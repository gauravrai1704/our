"""Generate (and optionally run) every config the paper needs from one base config.

    python experiments.py --base configs/cl_adapters.yaml --suite main --seeds 0 1 2          # list
    python experiments.py --base configs/cl_adapters.yaml --suite main --seeds 0 1 2 --run    # run
    python aggregate.py                                                                        # tables

Configs go to configs/generated/<variant>_s<seed>.yaml and runs to runs/<variant>_s<seed>/.
Runs whose results.json already exists are skipped, so --run can be resumed.

Suites
  main     : specialists (one per task), joint, finetune, ER, EWC, MAS, LwF, adapters-only, proposed
  proposal : our ICVGIP model [1] reproduced (BLIP-2 Q-Former FDI, no freq / dual loss) as an
             SR specialist and trained sequentially, then a cumulative ladder that adds one
             upgrade from the proposal at a time:
               icvgip_cl  = [1] + adapters/replay/EWC
               +dino      = DINOv2 teacher instead of BLIP-2 Q-Former      [4]
               +freq      = + frequency self-distillation                  [5]
               +dual      = + dual input  (= proposed)                     [6]
             External methods ([2]-[6], all-in-one models) are scored with eval_external.py.
  ablation : the proposed method with one component changed at a time
  order    : the proposed method and finetune under reversed and shuffled task orders
  quant    : INT8 after every task (RQ3): snapshot QAT of the FP32 model after each task, and
             fully quantized continual learning (INT8 from task 1 on), for proposed / ER / finetune
  bits     : bit-width sweep of fully quantized continual learning (forgetting vs bits figure):
             weights 6 / 4 bit, activations 6 bit, 4-bit adapters on an 8-bit base
  main also has rwf_style / rwf_style_denoise_first: our reimplementation of RwF (frozen base
  after task 1, LoRA on every layer, no replay / EWC, routing by prototypes of frozen early
  backbone features). RwF pretrains its backbone on denoising, hence the second order.
"""
import argparse
import copy
import os
import subprocess
import sys
import time

import yaml


def _cl(cfg, **kw):
    cfg["cl"] = {**cfg.get("cl", {}), **kw}
    return cfg


def _loss(cfg, **kw):
    cfg["loss"] = {**cfg.get("loss", {}), **kw}
    return cfg


def _model(cfg, **kw):
    cfg["model"] = {**cfg.get("model", {}), **kw}
    return cfg


def _no_cl(cfg, mode):
    return _cl(cfg, mode=mode, replay_per_task=0, ewc_lambda=0.0, lwf=0.0)


def _baseline(cfg, **kw):
    """finetune + one CL component. kw values must be read BEFORE _no_cl resets them."""
    return _cl(_no_cl(cfg, "finetune"), **kw)


TEACHER_1 = {"name": "blip2"}  # FDI teacher of [1]; --blip2 overrides it (e.g. "random" offline)


def icvgip(step=0):
    """Our ICVGIP model [1] plus the first `step` upgrades of the proposal.

    step 0: BLIP-2 Q-Former FDI, no frequency / dual-input loss   (= [1])
    step 1: + DINOv2 teacher (the base config's teacher)          [4]
    step 2: + frequency self-distillation                         [5]
    (step 3, + dual input [6], is the base config itself = "proposed")
    """
    def f(cfg):
        teacher, freq = cfg.get("teacher"), cfg.get("loss", {}).get("freq", 0.05)
        cfg = _loss(cfg, freq=0.0, dual=0.0)
        cfg["teacher"] = teacher if step >= 1 else TEACHER_1["name"]
        if step >= 2:
            cfg = _loss(cfg, freq=freq)
        return cfg
    return f


def _qat(cfg, continual, **bits):
    cfg["qat"] = {**cfg.get("qat", {}), "continual": continual, **bits}
    return cfg


def rwf_style(cfg):
    """RwF (Ashrafee & Krawczyk 2026) in our framework: the base is frozen after task 1, every
    later task gets LoRA on all linear layers, no replay / EWC / auxiliary losses, and the
    adapter is chosen by nearest prototype of frozen early backbone features."""
    cfg = _no_cl(cfg, "adapters")
    cfg = _cl(cfg, shared_trainable=[])
    cfg = _model(cfg, lora_backbone=True)
    cfg = _loss(cfg, task=0.0, fdi=0.0, freq=0.0, dual=0.0)
    cfg["teacher"] = "none"
    cfg["eval_routings"] = ["ncm_early", "ncm"]
    return cfg


def specialist(task):
    def f(cfg):
        st = [s for s in cfg["stages"] if s["task"] == task]
        if not st:
            return None
        cfg["stages"] = st
        cfg["eval"] = {task: cfg["eval"][task]} if task in cfg.get("eval", {}) else {}
        return _no_cl(cfg, "adapters")
    return f


def reorder(order):
    def f(cfg):
        old = cfg["stages"]
        by_task = {s["task"]: s for s in old}
        # each task keeps its data/patch settings; the schedule follows the position
        # (position 0 trains the whole base network, so it keeps the long schedule)
        sched = [{k: s[k] for k in ("iters", "lr", "warmup") if k in s} for s in old]
        cfg["stages"] = [{**by_task[t], **sched[i]} for i, t in enumerate(t for t in order if t in by_task)]
        return cfg
    return f


def _then(*fs):
    def f(cfg):
        for g in fs:
            cfg = g(cfg)
        return cfg
    return f


SUITES = {
    "main": {
        **{f"specialist_{t}": specialist(t) for t in ("sr", "denoise", "deblur", "jpeg")},
        "joint": lambda c: _no_cl(c, "joint"),
        "finetune": lambda c: _no_cl(c, "finetune"),
        "er": lambda c: _baseline(c, replay_per_task=c["cl"].get("replay_per_task") or 500),
        "ewc": lambda c: _baseline(c, ewc_lambda=c["cl"].get("ewc_lambda") or 100.0),
        "mas": lambda c: _baseline(c, ewc_lambda=c["cl"].get("ewc_lambda") or 100.0, importance="mas"),
        "lwf": lambda c: _baseline(c, lwf=1.0),
        "adapters_only": lambda c: _no_cl(c, "adapters"),
        "rwf_style": rwf_style,
        "rwf_style_denoise_first": _then(reorder(["denoise", "sr", "deblur", "jpeg"]), rwf_style),
        "proposed": lambda c: c,
    },
    "proposal": {
        "icvgip_sr": _then(specialist("sr"), icvgip(0)),          # [1] as published: SR only
        "icvgip_seq_finetune": _then(icvgip(0), lambda c: _no_cl(c, "finetune")),  # [1] trained naively
        "icvgip_cl": icvgip(0),                                     # [1] + our continual learning
        "icvgip_cl_dino": icvgip(1),
        "icvgip_cl_dino_freq": icvgip(2),
        # last rung (+ dual input) = "proposed" in the main suite
    },
    "ablation": {
        "abl_blip2_teacher": lambda c: {**c, "teacher": TEACHER_1["name"]},
        "abl_no_replay": lambda c: _cl(c, replay_per_task=0),
        "abl_no_ewc": lambda c: _cl(c, ewc_lambda=0.0),
        "abl_replay100": lambda c: _cl(c, replay_per_task=100),
        "abl_replay1000": lambda c: _cl(c, replay_per_task=1000),
        "abl_ewc10": lambda c: _cl(c, ewc_lambda=10.0),
        "abl_ewc1000": lambda c: _cl(c, ewc_lambda=1000.0),
        "abl_lwf": lambda c: _cl(c, lwf=1.0),
        "abl_lora_backbone": lambda c: _model(c, lora_backbone=True),
        "abl_rank4": lambda c: _model(c, lora_rank=4),
        "abl_rank16": lambda c: _model(c, lora_rank=16),
        "abl_frozen_encoder": lambda c: _cl(c, shared_trainable=["task_head.*"]),
        "abl_no_teacher": lambda c: {**c, "teacher": "none"},
        "abl_no_freq": lambda c: _loss(c, freq=0.0),
        "abl_no_dual": lambda c: _loss(c, dual=0.0),
        "abl_no_taskce": lambda c: _loss(c, task=0.0),
    },
    "quant": {
        "proposed_q_snapshot": lambda c: _qat(c, "snapshot"),
        "proposed_q_quantized": lambda c: _qat(c, "quantized"),
        "er_q_quantized": lambda c: _qat(_baseline(c, replay_per_task=c["cl"].get("replay_per_task") or 500), "quantized"),
        "finetune_q_quantized": lambda c: _qat(_no_cl(c, "finetune"), "quantized"),
    },
    "bits": {
        "proposed_q_w6a8": lambda c: _qat(c, "quantized", wbits=6),
        "proposed_q_w4a8": lambda c: _qat(c, "quantized", wbits=4),
        "proposed_q_w8a6": lambda c: _qat(c, "quantized", abits=6),
        "proposed_q_w8a8_ad4": lambda c: _qat(c, "quantized", adapter_bits=4),
        "finetune_q_w6a8": lambda c: _qat(_no_cl(c, "finetune"), "quantized", wbits=6),
        "finetune_q_w4a8": lambda c: _qat(_no_cl(c, "finetune"), "quantized", wbits=4),
        "er_q_w4a8": lambda c: _qat(_baseline(c, replay_per_task=c["cl"].get("replay_per_task") or 500),
                                    "quantized", wbits=4),
    },
    "order": {
        "order_rev_proposed": reorder(["jpeg", "deblur", "denoise", "sr"]),
        "order_rev_finetune": _then(reorder(["jpeg", "deblur", "denoise", "sr"]), lambda c: _no_cl(c, "finetune")),
        "order_mix_proposed": reorder(["denoise", "jpeg", "sr", "deblur"]),
        "order_mix_finetune": _then(reorder(["denoise", "jpeg", "sr", "deblur"]), lambda c: _no_cl(c, "finetune")),
    },
}


def build(base, suite, seeds, scale=1.0):
    out = []
    names = list(SUITES) if suite == "all" else [suite]
    for sname in names:
        for vname, fn in SUITES[sname].items():
            for seed in seeds:
                cfg = fn(copy.deepcopy(base))
                if cfg is None:
                    continue
                cfg["name"] = f"{vname}_s{seed}"
                cfg["seed"] = seed
                cfg["variant"], cfg["suite"] = vname, sname
                if scale != 1.0:  # quick pilot runs: shrink every schedule
                    for st in cfg["stages"]:
                        st["iters"] = max(1, int(st["iters"] * scale))
                        st["warmup"] = max(1, int(st.get("warmup", 1000) * scale))
                out.append(cfg)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--suite", default="main", choices=list(SUITES) + ["all"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--only", nargs="*", default=None, help="variant names to keep")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply all iters (pilot runs)")
    ap.add_argument("--out", default="configs/generated")
    ap.add_argument("--blip2", default="blip2", help='teacher used for [1]; "random" for offline smoke tests')
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th config starting at i (one per GPU)")
    ap.add_argument("--eval_on", default="eval", choices=["eval", "val"],
                    help="val = hyperparameter search on the val split; eval = final test numbers")
    ap.add_argument("--max_hours", type=float, default=0.0,
                    help="total time budget for this invocation (free GPUs: ~11 for a 12 h session). "
                         "The running job checkpoints and stops; re-run the same command next session")
    ap.add_argument("--keep_replay", action="store_true",
                    help="keep runs/<run>/replay.pt (~0.7 GB) after a run is finished; by default it is deleted "
                         "(qat.py then calibrates on training patches instead)")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--qat", action="store_true", help="also run qat.py after each training run")
    a = ap.parse_args()
    TEACHER_1["name"] = a.blip2
    base = yaml.safe_load(open(a.base))
    os.makedirs(a.out, exist_ok=True)
    cfgs = build(base, a.suite, a.seeds, a.scale)
    if a.only:
        cfgs = [c for c in cfgs if c["variant"] in a.only]
    si, sn = map(int, a.shard.split("/"))
    t_start = time.time()
    for i, cfg in enumerate(cfgs):
        path = os.path.join(a.out, cfg["name"] + ".yaml")
        yaml.safe_dump(cfg, open(path, "w"), sort_keys=False)
        if i % sn != si:
            continue
        run_name = cfg["name"] + ("_val" if a.eval_on == "val" else "")
        done = os.path.exists(os.path.join("runs", run_name, "results.json"))
        want_qat = a.qat and cfg["cl"].get("mode") != "joint" and a.eval_on == "eval" \
            and cfg.get("qat", {}).get("continual", "none") != "quantized"
        qat_done = os.path.exists(os.path.join("runs", run_name, "qat", "results.json"))
        print(f"{'[done] ' if done and (qat_done or not want_qat) else ''}{path}")
        if not a.run or (done and (qat_done or not want_qat)):
            continue
        left = a.max_hours - (time.time() - t_start) / 3600 if a.max_hours else 0
        if a.max_hours and left < 0.25:
            print("time budget used up; re-run the same command to continue")
            return
        if not done:
            r = subprocess.run([sys.executable, "train.py", "--config", path, "--eval_on", a.eval_on, "--resume",
                                "--max_hours", str(max(left, 0))])
            if r.returncode == 3:
                print("time budget used up; re-run the same command to continue")
                return
            if r.returncode != 0:
                raise SystemExit(f"train.py failed on {path} (exit {r.returncode})")
        if want_qat and not qat_done:
            subprocess.run([sys.executable, "qat.py", "--config", path], check=True)
        rfile = os.path.join("runs", run_name, "replay.pt")
        if not a.keep_replay and os.path.exists(rfile):
            os.remove(rfile)


if __name__ == "__main__":
    main()
