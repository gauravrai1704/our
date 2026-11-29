"""Representation-drift analysis across the task sequence (evidence for the forgetting story,
e.g. FP32 vs INT8 continual learning).

    python analysis.py drift --run runs/proposed_s0 --hq_dir datasets/DIV2K/valid_HR
    python analysis.py drift --run runs/proposed_q_quantized_s0 --hq_dir datasets/DIV2K/valid_HR

For every task j, a FIXED set of degraded inputs is built from the same clean images. Each
stage checkpoint i >= s_j (s_j = the stage that learned task j) is loaded and, with task j's
adapter active, we record
  * linear CKA (Kornblith et al. 2019) between stage s_j and stage i of
      - the FDI embedding (degradation encoder output)
      - the pooled features of the last transformer block
  * output drift: mean |out_i - out_{s_j}| in 0-255 grey levels
  * PSNR on that task at stage i (RGB, fixed synthetic degradation; a drift-matched R row)
plus relative parameter change of each module group between consecutive stages.
Writes <run>/drift.json; plot with  python figures.py drift --runs ...
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import torch

from common import load_checkpoint
from data.datasets import list_images, load_rgb, to_tensor
from data.degrade import TASKS, degrade
from metrics import psnr
from models.lora import set_active_task


def linear_cka(X, Y):
    """Linear CKA between (n, d1) and (n, d2) feature matrices."""
    X = X - X.mean(0, keepdims=True)
    Y = Y - Y.mean(0, keepdims=True)
    hsic = np.linalg.norm(Y.T @ X) ** 2
    return float(hsic / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y) + 1e-12))


def fixed_inputs(hq_dir, task, n, crop, seed=0):
    rng = np.random.default_rng(seed)
    lq, hq = [], []
    for path in list_images(hq_dir):
        img = load_rgb(path)
        h, w = img.shape[:2]
        if h < crop or w < crop:
            continue
        r, c = (h - crop) // 2, (w - crop) // 2
        img = np.ascontiguousarray(img[r:r + crop, c:c + crop])
        lq.append(to_tensor(degrade(img, task, rng)))
        hq.append(to_tensor(img))
        if len(lq) >= n:
            break
    return torch.stack(lq), torch.stack(hq)


@torch.no_grad()
def features(model, lq, key, dev, bs=8):
    set_active_task(model, key)
    f_fdi, f_blk, outs = [], [], []
    for i in range(0, len(lq), bs):
        x = lq[i:i + bs].to(dev)
        out, aux = model(x, return_feats=True)
        f_fdi.append(aux["fdi"].float().cpu())
        f_blk.append(aux["feats"][-1].float().mean((1, 2)).cpu())  # (B, C) pooled over tokens
        outs.append(out.clamp(0, 1).float().cpu())
    set_active_task(model, None)
    return torch.cat(f_fdi).numpy(), torch.cat(f_blk).numpy(), torch.cat(outs)


def group_of(name):
    return name.split(".")[0]


def drift(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ckpts = [p for p in glob.glob(os.path.join(a.run, "stage*.pt")) if re.search(r"stage\d+\.pt$", p)]
    ckpts.sort(key=lambda p: int(re.search(r"stage(\d+)\.pt$", p).group(1)))
    assert ckpts, f"no stage checkpoints in {a.run}"
    _, ck0, _ = load_checkpoint(ckpts[-1], "cpu")
    order = [s["task"] for s in ck0["cfg"]["stages"]]
    if ck0["cfg"].get("cl", {}).get("mode") == "joint":
        raise SystemExit("joint runs have one stage; nothing to track")
    inputs = {t: fixed_inputs(a.hq_dir, t, a.n, a.crop) for t in order if t in TASKS}
    ref, out = {}, {"run": a.run, "order": order, "tasks": {}, "params": []}
    prev_params = None
    for i, p in enumerate(ckpts):
        model, ck, keys = load_checkpoint(p, dev)
        params = {n: t.detach().float().cpu() for n, t in model.named_parameters()
                  if ".A." not in n and ".B." not in n and not n.startswith(("task_head", "fdi_head"))}
        if prev_params is not None:
            rel = {}
            for n, t in params.items():
                if n in prev_params:
                    g = group_of(n)
                    d, b = rel.get(g, (0.0, 0.0))
                    rel[g] = (d + float((t - prev_params[n]).pow(2).sum()), b + float(prev_params[n].pow(2).sum()))
            out["params"].append({"stage": i, "rel_change": {g: (d / max(b, 1e-12)) ** 0.5 for g, (d, b) in rel.items()}})
        prev_params = params
        for j, t in enumerate(order[:i + 1]):
            tid = TASKS.index(t)
            lq, hq = inputs[t]
            fdi, blk, o = features(model, lq, keys.get(tid), dev)
            if t not in ref:
                ref[t] = (fdi, blk, o)
                out["tasks"][t] = {"learned_at": j, "stages": []}
            r_fdi, r_blk, r_o = ref[t]
            out["tasks"][t]["stages"].append({
                "stage": i, "cka_fdi": linear_cka(r_fdi, fdi), "cka_block": linear_cka(r_blk, blk),
                "out_drift_255": float((o - r_o).abs().mean() * 255),
                "psnr": float(np.mean(psnr(o, hq, "denoise")))})
        print(f"stage {i}: " + "  ".join(f"{t}: CKA_fdi {v['stages'][-1]['cka_fdi']:.3f} "
                                         f"drift {v['stages'][-1]['out_drift_255']:.2f}"
                                         for t, v in out["tasks"].items()))
        del model
    path = os.path.join(a.run, "drift.json")
    json.dump(out, open(path, "w"), indent=2)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("drift")
    d.add_argument("--run", required=True)
    d.add_argument("--hq_dir", required=True)
    d.add_argument("--n", type=int, default=64)
    d.add_argument("--crop", type=int, default=256)
    a = ap.parse_args()
    if a.cmd == "drift":
        drift(a)


if __name__ == "__main__":
    main()
