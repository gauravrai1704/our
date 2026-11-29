"""Paper figures from the run outputs. Every figure is saved as PDF (for LaTeX) and PNG.

    python figures.py rmatrix   --variants finetune er proposed proposed_q_quantized
    python figures.py bits      --methods proposed finetune er
    python figures.py routing   --variants proposed rwf_style --routing ncm
    python figures.py tsne      --ckpt runs/proposed_s0/stage3.pt        # run probe.py first
    python figures.py drift     --runs runs/proposed_s0 runs/proposed_q_quantized_s0
    python figures.py tradeoff  --dataset Set5_x4
    python figures.py visuals   --config configs/cl_adapters.yaml --dataset Urban100_x4 --index 3 \
        --crop 120,200,96 --ckpt ours=runs/proposed_s0/stage3.pt --ckpt finetune=runs/finetune_s0/stage3.pt \
        --external PromptIR=results_external/PromptIR
    python figures.py all       # every figure whose inputs exist, with default variants

Variants are run names without the _s<seed> suffix; seeds are averaged (std shown where it
applies). Output: runs/figures/<name>.{pdf,png}.
"""
import argparse
import glob
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TASK_LABEL = {"sr": "SR ×4", "denoise": "Denoise", "deblur": "Deblur", "jpeg": "JPEG"}
# Okabe-Ito: colour-blind safe, prints in grey distinguishably
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"), bbox_inches="tight", dpi=300 if ext == "png" else None)
    plt.close(fig)
    print(f"wrote {out_dir}/{name}.pdf/.png")


def runs_of(runs_dir, variant):
    out = []
    for p in sorted(glob.glob(os.path.join(runs_dir, f"{variant}_s*", "results.json"))):
        if re.fullmatch(rf"{re.escape(variant)}_s\d+", os.path.basename(os.path.dirname(p))):
            out.append(json.load(open(p)))
    return out


def task_mean(res, task, key="psnr"):
    if not res or task not in res:
        return np.nan
    v = [d[key] for d in res[task].values() if d.get(key) is not None]
    return float(np.mean(v)) if v else np.nan


# ---------------------------------------------------------------- R matrix heatmaps
def fig_rmatrix(a):
    found = [(v, runs_of(a.runs, v)) for v in a.variants]
    found = [(v, rs) for v, rs in found if rs and len(rs[0]["R"]) > 1]
    if not found:
        print("rmatrix: no multi-stage runs found for", a.variants)
        return
    key = "R_int8" if a.int8 else "R"
    fig, axes = plt.subplots(1, len(found), figsize=(2.3 * len(found) + 1.2, 2.4), squeeze=False)
    # colour = change w.r.t. the score right after the task was learned (dB): forgetting is red
    for k, (ax, (v, rs)) in enumerate(zip(axes[0], found)):
        R = np.mean([np.asarray(r.get(key) or r["R"], float) for r in rs], 0)
        order = rs[0]["eval_tasks"]
        stages = [r_h["tasks"][0] for r_h in rs[0]["history"]]
        learned = [stages.index(t) if t in stages else 0 for t in order]
        D = np.full_like(R, np.nan)
        for j, s in enumerate(learned):
            D[s:, j] = R[s:, j] - R[s, j]
        im = ax.imshow(D, cmap="RdBu", vmin=-a.vmax, vmax=a.vmax)
        for i in range(R.shape[0]):
            for j in range(R.shape[1]):
                if i >= learned[j]:
                    ax.text(j, i, f"{R[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                            color="white" if abs(D[i, j]) > 0.6 * a.vmax else "black")
        ax.set_xticks(range(len(order)), [TASK_LABEL.get(t, t) for t in order], rotation=30, ha="right")
        ax.set_yticks(range(len(stages)), [f"after {TASK_LABEL.get(t, t)}" for t in stages] if k == 0 else [])
        ax.set_title(f"{v} (n={len(rs)})")
        ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="Δ PSNR since learned (dB)")
    save(fig, a.out, "rmatrix_int8" if a.int8 else "rmatrix")


# ---------------------------------------------------------------- forgetting vs bits
BITS_SUFFIX = {32: "", 8: "_q_quantized", 6: "_q_w6a8", 4: "_q_w4a8"}


def fig_bits(a):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 2.4), gridspec_kw={"wspace": 0.45})
    any_data = False
    for k, m in enumerate(a.methods):
        xs, acc, accs, bwt, bwts = [], [], [], [], []
        for b, suf in BITS_SUFFIX.items():
            rs = runs_of(a.runs, m + suf)
            if not rs:
                continue
            A = [r["summary"]["ACC"] for r in rs]
            B = [r["summary"].get("BWT", np.nan) for r in rs]
            xs.append(b)
            acc.append(np.mean(A))
            accs.append(np.std(A, ddof=1) if len(A) > 1 else 0)
            bwt.append(np.mean(B))
            bwts.append(np.std(B, ddof=1) if len(B) > 1 else 0)
        if len(xs) < 2:
            continue
        any_data = True
        pos = [list(BITS_SUFFIX).index(x) for x in xs]
        kw = dict(color=COLORS[k % len(COLORS)], marker="o", ms=3.5, lw=1.4, capsize=2, label=m)
        ax1.errorbar(pos, acc, yerr=accs, **kw)
        ax2.errorbar(pos, bwt, yerr=bwts, **kw)
    if not any_data:
        plt.close(fig)
        print("bits: need at least two bit-widths per method (runs <m>, <m>_q_quantized, <m>_q_w6a8, <m>_q_w4a8)")
        return
    for ax, yl in ((ax1, "ACC (PSNR dB)"), (ax2, "BWT (dB, ↓ = forgetting)")):
        ax.set_xticks(range(len(BITS_SUFFIX)), ["FP32", "W8A8", "W6A8", "W4A8"])
        ax.set_ylabel(yl)
        ax.grid(axis="y", lw=0.4, alpha=0.5)
    ax2.axhline(0, color="grey", lw=0.6)
    ax1.legend(frameon=False, loc="lower left")
    save(fig, a.out, "bits")


# ---------------------------------------------------------------- routing confusion
def fig_routing(a):
    found = [(v, runs_of(a.runs, v)) for v in a.variants]
    found = [(v, rs) for v, rs in found if rs and rs[0]["history"][-1].get(a.routing)]
    if not found:
        print(f"routing: no runs with '{a.routing}' routing results for", a.variants)
        return
    fig, axes = plt.subplots(1, len(found), figsize=(2.4 * len(found), 2.3), squeeze=False)
    for ax, (v, rs) in zip(axes[0], found):
        tasks = [t for t in rs[0]["eval_tasks"]]
        M = np.zeros((len(tasks), len(tasks)))
        for r in rs:
            res = r["history"][-1][a.routing]
            for i, t in enumerate(tasks):
                for d in res.get(t, {}).values():
                    for k, n in d.get("routed_to", {}).items():
                        if k in tasks:
                            M[i, tasks.index(k)] += n
        M = M / np.maximum(M.sum(1, keepdims=True), 1)
        ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(tasks)):
            for j in range(len(tasks)):
                ax.text(j, i, f"{100 * M[i, j]:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if M[i, j] > 0.6 else "black")
        lab = [TASK_LABEL.get(t, t) for t in tasks]
        ax.set_xticks(range(len(tasks)), lab, rotation=30, ha="right")
        ax.set_yticks(range(len(tasks)), lab)
        ax.set_xlabel("routed to")
        ax.set_title(f"{v}: {100 * np.trace(M) / len(tasks):.1f}% acc.")
        ax.spines[:].set_visible(False)
    axes[0][0].set_ylabel("true degradation")
    save(fig, a.out, f"routing_{a.routing}")


# ---------------------------------------------------------------- t-SNE of FDI embeddings
def fig_tsne(a):
    path = os.path.join(os.path.dirname(a.ckpt), "probe", "embeddings.npz")
    if not os.path.exists(path):
        print(f"tsne: {path} missing; run  python probe.py --ckpt {a.ckpt} --hq_dir datasets/DIV2K/valid_HR")
        return
    d = np.load(path)
    X, y = d["X"], d["y"]
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    try:
        from sklearn.manifold import TSNE
        Z = TSNE(2, perplexity=min(30, max(5, len(X) // 10)), init="pca", random_state=0).fit_transform(X)
        method = "t-SNE"
    except ImportError:
        U, S, _ = np.linalg.svd(X - X.mean(0), full_matrices=False)
        Z, method = U[:, :2] * S[:2], "PCA (install scikit-learn for t-SNE)"
    from data.degrade import TASKS
    fig, ax = plt.subplots(figsize=(3.0, 2.7))
    for k, t in enumerate(sorted(set(y.tolist()))):
        m = y == t
        ax.scatter(Z[m, 0], Z[m, 1], s=6, alpha=0.75, color=COLORS[k % len(COLORS)], label=TASK_LABEL.get(TASKS[t], TASKS[t]),
                   linewidths=0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"FDI embedding ({method})")
    ax.legend(frameon=False, markerscale=2, loc="best")
    save(fig, a.out, "tsne_fdi")


# ---------------------------------------------------------------- representation drift
def fig_drift(a):
    data = [(r, json.load(open(os.path.join(r, "drift.json")))) for r in a.runs_list
            if os.path.exists(os.path.join(r, "drift.json"))]
    if not data:
        print("drift: no drift.json found; run  python analysis.py drift --run <run> --hq_dir ...")
        return
    keys = [("cka_fdi", "CKA, FDI embedding"), ("cka_block", "CKA, last block"), ("psnr", "PSNR (dB)")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
    styles = ["-", "--", ":", "-."]
    for ri, (run, d) in enumerate(data):
        for k, (t, v) in enumerate(d["tasks"].items()):
            st = [s["stage"] for s in v["stages"]]
            for ax, (key, _) in zip(axes, keys):
                ax.plot(st, [s[key] for s in v["stages"]], styles[ri % len(styles)], color=COLORS[k % len(COLORS)],
                        marker="o", ms=2.5, lw=1.2, label=f"{TASK_LABEL.get(t, t)}" if ri == 0 else None)
    for ax, (_, yl) in zip(axes, keys):
        ax.set_xlabel("after stage")
        ax.set_ylabel(yl)
        ax.grid(lw=0.4, alpha=0.5)
    axes[0].legend(frameon=False, title=None)
    names = "  ".join(f"{styles[i % len(styles)]} {os.path.basename(r)}" for i, (r, _) in enumerate(data))
    fig.suptitle(f"line style: {names}", fontsize=7, y=1.02)
    save(fig, a.out, "drift")


# ---------------------------------------------------------------- quality vs size
def fig_tradeoff(a):
    from aggregate import external_rows, load
    groups = load(a.runs)
    pts = []
    for g, rs in groups.items():
        if g not in a.ours:
            continue
        vals = [d.get(a.dataset, {}).get("psnr") for r in rs for d in r["history"][-1]["oracle"].values()]
        vals = [v for v in vals if v is not None]
        p = rs[0].get("params", {}).get("deployable")
        if vals and p:
            pts.append((f"ours: {g}", p / 1e6, float(np.mean(vals)), True))
    for name, res, meta in external_rows(a.runs, a.registry):
        v = res.get(a.dataset, {}).get("psnr")
        if v is not None and meta.get("params_M"):
            pts.append((name, float(meta["params_M"]), float(v), False))
    if len(pts) < 2:
        print(f"tradeoff: need >= 2 methods with params and PSNR on {a.dataset} "
              "(fill params_M in configs/external_baselines.yaml)")
        return
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for name, p, v, ours in pts:
        ax.scatter(p, v, s=30 if ours else 18, color=COLORS[0] if ours else COLORS[1], marker="*" if ours else "o",
                   zorder=3)
        ax.annotate(name.replace("ours: ", ""), (p, v), xytext=(3, 3), textcoords="offset points", fontsize=6.5)
    ax.set_xscale("log")
    ax.set_xlabel("parameters (M, log)")
    ax.set_ylabel(f"PSNR on {a.dataset} (dB)")
    ax.grid(lw=0.4, alpha=0.5)
    save(fig, a.out, f"tradeoff_{a.dataset}")


# ---------------------------------------------------------------- qualitative grid
def fig_visuals(a):
    import torch
    import yaml

    from common import load_checkpoint
    from data.datasets import load_rgb, to_tensor
    from evaluate import build_eval_sets, route, tiled_forward
    from data.degrade import TASKS
    from metrics import psnr
    from models.lora import set_active_task
    from eval_external import find_output

    cfg = yaml.safe_load(open(a.config))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    hit = [(t, ds, sc) for t, items in build_eval_sets(cfg).items() for n, ds, sc in items if n == a.dataset]
    assert hit, f"{a.dataset} is not an eval dataset in {a.config}"
    task, ds, scale = hit[0]
    b = ds[a.index]
    lq, hq = b["lq"][None], b["hq"][None]
    panels = [("Input", lq[0]), ]
    with torch.no_grad():
        for spec in a.ckpt or []:
            label, path = spec.split("=", 1)
            model, ck, keys = load_checkpoint(path, dev)
            seen = [TASKS.index(t) for t in ck["seen_tasks"]]
            x = lq.to(dev)
            if a.routing == "oracle" or task not in TASKS:
                tid = TASKS.index(task) if task in TASKS else seen[-1]
                set_active_task(model, keys.get(tid))
            else:
                _, active = route(model, x, keys, seen, a.routing)
                set_active_task(model, active)
            panels.append((label, tiled_forward(model, x, cfg.get("eval_tile", 0)).clamp(0, 1).cpu()[0]))
            del model
    for spec in a.external or []:
        label, folder = spec.split("=", 1)
        f = find_output(os.path.join(folder, a.dataset), os.path.splitext(b["name"])[0])
        if f:
            o = to_tensor(load_rgb(f))[:, :hq.shape[-2], :hq.shape[-1]]
            panels.append((label, o))
        else:
            print(f"visuals: no output for {b['name']} in {folder}/{a.dataset}")
    panels.append(("GT", hq[0]))
    y0, x0, sz = map(int, a.crop.split(",")) if a.crop else (0, 0, min(hq.shape[-2:]))
    n = len(panels) + 1
    fig, axes = plt.subplots(1, n, figsize=(1.45 * n, 1.75))
    full = hq[0].permute(1, 2, 0).numpy()
    axes[0].imshow(full)
    axes[0].add_patch(plt.Rectangle((x0, y0), sz, sz, fill=False, ec="#D55E00", lw=1.2))
    axes[0].set_title(b["name"], fontsize=7)
    for ax, (label, img) in zip(axes[1:], panels):
        crop = img[:, y0:y0 + sz, x0:x0 + sz]
        ax.imshow(crop.permute(1, 2, 0).clamp(0, 1).numpy(), interpolation="nearest")
        sub = "" if label == "GT" else f"\n{psnr(img[None], hq, task if task in TASKS else 'compound', scale)[0]:.2f} dB"
        ax.set_title(label + sub, fontsize=7)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
    save(fig, a.out, f"visual_{a.dataset}_{a.index}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="runs/figures")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("rmatrix")
    p.add_argument("--variants", nargs="+", default=["finetune", "er", "proposed", "proposed_q_quantized"])
    p.add_argument("--int8", action="store_true", help="plot R_int8 of snapshot runs")
    p.add_argument("--vmax", type=float, default=2.0, help="colour range of Δ PSNR (dB)")
    p = sub.add_parser("bits")
    p.add_argument("--methods", nargs="+", default=["proposed", "finetune", "er"])
    p = sub.add_parser("routing")
    p.add_argument("--variants", nargs="+", default=["proposed", "rwf_style"])
    p.add_argument("--routing", default="ncm", choices=["inferred", "ncm", "ncm_early", "soft"])
    p = sub.add_parser("tsne")
    p.add_argument("--ckpt", default="runs/proposed_s0/stage3.pt")
    p = sub.add_parser("drift")
    p.add_argument("--runs_list", "--run_dirs", dest="runs_list", nargs="+",
                   default=["runs/proposed_s0", "runs/proposed_q_quantized_s0"])
    p = sub.add_parser("tradeoff")
    p.add_argument("--dataset", default="Set5_x4")
    p.add_argument("--registry", default="configs/external_baselines.yaml")
    p.add_argument("--ours", nargs="+", default=["proposed", "proposed_q_quantized", "icvgip_sr", "rwf_style"])
    p = sub.add_parser("visuals")
    p.add_argument("--config", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--crop", default=None, help="y,x,size of the zoomed region (HQ pixels)")
    p.add_argument("--ckpt", action="append", help="label=path/to/stage3.pt (repeatable)")
    p.add_argument("--external", action="append", help="label=results_external/<Method> (repeatable)")
    p.add_argument("--routing", default="oracle", choices=["oracle", "inferred", "ncm", "ncm_early", "soft"])
    sub.add_parser("all")
    a = ap.parse_args()
    if a.cmd == "all":
        for name, fn, extra in (("rmatrix", fig_rmatrix, {"variants": ["finetune", "er", "proposed", "proposed_q_quantized"],
                                                           "int8": False, "vmax": 2.0}),
                                ("bits", fig_bits, {"methods": ["proposed", "finetune", "er"]}),
                                ("routing", fig_routing, {"variants": ["proposed", "rwf_style"], "routing": "ncm"}),
                                ("tsne", fig_tsne, {"ckpt": "runs/proposed_s0/stage3.pt"}),
                                ("drift", fig_drift, {"runs_list": ["runs/proposed_s0", "runs/proposed_q_quantized_s0"]}),
                                ("tradeoff", fig_tradeoff, {"dataset": "Set5_x4", "registry": "configs/external_baselines.yaml",
                                                            "ours": ["proposed", "proposed_q_quantized", "icvgip_sr", "rwf_style"]})):
            print(f"[{name}]")
            fn(argparse.Namespace(runs=a.runs, out=a.out, **extra))
        return
    {"rmatrix": fig_rmatrix, "bits": fig_bits, "routing": fig_routing, "tsne": fig_tsne, "drift": fig_drift,
     "tradeoff": fig_tradeoff, "visuals": fig_visuals}[a.cmd](a)


if __name__ == "__main__":
    main()
