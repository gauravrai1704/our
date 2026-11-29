"""Builds the Kaggle notebooks in this folder. Edit the cells here, then run:

    python kaggle/make_notebooks.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def nb(cells):
    out = []
    for kind, src in cells:
        src = src.strip("\n")
        c = {"cell_type": kind, "metadata": {}, "source": [line + "\n" for line in src.split("\n")]}
        c["source"][-1] = c["source"][-1].rstrip("\n")
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        out.append(c)
    return {"cells": out, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}}}


HELPERS = r'''
import glob, json, os, shutil, subprocess, sys, time

OUT = "/kaggle/working"          # saved with the notebook version (keep it under ~19 GB)
TMP = "/tmp/dl"                  # scratch space, not saved
os.makedirs(TMP, exist_ok=True)

def sh(cmd, check=True):
    """Run a shell command and stream its output."""
    print(f"$ {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {cmd}")
    return r.returncode

EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
def n_images(d):
    return sum(1 for f in glob.glob(os.path.join(d, "**", "*"), recursive=True) if f.lower().endswith(EXT))

def report(paths):
    for p in paths:
        print(f"{n_images(p):6d} images  {p}" if os.path.isdir(p) else f"     -  MISSING  {p}")
'''

SAVE_NOTE = """
**When it finishes:** open the notebook's *Output* tab and click **New Dataset**. Name it `{name}` and keep it private.
The training notebook finds it automatically once you add it as an input."""

# ---------------------------------------------------------------- 01: SR data
NB1 = nb([
    ("markdown", """
# OUR project · data 1/3: DIV2K, Flickr2K, SR benchmarks, Kodak24

Downloads ~14 GB straight into Kaggle, so nothing goes through your computer.

**Settings (right panel):** Accelerator **None** (this needs no GPU, so it doesn't use GPU quota) · Internet **On**.
Then click **Save Version → Save & Run All (Commit)**. It takes about 30–60 min and you can close the browser.
""" + SAVE_NOTE.format(name="our-data-sr")),
    ("code", HELPERS),
    ("code", r'''
# DIV2K (ETH Zurich): 800 train + 100 valid HR images
for name in ("DIV2K_train_HR", "DIV2K_valid_HR"):
    if n_images(f"{OUT}/{name}") < (800 if "train" in name else 100):
        sh(f"wget -q --tries=5 -O {TMP}/{name}.zip http://data.vision.ee.ethz.ch/cvl/DIV2K/{name}.zip")
        sh(f"unzip -q -o {TMP}/{name}.zip -d {OUT}")
        os.remove(f"{TMP}/{name}.zip")
report([f"{OUT}/DIV2K_train_HR", f"{OUT}/DIV2K_valid_HR"])
'''),
    ("code", r'''
# Flickr2K (EDSR authors): stream the tar and keep only the 2650 HR images (no LR copies, no tar on disk)
if n_images(f"{OUT}/Flickr2K/Flickr2K_HR") < 2650:
    sh(f"wget -q --tries=5 -O - https://cv.snu.ac.kr/research/EDSR/Flickr2K.tar "
       f"| tar -x -C {OUT} --wildcards '*Flickr2K_HR*'")
report([f"{OUT}/Flickr2K/Flickr2K_HR"])
'''),
    ("code", r'''
# SR benchmarks with the official MATLAB-bicubic LR images: Set5, Set14, B100, Urban100
if not os.path.isdir(f"{OUT}/benchmark"):
    sh(f"wget -q --tries=5 -O - https://cv.snu.ac.kr/research/EDSR/benchmark.tar | tar -x -C {OUT}")
report(sorted(glob.glob(f"{OUT}/benchmark/*/HR")) + sorted(glob.glob(f"{OUT}/benchmark/*/LR_bicubic/X4")))
'''),
    ("code", r'''
# Kodak24 (denoising test)
os.makedirs(f"{OUT}/Kodak24", exist_ok=True)
for i in range(1, 25):
    f = f"{OUT}/Kodak24/kodim{i:02d}.png"
    if not os.path.exists(f):
        sh(f"wget -q --tries=5 -O {f} http://r0k.us/graphics/kodak/kodak/kodim{i:02d}.png")
report([f"{OUT}/Kodak24"])
'''),
    ("code", r'''
# summary: expected 800 / 100 / 2650 / Set5 5 / Set14 14 / B100 100 / Urban100 100 / Kodak24 24
report([f"{OUT}/DIV2K_train_HR", f"{OUT}/DIV2K_valid_HR", f"{OUT}/Flickr2K/Flickr2K_HR", f"{OUT}/Kodak24"]
       + sorted(glob.glob(f"{OUT}/benchmark/*/HR")))
sh(f"du -sh {OUT}")
'''),
])

# ---------------------------------------------------------------- 02: GoPro
NB2 = nb([
    ("markdown", """
# OUR project · data 2/3: GoPro (motion deblurring)

**One manual step:** open https://seungjunnah.github.io/Datasets/gopro, copy the download link for **GOPRO_Large.zip**
(≈ 8.9 GB; *not* GOPRO_Large_all, which is 45 GB), and paste it into `GOPRO_URL` below.
Google Drive and Hugging Face links both work.

**Settings:** Accelerator **None** · Internet **On** · then **Save Version → Save & Run All (Commit)**.
""" + SAVE_NOTE.format(name="our-data-gopro")),
    ("code", HELPERS),
    ("code", r'''
GOPRO_URL = ""   # <- paste the GOPRO_Large.zip link here
'''),
    ("code", r'''
assert GOPRO_URL, "paste the GOPRO_Large.zip link into GOPRO_URL (cell above)"
zip_path = f"{TMP}/GOPRO_Large.zip"
if not os.path.exists(zip_path):
    if "drive.google.com" in GOPRO_URL:
        sh("pip install -q gdown")
        sh(f'gdown --fuzzy "{GOPRO_URL}" -O {zip_path}')
    else:
        sh(f'wget -q --tries=5 -O {zip_path} "{GOPRO_URL}"')
sh(f"ls -lh {zip_path}")
sh(f"unzip -q -o {zip_path} -d {OUT}")
os.remove(zip_path)
'''),
    ("code", r'''
# find the extracted root (folder with train/ and test/) and name it GOPRO_Large
# .../<root>/train/<sequence>/blur  ->  <root>
roots = [os.path.dirname(os.path.dirname(os.path.dirname(p))) for p in glob.glob(f"{OUT}/**/train/*/blur", recursive=True)]
assert roots, "no train/<sequence>/blur folders found; check what the zip contained:  !ls -R /kaggle/working | head"
root = sorted(set(roots), key=len)[0]
if os.path.basename(root) != "GOPRO_Large":
    shutil.move(root, f"{OUT}/GOPRO_Large")
for split in ("train", "test"):
    b = len(glob.glob(f"{OUT}/GOPRO_Large/{split}/*/blur/*.png"))
    s = len(glob.glob(f"{OUT}/GOPRO_Large/{split}/*/sharp/*.png"))
    print(f"{split}: {b} blur / {s} sharp   (expected {'2103' if split == 'train' else '1111'} pairs)")
sh(f"du -sh {OUT}")
'''),
])

# ---------------------------------------------------------------- 03: test sets
NB3 = nb([
    ("markdown", """
# OUR project · data 3/3: small test sets + real-world SR

* **CBSD68, McMaster** (denoising), **LIVE1, Classic5** (JPEG): copied from the test-set folders of public
  restoration repos. The notebook clones a few repos and keeps the first folder whose image count matches.
* **RealSR / DRealSR** (real-world ×4 SR): test crops from the Hugging Face dataset `Iceclear/StableSR-TestSets`,
  which the generative SR papers ([2]–[6]) also evaluate on.

Anything not found is reported. Training still runs without it; that table just has a gap.

**Settings:** Accelerator **None** · Internet **On** · then **Save Version → Save & Run All (Commit)**.
""" + SAVE_NOTE.format(name="our-data-test")),
    ("code", HELPERS),
    ("code", r'''
# candidate repos with test-set folders (shallow clones; not saved)
REPOS = ["https://github.com/cszn/KAIR", "https://github.com/cszn/FFDNet", "https://github.com/cszn/DPIR",
         "https://github.com/jiaxi-jiang/FBCNN", "https://github.com/JingyunLiang/SwinIR"]
for url in REPOS:
    dst = f"{TMP}/{url.rstrip('/').split('/')[-1]}"
    if not os.path.isdir(dst):
        sh(f"git clone -q --depth 1 {url} {dst}", check=False)

WANT = {  # output name: (folder names to look for, expected image count)
    "CBSD68": (["CBSD68", "cbsd68"], 68),
    "McMaster": (["McMaster", "mcmaster"], 18),
    "LIVE1": (["LIVE1_color", "LIVE1", "live1", "LIVE1_RGB"], 29),
    "Classic5": (["Classic5", "classic5"], 5),
}
found = {}
for out_name, (names, expected) in WANT.items():
    cands = [d for n in names for d in glob.glob(f"{TMP}/**/{n}", recursive=True) if os.path.isdir(d)]
    cands = sorted(cands, key=lambda d: (n_images(d) != expected, -n_images(d)))
    if cands and n_images(cands[0]) > 0:
        src = cands[0]
        dst = f"{OUT}/{out_name}"
        shutil.rmtree(dst, ignore_errors=True)
        os.makedirs(dst)
        for f in glob.glob(f"{src}/**/*", recursive=True):
            if f.lower().endswith(EXT):
                shutil.copy(f, dst)
        found[out_name] = (n_images(dst), expected, src)
for k in WANT:
    n, e, src = found.get(k, (0, WANT[k][1], "NOT FOUND"))
    flag = "ok " if n == e else ("??" if n else "--")
    print(f"{flag} {k:9s} {n:3d} images (expected {e})  from {src}")
'''),
    ("code", r'''
# real-world SR test crops (RealSR, DRealSR) from Hugging Face
sh("pip install -q huggingface_hub")
from huggingface_hub import HfApi, hf_hub_download
REPO = "Iceclear/StableSR-TestSets"
files = HfApi().list_repo_files(REPO, repo_type="dataset")
print(len(files), "files in", REPO)
for f in files[:40]:
    print("  ", f)
want = [f for f in files if "realsr" in f.lower()]
print("RealSR-related:", want)
for f in want:
    p = hf_hub_download(REPO, f, repo_type="dataset", local_dir=f"{TMP}/hf")
    if p.endswith((".zip",)):
        sh(f"unzip -q -o '{p}' -d {TMP}/hf_x")
    elif p.endswith((".tar", ".tar.gz", ".tgz")):
        os.makedirs(f"{TMP}/hf_x", exist_ok=True)
        sh(f"tar -xf '{p}' -C {TMP}/hf_x")
'''),
    ("code", r'''
# find LR/HR folder pairs for RealSR and DRealSR and normalise them to <name>_test/{LR,HR}
LQ_NAMES = ("lr", "lq", "input", "lr4", "x4")
HQ_NAMES = ("hr", "gt", "target")
def pairs_under(root):
    out = []
    for d in glob.glob(f"{root}/**/", recursive=True):
        subs = {s.lower(): os.path.join(d, s) for s in os.listdir(d) if os.path.isdir(os.path.join(d, s))}
        lq = next((subs[s] for s in subs if s in LQ_NAMES or s.endswith(("_lr", "lr"))), None)
        hq = next((subs[s] for s in subs if s in HQ_NAMES or s.endswith(("_hr", "hr", "gt"))), None)
        if lq and hq and lq != hq and n_images(lq) == n_images(hq) > 0:
            out.append((d.rstrip("/"), lq, hq))
    return out

for name in ("DRealSR", "RealSR"):          # DRealSR first: "realsr" also matches it
    cands = [p for root in (f"{TMP}/hf", f"{TMP}/hf_x") if os.path.isdir(root) for p in pairs_under(root)]
    cands = [p for p in cands if name.lower() in p[0].lower()
             and (name == "DRealSR" or "drealsr" not in p[0].lower())]
    if not cands:
        print(f"-- {name}: no LR/HR pair found (see the file list above; tell Claude the layout)")
        continue
    d, lq, hq = cands[0]
    for kind, src in (("LR", lq), ("HR", hq)):
        dst = f"{OUT}/{name}_test/{kind}"
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(src, dst)
    print(f"ok {name}_test: {n_images(f'{OUT}/{name}_test/LR')} pairs  (from {d})")
'''),
    ("code", r'''
report([f"{OUT}/{k}" for k in ("CBSD68", "McMaster", "LIVE1", "Classic5", "RealSR_test/HR", "DRealSR_test/HR")])
sh(f"du -sh {OUT}")
'''),
])

# ---------------------------------------------------------------- 04: training
NB4 = nb([
    ("markdown", """
# OUR project · training (one Kaggle session = one run of this notebook)

**Before the first run**
1. Settings: Accelerator **GPU T4 ×2** · Internet **On** · Persistence **Files**.
2. *Add-ons → Secrets*: add `GITHUB_TOKEN` (a GitHub fine-grained token with read access to `gauravrai1704/our`).
3. *Add Input → Your Datasets*: **our-data-sr**, **our-data-gopro**, **our-data-test**.

**Every session**
1. Set `STEP` in the next cell (the table there says which step to run).
2. From the 2nd session on: *Add Input → Your Work → this notebook → latest version output*,
   so the previous runs are restored. Only the newest version needs to be attached.
3. **Save Version → Save & Run All (Commit)**. It runs for up to ~11.5 h in the background.
4. Afterwards, open the log at the bottom of the version. It says whether to run the **same STEP again** (unfinished)
   or go to the **next STEP**.
"""),
    ("code", r'''
STEP = "pilot"
# pilot     session 1: speed estimate + short pilot on the val split           -> go/no-go 1 (GUIDE section 6)
# sweep     hyperparameters on val (EWC strength, replay size); then freeze the config (commit + push)
# main      main table, seed 0                                                  (~3 sessions) -> go/no-go 2
# quant     INT8 after every task, seed 0                                       (~2 sessions) -> go/no-go 3
# bits      bit-width sweep, seed 0                                             (~2 sessions)
# seeds     seeds 1-2 for the key methods                                       (~3 sessions)
# proposal  ICVGIP [1] ladder                                                   (~1 session)
# analysis  probe, drift, tables, figures (no training)

SCALE = 0.25        # keep the same for the whole project (run names do not include it)
MAX_HOURS = 10.5    # training budget per session (Kaggle stops sessions at 12 h)
BRANCH = "claude/compassionate-hawking-bj55nv"
'''),
    ("code", HELPERS),
    ("code", r'''
# code
REPO_DIR = f"{OUT}/our"
token = ""
try:
    from kaggle_secrets import UserSecretsClient
    token = UserSecretsClient().get_secret("GITHUB_TOKEN")
except Exception as e:
    print("no GITHUB_TOKEN secret (fine if the repo is public):", e)
auth = f"{token}@" if token else ""
shutil.rmtree(REPO_DIR, ignore_errors=True)
sh(f"git clone -q -b {BRANCH} https://{auth}github.com/gauravrai1704/our.git {REPO_DIR}")
os.chdir(REPO_DIR)
sh("git log --oneline -1")
sh("pip install -q -r requirements.txt 2>&1 | grep -v -i 'already satisfied' || true", check=False)
import torch
print("GPU:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] or "NONE - turn on the GPU accelerator")
'''),
    ("code", r'''
# datasets: find the inputs, build train/val/test splits, drop what is missing, check
def find_dir(name, under="/kaggle/input"):
    hits = [d for d in glob.glob(f"{under}/**/{name}", recursive=True) if os.path.isdir(d)]
    return sorted(hits, key=len)[0] if hits else None

args = ["--raw /kaggle/input --out datasets"]
for flag, name in (("--div2k_train", "DIV2K_train_HR"), ("--div2k_valid", "DIV2K_valid_HR"),
                   ("--flickr2k", "Flickr2K_HR"), ("--gopro", "GOPRO_Large"), ("--benchmark", "benchmark")):
    d = find_dir(name)
    print(f"{name:15s} -> {d}")
    if d:
        args.append(f"{flag} {d}")
links = []
for name in ("Kodak24", "CBSD68", "McMaster", "LIVE1", "Classic5", "RealSR_test", "DRealSR_test", "BSD400", "WED"):
    d = find_dir(name)
    print(f"{name:15s} -> {d}")
    if d:
        links.append(f"{name}={d}")
if links:
    args.append("--link " + " ".join(links))
sh("python scripts/build_splits.py " + " ".join(args))
sh("python scripts/prune_config.py --config configs/kaggle.yaml --out configs/kaggle_local.yaml")
sh("python scripts/check_data.py --config configs/kaggle_local.yaml")
'''),
    ("code", r'''
# restore runs from the previous session's output (attached as an input)
prev = sorted({os.path.dirname(os.path.dirname(p))
               for p in glob.glob("/kaggle/input/**/runs/*/config.yaml", recursive=True)},
              key=lambda d: -max(os.path.getmtime(f) for f in glob.glob(f"{d}/**/*", recursive=True)))
os.makedirs("runs", exist_ok=True)
for d in prev:   # newest first; cp -n never overwrites, so the newest copy of each file wins
    print("restoring from", d)
    sh(f"cp -rn {d}/. runs/")
print(len(os.listdir("runs")), "run folders present")
'''),
    ("code", r'''
PLAN = {
    "pilot":    [["--suite", "main", "--only", "proposed", "finetune", "--seeds", "0", "--scale", "0.05", "--eval_on", "val"]],
    "sweep":    [["--suite", "ablation", "--only", "abl_ewc10", "abl_ewc1000", "abl_no_ewc", "abl_replay100",
                  "--seeds", "0", "--scale", "0.1", "--eval_on", "val"]],
    "main":     [["--suite", "main", "--only", "proposed", "finetune", "er", "ewc", "lwf", "rwf_style", "joint",
                  "specialist_sr", "specialist_denoise", "specialist_deblur", "specialist_jpeg", "--seeds", "0"]],
    "quant":    [["--suite", "quant", "--seeds", "0"]],
    "bits":     [["--suite", "bits", "--only", "proposed_q_w6a8", "proposed_q_w4a8", "proposed_q_w8a8_ad4",
                  "finetune_q_w4a8", "--seeds", "0"]],
    "seeds":    [["--suite", "main", "--only", "proposed", "finetune", "er", "--seeds", "1", "2"],
                 ["--suite", "quant", "--only", "proposed_q_quantized", "finetune_q_quantized", "--seeds", "1", "2"]],
    "proposal": [["--suite", "proposal", "--only", "icvgip_cl", "icvgip_cl_dino", "icvgip_cl_dino_freq", "--seeds", "0"]],
}
CFG = "configs/kaggle_local.yaml"

def with_scale(a):
    return a if "--scale" in a else a + ["--scale", str(SCALE)]

def status(a):
    out = subprocess.run([sys.executable, "experiments.py", "--base", CFG] + with_scale(a),
                         capture_output=True, text=True).stdout.splitlines()
    runs = [l for l in out if l.strip().endswith(".yaml")]
    return sum(l.startswith("[done]") for l in runs), len(runs)

if STEP == "pilot":
    sh(f"python scripts/estimate_gpu_time.py --base {CFG} --suite main --seeds 0 --iters 10 --eval_images 200", check=False)

if STEP != "analysis":
    t0 = time.time()
    for a in PLAN[STEP]:
        left = MAX_HOURS - (time.time() - t0) / 3600
        if left < 0.3:
            break
        cmd = " ".join(with_scale(a))
        sh(f"CONFIG={CFG} MAX_HOURS={left:.2f} bash scripts/kaggle_session.sh {cmd}", check=False)
    done = [status(a) for a in PLAN[STEP]]
    d, n = sum(x for x, _ in done), sum(y for _, y in done)
    print("\n" + "=" * 70)
    print(f"STEP '{STEP}': {d}/{n} runs finished.")
    print("-> run the SAME STEP again next session" if d < n else "-> step complete: go to the NEXT STEP")
    print("=" * 70)
'''),
    ("code", r'''
# analysis (STEP = "analysis"; also safe to run any time for a progress view)
if STEP == "analysis":
    for r in ("proposed_s0", "proposed_q_quantized_s0", "finetune_s0", "finetune_q_quantized_s0"):
        if os.path.exists(f"runs/{r}/stage3.pt"):
            sh(f"python analysis.py drift --run runs/{r} --hq_dir datasets/DIV2K/valid_HR", check=False)
    if os.path.exists("runs/proposed_s0/stage3.pt"):
        sh("python probe.py --ckpt runs/proposed_s0/stage3.pt --hq_dir datasets/DIV2K/valid_HR", check=False)
    sh("python figures.py all", check=False)
sh("python aggregate.py > runs/tables_stdout.txt 2>&1", check=False)
print(open("runs/tables.md").read()[:6000] if os.path.exists("runs/tables.md") else "no finished runs yet")
'''),
    ("code", r'''
# keep the saved output small: drop the dataset symlinks and toy data; runs/ is what matters
shutil.rmtree("datasets", ignore_errors=True)
shutil.rmtree("toy_data", ignore_errors=True)
sh(f"du -sh {REPO_DIR}/runs")
print("Done. This version's output (our/runs) is what the next session restores.")
'''),
])


def main():
    for name, book in (("01_data_sr.ipynb", NB1), ("02_data_gopro.ipynb", NB2),
                       ("03_data_test.ipynb", NB3), ("04_train.ipynb", NB4)):
        path = os.path.join(HERE, name)
        json.dump(book, open(path, "w"), indent=1)
        print("wrote", path)


if __name__ == "__main__":
    main()
