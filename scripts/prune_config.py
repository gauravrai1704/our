"""Write a copy of a config without the datasets that are not on disk.

    python scripts/prune_config.py --config configs/kaggle.yaml --out configs/kaggle_local.yaml

Train items whose folder is missing are dropped (a stage left with no training data is an
error). Val / eval entries whose folders are missing are dropped too. Everything dropped is
printed, so you know which tables will have a gap. The run name is kept, so runs stay
resumable across sessions as long as the same datasets are attached.
"""
import argparse
import os
import sys

import yaml


def present(item):
    return all(os.path.isdir(item[k]) for k in ("lq_dir", "hq_dir") if k in item)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    dropped = []
    for st in cfg["stages"]:
        keep = [it for it in st["train"] if present(it)]
        dropped += [f"train/{st['task']}: {it['hq_dir']}" for it in st["train"] if not present(it)]
        if not keep:
            sys.exit(f"stage '{st['task']}' has no training data on disk: {[it['hq_dir'] for it in st['train']]}")
        st["train"] = keep
    for key in ("val", "eval"):
        for task in list(cfg.get(key, {})):
            items = cfg[key][task]
            keep = [it for it in items if present(it)]
            dropped += [f"{key}/{task}: {it['name']}" for it in items if not present(it)]
            if keep:
                cfg[key][task] = keep
            else:
                del cfg[key][task]
    yaml.safe_dump(cfg, open(a.out, "w"), sort_keys=False)
    print(f"wrote {a.out}")
    print("dropped (not on disk):" if dropped else "nothing dropped")
    for d in dropped:
        print("  -", d)


if __name__ == "__main__":
    main()
