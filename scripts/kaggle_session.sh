#!/usr/bin/env bash
# One Kaggle notebook session (free GPU, 12 h limit): restore runs from the previous session,
# train until the time budget is used, leave runs/ in /kaggle/working so "Save Version" keeps it.
#
# In a Kaggle notebook (GPU on, Internet on), run in one cell:
#   !git clone -b claude/compassionate-hawking-bj55nv https://$GITHUB_TOKEN@github.com/gauravrai1704/our.git /kaggle/working/our
#   !cd /kaggle/working/our && PREV_RUNS=/kaggle/input/our-runs/runs bash scripts/kaggle_session.sh \
#        --suite main --only proposed finetune er --seeds 0 --scale 0.25
#
# Environment variables:
#   PREV_RUNS   runs/ folder from the previous session's saved output (attached as an input); optional
#   MAX_HOURS   training budget for this session (default 10.5: leaves time for eval + saving)
#   CONFIG      base config (default configs/kaggle.yaml)
#   GPUS        1 or 2 (T4 x2 accelerator: two shards run in parallel); default: detected
# All other arguments are passed to experiments.py.
set -euo pipefail
cd "$(dirname "$0")/.."
MAX_HOURS=${MAX_HOURS:-10.5}
CONFIG=${CONFIG:-configs/kaggle.yaml}
GPUS=${GPUS:-$(python -c "import torch; print(max(1, torch.cuda.device_count()))")}

echo "== deps"
pip install -q -r requirements.txt 2>&1 | grep -v -i "warning\|already satisfied" || true
python -c "import os, torch; assert torch.cuda.is_available() or os.environ.get('ALLOW_CPU'), 'turn on a GPU accelerator'; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU (ALLOW_CPU test mode)', 'x', torch.cuda.device_count())"

echo "== datasets"
if [ ! -d datasets/DF2K ]; then
  python scripts/build_splits.py --raw /kaggle/input --out datasets
fi
python scripts/check_data.py --config "$CONFIG" || { echo "fix the datasets first (see GUIDE.pdf, part B)"; exit 1; }

echo "== restore previous runs"
mkdir -p runs
if [ -n "${PREV_RUNS:-}" ] && [ -d "$PREV_RUNS" ]; then
  cp -rn "$PREV_RUNS"/. runs/   # -n: never overwrite newer files of this session
  echo "restored $(ls runs | wc -l) run folders from $PREV_RUNS"
fi

echo "== train ($GPUS GPU(s), budget ${MAX_HOURS} h)"
if [ "$GPUS" -ge 2 ]; then
  CUDA_VISIBLE_DEVICES=0 python experiments.py --base "$CONFIG" --run --max_hours "$MAX_HOURS" --shard 0/2 "$@" > runs/session_gpu0.log 2>&1 &
  CUDA_VISIBLE_DEVICES=1 python experiments.py --base "$CONFIG" --run --max_hours "$MAX_HOURS" --shard 1/2 "$@" > runs/session_gpu1.log 2>&1 &
  wait
  tail -n 5 runs/session_gpu0.log runs/session_gpu1.log
else
  python experiments.py --base "$CONFIG" --run --max_hours "$MAX_HOURS" "$@" 2>&1 | tee runs/session_gpu0.log
fi

echo "== tables so far"
python aggregate.py || true
echo "== done. Click 'Save Version' (or let 'Save & Run All' finish) so /kaggle/working/our/runs is kept."
du -sh runs
