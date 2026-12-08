# stochastic_restore/scripts/common.sh — shared settings. All outputs go under $SR.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SR=$REPO/stochastic_restore
PY=$REPO/env/bin/python
# trained PAD checkpoint location (no retraining; see models/WEIGHTS.md)
ckpt() { echo "$REPO/runs/walker_walk/pad_replay500k/s${1}/final.pt"; }
export PYTHONDONTWRITEBYTECODE=1        # no __pycache__ in other folders
# original PAD evaluation options (identical to scripts_pad_replay500k_parallel.sh)
PAD_EVAL="--reset --modes color_hard video_easy --video_order sequential --seeds 0 1 2 3 4 5 6 7 8 9 --episodes 10 --source_episodes 3"
PAD_OPT="--methods pad --lr 1e-3 --scope all --pad_head 1 --resume_opt 0"
