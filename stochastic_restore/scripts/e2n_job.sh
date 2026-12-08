#!/bin/bash
# stochastic_restore/scripts/e2n_job.sh — E2, Stochastic Restore PAD: continual color_hard -> video_easy -> color_hard, no reset.
# Only weights are restored; the optimizer state is left unchanged (as in CoTTA).
# Usage: CUDA_VISIBLE_DEVICES=<gpu> bash stochastic_restore/scripts/e2n_job.sh <source-seed> <restore-prob>
set -euo pipefail
source "$(dirname "$0")/common.sh"
S=${1:?seed}; P=${2:?restore prob}
cd "$REPO"; O=stochastic_restore/runs/walker_walk/sequence_padarch500k; mkdir -p "$O" stochastic_restore/logs
T="restore_noadam_p${P}"
OUT="$O/s${S}_${T}.csv"
[ -e "$OUT" ] && { echo "refusing to append to existing $OUT"; exit 1; }
SEQ="--sequence color_hard video_easy color_hard --sequence_episodes 5 --video_order sequential --seeds 0 1 2 3 4 --source_episodes 3"
$PY -u -m stochastic_restore.adapt "$(ckpt "$S")" $SEQ --tag "$T" --out "$OUT" \
  --methods pad --scope all --lr 1e-3 --pad_head 1 --resume_opt 0 --restore_prob "$P" \
  2>&1 | grep --line-buffered -v libEGL > "stochastic_restore/logs/e2_s${S}_${T}.log"
echo "rows: $(($(wc -l < "$OUT") - 1)) (expected 5)"
