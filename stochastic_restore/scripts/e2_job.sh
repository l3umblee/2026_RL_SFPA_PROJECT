#!/bin/bash
# stochastic_restore/scripts/e2_job.sh — baselines for E2: continual color_hard -> video_easy -> color_hard, no reset.
# Usage: CUDA_VISIBLE_DEVICES=<gpu> bash stochastic_restore/scripts/e2_job.sh <source-seed> <none|pad|gated>
# Stochastic Restore PAD is run with e2n_job.sh.
set -euo pipefail
source "$(dirname "$0")/common.sh"
S=${1:?seed}; T=${2:?tag}
cd "$REPO"; O=stochastic_restore/runs/walker_walk/sequence_padarch500k; mkdir -p "$O" stochastic_restore/logs
OUT="$O/s${S}_${T}.csv"
[ -e "$OUT" ] && { echo "refusing to append to existing $OUT"; exit 1; }
SEQ="--sequence color_hard video_easy color_hard --sequence_episodes 5 --video_order sequential --seeds 0 1 2 3 4 --source_episodes 3"
COMMON="--scope all --lr 1e-3 --pad_head 1 --resume_opt 0"
case "$T" in
  none)  EXTRA="--methods none" ;;
  pad)   EXTRA="--methods pad $COMMON" ;;
  gated) EXTRA="--methods gated_pad $COMMON --gate_multiplier 1.5 --gate_warmup 32 --gate_ema_decay 0.05" ;;
  *) echo "unknown tag $T (use e2n_job.sh for Stochastic Restore PAD)"; exit 1 ;;
esac
$PY -u -m stochastic_restore.adapt "$(ckpt "$S")" $SEQ --tag "$T" --out "$OUT" $EXTRA \
  2>&1 | grep --line-buffered -v libEGL > "stochastic_restore/logs/e2_s${S}_${T}.log"
echo "rows: $(($(wc -l < "$OUT") - 1)) (expected 5)"
