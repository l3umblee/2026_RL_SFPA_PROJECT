#!/bin/bash
# stochastic_restore/scripts/e1_job.sh — baselines for E1 (reset protocol): no adaptation or PAD (p = 0).
# Usage: CUDA_VISIBLE_DEVICES=<gpu> bash stochastic_restore/scripts/e1_job.sh <source-seed> <none|0>
# Stochastic Restore PAD (p > 0) is run with e1n_job.sh.
set -euo pipefail
source "$(dirname "$0")/common.sh"
S=${1:?source seed}; P=${2:?none or 0}
cd "$REPO"                                    # run from repo: stochastic_restore.adapt (modified copy) + repo sfpa (rest)
if [ "$P" = none ]; then TAG=none; EXTRA="--methods none"
elif [ "$P" = 0 ];  then TAG=pad_rerun; EXTRA="$PAD_OPT --restore_prob 0"
else echo "use e1n_job.sh for restore probability $P"; exit 1; fi
OUT="stochastic_restore/runs/walker_walk/restore_pad_500k/${TAG}/s${S}.csv"
[ -e "$OUT" ] && { echo "refusing to append to existing $OUT"; exit 1; }
mkdir -p "$(dirname "$OUT")" stochastic_restore/logs
$PY -u -m stochastic_restore.adapt "$(ckpt "$S")" $PAD_EVAL $EXTRA --tag "$TAG" --out "$OUT" \
  2>&1 | grep --line-buffered -v libEGL > "stochastic_restore/logs/e1_${TAG}_s${S}.log"
echo "rows: $(($(wc -l < "$OUT") - 1)) (expected 20)"
