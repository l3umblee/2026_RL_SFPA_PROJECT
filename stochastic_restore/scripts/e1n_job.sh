#!/bin/bash
# stochastic_restore/scripts/e1n_job.sh — E1 (reset protocol), Stochastic Restore PAD: one source seed x one p.
# Only weights are restored; the optimizer state is left unchanged (as in CoTTA).
# Usage: CUDA_VISIBLE_DEVICES=<gpu> bash stochastic_restore/scripts/e1n_job.sh <source-seed> <restore-prob>
set -euo pipefail
source "$(dirname "$0")/common.sh"
S=${1:?source seed}; P=${2:?restore prob}
cd "$REPO"
TAG="restore_noadam_p${P}"
OUT="stochastic_restore/runs/walker_walk/restore_pad_500k/${TAG}/s${S}.csv"
[ -e "$OUT" ] && { echo "refusing to append to existing $OUT"; exit 1; }
mkdir -p "$(dirname "$OUT")" stochastic_restore/logs
$PY -u -m stochastic_restore.adapt "$(ckpt "$S")" $PAD_EVAL $PAD_OPT --restore_prob "$P" --tag "$TAG" --out "$OUT" \
  2>&1 | grep --line-buffered -v libEGL > "stochastic_restore/logs/e1_${TAG}_s${S}.log"
echo "rows: $(($(wc -l < "$OUT") - 1)) (expected 20)"
