#!/usr/bin/env bash
# Evaluate one full-TEMPO source seed under the same reward-free protocol.
# Usage: CUDA_VISIBLE_DEVICES=1 bash scripts_tempo_eval.sh 0
set -euo pipefail

seed=${1:?usage: scripts_tempo_eval.sh <source_seed>}
root="runs/walker_walk/tempo2m_s${seed}"
checkpoint="${root}/ckpt/final.pt"
out="runs/walker_walk/tempo_full/s${seed}.csv"
test -f "$checkpoint"
mkdir -p "$(dirname "$out")"

env/bin/python -u -m sfpa.adapt "$checkpoint" \
  --methods none qmax tempo_memory tempo \
  --modes color_hard video_easy --video_order sequential \
  --seeds 0 1 2 3 4 --episodes 10 --source_episodes 3 \
  --tempo_lr 5e-6 --tempo_memory 16000 --tempo_batch 2000 --tempo_interval 128 --tempo_lambda 0.5 \
  --tag tempo_full_p1 --out "$out"
