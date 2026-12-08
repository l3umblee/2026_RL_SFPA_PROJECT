#!/bin/bash
# Evaluate the proposed source-free gated PAD on one existing PAD source seed.
# Usage: CUDA_VISIBLE_DEVICES=<gpu> bash scripts_gated_pad_eval.sh <source-seed>
set -euo pipefail
cd "$(dirname "$0")"

S=${1:?source seed required}
RUN="runs/walker_walk/pad_arch2m_replay500k_v2_s${S}"
OUT="runs/walker_walk/gated_pad_500k/s${S}.csv"
mkdir -p "$(dirname "$OUT")" logs

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?set GPU}" env/bin/python -u -m sfpa.adapt "${RUN}/ckpt/final.pt" \
  --methods gated_pad --reset --modes color_hard video_easy --video_order sequential \
  --seeds 0 1 2 3 4 5 6 7 8 9 --episodes 10 --source_episodes 3 \
  --scope all --lr 1e-3 --pad_head 1 --resume_opt 0 \
  --gate_multiplier 1.5 --gate_warmup 32 --gate_ema_decay 0.05 \
  --tag gated_pad_m1.5_w32 --out "$OUT"
