#!/usr/bin/env bash
# Critic-guided test-time adaptation baselines from TEMPO (Alfarra et al., 2026).
# Usage: CUDA_VISIBLE_DEVICES=1 bash scripts_tempo_baselines.sh
#
# qmax is Eq. (1), and tempo_memory is the score-memory component (Eqs. 3--4)
# using this project's existing scalar critic.  Full TEMPO requires a separately
# trained distributional critic and is therefore not labelled as a TEMPO result.
set -euo pipefail

mkdir -p runs/walker_walk/tempo_scalar
for source_seed in 0 1 2; do
  checkpoint="runs/walker_walk/bn2m_s${source_seed}/ckpt/final.pt"
  out="runs/walker_walk/tempo_scalar/s${source_seed}.csv"
  env/bin/python -m sfpa.adapt "$checkpoint" \
    --methods none qmax tempo_memory \
    --modes color_hard video_easy \
    --seeds 0 1 2 3 4 \
    --episodes 10 --source_episodes 3 \
    --tempo_lr 5e-6 --tempo_memory 16000 --tempo_batch 2000 --tempo_interval 128 \
    --tag tempo_scalar_ablation --out "$out"
done
