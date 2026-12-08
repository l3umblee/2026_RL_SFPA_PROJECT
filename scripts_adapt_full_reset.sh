#!/bin/bash
# Full adaptation grid, per-episode reset protocol (original PAD), GPU 1.
# PAD main = original protocol with lr 1e-4 (1e-3 collapses our encoder, see PROGRESS 2026-11-27 PAD sweep).
cd "$(dirname "$0")"
O=runs/walker_walk/adapt_reset; mkdir -p $O
run() { S=$1; T=$2; shift 2
  CUDA_VISIBLE_DEVICES=1 env/bin/python -u -m sfpa.adapt runs/walker_walk/bn_s$S/ckpt/final.pt --reset \
    --modes color_easy color_hard video_easy video_hard --seeds 0 1 2 3 4 --episodes 10 --source_episodes 3 \
    --tag $T --out $O/s${S}_$T.csv "$@" 2>&1 | grep --line-buffered -v libEGL > logs/full_s${S}_$T.log; }
for S in 0 1 2; do
  run $S none --methods none &
  run $S pad --methods pad --lr 1e-4 --scope conv --pad_head 1 --resume_opt 1 &
  run $S pad_nohead_1e-5 --methods pad --lr 1e-5 --scope conv --pad_head 0 --resume_opt 1 &
  run $S bn_stats --methods bn_stats &
  run $S tent --methods tent --lr 1e-4 --scope norm &
done
wait
echo ALL_DONE
