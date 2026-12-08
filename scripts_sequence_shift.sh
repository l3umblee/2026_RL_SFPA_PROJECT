#!/bin/bash
# Continual target-shift experiment: retain one adapted policy across
# color_hard -> video_easy -> color_hard.  GPU 1 runs all 12 jobs in parallel.
cd "$(dirname "$0")"
O=runs/walker_walk/sequence_bn2m
mkdir -p "$O" logs

run() {
  S=$1
  T=$2
  shift 2
  CUDA_VISIBLE_DEVICES=1 env/bin/python -u -m sfpa.adapt "runs/walker_walk/bn2m_s${S}/ckpt/final.pt" \
    --sequence color_hard video_easy color_hard --sequence_episodes 5 \
    --seeds 0 1 2 3 4 --source_episodes 3 --tag "$T" --out "$O/s${S}_${T}.csv" "$@" \
    2>&1 | grep --line-buffered -v libEGL > "logs/sequence_s${S}_${T}.log"
}

for S in 0 1 2; do
  run "$S" none --methods none &
  run "$S" pad_1e-4 --methods pad --lr 1e-4 --scope all --pad_head 1 --resume_opt 0 &
  run "$S" bn_stats --methods bn_stats &
  run "$S" tent --methods tent --lr 1e-4 --scope norm &
done
wait
echo ALL_DONE
