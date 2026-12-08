#!/bin/bash
# Faithful PAD reproduction: 500k-transition replay, 2M environment frames.
# One job at a time fits GPU 1's 24 GB VRAM.  Evaluate each completed seed
# with the original per-episode-reset PAD protocol and sequential video order.
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=1
O=runs/walker_walk/pad_replay500k
mkdir -p "$O" logs

for S in 0 1 2; do
  RUN="runs/walker_walk/pad_arch2m_replay500k_s${S}"
  env/bin/python -u -m sfpa.train configs/walker_walk_pad_replay500k.yaml \
    "seed=${S}" "out=${RUN}" 2>&1 | grep --line-buffered -v libEGL | tee "logs/pad_replay500k_train_s${S}.log"

  for METHOD in none pad_orig; do
    if [ "$METHOD" = none ]; then
      EXTRA="--methods none"
    else
      EXTRA="--methods pad --lr 1e-3 --scope all --pad_head 1 --resume_opt 0"
    fi
    # shellcheck disable=SC2086
    env/bin/python -u -m sfpa.adapt "${RUN}/ckpt/final.pt" --reset \
      --modes color_hard video_easy --video_order sequential --seeds 0 1 2 3 4 5 6 7 8 9 \
      --episodes 10 --source_episodes 3 --tag "$METHOD" --out "$O/s${S}_${METHOD}.csv" $EXTRA \
      2>&1 | grep --line-buffered -v libEGL | tee "logs/pad_replay500k_eval_s${S}_${METHOD}.log"
  done
done
echo ALL_DONE
