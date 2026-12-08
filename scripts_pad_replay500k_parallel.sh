#!/bin/bash
# Faithful PAD reproduction with two GPUs: seeds 0 and 1 train concurrently,
# then seed 2 uses GPU 1.  Each GPU holds only one 500k-transition replay.
cd "$(dirname "$0")"
O=runs/walker_walk/pad_replay500k_v2
mkdir -p "$O" logs

train_and_evaluate() {
  GPU=$1
  S=$2
  RUN="runs/walker_walk/pad_arch2m_replay500k_v2_s${S}"
  CUDA_VISIBLE_DEVICES="$GPU" env/bin/python -u -m sfpa.train configs/walker_walk_pad_replay500k.yaml \
    "seed=${S}" "out=${RUN}" 2>&1 | grep --line-buffered -v libEGL | tee "logs/pad_replay500k_v2_train_s${S}.log"

  CUDA_VISIBLE_DEVICES="$GPU" env/bin/python -u -m sfpa.adapt "${RUN}/ckpt/final.pt" --reset \
    --modes color_hard video_easy --video_order sequential --seeds 0 1 2 3 4 5 6 7 8 9 \
    --episodes 10 --source_episodes 3 --tag none --out "$O/s${S}_none.csv" --methods none \
    2>&1 | grep --line-buffered -v libEGL | tee "logs/pad_replay500k_v2_eval_s${S}_none.log"

  CUDA_VISIBLE_DEVICES="$GPU" env/bin/python -u -m sfpa.adapt "${RUN}/ckpt/final.pt" --reset \
    --modes color_hard video_easy --video_order sequential --seeds 0 1 2 3 4 5 6 7 8 9 \
    --episodes 10 --source_episodes 3 --tag pad_orig --out "$O/s${S}_pad_orig.csv" \
    --methods pad --lr 1e-3 --scope all --pad_head 1 --resume_opt 0 \
    2>&1 | grep --line-buffered -v libEGL | tee "logs/pad_replay500k_v2_eval_s${S}_pad_orig.log"
}

train_and_evaluate 1 0 &
train_and_evaluate 2 1 &
wait
train_and_evaluate 1 2
echo ALL_DONE
