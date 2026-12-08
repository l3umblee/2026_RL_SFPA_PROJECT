#!/bin/bash
# PAD sweep 2: is the IDM head absorbing the shift? head frozen (E,F,H) vs original (A,B). Paired by eval seed.
cd "$(dirname "$0")"
CK=runs/walker_walk/bn_s0/ckpt/final.pt; O=runs/walker_walk/pad_sweep2; mkdir -p $O
C="--modes color_hard video_easy --seeds 0 1 2 3 --episodes 3 --source_episodes 1 --reset --scope conv --resume_opt 1"
run() { T=$1; shift; CUDA_VISIBLE_DEVICES=1 env/bin/python -u -m sfpa.adapt $CK $C --tag $T --out $O/$T.csv "$@" 2>&1 | grep -v libEGL > logs/pad_sweep2_$T.log; }
run none --methods none &
run A_head_1e-3 --methods pad --lr 1e-3 --pad_head 1 &
run B_head_1e-4 --methods pad --lr 1e-4 --pad_head 1 &
run H_nohead_1e-3 --methods pad --lr 1e-3 --pad_head 0 &
run E_nohead_1e-4 --methods pad --lr 1e-4 --pad_head 0 &
run F_nohead_1e-5 --methods pad --lr 1e-5 --pad_head 0 &
wait
