#!/bin/bash
# PAD reproduction sweep on seed-0 policy (short): A=original settings, B-D = one change each.
cd "$(dirname "$0")"
CK=runs/walker_walk/bn_s0/ckpt/final.pt; O=runs/walker_walk/pad_sweep
C="--modes color_hard video_easy --seeds 0 1 --episodes 3 --source_episodes 1 --reset"
run() { T=$1; shift; CUDA_VISIBLE_DEVICES=1 env/bin/python -u -m sfpa.adapt $CK $C --tag $T --out $O/$T.csv "$@" 2>&1 | grep -v libEGL > logs/pad_sweep_$T.log; }
run none --methods none &
run A_orig --methods pad --lr 1e-3 --scope conv --pad_head 1 --resume_opt 1 &
run B_lr1e-4 --methods pad --lr 1e-4 --scope conv --pad_head 1 --resume_opt 1 &
run C_freshAdam --methods pad --lr 1e-3 --scope conv --pad_head 1 --resume_opt 0 &
run D_scopeAll --methods pad --lr 1e-3 --scope all --pad_head 1 --resume_opt 1 &
wait
