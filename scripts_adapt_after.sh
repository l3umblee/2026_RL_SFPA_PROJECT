#!/bin/bash
# Wait for a checkpoint, then run adaptation on GPU 1 in a detached tmux session.
# usage: bash scripts_adapt_after.sh <session> <ckpt> [sfpa.adapt args ...]
cd "$(dirname "$0")"
S=$1; CK=$2; shift 2
tmux new-session -d -s "$S" "while [ ! -f $CK ]; do sleep 60; done; sleep 10; CUDA_VISIBLE_DEVICES=1 env/bin/python -u -m sfpa.adapt $CK $* 2>&1 | grep --line-buffered -v libEGL | tee logs/$S.log"
