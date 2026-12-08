#!/bin/bash
# Launch source training in a detached tmux session on GPU 1 (survives SSH disconnect).
# usage: bash scripts_train.sh <session> <config> [key=value ...]
cd "$(dirname "$0")"
S=$1; shift
tmux new-session -d -s "$S" "CUDA_VISIBLE_DEVICES=1 env/bin/python -u -m sfpa.train $* 2>&1 | grep --line-buffered -v libEGL | tee logs/$S.log"
