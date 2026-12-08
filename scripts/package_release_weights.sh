#!/bin/bash
# Prepare compact, immutable GitHub Release assets; does not modify source checkpoints.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=release_assets
rm -rf "$OUT"
mkdir -p "$OUT/pad_replay500k" "$OUT/bn2m" "$OUT/tempo2m"

for s in 0 1 2; do
  cp "runs/walker_walk/pad_arch2m_replay500k_v2_s${s}/ckpt/final.pt" "$OUT/pad_replay500k/s${s}_final.pt"
  cp "runs/walker_walk/bn2m_s${s}/ckpt/final.pt" "$OUT/bn2m/s${s}_final.pt"
  cp "runs/walker_walk/tempo2m_s${s}/ckpt/final.pt" "$OUT/tempo2m/s${s}_final.pt"
done

tar -C "$OUT" -czf "$OUT/pad_replay500k.tar.gz" pad_replay500k
tar -C "$OUT" -czf "$OUT/bn2m.tar.gz" bn2m
tar -C "$OUT" -czf "$OUT/tempo2m.tar.gz" tempo2m
rm -rf "$OUT/pad_replay500k" "$OUT/bn2m" "$OUT/tempo2m"
(cd "$OUT" && sha256sum *.tar.gz > SHA256SUMS.txt)
ls -lh "$OUT"
