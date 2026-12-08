# Released model weights

The following final PyTorch checkpoints reproduce the reported three-source-seed results. Checkpoints are intentionally published as GitHub Release assets rather than Git objects, because each file is 105–119 MB.

| Experiment family | Release asset | Files in archive | Expected checkpoint path | Approximate total size |
|---|---|---|---|---:|
| Faithful PAD and gated PAD | `pad_replay500k.tar.gz` | `pad_replay500k/s{0,1,2}_final.pt` | `runs/walker_walk/pad_arch2m_replay500k_v2_s{0,1,2}/ckpt/final.pt` | 358 MB |
| BatchNorm / TENT baselines | `bn2m.tar.gz` | `bn2m/s{0,1,2}_final.pt` | `runs/walker_walk/bn2m_s{0,1,2}/ckpt/final.pt` | 317 MB |
| TEMPO | `tempo2m.tar.gz` | `tempo2m/s{0,1,2}_final.pt` | `runs/walker_walk/tempo2m_s{0,1,2}/ckpt/final.pt` | 326 MB |

## Placement

Download the three archives and `SHA256SUMS.txt` from the release into the repository root, then verify them and move each checkpoint to the path the evaluation scripts read (`scripts_gated_pad_eval.sh`, `scripts_tempo_eval.sh`, `scripts_sequence_shift.sh`):

```bash
sha256sum -c SHA256SUMS.txt
mkdir -p release_assets
for a in pad_replay500k bn2m tempo2m; do tar -xzf "$a.tar.gz" -C release_assets; done
for s in 0 1 2; do
  for pair in pad_replay500k:pad_arch2m_replay500k_v2 bn2m:bn2m tempo2m:tempo2m; do
    src=${pair%%:*}; dst=runs/walker_walk/${pair##*:}_s${s}/ckpt
    mkdir -p "$dst" && mv "release_assets/$src/s${s}_final.pt" "$dst/final.pt"
  done
done
```

The evaluation scripts then work without changing checkpoint paths.

## Packaging

Use `bash scripts/package_release_weights.sh` on the experiment machine to create the three release archives and a SHA-256 manifest under the ignored `release_assets/` directory. It reads from the same `runs/walker_walk/*/ckpt/final.pt` paths listed above.

The files contain PyTorch checkpoint dictionaries with the source-training configuration, agent parameters, optimizer states, and training frame count. Load checkpoints only from this project or another trusted source.
