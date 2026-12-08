# Released model weights

The following final PyTorch checkpoints reproduce the reported three-source-seed results. Checkpoints are intentionally published as GitHub Release assets rather than Git objects, because each file is 105–119 MB.

| Experiment family | Release asset directory | Checkpoints | Approximate total size |
|---|---|---|---:|
| Faithful PAD and gated PAD | `pad_replay500k/` | `s0/final.pt`, `s1/final.pt`, `s2/final.pt` | 358 MB |
| BatchNorm / TENT baselines | `bn2m/` | `s0/final.pt`, `s1/final.pt`, `s2/final.pt` | 317 MB |
| TEMPO | `tempo2m/` | `s0/final.pt`, `s1/final.pt`, `s2/final.pt` | 326 MB |

After downloading the release assets, preserve the directory names above under `runs/walker_walk/`. The supplied evaluation scripts then work without changing checkpoint paths.

Use `bash scripts/package_release_weights.sh` on the experiment machine to create the three release archives and a SHA-256 manifest under the ignored `release_assets/` directory.

The files contain PyTorch checkpoint dictionaries with the source-training configuration, agent parameters, optimizer states, and training frame count. Load checkpoints only from this project or another trusted source.
