# Source-Free Visual Policy Adaptation

This repository reproduces **Policy Adaptation during Deployment (PAD)** for pixel-based continuous control and evaluates source-free test-time adaptation under DMC-GB visual shifts. The project uses the `walker_walk` task, RGB observations, and continuous joint-torque actions.

The deployment constraint is strict: adaptation receives target observations and the agent's own actions, but never receives target rewards, target labels, source images, or source replay transitions.

## Main findings

The faithful PAD track uses the original-style 11-convolution architecture, 2 million environment frames, a 500,000-transition replay buffer, three source-training seeds, and ten target evaluation seeds.

| Visual shift | No adaptation | PAD | Proposed gated PAD | Gated PAD − no adaptation, paired 95% CI |
|---|---:|---:|---:|---:|
| `color_hard` | 409.4 | **476.1** | 468.5 | +59.1 [+42.2, +76.2] |
| `video_easy` | 681.1 | 694.2 | **698.8** | +17.7 [+6.1, +29.1] |

The proposed **inverse-dynamics-loss-gated PAD** rejects a PAD update when the current inverse-dynamics error exceeds 1.5 times an exponential moving average of accepted errors. It does not add a neural network or use rewards. Its direct difference from PAD is not statistically significant: −7.6 [−23.6, +8.6] on `color_hard` and +4.6 [−7.5, +16.3] on `video_easy`.

The project also evaluates Batch Normalization statistics adaptation, Test-time Entropy Minimization (TENT), QMax, and full TEMPO. TEMPO's full distributional-critic version did not show a statistically reliable improvement under pixel visual shifts; see the result tables below.

## Repository contents

| Path | Purpose |
|---|---|
| `sfpa/` | SAC/DrQ source training, faithful PAD architecture, source-free adaptation, TEMPO distributional critic |
| `configs/` | Reproducible source-training configurations |
| `scripts_*.sh` | Training and evaluation commands for PAD, gated PAD, sequential shifts, and TEMPO |
| `tests/` | Component tests for replay, PAD, observation memory, and distributional critic updates |
| `reports/REPORT.md` | Project report draft |
| `reports/figures/` | Publication-ready result figures and neural-network overview |
| `reports/media/` | Actual trained `walker_walk` policy rollout videos under source and shifted observations |
| `runs/walker_walk/*/summary.csv` | Final, compact result tables used in the report |

## Environment setup

Tested with Python 3.11, PyTorch, CUDA, MuJoCo EGL rendering, and an NVIDIA GPU.

```bash
conda create -p ./env python=3.11 -y
env/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
env/bin/pip install -r requirements.txt
```

Download the DMC-GB video data from the [DMControl Generalization Benchmark](https://github.com/nicklashansen/dmcontrol-generalization-benchmark) and place it under `third_party/dmcgb/data/`. The repository already contains the shift code and color settings. Headless rendering uses `MUJOCO_GL=egl`.

## Reproduce the experiments

Run the component tests first.

```bash
CUDA_VISIBLE_DEVICES=0 env/bin/python -m pytest -q tests/test_components.py
```

Train one Batch Normalization SAC/DrQ source policy.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts_train.sh bn_source_s0 configs/walker_walk.yaml \
  seed=0 out=runs/walker_walk/bn2m_s0 frames=2000000
```

Train one faithful PAD source policy with the original-style replay capacity.

```bash
CUDA_VISIBLE_DEVICES=0 env/bin/python -u -m sfpa.train \
  configs/walker_walk_pad_replay500k.yaml \
  seed=0 out=runs/walker_walk/pad_arch2m_replay500k_v2_s0
```

Evaluate the proposed gated PAD from an existing faithful PAD checkpoint.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts_gated_pad_eval.sh 0
env/bin/python reports/analyze_gated_pad.py
```

Evaluate a TEMPO source checkpoint. Full TEMPO requires the distributional source configuration.

```bash
CUDA_VISIBLE_DEVICES=0 env/bin/python -u -m sfpa.train configs/walker_walk_tempo.yaml \
  seed=0 out=runs/walker_walk/tempo2m_s0
CUDA_VISIBLE_DEVICES=0 bash scripts_tempo_eval.sh 0
env/bin/python reports/analyze_tempo.py
```

## Final result files

| Experiment | Result file |
|---|---|
| PAD / proposed gated PAD | `runs/walker_walk/gated_pad_500k/summary.csv` |
| Full TEMPO component comparison | `runs/walker_walk/tempo_full/summary.csv` |
| Earlier PAD summary | `runs/walker_walk/adapt_padarch2m_summary.csv` |

Large training checkpoints, replay buffers, TensorBoard logs, and DMC-GB video data are intentionally excluded from Git. The three-seed PAD, BatchNorm, and TEMPO checkpoints are prepared as GitHub Release assets; see [models/WEIGHTS.md](models/WEIGHTS.md) for their filenames, placement, and checksum workflow.

## References

- Hansen et al., [Self-Supervised Policy Adaptation during Deployment](https://openreview.net/forum?id=o_V-MjyyGV_), ICLR 2021.
- Haarnoja et al., Soft Actor-Critic, ICML 2018.
- Kostrikov et al., Image Augmentation Is All You Need: Regularizing Deep Reinforcement Learning from Pixels, ICLR 2021.
- Wang et al., Tent: Fully Test-Time Adaptation by Entropy Minimization, ICLR 2021.
- Alfarra et al., [Efficient Test-Time Adaptation for Robot Policies](https://arxiv.org/abs/2610.20318), 2026.

## Third-party material

`third_party/dmcgb/` contains DMC-GB shift logic under its included MIT license. Project-specific agents, replay buffer, training loop, adaptation methods, and analysis scripts were implemented in this repository.
