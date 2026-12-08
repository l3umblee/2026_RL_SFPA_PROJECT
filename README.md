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

The second proposed method, **Stochastic Restore PAD**, keeps the PAD update unchanged and, after every inverse-dynamics update, resets each adapted weight to its source value with probability p: θ ← M ⊙ θ₀ + (1 − M) ⊙ θ′, M ~ Bernoulli(p). This is the stochastic restoration of CoTTA applied to PAD; the optimizer state is left unchanged. It reuses the same trained PAD checkpoints without retraining and stores only a copy of the source weights, so no rewards, labels, source images, or replay transitions are used. With p = 0 it is identical to PAD. It was evaluated under the same per-episode reset protocol (three source seeds × ten evaluation seeds), and no adaptation and PAD were re-run in the same session for a paired comparison.

| Visual shift | Metric | No adaptation | PAD | Stochastic Restore PAD (p = 0.005) | Restore − PAD, paired 95% CI |
|---|---|---:|---:|---:|---:|
| `color_hard` | target return | 409.4 | 470.6 | 466.9 | −3.7 [−22.1, +14.2] |
| `color_hard` | source return after adaptation | 906.7 | 803.7 | **871.3** | +67.6 [+21.9, +128.3] |
| `video_easy` | target return | 681.1 | 700.0 | 701.4 | +1.4 [−10.6, +13.6] |
| `video_easy` | source return after adaptation | 906.7 | 818.5 | **858.5** | +40.1 [+12.0, +71.2] |

Target return is not significantly different from PAD, while the source return after adaptation, a forgetting measure, is significantly higher on both shifts. Parameter drift ‖θ − θ₀‖ / ‖θ₀‖ at the end of the last episode falls from 0.0190 (PAD) to 0.0144 at p = 0.005; p = 0.0005 and p = 0.001 give smaller effects. The PAD values differ slightly from the table above because GPU adaptation is not bit-for-bit deterministic, which is why PAD was re-run for this comparison.

Stochastic Restore PAD was also evaluated under a continual visual shift without any reset: `color_hard` → `video_easy` → `color_hard`, five episodes per segment, three source seeds × five evaluation seeds. This setting extends the per-episode reset protocol used above.

| Segment | No adaptation | PAD | Stochastic Restore PAD (p = 0.005) | Restore − PAD, paired 95% CI |
|---|---:|---:|---:|---:|
| 1st `color_hard` | 403.0 | 388.5 | **491.7** | +103.1 [+56.8, +158.3] |
| `video_easy` | 668.4 | 491.8 | **696.9** | +205.1 [+115.9, +316.3] |
| 2nd `color_hard` | 444.3 | 384.0 | **508.0** | +124.0 [+41.6, +209.0] |
| source return after the sequence | 907.7 | 496.8 | **835.1** | +338.3 [+156.0, +528.4] |

Without a reset, PAD's accumulated updates fall below no adaptation from the `video_easy` segment onward, and its source return collapses to 496.8. Stochastic Restore PAD is significantly higher than PAD in all three target segments and in source return, and the cumulative parameter drift after 15 episodes falls from 0.077 (PAD) to 0.018. With n = 15 the intervals are wide.

The project also evaluates Batch Normalization statistics adaptation, Test-time Entropy Minimization (TENT), QMax, and full TEMPO. TEMPO's full distributional-critic version did not show a statistically reliable improvement under pixel visual shifts; see the result tables below.

## Demo

**No adaptation vs. gated PAD under visual shift.** Both panels use the same PAD source checkpoint (source seed 0), the same target environment seed, and the same episode. Gated PAD adapts online from target observations and its own actions only. The badge shows whether the current inverse-dynamics update passed the gate. Each clip is a single episode from the eval seed whose gain is closest to the reported mean gain, not the best case. Single-episode returns vary widely across seeds; the table above gives the averages.

| `color_hard` | `video_easy` |
|---|---|
| ![No adaptation vs. gated PAD on color_hard](reports/media/walker_color_hard_gated_pad.gif) | ![No adaptation vs. gated PAD on video_easy](reports/media/walker_video_easy_gated_pad.gif) |

**Random-crop augmentation.** The PAD agent renders 100×100 observations and takes random 84×84 crops for source training and for the test-time inverse-dynamics loss. Acting uses the center crop.

![Random 84x84 crops of a 100x100 walker_walk observation](reports/media/walker_random_crop.gif)

The clips show the agent's own low-resolution input, enlarged for display. Regenerate them with:

```bash
CUDA_VISIBLE_DEVICES=0 env/bin/python -m reports.make_readme_gifs
```

## Repository contents

| Path | Purpose |
|---|---|
| `sfpa/` | SAC/DrQ source training, faithful PAD architecture, source-free adaptation, TEMPO distributional critic |
| `configs/` | Reproducible source-training configurations |
| `scripts_*.sh` | Training and evaluation commands for PAD, gated PAD, sequential shifts, and TEMPO |
| `tests/` | Component tests for replay, PAD, observation memory, and distributional critic updates |
| `reports/REPORT.md` | Project report draft |
| `reports/figures/` | Publication-ready result figures and neural-network overview |
| `reports/media/` | README demo GIFs from trained `walker_walk` policies (`reports/make_readme_gifs.py`) |
| `runs/walker_walk/*/summary.csv` | Final, compact result tables used in the report |
| `stochastic_restore/` | Stochastic Restore PAD: modified adapter (`adapt.py`), evaluation scripts, CPU unit test, results, and analysis |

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

Evaluate the proposed Stochastic Restore PAD from the same faithful PAD checkpoints, placed at `runs/walker_walk/pad_replay500k/s{0,1,2}/final.pt` (no retraining). The modified adapter is `stochastic_restore/adapt.py`; `sfpa/adapt.py` is unchanged. Run each command for source seeds 0, 1, and 2, then analyze.

```bash
CUDA_VISIBLE_DEVICES= env/bin/python -m stochastic_restore.tests.test_restore_cpu
CUDA_VISIBLE_DEVICES=0 bash stochastic_restore/scripts/e1_job.sh 0 none     # no adaptation
CUDA_VISIBLE_DEVICES=0 bash stochastic_restore/scripts/e1_job.sh 0 0        # PAD (p = 0)
CUDA_VISIBLE_DEVICES=0 bash stochastic_restore/scripts/e1n_job.sh 0 0.005   # Stochastic Restore PAD
env/bin/python stochastic_restore/reports/analyze_restore_pad.py
```

Run the continual-shift evaluation the same way, for source seeds 0, 1, and 2.

```bash
CUDA_VISIBLE_DEVICES=0 bash stochastic_restore/scripts/e2_job.sh 0 none     # no adaptation
CUDA_VISIBLE_DEVICES=0 bash stochastic_restore/scripts/e2_job.sh 0 pad      # PAD
CUDA_VISIBLE_DEVICES=0 bash stochastic_restore/scripts/e2n_job.sh 0 0.005   # Stochastic Restore PAD
env/bin/python stochastic_restore/reports/analyze_restore_pad.py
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
| No adaptation / PAD / proposed Stochastic Restore PAD | `stochastic_restore/reports/e1_summary.csv` |
| Continual shift: no adaptation / PAD / proposed Stochastic Restore PAD | `stochastic_restore/reports/e2_summary.csv` |
| Full TEMPO component comparison | `runs/walker_walk/tempo_full/summary.csv` |
| Earlier PAD summary | `runs/walker_walk/adapt_padarch2m_summary.csv` |

Large training checkpoints, replay buffers, TensorBoard logs, and DMC-GB video data are intentionally excluded from Git. The three-seed PAD, BatchNorm, and TEMPO checkpoints are prepared as GitHub Release assets; see [models/WEIGHTS.md](models/WEIGHTS.md) for their filenames, placement, and checksum workflow.

## References

- Hansen et al., [Self-Supervised Policy Adaptation during Deployment](https://openreview.net/forum?id=o_V-MjyyGV_), ICLR 2021.
- Haarnoja et al., Soft Actor-Critic, ICML 2018.
- Kostrikov et al., Image Augmentation Is All You Need: Regularizing Deep Reinforcement Learning from Pixels, ICLR 2021.
- Wang et al., Tent: Fully Test-Time Adaptation by Entropy Minimization, ICLR 2021.
- Wang et al., Continual Test-Time Domain Adaptation (CoTTA), CVPR 2022.
- Alfarra et al., [Efficient Test-Time Adaptation for Robot Policies](https://arxiv.org/abs/2610.20318), 2026.

## Third-party material

`third_party/dmcgb/` contains DMC-GB shift logic under its included MIT license. Project-specific agents, replay buffer, training loop, adaptation methods, and analysis scripts were implemented in this repository.
