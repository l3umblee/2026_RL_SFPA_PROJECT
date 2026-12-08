# Source-Free Visual Policy Adaptation

2026-2 강화학습개론 기말 프로젝트

픽셀 입력 연속 제어에서 **Policy Adaptation during Deployment (PAD)** 를 재현하고, DMC-GB visual shift 상황에서 source-free test-time adaptation 방법들을 비교했습니다. 태스크는 `walker_walk` 하나이고, 입력은 RGB 이미지, 행동은 연속적인 관절 토크입니다.

이 프로젝트에서 "source-free"는 다음 제약을 뜻합니다. 배포(target) 환경에서 적응할 때 쓸 수 있는 것은 target observation과 agent 자신의 action뿐이고, target reward, target label, source 이미지, source replay transition은 전혀 쓰지 않습니다.

## 주요 결과

PAD 재현은 원 논문 구조(11-conv encoder)를 따랐고, 2M environment frames로 학습, replay buffer 500k, source 학습 seed 3개 × target 평가 seed 10개로 평가했습니다.

| Visual shift | No adaptation | PAD | Gated PAD (제안) | Gated PAD − No adaptation, paired 95% CI |
|---|---:|---:|---:|---:|
| `color_hard` | 409.4 | **476.1** | 468.5 | +59.1 [+42.2, +76.2] |
| `video_easy` | 681.1 | 694.2 | **698.8** | +17.7 [+6.1, +29.1] |

**제안 방법 1: Inverse-dynamics-loss-gated PAD.** 현재 inverse-dynamics loss가 지금까지 받아들인 loss의 지수이동평균(EMA)의 1.5배를 넘으면 그 PAD 업데이트를 건너뜁니다. 신경망을 추가하지 않고 reward도 쓰지 않습니다. 다만 PAD와의 직접 차이는 통계적으로 유의하지 않았습니다: `color_hard`에서 −7.6 [−23.6, +8.6], `video_easy`에서 +4.6 [−7.5, +16.3].

**제안 방법 2: Stochastic Restore PAD.** PAD 업데이트는 그대로 두고, inverse-dynamics 업데이트 직후 적응 중인 각 weight를 확률 p로 source 값으로 되돌립니다: θ ← M ⊙ θ₀ + (1 − M) ⊙ θ′, M ~ Bernoulli(p). CoTTA의 stochastic restoration을 PAD에 적용한 것이고, optimizer state는 건드리지 않습니다. 같은 PAD checkpoint를 재학습 없이 쓰고 source weight 사본 하나만 추가로 저장하므로 reward, label, source 이미지, replay transition은 쓰지 않습니다. p = 0이면 PAD와 동일합니다. 같은 per-episode reset 프로토콜(source seed 3개 × 평가 seed 10개)로 평가했고, paired 비교를 위해 No adaptation과 PAD도 같은 세션에서 다시 돌렸습니다.

| Visual shift | 지표 | No adaptation | PAD | Stochastic Restore PAD (p = 0.005) | Restore − PAD, paired 95% CI |
|---|---|---:|---:|---:|---:|
| `color_hard` | target return | 409.4 | 470.6 | 466.9 | −3.7 [−22.1, +14.2] |
| `color_hard` | 적응 후 source return | 906.7 | 803.7 | **871.3** | +67.6 [+21.9, +128.3] |
| `video_easy` | target return | 681.1 | 700.0 | 701.4 | +1.4 [−10.6, +13.6] |
| `video_easy` | 적응 후 source return | 906.7 | 818.5 | **858.5** | +40.1 [+12.0, +71.2] |

Target return은 PAD와 유의한 차이가 없었지만, forgetting 지표인 적응 후 source return은 두 shift 모두에서 유의하게 높았습니다. 마지막 episode 끝의 parameter drift ‖θ − θ₀‖ / ‖θ₀‖는 PAD 0.0190에서 p = 0.005일 때 0.0144로 줄었고, p = 0.0005와 p = 0.001은 효과가 더 작았습니다. 위 표와 PAD 수치가 조금 다른 것은 GPU 적응이 bit 단위로 결정적이지 않기 때문이고, 그래서 이 비교에서는 PAD를 다시 돌렸습니다.

Reset 없이 visual shift가 계속 바뀌는 상황에서도 평가했습니다: `color_hard` → `video_easy` → `color_hard`, 구간마다 5 episode, source seed 3개 × 평가 seed 5개. 위의 per-episode reset 프로토콜을 확장한 실험입니다.

| 구간 | No adaptation | PAD | Stochastic Restore PAD (p = 0.005) | Restore − PAD, paired 95% CI |
|---|---:|---:|---:|---:|
| 첫 번째 `color_hard` | 403.0 | 388.5 | **491.7** | +103.1 [+56.8, +158.3] |
| `video_easy` | 668.4 | 491.8 | **696.9** | +205.1 [+115.9, +316.3] |
| 두 번째 `color_hard` | 444.3 | 384.0 | **508.0** | +124.0 [+41.6, +209.0] |
| 전체 시퀀스 후 source return | 907.7 | 496.8 | **835.1** | +338.3 [+156.0, +528.4] |

Reset이 없으면 PAD는 업데이트가 누적되면서 `video_easy` 구간부터 No adaptation보다 낮아지고, source return도 496.8까지 떨어집니다. Stochastic Restore PAD는 세 target 구간과 source return 모두에서 PAD보다 유의하게 높았고, 15 episode 후 누적 parameter drift도 0.077(PAD)에서 0.018로 줄었습니다. 단, n = 15라서 신뢰구간이 넓습니다.

이 외에 Batch Normalization statistics adaptation, Test-time Entropy Minimization (TENT), QMax, full TEMPO도 비교했습니다. TEMPO는 distributional critic까지 포함한 전체 버전으로 돌렸지만 pixel visual shift에서는 통계적으로 의미 있는 개선이 없었습니다. 자세한 결과 파일은 아래에 정리했습니다.

## Demo

**Visual shift에서 No adaptation vs. Gated PAD.** 두 화면은 같은 PAD source checkpoint(source seed 0), 같은 target 환경 seed, 같은 episode입니다. Gated PAD는 target observation과 자기 action만으로 온라인 적응합니다. 오른쪽 위 배지는 현재 inverse-dynamics 업데이트가 gate를 통과했는지(accepted/rejected) 보여줍니다. 가장 잘 나온 장면을 고른 것이 아니라, gain이 보고된 평균에 가장 가까운 평가 seed의 한 episode입니다. 한 episode 단위로는 seed마다 return 편차가 크니 평균은 위 표를 참고해 주세요.

| `color_hard` | `video_easy` |
|---|---|
| ![No adaptation vs. gated PAD on color_hard](reports/media/walker_color_hard_gated_pad.gif) | ![No adaptation vs. gated PAD on video_easy](reports/media/walker_video_easy_gated_pad.gif) |

**Random-crop augmentation.** PAD agent는 100×100으로 렌더링한 뒤 무작위 84×84 crop을 source 학습과 test-time inverse-dynamics loss에 씁니다. 행동을 고를 때는 가운데 crop을 씁니다.

![Random 84x84 crops of a 100x100 walker_walk observation](reports/media/walker_random_crop.gif)

영상은 agent가 실제로 보는 저해상도 입력을 확대한 것입니다. 다시 만들려면:

```bash
CUDA_VISIBLE_DEVICES=0 env/bin/python -m reports.make_readme_gifs
```

## 저장소 구성

| 경로 | 내용 |
|---|---|
| `sfpa/` | SAC/DrQ source 학습, PAD 원 논문 구조, source-free 적응, TEMPO distributional critic |
| `configs/` | source 학습 설정 파일 |
| `scripts_*.sh` | PAD, gated PAD, sequential shift, TEMPO 학습·평가 명령 |
| `tests/` | replay, PAD, observation memory, distributional critic 업데이트 테스트 |
| `reports/REPORT.md` | 보고서 초안 |
| `reports/figures/` | 결과 그림과 신경망 구조 그림 |
| `reports/media/` | 학습된 `walker_walk` policy로 만든 README demo GIF (`reports/make_readme_gifs.py`) |
| `runs/walker_walk/*/summary.csv` | 보고서에 쓴 최종 결과 표 |
| `stochastic_restore/` | Stochastic Restore PAD: 수정한 adapter(`adapt.py`), 평가 스크립트, CPU 단위 테스트, 결과와 분석 |

## 환경 설정

Python 3.11, PyTorch, CUDA, MuJoCo EGL 렌더링, NVIDIA GPU 환경에서 테스트했습니다.

```bash
conda create -p ./env python=3.11 -y
env/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
env/bin/pip install -r requirements.txt
```

DMC-GB 배경 영상 데이터는 [DMControl Generalization Benchmark](https://github.com/nicklashansen/dmcontrol-generalization-benchmark)에서 받아 `third_party/dmcgb/data/` 아래에 두면 됩니다. shift 코드와 color 설정은 저장소에 이미 들어 있습니다. headless 렌더링은 `MUJOCO_GL=egl`을 씁니다.

## 실험 재현

먼저 컴포넌트 테스트를 돌립니다.

```bash
CUDA_VISIBLE_DEVICES=0 env/bin/python -m pytest -q tests/test_components.py
```

Batch Normalization SAC/DrQ source policy 학습 (seed 하나):

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts_train.sh bn_source_s0 configs/walker_walk.yaml \
  seed=0 out=runs/walker_walk/bn2m_s0 frames=2000000
```

원 논문과 같은 replay 크기로 PAD source policy 학습 (seed 하나):

```bash
CUDA_VISIBLE_DEVICES=0 env/bin/python -u -m sfpa.train \
  configs/walker_walk_pad_replay500k.yaml \
  seed=0 out=runs/walker_walk/pad_arch2m_replay500k_v2_s0
```

학습된 PAD checkpoint로 제안 방법 gated PAD 평가:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts_gated_pad_eval.sh 0
env/bin/python reports/analyze_gated_pad.py
```

같은 PAD checkpoint로 제안 방법 Stochastic Restore PAD 평가 (재학습 없음). checkpoint는 `runs/walker_walk/pad_replay500k/s{0,1,2}/final.pt`에 두고, 수정한 adapter는 `stochastic_restore/adapt.py`입니다(`sfpa/adapt.py`는 그대로). source seed 0, 1, 2에 대해 각각 실행한 뒤 분석합니다.

```bash
CUDA_VISIBLE_DEVICES= env/bin/python -m stochastic_restore.tests.test_restore_cpu
CUDA_VISIBLE_DEVICES=0 bash stochastic_restore/scripts/e1_job.sh 0 none     # no adaptation
CUDA_VISIBLE_DEVICES=0 bash stochastic_restore/scripts/e1_job.sh 0 0        # PAD (p = 0)
CUDA_VISIBLE_DEVICES=0 bash stochastic_restore/scripts/e1n_job.sh 0 0.005   # Stochastic Restore PAD
env/bin/python stochastic_restore/reports/analyze_restore_pad.py
```

연속 shift 평가도 같은 방식으로 source seed 0, 1, 2에 대해 실행합니다.

```bash
CUDA_VISIBLE_DEVICES=0 bash stochastic_restore/scripts/e2_job.sh 0 none     # no adaptation
CUDA_VISIBLE_DEVICES=0 bash stochastic_restore/scripts/e2_job.sh 0 pad      # PAD
CUDA_VISIBLE_DEVICES=0 bash stochastic_restore/scripts/e2n_job.sh 0 0.005   # Stochastic Restore PAD
env/bin/python stochastic_restore/reports/analyze_restore_pad.py
```

TEMPO source checkpoint 학습과 평가. full TEMPO는 distributional source 설정이 필요합니다.

```bash
CUDA_VISIBLE_DEVICES=0 env/bin/python -u -m sfpa.train configs/walker_walk_tempo.yaml \
  seed=0 out=runs/walker_walk/tempo2m_s0
CUDA_VISIBLE_DEVICES=0 bash scripts_tempo_eval.sh 0
env/bin/python reports/analyze_tempo.py
```

## 최종 결과 파일

| 실험 | 결과 파일 |
|---|---|
| PAD / 제안 방법 gated PAD | `runs/walker_walk/gated_pad_500k/summary.csv` |
| No adaptation / PAD / 제안 방법 Stochastic Restore PAD | `stochastic_restore/reports/e1_summary.csv` |
| 연속 shift: No adaptation / PAD / 제안 방법 Stochastic Restore PAD | `stochastic_restore/reports/e2_summary.csv` |
| full TEMPO 구성요소 비교 | `runs/walker_walk/tempo_full/summary.csv` |
| 이전 PAD 결과 요약 | `runs/walker_walk/adapt_padarch2m_summary.csv` |

학습 checkpoint, replay buffer, TensorBoard 로그, DMC-GB 영상 데이터는 용량 때문에 Git에서 제외했습니다. seed 3개짜리 PAD, BatchNorm, TEMPO checkpoint는 GitHub Release로 올려두었고, 파일 이름과 배치 경로, checksum 확인 방법은 [models/WEIGHTS.md](models/WEIGHTS.md)에 정리했습니다.

## 참고 문헌

- Hansen et al., [Self-Supervised Policy Adaptation during Deployment](https://openreview.net/forum?id=o_V-MjyyGV_), ICLR 2021.
- Haarnoja et al., Soft Actor-Critic, ICML 2018.
- Kostrikov et al., Image Augmentation Is All You Need: Regularizing Deep Reinforcement Learning from Pixels, ICLR 2021.
- Wang et al., Tent: Fully Test-Time Adaptation by Entropy Minimization, ICLR 2021.
- Wang et al., Continual Test-Time Domain Adaptation (CoTTA), CVPR 2022.
- Alfarra et al., [Efficient Test-Time Adaptation for Robot Policies](https://arxiv.org/abs/2610.20318), 2026.

## 외부 코드

`third_party/dmcgb/`에는 DMC-GB의 shift 로직이 포함된 MIT 라이선스와 함께 들어 있습니다. 그 외 agent, replay buffer, 학습 루프, 적응 방법, 분석 스크립트는 이 저장소에서 직접 구현했습니다.
