---
title: "Source-Free Policy Adaptation under Visual Shifts"
subtitle: "강화학습개론 기말 프로젝트 보고서 초안"
author: "팀원 이름·학번을 입력하세요 | GitHub: 링크를 입력하세요"
date: "2026-11-29"
lang: ko-KR
geometry: margin=22mm
fontsize: 10pt
---

# 1. 주제와 목표

본 프로젝트는 픽셀 관측으로 연속 제어를 수행하는 강화학습 정책을 학습한 뒤, 배포 시점에 배경 또는 색상이 바뀌는 상황을 다룬다. 목표는 **source 데이터와 target reward를 사용할 수 없는 조건**에서 target 관측과 실행 action만으로 정책을 온라인 적응시키는 것이다.

source MDP와 target MDP는 dynamics와 reward는 같지만 관측 함수가 다르다. 즉, $M_s$와 $M_t$에서 $O_s \ne O_t$이며, target 환경의 reward를 보지 않은 채 return을 높이는 것이 목표다. 이 설정은 카메라·조명·배경 변화가 있는 로봇 또는 비전 기반 제어의 배포 문제를 단순화한 것이다.

연구 질문은 다음과 같다.

1. PAD(Policy Adaptation during Deployment)의 inverse dynamics 기반 적응은 DMC-GB visual shift에서 재현되는가?
2. BatchNorm 통계 갱신과 TENT는 PAD 및 적응 없음과 비교해 target return을 개선하는가?
3. target 성능 개선은 source 환경 성능 망각과 어떤 trade-off를 이루는가?

# 2. 환경과 문제 정의

환경은 DMControl Generalization Benchmark(DMC-GB)의 `walker_walk`이며, source 학습과 target 평가는 동일한 동역학과 reward를 공유한다. target shift는 `color_easy`, `color_hard`, `video_easy`, `video_hard` 네 가지다. `color_*`는 물체/배경 색을 바꾸며, `video_*`는 자연 영상 배경을 합성한다. `hard`는 더 넓은 shift 분포를 뜻한다.

- **State:** camera 0에서 렌더링한 84×84 RGB 이미지 3장을 stack한 `(9, 84, 84)` uint8 텐서
- **Action:** walker 관절의 연속 torque, 각 차원은 `[-1, 1]`
- **Reward:** DMControl 기본 walker walking reward. source SAC 학습과 사후 평가 기록에만 사용하며 target adaptation module에는 전달하지 않음
- **Episode:** action repeat 4, DMControl time limit까지 실행

원본 DMC-GB의 shift 로직은 현재 MuJoCo/Python 환경에서 직접 실행되지 않아 MIT 라이선스 아래의 shift logic만 포팅했다. SAC agent, replay buffer, source 학습, adaptation loop는 본 프로젝트에서 구현했다.

# 3. 방법

## 3.1 Source policy

기본 정책은 SAC와 DrQ random-shift augmentation을 결합한 pixel-based agent다. critic gradient가 encoder를 학습하며, auxiliary inverse dynamics model(IDM)은 $(o_t,o_{t+1})$에서 $a_t$를 예측한다. actor와 critic은 2개 1024-unit MLP를 사용했다. 학습은 2M environment frames(500k agent steps), 3개 source seed로 수행했다.

PAD 원논문 재현에는 별도 PAD architecture를 구현했다. 이 구조는 11개의 convolution layer, shared 8-layer trunk, 별도 IDM branch, 100→84 random crop을 사용하며 BatchNorm은 포함하지 않는다. PAD 원본 방식처럼 test-time Adam은 새로 생성하고, 에피소드마다 source policy에서 다시 시작한다.

## 3.2 Target adaptation methods

| 방법 | target에서 쓰는 정보 | 업데이트 |
|---|---|---|
| None | 없음 | source policy 고정 |
| PAD | $(o_t, a_t, o_{t+1})$ | IDM loss로 encoder/IDM branch 업데이트 |
| BN stats | target 관측 | BN running mean/variance만 갱신 |
| TENT | target 관측 | BN 통계 갱신 + BN affine parameter를 entropy 최소화로 갱신 |

BN-DrQ 비교에서는 10개 continual target episode를 실행했다. PAD는 fresh Adam, learning rate $10^{-4}$ 및 $10^{-3}$을 비교했고, BN stats의 momentum은 0.05, TENT learning rate는 $10^{-4}$이다. 모든 adaptation method는 target reward를 입력으로 받지 않는다.

# 4. 실험 설계와 지표

각 source policy는 seed 3개로 학습했다. 각 source seed와 shift마다 target evaluation seed 5개를 사용했다. 따라서 method·shift 조건마다 기본적으로 15개 독립 실행이 있으며, 각 실행은 10개 target episode를 포함한다.

주 지표는 target episode return이며, 적응 없음과 동일한 episode/seed를 짝지어 paired difference를 계산했다. PAD 재현 결과는 IQM과 bootstrap 95% confidence interval(CI)을 보고한다. adaptation 뒤에는 source 환경에서 3 episode를 추가 실행해 forgetting을 측정했다.

학습 seed가 3개뿐이므로 CI가 있어도 seed 간 일반화에 한계가 있다. 특히 target episode는 동일 source policy를 공유하므로 target evaluation seed의 반복과 source training seed의 반복을 구분해 해석했다.

# 5. 결과

## 5.1 PAD 충실 재현

![PAD reproduction](figures/pad_reproduction.png){ width=94% }

PAD architecture를 2M frames 학습한 뒤 원본 PAD 설정을 재현했다. `color_hard`에서 PAD는 **417에서 461**로 개선됐으며 paired difference는 **+43 [95% CI: +10, +77]**였다. PAD 논문에 보고된 대응 수치 `468±47`에 가까워 color shift 재현은 성공으로 판단했다.

| Shift | None | PAD | Paired Δ, 95% CI | 해석 |
|---|---:|---:|---:|---|
| color_easy | 544 | 623 | +79 [+40, +119] | 유의한 개선 |
| color_hard | 417 | 461 | +43 [+10, +77] | 논문 결과와 근접 |
| video_easy | 612 | 628 | +16 [−8, +41] | 개선 불확실 |
| video_hard | 80 | 113 | +33 [+18, +47] | 낮은 절대 성능 |

`video_easy`가 논문의 PAD 수치(717±79)에 미달한 원인 후보는 원본보다 작은 replay buffer(200k 대 500k), 평가 video ordering, evaluation seed 차이다. 순차 video ordering을 추가로 점검했지만, 그 자체가 격차를 완전히 설명한다는 증거는 아직 없다.

## 5.2 BN-DrQ에서의 방법 비교

![BN comparison](figures/bn_comparison.png){ width=96% }

다음 표는 3 source seed × 5 evaluation seed의 15개 실행 평균이다. 이 비교는 PAD 충실 재현과 다른 BN encoder 위에서 수행되었으므로, “BN을 사용하는 source policy에서의 method comparison”으로 해석한다.

| Shift | None | PAD 1e-4 | PAD 1e-3 | BN stats | TENT |
|---|---:|---:|---:|---:|---:|
| color_easy | 269 | 303 | 306 | **567** | 541 |
| color_hard | 149 | 152 | 143 | **333** | 319 |
| video_easy | 211 | 249 | 243 | 357 | **364** |
| video_hard | 28 | 28 | 26 | **38** | 36 |

BN stats는 adaptation 없음 대비 각각 +298, +184, +146, +9 return을 보였다. TENT도 `color_easy`, `color_hard`, `video_easy`에서 비슷한 회복을 보였지만 BN stats를 일관되게 넘지는 못했다. PAD는 color/video easy에서는 작게 개선됐으나, color hard 및 video hard에서는 효과가 거의 없었다. 모든 방법은 `video_hard`에서 낮은 return에 머물렀다.

## 5.3 원 논문과의 정량 비교 (500k replay 재현)

![Paper comparison](figures/paper_comparison.png){ width=94% }

이 비교는 동일한 PAD architecture와 PAD deployment protocol, 그리고 저자 공개 구현과 같은 500k-transition replay capacity를 사용한 최종 재현 트랙에 한정한다. 원 논문의 walker-walk random colors는 이 프로젝트의 `color_hard`, natural video backgrounds는 순차 `video_easy`에 대응한다. 논문은 10 seed 평균±표준편차, 우리는 3 source seed × 10 evaluation seed이며 표의 표준편차는 source seed 평균들에서 계산했다. 따라서 완전히 동등한 통계 검정은 할 수 없지만, 절대값과 효과 크기는 비교할 수 있다.

| 조건 | 논문 IDM | 논문 PAD | 우리 None | 우리 PAD | 결론 |
|---|---:|---:|---:|---:|---|
| Random colors / color_hard | 406±29 | 468±47 | 409±106 | 476±98 | 정량 재현 성공 |
| Natural videos / video_easy | 694±85 | 717±79 | 681±95 | 694±103 | baseline 재현, PAD 이득은 작음 |

색상 변화에서 baseline과 PAD 모두 논문 수치에 가깝다. 자연 영상에서는 500k replay 및 순차 video protocol을 적용해 baseline 격차가 13까지 줄었고, PAD는 논문보다 23 낮다. 우리 PAD의 paired 개선 폭은 +13 [+2, +24]이며 논문은 +23이다. 즉, replay capacity와 video ordering이 기존 격차 대부분을 설명했지만 PAD의 추가 이득은 여전히 작다.

## 5.4 Forgetting trade-off

![Forgetting](figures/forgetting.png){ width=96% }

BN stats와 TENT의 target 회복에는 source 성능 손실이 동반됐다. 예를 들어 color_easy target adaptation 뒤 source return은 None 958, BN stats 441, TENT 436이었다. PAD 1e-4는 source return 954로 보존적이었지만 target 성능 이득도 작았다. 따라서 본 결과는 target robustness와 source retention 간 trade-off를 보여준다.

# 6. 연속 shift 실험

`color_hard → video_easy → color_hard`를 각 5 episode씩, 총 15 episode 연속 적용했다. adaptation state를 shift 경계에서 reset하지 않으므로, BN stats/TENT가 video domain을 거친 뒤 color domain으로 복귀할 때의 drift와 recovery를 측정한다. source seed 3개, evaluation seed 5개, None/PAD 1e-4/BN stats/TENT의 총 60개 seed-method 실행으로 구성했다.

| Method | 첫 color_hard | video_easy | 두 번째 color_hard |
|---|---:|---:|---:|
| None | 154 | 206 | 144 |
| PAD 1e-4 | 159 | **251** | 159 |
| BN stats | 307 | **267** | **267** |
| TENT | **342** | 201 | 220 |

BN stats와 TENT는 첫 color_hard에서 adaptation 없음보다 크게 높았고, BN stats는 video를 거친 뒤에도 두 번째 color_hard에서 267을 유지했다. TENT는 첫 color_hard에서는 가장 높았지만 video 구간에서 201, 복귀 후 220으로 낮아졌다. PAD는 source 보존에는 유리하지만 이 시퀀스의 두 color 구간에서 적응 없음과 거의 같다. 각 5-episode segment의 분산이 커서, 최종 발표용 표에는 paired bootstrap CI를 추가해야 한다.

# 7. 토의와 결론

첫째, PAD는 원래 구조와 적절한 학습량을 갖출 때 color shift에서 재현됐다. 초기 실패는 알고리즘 자체의 부재보다 test-time optimizer state와 source architecture 차이에 민감했기 때문이다. 특히 training Adam state를 이어 쓰면 update 크기가 불안정해져 성능이 붕괴할 수 있었다.

둘째, BN running statistics만 target domain에 맞추는 단순한 방법이 BN-DrQ 정책에서는 가장 강한 평균 성능을 냈다. 이는 visual shift의 상당 부분이 intermediate feature distribution shift로 설명될 수 있음을 시사한다. 다만 target 통계를 저장하면 source domain에서의 normalizing statistics를 잃어 source performance가 낮아졌다.

셋째, TENT는 연속 action SAC policy에서도 작동했지만 BN stats를 확실히 개선하지 못했다. entropy 최소화가 deterministic action과 결합될 때 추가 이득보다 불안정성을 낳을 가능성이 있다.

한계는 한 task(`walker_walk`)와 source seed 3개만 사용했다는 점, video_hard에서 모든 방법이 실패했다는 점, PAD 재현과 BN method comparison이 서로 다른 encoder architecture에 기반한다는 점이다. 후속 연구로는 더 큰 replay buffer, multiple control tasks, feature-statistic alignment, reward-aware oracle upper bound를 검토할 수 있다.

# 8. 재현 방법과 역할 분담

설치와 실행 명령은 저장소 `README.md`에 기록되어 있다. 요구사항상 checkpoint는 다운로드 가능하게 배포해야 하므로, 제출 전 release 또는 cloud storage 링크를 README에 추가해야 한다. 첫 슬라이드/첫 페이지에는 팀원 이름·학번·GitHub URL을 넣고, 아래 역할을 실제 기여에 맞춰 수정한다.

| 역할 | 담당자 |
|---|---|
| 환경·source 학습·실험 실행·README | 팀원 A |
| adaptation 구현·통계·시각화·PPT | 팀원 B |

# References

1. Hansen et al. *Self-Supervised Policy Adaptation during Deployment*. ICLR, 2021.
2. Wang et al. *Tent: Fully Test-Time Adaptation by Entropy Minimization*. ICLR, 2021.
3. Kostrikov et al. *Image Augmentation Is All You Need: Regularizing Deep Reinforcement Learning from Pixels*. ICLR, 2021.
4. Agarwal et al. *Deep Reinforcement Learning at the Edge of the Statistical Precipice*. NeurIPS, 2021.
5. Hansen and Wang. *Generalization in Reinforcement Learning by Soft Data Augmentation*. ICRA, 2021. (DMC-GB)
