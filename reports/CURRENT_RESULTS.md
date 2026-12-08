# 현재 실험 결과 리포트

기준 시각: 2026-11-29. 수치가 확정된 실험과 실행 중인 실험을 구분한다.

## 프로젝트 목표

본 프로젝트는 픽셀 관측 기반 연속 제어 정책을 source 환경에서 학습한 뒤, 배포 시점의 시각적 변화(color, natural video background)에 **target reward와 source replay data 없이** 적응시키는 source-free policy adaptation 연구다. 주 환경은 DMC-GB `walker_walk`이다.

핵심 질문은 다음과 같다.

1. PAD(Policy Adaptation during Deployment)를 원 설정에서 재현할 수 있는가?
2. BN 통계 갱신과 TENT는 PAD 및 적응 없음보다 target 성능을 회복하는가?
3. target 성능 회복과 source 성능 망각 사이에 어떤 trade-off가 있는가?
4. domain이 연속으로 바뀔 때 어떤 방법이 가장 안정적인가?

## 실험 환경과 반복

- Task: DMC-GB `walker_walk`
- Observation: 84×84 RGB 3-frame stack
- Action: continuous joint torque
- Shifts: `color_easy`, `color_hard`, `video_easy`, `video_hard`
- Source learning seed: 3개
- Target evaluation seed: 기본 5개, 최신 PAD 재현은 10개로 확장 중
- Target reward는 adaptation method에 전달하지 않으며, 평가 기록용으로만 사용

## 결과 1 — PAD 충실 재현 (확정)

PAD 원 구조(11 conv, shared trunk + IDM branch, BatchNorm 없음)를 직접 구현하고 2M environment frames로 학습했다. test-time에는 fresh Adam, learning rate 1e-3, IDM branch/head 업데이트, 매 episode source policy reset이라는 PAD 원 protocol을 사용했다.

| Shift | None | PAD | Paired Δ [95% CI] | 해석 |
|---|---:|---:|---:|---|
| color_easy | 544 | 623 | +79 [+40, +119] | 유의한 개선 |
| color_hard | 417 | 461 | +43 [+10, +77] | 유의한 개선 |
| video_easy | 612 | 628 | +16 [−8, +41] | 개선 불확실 |
| video_hard | 80 | 113 | +33 [+18, +47] | 개선되지만 절대 성능 낮음 |

### 원 논문과의 대응 비교 (500k replay 최종 재현)

| 조건: Walker Walk | 원 논문 | 우리 결과 | 판단 |
|---|---:|---:|---|
| Random colors: IDM / None | 406±29 | 409±106 | 근접 |
| Random colors: IDM (PAD) | 468±47 | 476±98 | 근접 |
| Natural videos: IDM / None | 694±85 | 681±95 | 근접 |
| Natural videos: IDM (PAD) | 717±79 | 694±103 | PAD 이득은 더 작음 |

`color_hard`는 논문의 random colors, `video_easy`는 natural video backgrounds에 대응한다. 이 최종 재현은 500k-transition replay와 순차 video ordering을 사용한다. 색상 변화는 정량적으로 재현됐고, 자연 영상 baseline도 논문과 거의 일치한다. 다만 우리 PAD의 natural-video 이득은 +13 [paired bootstrap 95% CI: +2, +24]로 논문의 +23보다 작다.

## 결과 2 — 제안 기법: IDM-loss gated PAD (확정)

`gated_pad`는 target reward·source replay·label 없이, 현재 IDM loss가 이전에 신뢰된 loss EMA의 1.5배를 넘으면 해당 encoder/IDM update를 생략한다. 첫 32 transition은 gate를 열어 reference를 만든다. 최종 500k-replay PAD 정책의 3 source seed × 10 evaluation seed에서 PAD와 같은 episode-reset protocol로 평가했다.

| Shift | None | PAD | Gated PAD (ours) | Ours−None, paired 95% CI | Source after (PAD / ours) |
|---|---:|---:|---:|---|---:|
| color_hard | 409.4 | **476.1** | 468.5 | +59.1 [+42.2, +76.2] | 846.0 / **857.1** |
| video_easy | 681.1 | 694.2 | **698.8** | +17.7 [+6.1, +29.1] | 831.9 / **863.6** |

Gated PAD와 PAD의 직접 paired 차이는 color_hard −7.6 [−23.6, +8.6], video_easy +4.6 [−7.5, +16.3]로 모두 0을 포함한다. 따라서 PAD를 확실히 능가한다고 주장하지 않는다. 다만 natural-video에서 PAD와 같은 source-free 제약 아래 평균 return 및 source retention이 더 높다는 신호를 확인했으며, gate가 visual outlier update를 줄이는지 더 많은 task에서 검증할 필요가 있다.

## 결과 3 — BN-DrQ에서의 방법 비교 (확정)

BN encoder를 가진 별도 2M-frame source policy에서 no adaptation, PAD, BN statistics adaptation, TENT를 비교했다. 아래 수치는 source seed 3 × evaluation seed 5, 즉 방법·shift당 15개 실행의 평균 return이다.

| Shift | None | PAD 1e-4 | PAD 1e-3 | BN stats | TENT |
|---|---:|---:|---:|---:|---:|
| color_easy | 269 | 303 | 306 | **567** | 541 |
| color_hard | 149 | 152 | 143 | **333** | 319 |
| video_easy | 211 | 249 | 243 | 357 | **364** |
| video_hard | 28 | 28 | 26 | **38** | 36 |

### 해석

- BN stats는 None 대비 color_easy +298, color_hard +184, video_easy +146으로 가장 큰 회복을 보였다.
- TENT도 비슷하게 회복했지만 BN stats를 일관되게 넘지 못했다.
- PAD는 이 BN encoder에서 작은 이득만 보였고, color_hard/video_hard에서는 효과가 거의 없었다.
- `video_hard`에서는 모든 방법이 실패했다.
- 이 비교는 PAD 충실 재현과 encoder architecture가 다르므로, 원 논문 PAD 수치와 직접 비교하지 않는다.

## 결과 3 — Source forgetting (확정)

BN statistics adaptation과 TENT는 target 성능을 회복하는 대신 source 환경 성능을 크게 낮췄다. 예를 들어 color_easy adaptation 뒤 source return은 None 958, BN stats 441, TENT 436이었다. PAD 1e-4는 954로 source 성능을 보존했지만 target 성능 이득도 작았다.

**결론:** target robustness와 source retention 사이에 뚜렷한 trade-off가 있다.

## 결과 4 — 연속 shift: color → video → color (확정)

순서는 `color_hard → video_easy → color_hard`이고 각 구간은 5 episode다. shift 경계에서 adaptation state를 reset하지 않았다. source seed 3 × evaluation seed 5 × 방법 4의 총 60개 실행 평균이다.

| Method | 첫 color_hard | video_easy | 두 번째 color_hard |
|---|---:|---:|---:|
| None | 154 | 206 | 144 |
| PAD 1e-4 | 159 | **251** | 159 |
| BN stats | 307 | **267** | **267** |
| TENT | **342** | 201 | 220 |

BN stats는 video shift를 거친 뒤에도 두 번째 color_hard에서 267을 유지해 가장 안정적이었다. TENT는 첫 color 구간이 가장 높았지만 후속 구간에서 낮아졌다. PAD는 video 구간에서는 높았지만 color 구간의 이득은 작았다. 최종 발표 전에는 이 표에도 paired bootstrap 95% CI를 추가한다.

## 결과 5 — 원 논문 replay capacity 재현 (확정)

기존 PAD source 학습은 GPU 메모리 제약 때문에 replay capacity 125,000 agent transition을 사용했다. 원 저자 공개 구현의 capacity 500,000 transition에 맞춘 재학습을 완료했다.

- Config: `configs/walker_walk_pad_replay500k.yaml`
- 학습량: 2M environment frames = 500k agent steps
- Replay capacity: 500k agent transitions
- GPU 1·2에서 seed 0·1을 병렬 학습하고, GPU 1에서 seed 2를 완료
- 각 seed에서 `color_hard`, 순차 `video_easy`를 None/PAD 및 evaluation seed 10개로 평가
- 결과: color_hard None/PAD = 409/476, video_easy None/PAD = 681/694

이 실험은 자연 영상 성능 격차의 대부분이 replay capacity 및 video ordering 차이와 관련됨을 보여준다. 다만 PAD 이득 자체는 논문보다 작으므로, 구현·학습 seed·평가 환경의 남은 차이를 한계로 보고한다.

## 현 시점의 결론

1. PAD는 원래 architecture와 protocol에서 color shift에 대해 재현된다.
2. BN 통계 갱신은 BN 기반 정책에서 가장 강한 source-free adaptation baseline이며, TENT의 추가 gradient update는 일관된 이득을 보이지 못했다.
3. visual shift가 매우 강한 `video_hard`에서는 모든 방법이 실패한다.
4. target adaptation은 source-domain forgetting을 유발하며, 연속 shift에서는 BN stats가 가장 안정적이었다.
5. 500k replay와 순차 video ordering은 natural-video baseline을 논문 수준까지 회복했지만, PAD의 추가 이득은 논문보다 작다.

## 산출물 위치

- 보고서 PDF: `reports/source_free_policy_adaptation_report.pdf`
- 편집용 전체 원고: `reports/REPORT.md`
- PAD 재현 요약: `runs/walker_walk/adapt_padarch2m_summary.csv`
- BN 방법 비교 raw CSV: `runs/walker_walk/adapt_bn2m/`
- 연속 shift raw CSV: `runs/walker_walk/sequence_bn2m/`
