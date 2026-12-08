# 최종 프로젝트 로드맵 — Source-Free Visual Policy Adaptation

기준일: 2026-12-01 · 제출일: 2026-12-09

## 제안하는 최종 주제

**시각적 domain shift에서 보상·source replay 없이 수행하는 source-free policy adaptation: PAD 재현에서 최신 TEMPO까지의 공정한 비교와 실패 조건 분석**

한 문장으로는, source에서 학습한 pixel SAC policy가 background/color shift를 만났을 때, target reward 없이 어떤 online adaptation이 실제 return을 회복하고 어떤 방법이 source 성능을 잃는지 검증한다.

이 주제는 단순 PAD 재현보다 강하다. PAD 원 프로토콜을 정량 재현했고, BN statistics/TENT의 강한 visual baseline과 continual shift를 보였으며, 최신 TEMPO를 distributional critic까지 직접 구현해 같은 제약에서 검증한다.

## 과제 기준과 증거

| 평가 기준 | 확보한 증거 | 마감 전 보강 |
|---|---|---|
| 문제 정의·환경 (25) | DMC-GB walker_walk, 4 visual shifts, 84×84×3 pixel state, continuous torque action, source-only reward | 환경 pipeline 그림, source/target 정보 접근 표 |
| 알고리즘·설계 (30) | 직접 구현한 SAC/DrQ/IDM, PAD 원 구조, AdaBN, TENT, TEMPO categorical critic | TEMPO objective·memory algorithm 의사코드, parameter/update 범위 표 |
| 결과·해석 (30) | PAD 논문 수치 대응, 3 source seed, target seeds, CI, forgetting, continual shift | full TEMPO component ablation과 모든 최종 표의 paired bootstrap CI |
| 보고서·코드 (15) | PDF 초안·raw CSV·test 존재 | 발표용 PPT, 재실행 명령, checkpoint 링크, 팀원 기여·GitHub 링크 |

## 이미 끝난 핵심 실험

1. **PAD faithful reproduction.** 원 구조·2M frames·500k replay에서 random color는 논문 PAD 468±47에 대해 우리 476±98로 재현됐다. natural video baseline은 681±95로 논문 694±85에 근접한다.
2. **강한 비교 기준선.** BN statistics가 color/video shift에서 가장 강했고, TENT는 유사하지만 일관되게 우세하지 않았다.
3. **배포 trade-off.** BN/TENT는 target return을 높이지만 source return을 낮추며, PAD는 보수적이다.
4. **continual shift.** color→video→color에서 BN statistics가 가장 안정적이고 TENT는 drift를 보였다.
5. **TEMPO scalar pilot.** scalar-Q QMax와 score memory는 개선에 실패했다. 이는 full distributional TEMPO를 별도로 검증해야 하는 동기다.

## 지금부터 실행할 실험

### P0 — full TEMPO source 정책 검증

- 설정: `configs/walker_walk_tempo.yaml`, 2M environment frames, source seed 0/1/2.
- 성공 기준: source evaluation curve가 기존 BN-DrQ와 같은 범위로 안정적으로 상승하고 checkpoint가 저장될 것.
- 산출물: `runs/walker_walk/tempo2m_s{0,1,2}/`, source learning curve.
- 현재: **seed 0 학습 시작**. seed 0의 학습 곡선이 정상인지 확인한 뒤 seed 1/2를 순차 실행한다.

### P1 — 최신 방법의 핵심 결과

같은 TEMPO source checkpoint에서 target reward 없이 다음 네 방법을 비교한다.

| Method | 목적 |
|---|---|
| None | 적응 없는 하한 |
| QMax | frozen critic actor update의 효과 |
| score-memory QMax | hard-state memory만의 효과 |
| full TEMPO | distributional entropy + score-memory의 효과 |

- Shifts: `color_hard`, sequential `video_easy`.
- 반복: source seed 3 × evaluation seed 5, 방법 간 동일 evaluation stream.
- 측정: episode mean/last return, paired Δ vs None, 95% bootstrap CI, adaptation 후 source return.
- 핵심 주장 규칙: full TEMPO의 CI가 0보다 크지 않으면 “성능 향상”이 아니라 **critic calibration/visual shift에서의 실패 분석**으로 쓴다.

### P2 — 해석력을 높이는 최소 ablation

P1 후 full TEMPO가 가장 유망한 shift 하나에서 실행한다.

1. entropy weight λ: 0 (score-memory) vs 0.5 (논문값).
2. memory capacity: 2k vs 16k observations.
3. update period: 128 (논문값) vs 256 steps.

각각 source seed 0, evaluation seed 5로 시작하고, 효과가 보이는 축만 3 source seed로 확장한다. 이 방식은 임의의 hyperparameter 탐색이 아니라 TEMPO의 설계 요소를 검증한다.

### P3 — continual deployment extension

P1에서 가장 안정적인 TEMPO variant와 기존 최고 기준선 BN statistics를 `color_hard → video_easy → color_hard`에서 비교한다.

- adaptation state는 경계에서 reset하지 않는다.
- 지표: 각 segment return, 복귀 color 성능, source forgetting.
- 의미: 논문 재현을 넘어 실제 배포의 domain drift 문제로 확장한다.

## 실행 순서와 의사결정

| 시점 | 작업 | 다음 결정 |
|---|---|---|
| 12/1 | TEMPO seed 0 학습·source curve 확인 | 정상일 때 seed 1/2 시작 |
| 12/2–3 | P1 full TEMPO 비교 | 결과가 있으면 P2를 유망 shift에만 실행 |
| 12/4 | P2 및 P3 | CI/그래프 생성, 결론 고정 |
| 12/5 | 보고서·PPT 갱신 | 누락된 CI와 figure 점검 |
| 12/6–8 | README, checkpoint 링크, 발표 리허설 | 제출 패키지 검증 |

## 발표의 결론 구조

1. PAD는 원 논문 protocol에서 재현됐다.
2. visual shift에서는 놀랍게도 BN statistics가 매우 강하지만 source forgetting을 낳는다.
3. scalar critic QMax가 실패한 이유와, distributional entropy·hard-state memory를 가진 full TEMPO가 이 문제를 해결하는지 직접 시험한다.
4. 성공·실패 어느 경우에도, **어떤 정보 제약·shift·continual setting에서 어떤 적응이 신뢰할 만한가**라는 답을 제공한다.

## 제출 전 체크

- 첫 슬라이드: 이름·학번·GitHub URL.
- State/action/reward와 “adaptation에는 target reward를 사용하지 않음”을 명시.
- 모든 최종 표에 source/evaluation seed 수, 평균, 95% CI를 병기.
- PAD architecture track과 BN/TEMPO track은 절대 return을 직접 비교하지 않음을 명시.
- raw CSV, config, 실행 명령, checkpoint 다운로드 경로를 README에 연결.
- 팀원별 구현·실험·분석 기여를 별도 slide에 작성.
