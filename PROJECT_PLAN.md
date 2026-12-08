# Source-Free Policy Adaptation — 프로젝트 계획

강화학습개론 기말 프로젝트 (2인 팀). 마감: **2026-12-09 (수)**.
이 문서는 로컬에서 진행한 주제 논의 결과를 정리한 것으로, 서버에서 작업을 이어가기 위한 기준 문서다.

---

## 0. 과제 요구사항 요약 (handout)

- 주제 우선순위: 새로운 데이터/환경 설계 > 논문 재현(+확장) > gymnasium 문제 해결.
- 제출: GitHub(팀원 1명 계정)에 코드 + README(실행 방법) + 학습된 모델 다운로드 링크. 보고서는 **PPT**로 GitHub과 사이버캠퍼스 모두에 올림. 첫 슬라이드에 학번/이름 + GitHub 링크.
- 보고서 구성: 주제·목표 / 환경·데이터 / State·Action·Reward 설계 / 알고리즘·하이퍼파라미터 / 실험 셋업(환경, evaluation metric) / 결과(그래프·표, 알고리즘·하이퍼파라미터 비교, **seed 변경과 신뢰구간**) / 토의·결론 / 팀원별 기여.
- 배점: 문제 정의·환경 25 / 알고리즘·실험 설계 30 / 결과 분석·해석 30 / 보고서·코드·README 15.
- 주의: 인터넷 코드 복붙 금지(표절). AI 코딩은 허용되지만 반드시 직접 검증해야 함. 작은 문제라도 명확하게 해결하는 것이 중요함.

## 1. 문제 정의

- 상황: 픽셀 입력 연속 제어 정책을 source 환경에서 학습한 뒤, 관측 분포가 바뀐 target 환경(배경·색 변화)에 배포한다.
- 제약 (source-free deployment):
  - source 데이터와 replay buffer에 접근할 수 없다.
  - target에서 reward를 관측할 수 없다.
  - 쓸 수 있는 것은 target 관측 이미지와 자신이 실행한 action뿐이다.
- 정식화: source MDP M_s와 target MDP M_t는 dynamics·reward가 같고 관측 함수만 다르다 (O_s ≠ O_t). reward 없이 온라인으로 적응해 M_t에서의 return을 최대화한다.
- 회색지대 규칙은 보고서에 명시한다. 예: source feature의 평균·공분산 같은 **통계 저장**은 허용하되 별도 카테고리로 표시한다.

## 2. 환경

- DMControl Generalization Benchmark (DMC-GB). 환경 래퍼를 쓰면 출처를 명시하고, 에이전트와 적응 코드는 직접 구현한다.
- 태스크: **`walker_walk` 1개**. 학습 곡선이 안 올라오면 대체안은 `cartpole_swingup`.
- Shift 4종: `color_easy`, `color_hard`, `video_easy`, `video_hard`. video는 DAVIS 배경 영상이 필요하다.
- State: 84×84 RGB, 3프레임 stack. Action: 연속 관절 토크. Reward: DMC 기본값이며 source 학습에만 쓴다.
- 서버 렌더링: headless이므로 `MUJOCO_GL=egl`.

## 3. 방법

**Source agent**: SAC + DrQ식 random-shift augmentation + **IDM(inverse dynamics) 보조 헤드**를 직접 구현한다. PAD 충실 재현은 원 논문의 별도 PAD 구조에서 수행했고, 최신 방법 비교는 BN-DrQ source policy에서 수행한다. 따라서 두 트랙의 절대 return을 직접 비교하지 않는다.

**적응 방법 (비교 대상)**

| 방법 | 출처 | RL 적용 방식 | 비고 |
|---|---|---|---|
| No adaptation | — | source 정책 그대로 | 하한 |
| PAD (IDM) | Hansen et al., ICLR 2021 | test에서 (o_t, o_{t+1}) → a_t 손실로 encoder 업데이트 | 재현 대상 |
| QMax | Alfarra et al., 2026 | frozen critic으로 actor만 $Q(o,\pi(o))$ 증가 | TEMPO의 직접 baseline |
| TEMPO | Alfarra et al., 2026 | QMax + distributional-critic entropy + hard-state memory | **최신 주 방법: distributional source 재학습 필요** |
| Norm 통계 적응 | AdaBN 계열 | normalization 통계만 target으로 갱신 | encoder의 norm 구조(BN/LN) 선택이 변수가 됨 |
| TENT | Wang et al., ICLR 2021 | 정책 entropy 최소화, norm affine 파라미터만 업데이트 | tanh-Gaussian에서 saturation·std 붕괴 가능 → 실패도 분석거리 |
| Consistency (mean-teacher) | CoTTA 계열 | EMA teacher vs 증강 관측의 actor 출력 일관성 | continual shift 안정성 비교 |
| Feature 통계 정렬 | CORAL / TTT++ 계열 | 저장해 둔 source feature mean/cov에 정렬 | 여유가 있을 때 |
| Oracle fine-tune | — | target reward로 SAC fine-tune | 제약 위반, 상한 참고용 |

## 4. 실험 설계

**Seed**
- 학습 seed 최대 **3개** (source 정책 3개).
- 평가·적응 seed는 정책마다 5~10회 반복한다 (shift 인스턴스와 적응 랜덤성을 바꿔가며). 재학습이 필요 없어 저렴하다.
- 학습 seed 간 분산과 평가 seed 간 분산을 분리해 보고하고, 학습 seed가 3개라는 한계를 토의에 명시한다.

**평가 지표**
- 적응 후 평균 return
- 적응 중 누적 return (배포 중 성능)
- Recovery ratio = (R_adapt − R_noadapt) / (R_source − R_noadapt)
- Source 성능 유지 (forgetting): 적응 후 원래 환경에서의 return
- 통계: IQM과 bootstrap 95% CI (rliable 방식, Agarwal et al., NeurIPS 2021)

**Ablation 축**
1. 업데이트할 파라미터 범위: encoder 전체 / norm 층만 / 마지막 층만
2. 적응 learning rate
3. 적응 step 수
4. 에피소드마다 reset vs continual 적응
5. 연속 shift 시퀀스 (예: color → video → color)에서의 누적 drift
6. TEMPO 구성요소: None / QMax(FIFO) / score-memory / full entropy-regularized TEMPO

**가설** (반대 결과가 나와도 분석 대상)
- H1: shift가 클수록 적응의 이득이 크지만 불안정성도 커진다.
- H2: TENT는 연속 action에서 실패하고, IDM이나 consistency 계열이 안정적이다.
- H3: norm 층만 업데이트하면 encoder 전체를 업데이트할 때보다 forgetting이 적다.
- H4: critic가 visual shift에도 calibration을 유지할 때 QMax/TEMPO가 PAD보다 적은 update로 recovery를 보인다. scalar critic에서 실패하면 distributional entropy와 critic calibration의 필요성을 보인다.

## 5. 자원과 구현 메모

- GPU: RTX 3090 (별도 Linux 서버). RTX Pro 6000을 쓸 수 있으면 적응·ablation 실험에 활용한다.
- Source 학습: 1 태스크 × 3 seed = 3 run, 동시 실행. 500k frames 기준 run당 수 시간으로 예상하며 **첫날 실측**한다.
- Replay buffer: 단일 프레임으로 저장하고 샘플링할 때 stack한다. 크기는 100k~200k. RAM이 병목이다.
- 동시 실행 수는 CPU 렌더링이 결정할 가능성이 크다.
- 로깅: 학습 곡선, 처리 속도(steps/sec), 주기적 checkpoint 저장 (중간 checkpoint로 적응 코드 디버깅).

## 6. 일정

| 날짜 | 할 일 |
|---|---|
| 11/27–28 | 서버 환경 세팅 (DMC, DMC-GB, EGL), SAC+DrQ+IDM 구현, 처리 속도 측정 |
| 11/29–30 | Source 3 run 학습. 학습 중에 적응 방법 구현 |
| 12/1–12/4 | 적응 실험 전체 + ablation + oracle |
| 12/5–12/6 | 분석, 그래프, CI |
| 12/7–12/8 | PPT, README, 모델 업로드 |
| 12/9 | 여유 하루, 제출 |

**Go/no-go (11/29)**: `walker_walk` 학습 곡선이 오르지 않거나 run 하나가 10시간을 넘으면 `cartpole_swingup`으로 바꾸거나 frames를 250k로 줄인다.

## 7. 미결 사항

- 팀원 간 역할 분담 (초안: A = 환경·source 학습·ablation 실행·README / B = 적응 방법 구현·통계·PPT)
- RTX Pro 6000 사용 가능 여부
- GitHub 저장소 (팀원 중 누구 계정, public 시점)
