# TEMPO 최신 방법 도입 상태

기준 논문: Motasem Alfarra et al., *Efficient Test-Time Adaptation For Robot Policies*, arXiv:2610.20318 (2026).  논문은 reward 없이 deployment observation만 사용하고, critic을 고정한 채 actor만 online update한다.

## 현재 프로젝트와의 대응

| TEMPO 구성요소 | 논문 설정 | 이 프로젝트의 상태 |
|---|---|---|
| QMax | frozen critic의 $-Q(o,\pi(o))$ minimization | 구현 완료 (`qmax`) |
| FIFO observation memory | 16k observations, 2k batch, 매 128 control steps | 구현 완료 |
| score memory | $S(o)=1/(Q(o,\pi(o))+\epsilon)$, hard state 보존·prioritized sampling | 구현 완료 (`tempo_memory`) |
| actor-only update | Adam $5\times10^{-6}$, critic 고정 | 구현 완료 |
| critic-distribution entropy | $-\left[Q+0.5H(Z)\right]$ | 구현 완료 (`arch: tempo`, 새 source 학습 필요) |

기존 `Agent`는 scalar twin-Q만 가지므로 `tempo_memory`는 논문 TEMPO의 memory ablation이며, full TEMPO 결과로 표기하지 않는다. 새 `TempoAgent`는 categorical $Z(o,a)$를 학습하며 `--methods tempo`가 $Q+0.5H(Z)$, score-memory, actor-only update를 사용한다. 이 구분은 최신 방법의 이름만 빌려 과대 주장하는 것을 막기 위한 것이다.

## 첫 pilot 결과 (완료)

기존 BN-DrQ source seed 0에서 `none`, `qmax`, `tempo_memory`를 `color_hard`의 같은 evaluation seed 0--2로 비교했다. 논문의 learning rate, memory capacity, batch, update period를 그대로 사용했다.

| Method | Mean target return (3 eval seeds) | paired difference vs None | source return after |
|---|---:|---:|---:|
| None | 279.6 | — | 961.5 |
| QMax | 259.5 | −20.1 | 966.1 |
| score-memory QMax | 263.6 | −16.0 | 965.2 |

마지막 episode 평균은 None 335.1, QMax 136.9, score-memory QMax 176.9였다. 즉 현재 scalar critic의 Q-maximization은 source retention은 유지하지만 visual shift의 target recovery를 만들지 못했다. 이 결과는 3 evaluation seed의 pilot이므로 확정적인 방법 비교가 아니며, full TEMPO라고 표기하지 않는다. 원시 결과는 `runs/walker_walk/tempo_scalar/pilot_s0_color_hard.csv`에 있다.

## full TEMPO 재현에 필요한 다음 단계

1. `configs/walker_walk_tempo.yaml`로 distributional source policy를 3 seed 학습한다.
2. 같은 DMC-GB visual shifts에서 None, QMax, score-memory-only, full TEMPO를 같은 source/evaluation seed로 비교한다.

이것은 논문의 MuJoCo Playground proprioceptive physics shifts와 본 프로젝트의 pixel DMC-GB visual shifts가 다르다는 점도 함께 명시해야 한다. 따라서 목표는 원 논문의 절대 return 복제가 아니라, 동일한 source-free visual-control protocol에서 TEMPO의 구성요소를 검증하는 것이다.
