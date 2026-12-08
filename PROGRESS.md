# PROGRESS

## 2026-11-27

### 서버 점검
- GPU: RTX 3090 ×8, driver 580.178.04 (CUDA 13.0). **GPU 1번 사용** (점검 시 15MiB, 0%로 비어 있음). 0·7번은 다른 사용자 프로세스가 약 8GB 사용, 2–6번은 16GB와 21–99% 사용률로 점유 중.
- CPU 40코어. RAM 187GiB 중 가용 약 40GiB, swap 2GiB는 전부 사용 중. → **RAM이 동시 실행 수의 병목이 될 가능성 있음.**
- 디스크: /C_new1 여유 477G, / 여유 79G(96% 사용). → 캐시와 checkpoint는 모두 /C_new1 아래에 둔다.
- conda: /usr/anaconda3. 프로젝트 env `./env`(python 3.11.18)는 미리 만들어져 있어 그대로 사용.

### 환경 세팅
- torch 2.11.0+cu128, mujoco 4.0.1, dm_control 1.0.52 설치 (pip 캐시 `./.cache/pip`).
- `MUJOCO_GL=egl`로 walker 84×84 headless 렌더링 확인. `/dev/dri` 권한 관련 libEGL 경고가 뜨지만 무해함(NVIDIA EGL이 사용됨).
- 의존성: `requirements.txt`.

### DMC-GB
- 원본은 2020년 dm_control fork(py3.7, mujoco 2.0)를 포함하고 있어 현재 환경에서 실행 불가. shift 로직만 `third_party/dmcgb/shifts.py`로 포팅함(MIT, 출처 README).
- DAVIS는 `distracting_cs` 모드 전용이라 불필요. video_easy(10개, 34.5MB)와 video_hard(100개, 59.7MB)를 사용자 승인 후 다운로드(git 제외).
- `color_*.pt`(legacy torch pickle)는 numpy global만 허용하는 제한 unpickler로 읽어 JSON으로 변환.

### 렌더링 문제와 해결
- EGL이 Mesa llvmpipe(CPU)로 떨어져 env 속도가 23 step/s에 그침. 원인: 사용자가 video/render 그룹에 없어 /dev/dri 접근 불가.
- sudo 없이 해결: `__EGL_VENDOR_LIBRARY_FILENAMES`로 NVIDIA EGL vendor를 강제 → 194 step/s. EGL device id는 물리 GPU 번호라 `CUDA_VISIBLE_DEVICES`에서 자동으로 맞춤(GPU 1 사용 확인).

### 구현 (sfpa/)
- envs.py, replay.py(단일 프레임 저장, GPU 텐서), agent.py(SAC+DrQ+IDM, BN encoder), train.py, adapt.py(none/pad/bn_stats/tent).
- 테스트 5개 통과(tests/test_components.py).
- 결정: encoder conv에 BatchNorm 사용(AdaBN, TENT, norm-only ablation을 모두 정의할 수 있는 유일한 선택). 근거는 docs/DESIGN.md. 위험: BN이 source 학습을 불안정하게 만들 수 있음 → 학습 곡선으로 확인 예정, 대안은 `norm=gn`.
- 결정: action_repeat 4(DMC-GB/PAD 프로토콜), batch 128.

### 실행 (00:21~, 전부 GPU 1, tmux)
- walker_walk seed 0/1/2 (500k frames) + cartpole_swingup seed 0 (200k frames, sanity check). 4개 동시 실행.
- 처리 속도(4개 동시): run당 약 13–17 step/s(walker 약 52–68 frames/s). GPU 1 사용률 66–76%, VRAM 13GB, run당 RAM 1.9GB, CPU 117%.
- 예상: walker 500k frames 약 2.1–2.7시간/run → go/no-go 기준(10시간) 충족.
- 초기 곡선: walker eval 22 → 84–213 (20k frames), cartpole 28 → 250 (40k frames).
- 적응 대기 작업: seed 0의 100k checkpoint로 디버그 run, 각 seed의 final.pt로 전체 적응 실험(4 shift × 5 seed × 4 방법).

### 막힌 점
- git remote 없음, gh 미로그인 → 사용자가 로그인하고 remote를 알려줄 예정. 지금은 로컬 commit만 함.

### 01:39 중간 점검
- cartpole sanity 완료: eval 28 → 842 (200k frames). sanity check 통과.
- walker 약 260k frames(78분 경과): eval 545 / 775 / 719 (s1/s0/s2), 계속 상승 중. 약 17 step/s → 종료 예상 02:55 전후.
- 적응 디버그(seed 0, 100k ckpt, shift 2종 × seed 2 × 3 ep, 노이즈 큼):
  - none: color_hard에서 135/67로 붕괴(source 약 490).
  - bn_stats: color_hard 369/346으로 크게 회복. tent도 비슷하지만 불안정.
  - pad(lr 1e-4, encoder 전체): 오히려 악화(44/29)하고 source 성능도 59/105로 망가짐 → lr/scope 튜닝 필요.
  - video_easy: 모든 방법의 이득이 작음.
- 위험: 서버 RAM 가용 4GB(다른 사용자가 170GB 사용, swap 가득 참). 우리 run은 각 1.4GB. OOM 시 run이 죽을 수 있으며, resume은 미구현(replay 미저장).

### 05:05 학습 + 1차 적응 실험 완료
- walker source 최종 eval(500k): s0 854, s1 674, s2 901 (평균 약 810). 3개 모두 약 2.5시간에 완료.
- 적응 실험 240조합(정책 3 × shift 4 × eval seed 5 × 방법 4, continual 10 ep) 완료. 요약: runs/walker_walk/adapt_summary.csv (IQM, bootstrap 95% CI).
- IQM [95% CI]:
  - color_easy: none 293 [244,332] / pad 248 / bn_stats 542 [486,593] / tent 489
  - color_hard: none 117 [94,153] / pad 78 / bn_stats 362 [303,402] / tent 312
  - video_easy: none 163 [124,208] / pad 94 / bn_stats 290 [232,349] / tent 256
  - video_hard: none 26 / pad 27 / bn_stats 33 / tent 34 (모두 붕괴)
- 해석:
  - BN 통계 적응이 모든 shift에서 가장 좋음. TENT는 이와 비슷하거나 약간 낮고, 후반 episode에서 더 떨어짐(entropy 최소화의 부작용 가능성).
  - PAD(lr 1e-4, encoder 전체)는 episode가 갈수록 악화(color_easy 556 → 88)하고 forgetting도 심함 → 미튜닝 상태라 재현 결과로 쓸 수 없음. lr/scope 스윕 필요.
  - 적응 후 source 성능: none 808 → bn_stats 약 170–307. 통계를 target에 맞추면 source를 잊음(H3와 forgetting 분석 대상).

### 05:25 PAD 재현
- 원저자 코드(policy-adaptation-during-deployment)를 참고만 해서 우리 1차 구현과의 차이 3가지를 확인: (1) episode마다 정책 reset, (2) 학습 때 IDM Adam 상태를 이어 쓰고 lr 1e-3, (3) 공유 conv와 IDM head를 업데이트하고 policy 전용 층은 고정. adapt.py에 `--reset`, `--scope conv`, `--pad_head`, `--resume_opt` 추가.
- 진단(seed 0 정책): IDM 오차 source 0.025 → color_hard 0.218, video_easy 0.168. 신호는 있음. PAD 중에는 현재 transition 오차가 빠르게 0으로 떨어짐(과적합).
- 스윕 2(eval seed 4 × 3 ep, 적응 없음 대비 Δ, color_hard / video_easy):
  - 원본 lr 1e-3: −59 / −107이고 source 성능이 30대로 붕괴. head 고정이어도 동일 → 원인은 head가 아니라 lr.
  - lr 1e-4 + head 업데이트: +9 / +56 (최선). head 고정 lr 1e-5: −9 / +39, source 성능 보존.
  - 결론: 원본 lr은 우리 encoder(4층 conv + BN; 원본은 11층, BN 없음)에 너무 큼. 주 재현 설정 = 원본 프로토콜 + lr 1e-4.
- 05:22 전체 그리드 시작(tmux `adapt_full`, GPU 1, 프로세스 15개): 3 정책 × 4 shift × 5 seed × 10 ep, reset 프로토콜. 방법은 none / pad(1e-4, head) / pad_nohead_1e-5 / bn_stats / tent. 결과는 runs/walker_walk/adapt_reset/. 예상 종료 06:15 전후.
- 초기 관찰: pad(1e-4)도 일부 episode에서 붕괴함(s0 color_easy seed 0의 마지막 ep 87). 불안정성은 분석 대상.

### 20:58 전체 그리드(reset 프로토콜) 결과
- 300행 완료(06시대 종료). 요약: runs/walker_walk/adapt_reset_summary.csv. 지표는 episode 단위 IQM, 그리고 적응 없음과 같은 episode끼리 짝지은 Δ(bootstrap 95% CI).
- 짝지은 Δ [95% CI] (color_easy / color_hard / video_easy / video_hard):
  - pad (lr 1e-4, head): +23 [−13,57] / +47 [25,75] / +45 [19,71] / 0. 적응 후 source 성능 808 → 380–540.
  - pad_nohead_1e-5: +25 / +15 / +18 / 0. source 성능 거의 유지(740–810).
  - bn_stats: +274 / +255 / +145 / +12. tent: +267 / +242 / +144 / +12. source 성능은 90–430으로 떨어짐.
- 해석: PAD는 color_hard와 video_easy에서 유의하지만 작은 이득. BN 통계 계열이 5배 이상 큼. video_hard는 전부 실패. TENT는 bn_stats 대비 추가 이득 없음.
- 미결: PAD 구조 source 정책을 추가할지(선택지 B) 사용자 결정 대기 중. 그동안 GPU 1은 유휴 상태.

### 21:05 PAD 원본 구조 재현 시작 (사용자 승인: 선택지 B)
- `sfpa/pad_agent.py`: PAD 네트워크를 직접 구현(11 conv, 8 공유, IDM branch, BN 없음, 100 → 84 crop). 테스트 7개 통과.
- 범위 변경: source run이 3 → 6개(정책 구조 2종 × seed 3). 사용자 승인함.
- 21:02 학습 시작(tmux `padarch_s0..2`, GPU 1). 학습 단계 속도 11.6 step/s/run(GPU 사용률 100%) → 종료 예상 00:05 전후.
- 대기 작업: 각 seed의 final.pt가 나오면 none / pad_orig(lr 1e-3, 원본 그대로) / pad_1e-4를 reset 프로토콜로 실행 → runs/walker_walk/adapt_padarch/.

### 2026-11-28 01:12 PAD 구조 결과 + 정정
- PAD 구조 source 최종 eval: 627 / 574 / 591 (평균 597; BN-DrQ 구조는 810). 500k에서도 아직 상승 중.
- 적응 없음일 때 shift 견고성이 BN 구조보다 훨씬 높음(source 대비 비율): color_hard 285/597 = 48% (BN: 52 IQM/808 ≈ 6%), video_easy 424/597 = 71% (BN 약 9%).
- PAD lr 1e-4(학습 Adam 이어 씀): 4개 shift 모두 유의한 + 이득 (+46 / +26 / +20 / +5), source 성능 거의 유지(554–580).
- PAD lr 1e-3(학습 Adam 이어 씀): 전부 크게 악화(−140 ~ −234), source 성능 589 → 213–273.
- **정정:** 원저자 `load()`는 가중치만 복원하고 optimizer는 복원하지 않음 → 원본 PAD의 test 시 Adam은 **새 Adam**. 앞서 "원본 그대로"라고 부른 run은 학습 Adam 상태를 이어 쓴 변형이었음. 파일명과 태그를 `pad_1e-3_resumeAdam`으로 바꾸고, `--resume_opt` 기본값을 0으로 수정. DESIGN.md도 수정.
- 01:12 진짜 원본 설정(새 Adam, lr 1e-3)으로 재실행(tmux padadapt_fresh_s0..2).

### 01:54 PAD 재현 결과 (PAD 구조)
- **seed 1 정책의 IDM head가 학습 초반(<100k)에 dead ReLU로 붕괴.** 활성 unit 0%, IDM branch로 가는 gradient = 0 → PAD가 아무것도 바꾸지 못해 결과가 적응 없음과 동일. 같은 진단으로 PAD 구조 s0/s2와 BN 구조 s0–s2는 정상(81–94%).
- 로깅 버그: train.csv/TensorBoard에 IDM loss가 빠져 있어 이 붕괴를 놓침. 수정 완료(episode 평균, 고정 열) + 테스트 추가.
- 결과(s1 제외, 적응 없음 대비 짝지은 Δ [95% CI], color_easy / color_hard / video_easy / video_hard):
  - **원본 PAD(새 Adam, lr 1e-3): +60 [28,89] / +29 [3,55] / +12 [−10,35] / +10 [0,20]**, source 성능 609 → 504–546(video_hard 후 316).
  - lr 1e-4(학습 Adam 이어 씀): +68 / +39 / +30 / +8, source 성능 557–596.
  - lr 1e-3(학습 Adam 이어 씀): −296 / −213 / −351 / −20, 붕괴.
- 결론: 원본 PAD는 원본 구조에서 color shift에 대해 유의한 이득으로 재현됨. 앞서 본 붕괴의 원인은 구조가 아니라 **학습 Adam 상태를 이어 쓴 것**(제 오독). 가설: 학습 말기 IDM gradient가 작아 Adam 2차 moment가 작음 → test에서 shift로 커진 gradient에 대해 step이 폭증.
- 미결: s1 재학습(seed 3) 여부를 사용자에게 문의.

### 02:55 A·B 진행 (사용자 승인)
- **B: 우리 PAD 적응 코드 검증 완료.** 저자가 공개한 cartpole_swingup 가중치(37MB, third_party/pad_weights, git 제외, weights_only 로드)를 우리 PADAgent에 매핑(scripts/import_pad_weights.py)하고, color_hard 100 ep, reset, 새 Adam, lr 1e-3으로 실행.
  - 우리: 적응 없음 656 → PAD 719, 짝지은 Δ +63 [37,93]. 저자 README: 666 → 722 (Δ 56). → 적응 코드가 원본과 동등.
- **A: 학습 쪽 차이(원본 코드 대조)**
  1. **학습량:** 원본 PAD와 DMC-GB 모두 `train_steps=500k`가 agent step 수 → walker(action repeat 4)는 **2M frames**. README의 "500k frames"와 코드가 다름. 우리는 500k frames(125k step)로 원본의 1/4만 학습함. **가장 큰 차이.**
  2. **conv 초기화:** 원본은 delta-orthogonal(중앙 tap만), 우리는 full orthogonal.
  3. **입력 정규화:** 원본은 obs/255, 우리는 obs/255 − 0.5.
  4. 그 밖에 학습 시작 시 init_steps(1000)회 연속 업데이트. 사소함.
  - 2와 3은 config(`conv_init`, `obs_offset`)로 원본과 같게 맞춤. 기존 checkpoint는 예전 동작 유지.
- 결정 필요: 학습량(2M frames는 3개 병렬 시 run당 약 12시간 → go/no-go 10시간 초과).

### 02:55 PAD 구조 2M frames 재학습 시작 (사용자 승인: ①)
- tmux `padarch2m_s0..2`, GPU 1. 원본 설정: delta-orthogonal 초기화, obs/255, 500k agent step(2M frames).
- 원본과 다른 점: replay 200k(원본 500k; 100×100 프레임 50만 개 × 3 run은 GPU 1 24GB에 안 들어감), 평가 50k frames마다 10 ep(원본 400k frames마다).
- 속도 11.5 step/s/run, VRAM 21GB/24GB, GPU 사용률 97% → **종료 예상 11/28 15:00 전후.** 500k frames 시점(약 05:55)에 초기화 수정 효과를 중간 점검 예정.
- train.csv에 IDM loss가 기록되므로 IDM 붕괴를 학습 중에 감시할 수 있음.

### 11/28 20:45 PAD 구조 2M frames 학습 완료
- 최종 eval: s0 915, s1 900, s2 878 (평균 898). 이전 500k frames run은 597. 3개 모두 IDM 정상(loss 0.34 → 약 0.06).
- 500k frames 시점: 713 / 578 / 569 (평균 620, 이전 597) → 초기화·정규화 수정 효과는 작음. 성능 차이는 대부분 학습량에서 옴.
- 실수: 학습 종료 후 평가를 자동 연결하지 않아 GPU 1이 약 6시간 유휴. 20:45에 원본 PAD + 적응 없음 평가 시작(tmux pad2m_*), 결과는 runs/walker_walk/adapt_padarch2m/.

### 11/29 02:40 PAD 재현 최종 결과 (PAD 구조, 2M frames, 원본 PAD: 새 Adam, lr 1e-3, reset)
- 요약: runs/walker_walk/adapt_padarch2m_summary.csv. seed 3 × eval seed 5 × 10 ep.
- 평균 ± seed 간 표준편차 (적응 없음 → PAD), 짝지은 Δ [95% CI], 논문(DMC-GB 표의 PAD):
  - color_easy: 544 → 623, +79 [+40,+119]
  - color_hard: 417 → **461±68**, +43 [+10,+77] | 논문 **468±47** → 재현됨
  - video_easy: 612 → **628±14**, +16 [−8,+41] | 논문 **717±79** → 약 88%, 미달
  - video_hard: 80 → 113, +33 [+18,+47]
- 적응 후 source 성능: 899 → 663–801(forgetting 있음).
- video_easy 격차 후보: replay 200k(원본 500k), 영상 무작위 선택(원본은 순차), 평가 seed 차이. 미검증.
- 표의 열 확인: DMC-GB README 기준 "random colors" = color_hard, "natural videos" = video_easy.

### 11/29 03:50 video_easy 재평가 + 방법 비교 준비 (사용자 승인)
- `--video_order sequential` 추가: 원본 DMC-GB/PAD처럼 reset마다 video1, video2, … 순환. 기본값은 무작위 유지.
- 실행(GPU 1):
  1. video_easy 재평가(PAD 구조 2M, 순차 영상): none / pad_orig. tmux seqv_*, 결과는 runs/walker_walk/adapt_padarch2m_seqvideo/.
  2. BN-DrQ 구조 2M frames 재학습 3 seed(replay 200k, 평가 50k frames마다). tmux bn2m_*.
  3. 대기 작업: bn2m final.pt가 생기면 none / pad_orig(새 Adam 1e-3) / pad_1e-4(새 Adam) / bn_stats / tent 실행 → runs/walker_walk/adapt_bn2m/.
- 속도: 평가와 함께 도는 동안 BN 학습 10.5 step/s. 평가 종료 후 약 17 step/s 예상 → 학습 종료 약 12:30, 방법 비교 종료 약 14:00 예상.
- RAM 가용 37GB(다른 사용자 증가). 우리 프로세스 합계 약 15GB.
