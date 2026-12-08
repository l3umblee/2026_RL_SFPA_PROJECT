"""Build a Korean PDF report without external TeX dependencies."""
from pathlib import Path
from textwrap import wrap

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports' / 'source_free_policy_adaptation_report.pdf'
FONT = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
BOLD = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc')
mpl.rcParams['axes.unicode_minus'] = False


def paragraph(fig, text, x, y, width=60, size=13, leading=.048):
    for line in text.splitlines():
        if not line:
            y -= leading * .45
            continue
        for item in wrap(line, width=width, break_long_words=False):
            fig.text(x, y, item, fontproperties=FONT, fontsize=size, va='top')
            y -= leading
    return y


def page(pdf, title, body, subtitle=None):
    fig = plt.figure(figsize=(11.69, 8.27), facecolor='white')
    fig.text(.07, .91, title, fontproperties=BOLD, fontsize=25, color='#17365D')
    if subtitle:
        fig.text(.07, .865, subtitle, fontproperties=FONT, fontsize=12, color='#59636E')
    fig.add_artist(plt.Line2D([.07, .93], [.845, .845], color='#2F75B5', lw=1.5))
    paragraph(fig, body, .08, .79)
    fig.text(.92, .035, '강화학습개론 기말 프로젝트', ha='right', fontproperties=FONT, fontsize=8, color='#6B7280')
    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)


def figure_page(pdf, title, image, caption):
    fig = plt.figure(figsize=(11.69, 8.27), facecolor='white')
    fig.text(.07, .92, title, fontproperties=BOLD, fontsize=23, color='#17365D')
    ax = fig.add_axes([.12, .19, .76, .62])
    ax.imshow(plt.imread(image))
    ax.axis('off')
    paragraph(fig, caption, .09, .12, width=110, size=11, leading=.035)
    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)


with PdfPages(OUT) as pdf:
    page(pdf, 'Source-Free Policy Adaptation under Visual Shifts',
         '강화학습개론 기말 프로젝트 보고서 초안\n\n'
         '팀원 이름·학번: 제출 전 입력\nGitHub: 제출 전 입력\n\n'
         '픽셀 기반 연속 제어 정책이 색상·배경 변화가 있는 target 환경에 배포될 때, '
         'source replay buffer와 target reward 없이 온라인 적응하는 방법을 연구한다.',
         '2026-11-29 | walker_walk / DMC-GB')
    page(pdf, '문제 정의와 환경',
         '목표: source 환경에서 학습한 정책을 target 관측 분포 변화에 적응시킨다. '
         'source MDP와 target MDP는 dynamics와 reward는 같고 관측 함수만 다르다.\n\n'
         '제약: adaptation module은 target observation과 실행 action만 받는다. target reward와 source replay data는 사용하지 않는다.\n\n'
         '환경: DMC-GB walker_walk. State는 84×84 RGB 3-frame stack, action은 연속 관절 torque, '
         'reward는 source SAC 학습 및 사후 평가에만 사용한다. Shift는 color_easy, color_hard, '
         'video_easy, video_hard 네 종류다.')
    page(pdf, '방법과 실험 설계',
         'Source policy: SAC + DrQ random-shift augmentation + inverse dynamics model(IDM). '
         'PAD 충실 재현에는 원 논문의 11-convolution PAD architecture를 별도로 직접 구현했다.\n\n'
         '비교 방법: None(고정 policy), PAD(IDM loss), BN stats(BatchNorm running statistics 갱신), '
         'TENT(BN 통계 + entropy 최소화).\n\n'
         '반복: source training seed 3개, target evaluation seed 5개. 각 조건은 15개 실행과 '
         '실행당 10개 target episode를 포함한다. 사후 source episode 3개로 forgetting을 측정한다. '
         'PAD 재현 결과는 IQM 및 paired bootstrap 95% CI를 사용한다.')
    figure_page(pdf, '결과 1 — PAD 충실 재현', ROOT / 'reports/figures/pad_reproduction.png',
                '2M frames로 학습한 PAD architecture에서 color_hard는 417→461, paired Δ +43 [95% CI: +10, +77]로 개선됐다. '
                '논문 수치 468±47에 근접해 color shift 재현에 성공했다. video_easy는 612→628이지만 CI가 [−8, +41]이므로 유의한 개선으로 주장하지 않는다.')
    figure_page(pdf, '결과 1b — 원 논문과의 직접 비교', ROOT / 'reports/figures/paper_comparison.png',
                '500k-transition replay와 순차 video protocol을 적용한 최종 재현 트랙이다. random colors(color_hard)에서는 논문 IDM/PAD가 406±29/468±47, '
                '우리 None/PAD가 409±106/476±98로 근접한다. natural videos(video_easy)에서는 논문 694±85/717±79, 우리 681±95/694±103이다. '
                '논문은 10 seed, 우리는 3 source seed × 10 evaluation seed이므로 절대값 비교이며 동등한 통계 검정은 아니다.')
    figure_page(pdf, '결과 2 — BN-DrQ 방법 비교', ROOT / 'reports/figures/bn_comparison.png',
                '3 source seed × 5 evaluation seed의 평균이다. BN stats와 TENT가 color_easy, color_hard, video_easy에서 PAD보다 큰 회복을 보였다. '
                'video_hard는 모든 방법이 26~38 return으로 실패했다. 이 비교는 BN encoder 위에서만 성립하며 PAD 충실 재현과 architecture가 다름을 명시한다.')
    figure_page(pdf, '결과 3 — Target 성능과 source forgetting', ROOT / 'reports/figures/forgetting.png',
                'BN stats와 TENT는 target return을 크게 높이는 대신 source performance를 크게 잃었다. 예를 들어 color_easy 뒤 source return은 None 958, BN stats 441, TENT 436이다. '
                'PAD 1e-4는 source를 보존하지만 target 이득도 작다. 이는 robustness와 retention의 trade-off를 보인다.')
    figure_page(pdf, '결과 4 — 연속 shift: color → video → color', ROOT / 'reports/figures/continual_sequence.png',
                '각 구간은 5 episode이며 adaptation state를 유지했다. BN stats는 307→267→267으로 video shift 뒤에도 가장 안정적인 회복을 보였다. '
                'TENT는 첫 color_hard에서 342로 가장 높았지만 video와 재복귀 구간에서 낮아졌다. PAD는 video에서 251로 가장 높았으나 두 color 구간의 이득은 작다. '
                '15개 seed-method 실행 평균이므로 최종 발표용 수치에는 paired bootstrap CI를 추가한다.')
    page(pdf, '토의, 한계, 진행 중인 실험',
         'PAD는 적절한 architecture·학습량·fresh test-time Adam에서 color shift를 재현했다. '
         'BN statistics adaptation은 BN-DrQ에서 가장 강한 평균 성능을 냈지만 target 통계에 맞추며 source domain을 잊었다. '
         'TENT는 작동했지만 BN stats를 일관되게 넘지 못했다.\n\n'
         '한계: walker_walk 한 task, source seed 3개, video_hard 전체 실패, PAD 재현과 BN 비교의 architecture 차이.\n\n'
         '연속 shift: color_hard → video_easy → color_hard를 각 5 episode씩 연속 적용한 결과, BN stats는 video domain을 거친 뒤에도 가장 안정적인 회복을 보였다. '
         'TENT는 첫 구간 성능이 높았지만 후속 domain에서 저하됐고, PAD는 source 보존에 유리하나 color shift 이득은 작았다.\n\n'
         '제출 전: 팀원 정보·GitHub URL 입력, checkpoint 다운로드 링크 추가, 최신 BN 비교의 bootstrap CI 표 추가.')

print(OUT)
