"""Generate report figures from checked-in experiment CSVs."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / 'reports' / 'figures'
FIG.mkdir(parents=True, exist_ok=True)

MODE_ORDER = ['color_easy', 'color_hard', 'video_easy', 'video_hard']
MODE_LABEL = ['Color easy', 'Color hard', 'Video easy', 'Video hard']


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=220, bbox_inches='tight')
    plt.close(fig)


def pad_reproduction():
    rows = list(csv.DictReader(open(ROOT / 'runs/walker_walk/adapt_padarch2m_summary.csv')))
    values = {(r['mode'], r['method']): float(r['mean±sd(seeds)'].split('±')[0]) for r in rows}
    x = np.arange(4)
    fig, ax = plt.subplots(figsize=(8.3, 4.5))
    ax.bar(x - .19, [values[(m, 'none')] for m in MODE_ORDER], .38, label='No adaptation', color='#9AA5B1')
    ax.bar(x + .19, [values[(m, 'pad_orig')] for m in MODE_ORDER], .38, label='PAD (original protocol)', color='#2878B5')
    ax.set_xticks(x, MODE_LABEL)
    ax.set_ylabel('Mean episodic return')
    ax.set_title('Faithful PAD reproduction: 2M-frame PAD architecture')
    ax.legend(frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    save(fig, 'pad_reproduction.png')


def bn_comparison():
    methods = ['none', 'pad_1e-4', 'pad_orig', 'bn_stats', 'tent']
    labels = ['None', 'PAD 1e-4', 'PAD 1e-3', 'BN stats', 'TENT']
    colors = ['#9AA5B1', '#70A1D7', '#4C78A8', '#E07A5F', '#59A14F']
    sums, counts, source = {}, {}, {}
    for path in (ROOT / 'runs/walker_walk/adapt_bn2m').glob('*.csv'):
        for row in csv.DictReader(open(path)):
            key = (row['mode'], row['tag'])
            sums[key] = sums.get(key, 0) + float(row['mean_return'])
            source[key] = source.get(key, 0) + float(row['source_return_after'])
            counts[key] = counts.get(key, 0) + 1
    means = {(m, t): sums[m, t] / counts[m, t] for m in MODE_ORDER for t in methods}
    source_means = {(m, t): source[m, t] / counts[m, t] for m in MODE_ORDER for t in methods}
    x = np.arange(4)
    width = .16
    fig, ax = plt.subplots(figsize=(9.2, 4.7))
    for i, (method, label, color) in enumerate(zip(methods, labels, colors)):
        ax.bar(x + (i - 2) * width, [means[m, method] for m in MODE_ORDER], width, label=label, color=color)
    ax.set_xticks(x, MODE_LABEL)
    ax.set_ylabel('Mean episodic return')
    ax.set_title('BN-DrQ 2M: source-free adaptation comparison')
    ax.legend(ncol=3, frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    save(fig, 'bn_comparison.png')

    fig, ax = plt.subplots(figsize=(9.2, 4.7))
    for i, (method, label, color) in enumerate(zip(methods, labels, colors)):
        ax.bar(x + (i - 2) * width, [source_means[m, method] for m in MODE_ORDER], width, label=label, color=color)
    ax.set_xticks(x, MODE_LABEL)
    ax.set_ylabel('Return on source environment after target adaptation')
    ax.set_title('Forgetting cost after target adaptation (BN-DrQ 2M)')
    ax.legend(ncol=3, frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    save(fig, 'forgetting.png')


def continual_sequence():
    methods = ['none', 'pad_1e-4', 'bn_stats', 'tent']
    labels = ['None', 'PAD 1e-4', 'BN stats', 'TENT']
    colors = ['#9AA5B1', '#4C78A8', '#E07A5F', '#59A14F']
    values, counts = {}, {}
    for path in (ROOT / 'runs/walker_walk/sequence_bn2m').glob('*.csv'):
        for row in csv.DictReader(open(path)):
            segments = [[float(x) for x in segment.split()] for segment in row['segment_returns'].split(';')]
            for i, segment in enumerate(segments):
                key = (row['tag'], i)
                values[key] = values.get(key, 0) + np.mean(segment)
                counts[key] = counts.get(key, 0) + 1
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    x = np.arange(3)
    width = .19
    for i, (method, label, color) in enumerate(zip(methods, labels, colors)):
        ax.bar(x + (i - 1.5) * width, [values[method, j] / counts[method, j] for j in range(3)],
               width, label=label, color=color)
    ax.set_xticks(x, ['Color hard\n(episodes 1–5)', 'Video easy\n(episodes 6–10)', 'Color hard\n(episodes 11–15)'])
    ax.set_ylabel('Mean episodic return')
    ax.set_title('Continual shift sequence: color → video → color')
    ax.legend(frameon=False, ncol=2)
    ax.spines[['top', 'right']].set_visible(False)
    save(fig, 'continual_sequence.png')


def paper_comparison():
    # Hansen et al. (ICLR 2021), Tables 1 and 2: Walker walk, 10 seeds.
    conditions = ['Random colors\n(color_hard)', 'Natural videos\n(video_easy)']
    paper_none = [406, 694]
    paper_pad = [468, 717]
    # 500k-transition replay reproduction, 3 source seeds × 10 evaluation seeds.
    ours_none = [409, 681]
    ours_pad = [476, 694]
    paper_std = [[29, 85], [47, 79]]
    ours_std = [[106, 95], [98, 103]]
    x = np.arange(2)
    width = .18
    fig, ax = plt.subplots(figsize=(8.7, 4.8))
    series = [
        (paper_none, paper_std[0], 'Paper: IDM', '#A9B5C4'),
        (paper_pad, paper_std[1], 'Paper: IDM (PAD)', '#4C78A8'),
        (ours_none, ours_std[0], 'Ours: no adaptation', '#B7C7A5'),
        (ours_pad, ours_std[1], 'Ours: PAD', '#59A14F'),
    ]
    for i, (values, errors, label, color) in enumerate(series):
        ax.bar(x + (i - 1.5) * width, values, width, yerr=errors, capsize=3, label=label, color=color)
    ax.set_xticks(x, conditions)
    ax.set_ylabel('Episodic return (mean ± std)')
    ax.set_title('PAD reproduction against the original paper')
    ax.legend(frameon=False, ncol=2)
    ax.spines[['top', 'right']].set_visible(False)
    save(fig, 'paper_comparison.png')


if __name__ == '__main__':
    pad_reproduction()
    bn_comparison()
    continual_sequence()
    paper_comparison()
