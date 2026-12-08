"""Paired summary: PAD vs Stochastic Restore PAD.

E1: per-episode reset protocol, 3 source seeds x 10 eval seeds x {color_hard, video_easy}; pairs by (train_seed, eval_seed, mode).
E2: continual color_hard -> video_easy -> color_hard without reset, 3 source seeds x 5 eval seeds; pairs by (train_seed, eval_seed).
Inputs are read from stochastic_restore/runs and stochastic_restore/logs; outputs are written to
stochastic_restore/reports. The baseline for every CI is PAD run at the same time with the same code (p = 0).
Run from the repository root:  env/bin/python stochastic_restore/reports/analyze_restore_pad.py
"""
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

SR = Path(__file__).resolve().parents[1]
E1_ROOT = SR / 'runs/walker_walk/restore_pad_500k'
E2_ROOT = SR / 'runs/walker_walk/sequence_padarch500k'
LOGS = SR / 'logs'
OUT = SR / 'reports'
RNG = np.random.default_rng(0)
PS = ['0.0005', '0.001', '0.005']
# result folder names: none, pad_rerun (p = 0) and restore_noadam_p<p> (Stochastic Restore PAD)
E1_ORDER = ['none', 'pad_rerun'] + [f'restore_noadam_p{p}' for p in PS]
E1_NAME = {'none': 'None', 'pad_rerun': 'PAD', **{f'restore_noadam_p{p}': f'Stochastic Restore PAD p={p}' for p in PS}}
BASE = 'pad_rerun'


def ci(x, n=20_000):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return np.nan, np.nan
    return np.percentile(RNG.choice(x, (n, len(x)), replace=True).mean(1), [2.5, 97.5])


def read_tag(paths, tag, key):
    paths = [p for p in sorted(paths) if p.stat().st_size > 0]
    if not paths:
        return None
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True).assign(label=tag)
    if df.empty:
        return None
    dup = df.duplicated(key, keep=False)
    if dup.any():
        sys.exit(f'duplicate rows for {tag}:\n{df.loc[dup, key]}')
    return df


def mean_drift(pattern):
    vals = []
    for log in LOGS.glob(pattern):
        vals += [float(v) for v in re.findall(r' drift ([0-9.]+)', log.read_text())]
    return float(np.mean(vals)) if vals else np.nan


def fmt(m, lo, hi):
    return f'{m:+7.1f} [{lo:+7.1f}, {hi:+7.1f}]'


def e1():
    frames = [read_tag(E1_ROOT.glob(f'{t}/s[0-9].csv'), t, ['train_seed', 'eval_seed', 'mode']) for t in E1_ORDER]
    frames = [f for f in frames if f is not None]
    if not frames:
        print('(no results)'); return
    data = pd.concat(frames, ignore_index=True)
    tags = [t for t in E1_ORDER if t in set(data.label)]
    rows = []
    for mode, g in data.groupby('mode', sort=False):
        tr = g.pivot(index=['train_seed', 'eval_seed'], columns='label', values='mean_return')
        sa = g.pivot(index=['train_seed', 'eval_seed'], columns='label', values='source_return_after')
        for t in [t for t in tags if t in tr.columns]:
            lo, hi = ci(tr[t].dropna())
            row = dict(mode=mode, method=E1_NAME[t], n=int(tr[t].notna().sum()),
                       target_return=tr[t].mean(), target_ci_lo=lo, target_ci_hi=hi,
                       source_after=sa[t].mean(), drift_last_episode=mean_drift(f'e1_{t}_s*.log'))
            if t != BASE and BASE in tr:
                for name, piv in (('target', tr), ('source_after', sa)):
                    d = (piv[t] - piv[BASE]).dropna().to_numpy()
                    dlo, dhi = ci(d)
                    row.update({f'd_{name}_vs_pad': d.mean(), f'd_{name}_lo': dlo, f'd_{name}_hi': dhi, 'n_pairs': len(d)})
            rows.append(row)
    s = pd.DataFrame(rows)
    s.to_csv(OUT / 'e1_summary.csv', index=False)
    print('=== Reset protocol: paired deltas vs PAD re-run, bootstrap 95% CI ===')
    for mode, g in s.groupby('mode', sort=False):
        print(f'\n[{mode}]')
        print(f'{"method":31s} {"n":>3s} {"target":>7s} {"src_after":>9s} {"drift":>8s}   {"target - PAD":>27s}   {"src_after - PAD":>27s}')
        for _, r in g.iterrows():
            has = pd.notna(r.get('d_target_vs_pad', np.nan))
            dt = fmt(r.d_target_vs_pad, r.d_target_lo, r.d_target_hi) if has else '-'
            ds = fmt(r.d_source_after_vs_pad, r.d_source_after_lo, r.d_source_after_hi) if has else '-'
            print(f'{r.method:31s} {r.n:3d} {r.target_return:7.1f} {r.source_after:9.1f} {r.drift_last_episode:8.5f}   {dt:>27s}   {ds:>27s}')
    plot_tradeoff(s)


def plot_tradeoff(s):
    if 'PAD' not in set(s.method):
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ps = [float(p) for p in PS]
    x = [ps[0] / 3] + ps
    names = ['PAD'] + [E1_NAME[f'restore_noadam_p{p}'] for p in PS]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, mode in zip(axes, s['mode'].unique()):
        g = s[s['mode'] == mode].set_index('method')
        ok = [n in g.index for n in names]
        xs = [xx for xx, o in zip(x, ok) if o]
        ax.plot(xs, [g.loc[n, 'target_return'] for n, o in zip(names, ok) if o], 'o-', label='target return')
        ax.plot(xs, [g.loc[n, 'source_after'] for n, o in zip(names, ok) if o], 's-', label='source return after adaptation')
        if 'None' in g.index:
            ax.axhline(g.loc['None', 'target_return'], ls=':', c='gray', label='No adaptation, target')
            ax.axhline(g.loc['None', 'source_after'], ls='--', c='gray', label='No adaptation, source')
        ax.set_xscale('log'); ax.set_xticks(x); ax.set_xticklabels(['PAD\n(p=0)'] + [str(p) for p in ps])
        ax.minorticks_off(); ax.set_title(mode); ax.set_xlabel('restore probability p'); ax.set_ylabel('return')
    axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / 'e1_tradeoff.png', dpi=150)
    print(f'\nfigure: {OUT / "e1_tradeoff.png"}')


E2_ORDER = ['none', 'pad', 'restore_noadam_p0.001', 'restore_noadam_p0.005']
E2_NAME = {'none': 'None', 'pad': 'PAD', 'restore_noadam_p0.001': 'Stochastic Restore PAD p=0.001',
           'restore_noadam_p0.005': 'Stochastic Restore PAD p=0.005'}


def e2():
    files = sorted(E2_ROOT.glob('s[0-9]_*.csv'))
    tag_of = lambda p: re.sub(r'^s\d+_', '', p.stem)
    tags = [t for t in E2_ORDER if any(tag_of(f) == t for f in files)]
    if not tags:
        print('\n(E2: no results)'); return
    data = pd.concat([read_tag([f for f in files if tag_of(f) == t], t, ['train_seed', 'eval_seed']) for t in tags], ignore_index=True)
    segs = data['segment_returns'].str.split(';').apply(lambda ss: [np.mean([float(v) for v in x.split()]) for x in ss])
    for i in range(3):
        data[f'seg{i + 1}'] = segs.apply(lambda v: v[i])
    piv = {c: data.pivot(index=['train_seed', 'eval_seed'], columns='label', values=c)
           for c in ['seg1', 'seg2', 'seg3', 'source_return_after']}
    rows = []
    for t in tags:
        row = dict(method=E2_NAME[t], n=int(piv['seg1'][t].notna().sum()),
                   color_hard_1=piv['seg1'][t].mean(), video_easy=piv['seg2'][t].mean(), color_hard_2=piv['seg3'][t].mean(),
                   source_after=piv['source_return_after'][t].mean(), drift_cumulative=mean_drift(f'e2_s*_{t}.log'))
        if t != 'pad' and 'pad' in tags:
            for c, nm in (('seg3', 'color_hard_2'), ('source_return_after', 'source_after')):
                d = (piv[c][t] - piv[c]['pad']).dropna().to_numpy(); lo, hi = ci(d)
                row.update({f'd_{nm}_vs_pad': d.mean(), f'd_{nm}_lo': lo, f'd_{nm}_hi': hi})
        rows.append(row)
    # first two segments, computed after the rows above so their CIs do not shift the bootstrap stream
    for t, row in zip(tags, rows):
        if t != 'pad' and 'pad' in tags:
            for c, nm in (('seg1', 'color_hard_1'), ('seg2', 'video_easy')):
                d = (piv[c][t] - piv[c]['pad']).dropna().to_numpy(); lo, hi = ci(d)
                row.update({f'd_{nm}_vs_pad': d.mean(), f'd_{nm}_lo': lo, f'd_{nm}_hi': hi})
    s = pd.DataFrame(rows); s.to_csv(OUT / 'e2_summary.csv', index=False)
    print('\n=== Continual color_hard -> video_easy -> color_hard, no reset (paired deltas vs PAD) ===')
    print(f'{"method":31s} {"n":>3s} {"ch#1":>7s} {"video":>7s} {"ch#2":>7s} {"src_aft":>7s} {"drift":>8s}   {"ch#2 - PAD":>27s}   {"src_after - PAD":>27s}')
    for _, r in s.iterrows():
        has = pd.notna(r.get('d_color_hard_2_vs_pad', np.nan))
        a = fmt(r.d_color_hard_2_vs_pad, r.d_color_hard_2_lo, r.d_color_hard_2_hi) if has else '-'
        b = fmt(r.d_source_after_vs_pad, r.d_source_after_lo, r.d_source_after_hi) if has else '-'
        print(f'{r.method:31s} {r.n:3d} {r.color_hard_1:7.1f} {r.video_easy:7.1f} {r.color_hard_2:7.1f} {r.source_after:7.1f} {r.drift_cumulative:8.5f}   {a:>27s}   {b:>27s}')


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    e1()
    e2()
