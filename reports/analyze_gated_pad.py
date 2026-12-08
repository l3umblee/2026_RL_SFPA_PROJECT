"""Paired summary for PAD vs the proposed IDM-loss-gated PAD.

Inputs are the fixed 500k-replay PAD evaluation files and one gated result
file per source seed.  Each row is paired by (train_seed, eval_seed, mode).
"""
from pathlib import Path
import re

import numpy as np
import pandas as pd


PAD_ROOT = Path('runs/walker_walk/pad_replay500k_v2')
GATED_ROOT = Path('runs/walker_walk/gated_pad_500k')
OUT = GATED_ROOT / 'summary.csv'
RNG = np.random.default_rng(0)


def ci(x, n=20_000):
    x = np.asarray(x, dtype=float)
    return np.percentile(RNG.choice(x, (n, len(x)), replace=True).mean(1), [2.5, 97.5])


def source_files(root, suffix):
    return sorted(p for p in root.glob(f's*{suffix}.csv') if re.fullmatch(rf's\d+{re.escape(suffix)}\.csv', p.name))


def main():
    required = [*source_files(PAD_ROOT, '_none'), *source_files(PAD_ROOT, '_pad_orig'),
                *source_files(GATED_ROOT, '')]
    if len(required) != 9:
        raise SystemExit(f'need 3 files each for None, PAD, and gated PAD; found {len(required)}')
    none = pd.concat([pd.read_csv(p) for p in source_files(PAD_ROOT, '_none')])
    pad = pd.concat([pd.read_csv(p) for p in source_files(PAD_ROOT, '_pad_orig')])
    gated = pd.concat([pd.read_csv(p) for p in source_files(GATED_ROOT, '')])
    data = pd.concat([none.assign(label='none'), pad.assign(label='pad'), gated.assign(label='gated_pad')])
    rows = []
    for mode, group in data.groupby('mode', sort=False):
        pivot = group.pivot(index=['train_seed', 'eval_seed'], columns='label', values='mean_return')
        for method in ('none', 'pad', 'gated_pad'):
            values = pivot[method].dropna().to_numpy()
            lo, hi = ci(values)
            row = dict(mode=mode, method=method, n=len(values), mean_return=values.mean(),
                       return_ci_low=lo, return_ci_high=hi,
                       source_after=group.loc[group.label == method, 'source_return_after'].mean())
            if method != 'none':
                delta = (pivot[method] - pivot['none']).dropna().to_numpy()
                dlo, dhi = ci(delta)
                row.update(paired_delta=delta.mean(), delta_ci_low=dlo, delta_ci_high=dhi)
            rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT, index=False)
    print(summary.round(1).to_string(index=False))


if __name__ == '__main__':
    main()
