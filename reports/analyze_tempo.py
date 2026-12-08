"""Aggregate P1 full-TEMPO CSVs into a review-ready paired summary.

Run after `scripts_tempo_eval.sh` for each source seed:
  env/bin/python reports/analyze_tempo.py
"""
from pathlib import Path
import re

import numpy as np
import pandas as pd


ROOT = Path('runs/walker_walk/tempo_full')
OUT = ROOT / 'summary.csv'
METHODS = ('none', 'qmax', 'tempo_memory', 'tempo')
RNG = np.random.default_rng(0)


def bootstrap_mean(x, n=20_000):
    x = np.asarray(x, dtype=float)
    means = RNG.choice(x, (n, len(x)), replace=True).mean(1)
    return np.percentile(means, [2.5, 97.5])


def main():
    # Keep only per-source-seed raw outputs (s0.csv, s1.csv, ...).  The
    # generated summary.csv also begins with "s" and must not be re-ingested.
    files = sorted(p for p in ROOT.glob('s*.csv') if re.fullmatch(r's\d+\.csv', p.name))
    if not files:
        raise SystemExit(f'no CSVs found under {ROOT}')
    data = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    rows = []
    for mode, group in data.groupby('mode', sort=False):
        pivot = group.pivot(index=['train_seed', 'eval_seed'], columns='method', values='mean_return')
        for method in METHODS:
            if method not in pivot:
                continue
            values = pivot[method].dropna().to_numpy()
            row = dict(mode=mode, method=method, n=len(values), mean_return=values.mean(),
                       return_ci_low=bootstrap_mean(values)[0], return_ci_high=bootstrap_mean(values)[1],
                       source_after=group.loc[group.method == method, 'source_return_after'].mean())
            if method != 'none' and 'none' in pivot:
                paired = (pivot[method] - pivot['none']).dropna().to_numpy()
                ci = bootstrap_mean(paired)
                row.update(paired_delta=paired.mean(), delta_ci_low=ci[0], delta_ci_high=ci[1])
            rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT, index=False)
    print(summary.round(1).to_string(index=False))
    print('\nwrote', OUT)


if __name__ == '__main__':
    main()
