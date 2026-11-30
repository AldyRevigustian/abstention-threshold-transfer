# -*- coding: utf-8 -*-
"""Paired intervals for the differences between corrections.

Corrections are measured on the same language pairs, so their difference varies
less than either count. Languages are resampled with replacement, and every
ordered pair between the drawn copies is kept, without self-pairs.

Run:  python scripts/bootstrap_arms.py
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'results_miracl', 'bootstrap_arms.csv')

LANGS = ['english', 'indonesian', 'finnish', 'swahili', 'russian', 'arabic',
         'thai', 'telugu', 'bengali', 'korean', 'japanese']
N_BOOT = 4000
SEED = 42

# (label, file, arm A, arm B) -- A minus B, both from the same run
PAIRS = [
    ('oracle prevalence vs frozen', 'results_tydi/nb10tydi_constant_frontier.csv',
     'prev_oracle', 'const_1.0'),
    ('estimated prevalence vs frozen', 'results_tydi/nb10tydi_constant_frontier.csv',
     'prev_mixture', 'const_1.0'),
    ('oracle vs estimated prevalence', 'results_tydi/nb10tydi_constant_frontier.csv',
     'prev_oracle', 'prev_mixture'),
    ('coverage-anchored vs frozen', 'results_tydi/nb11tydi_invariance_arms.csv',
     'cov_anchor', 'const_1.0'),
    ('conservative vs frozen', 'results_tydi/nb11tydi_invariance_arms.csv',
     'conservative', 'const_1.0'),
    ('CP-bounded prevalence vs frozen', 'results_tydi/nb13tydi_guaranteed_rotation.csv',
     'prev_guaranteed', 'const_1.0'),
]


def cells(df, arm):
    d = df[df.arm == arm].assign(v=lambda x: x.guarantee.eq('VIOLATED').astype(float))
    return {k: g.v.values for k, g in d.groupby(['source', 'target'])}, len(d)


def paired_ci(a, b, n_cells, rng, n=N_BOOT):
    out = np.empty(n)
    for i in range(n):
        drawn = rng.choice(LANGS, size=len(LANGS), replace=True)
        keys = [(s, t) for s in drawn for t in drawn if s != t]
        va = np.concatenate([a[k] for k in keys if k in a])
        vb = np.concatenate([b[k] for k in keys if k in b])
        out[i] = va.mean() - vb.mean()
    return (out.mean() * n_cells,
            float(np.percentile(out, 2.5)) * n_cells,
            float(np.percentile(out, 97.5)) * n_cells)


def null_expected(n_cells, n_splits=60, n=20000, rng=None):
    """How many cells a one-sided 2-SE rule flags when the risk is exactly alpha.

    Each cell averages n_splits resampled risks; the criterion fires when that
    mean exceeds alpha by two of its own standard errors. Under an exactly-tight
    null the mean is alpha in expectation, so the flag rate is the upper tail of
    a t-like statistic on n_splits draws."""
    rng = rng or np.random.default_rng(SEED)
    z = rng.standard_normal((n, n_splits))
    stat = z.mean(axis=1) / (z.std(axis=1, ddof=1) / np.sqrt(n_splits))
    rate = float((stat > 2.0).mean())
    return rate, rate * n_cells


def main():
    rng = np.random.default_rng(SEED)
    rows = []
    print('=' * 78)
    print('  PAIRED LANGUAGE-CLUSTERED 95%% INTERVALS ON ARM DIFFERENCES')
    print('=' * 78)
    print('%-34s %8s %-22s %s' % ('comparison', 'diff', '95% interval', 'verdict'))
    print('-' * 78)
    cache = {}
    for label, path, arm_a, arm_b in PAIRS:
        full = os.path.join(ROOT, path)
        if full not in cache:
            cache[full] = pd.read_csv(full)
        df = cache[full]
        a, na = cells(df, arm_a)
        b, nb = cells(df, arm_b)
        if not a or not b:
            print('%-34s  missing arm' % label)
            continue
        m, lo, hi = paired_ci(a, b, na, rng)
        verdict = 'includes zero' if lo <= 0 <= hi else 'excludes zero'
        rows.append({'comparison': label, 'file': os.path.basename(path),
                     'arm A': arm_a, 'arm B': arm_b, 'cells': na,
                     'mean diff': m, 'lo': lo, 'hi': hi, 'verdict': verdict})
        print('%-34s %+8.1f [%+7.1f, %+7.1f]  %s' % (label, m, lo, hi, verdict))

    print()
    print('=' * 78)
    print('  WHAT THE 2-SE CRITERION FLAGS UNDER AN EXACTLY-TIGHT NULL')
    print('=' * 78)
    for n_cells in (1980, 330):
        rate, count = null_expected(n_cells)
        print('  %4d cells -> %.4f of them, about %.0f false breaches'
              % (n_cells, rate, count))
    print()
    print('  So the small counts the paper reports as successes are only')
    print('  meaningful against this floor, not against zero.')

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print('\nSaved %s' % os.path.relpath(OUT, ROOT))


if __name__ == '__main__':
    main()
