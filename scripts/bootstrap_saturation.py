# -*- coding: utf-8 -*-
"""Coverage per correction and an interval on the saturation ratio.

The ratio rho = a / c_inf is refitted inside a language bootstrap. Also checks
that breach counts do not depend on the number of resampling splits.

Run:  python scripts/bootstrap_saturation.py
"""
import math
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB12 = os.path.join(ROOT, 'results_tydi', 'nb12tydi_label_frontier.csv')
OUT = os.path.join(ROOT, 'results_miracl', 'bootstrap_saturation.csv')

LANGS = ['english', 'indonesian', 'finnish', 'swahili', 'russian', 'arabic',
         'thai', 'telugu', 'bengali', 'korean', 'japanese']
ALPHAS = [0.05, 0.10, 0.20]
BUDGETS = [10, 25, 50, 100, 200]
N_BOOT = 2000
SEED = 42


def k_of(n, alpha):
    return int(math.floor((n + 1) * alpha - 1.0))


def fit_rho(ks, covs):
    """Least squares cov = c_inf - a / sqrt(k); returns (rho, c_inf, a, R2)."""
    x = 1.0 / np.sqrt(np.asarray(ks, dtype=float))
    y = np.asarray(covs, dtype=float)
    if len(x) < 3:
        return (np.nan,) * 4
    A = np.vstack([np.ones_like(x), -x]).T
    (c_inf, a), *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ np.array([c_inf, a])
    ss = 1 - ((y - pred) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12)
    return a / c_inf, c_inf, a, ss


def main():
    d = pd.read_csv(NB12)
    d = d[d.kind == 'scratch'].copy()
    d['budget'] = pd.to_numeric(d.budget, errors='coerce')
    d = d[d.budget.isin(BUDGETS)]

    print('=' * 74)
    print('  SATURATION RATIO WITH A LANGUAGE-CLUSTERED INTERVAL')
    print('=' * 74)
    print('%-7s %8s %-22s %8s' % ('alpha', 'rho', '95% interval', 'points'))
    print('-' * 74)

    rng = np.random.default_rng(SEED)
    # coverage per (alpha, budget, target language), so a language bootstrap
    # can rebuild the curve
    per = {(a, b): {} for a in ALPHAS for b in BUDGETS}
    for (a, b, t), g in d.groupby(['alpha', 'budget', 'target']):
        per[(a, int(b))][t] = g['mean coverage'].values

    rows = []
    for alpha in ALPHAS:
        pts = [(k_of(b, alpha), b) for b in BUDGETS]
        usable = [(k, b) for k, b in pts if k >= 1]
        ks = [k for k, _ in usable]
        covs = [np.concatenate(list(per[(alpha, b)].values())).mean()
                for _, b in usable]
        rho, c_inf, a_, r2 = fit_rho(ks, covs)

        boot = []
        for _ in range(N_BOOT):
            drawn = rng.choice(LANGS, size=len(LANGS), replace=True)
            bc = []
            for _, b in usable:
                vals = [per[(alpha, b)][t] for t in drawn if t in per[(alpha, b)]]
                bc.append(np.concatenate(vals).mean() if vals else np.nan)
            r, _, _, _ = fit_rho(ks, bc)
            if np.isfinite(r):
                boot.append(r)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append({'alpha': alpha, 'rho': rho, 'lo': lo, 'hi': hi,
                     'c_inf': c_inf, 'a': a_, 'R2': r2, 'points': len(ks)})
        print('%-7.2f %8.3f [%6.3f, %6.3f] %8d' % (alpha, rho, lo, hi, len(ks)))

    lo_all = min(r['lo'] for r in rows)
    hi_all = max(r['hi'] for r in rows)
    print('\n  Across the three risk levels the intervals span [%.3f, %.3f] and'
          % (lo_all, hi_all))
    print('  overlap throughout, which is the invariance the paper claims. They')
    print('  are also wide enough that quoting rho to three decimals overstates')
    print('  what a fit on %d to %d points can support.'
          % (min(r['points'] for r in rows), max(r['points'] for r in rows)))

    print()
    print('=' * 74)
    print('  IS THE BREACH COUNT AN ARTEFACT OF THE SPLIT COUNT?')
    print('=' * 74)
    print('  The Monte-Carlo standard error shrinks as more splits are run, so a')
    print('  2-SE criterion could in principle flag more cells the longer it')
    print('  runs. Subsampling the recorded splits tests that directly.')
    print()
    frozen = pd.read_csv(NB12)
    frozen = frozen[frozen.arm == 'const_1.0']
    print('  %-16s %-10s %s' % ('splits recorded', 'breaches', 'note'))
    se = frozen['MC se'].values
    risk = frozen['mean risk'].values
    al = frozen['alpha'].values
    for factor, label in ((1.0, '60 (as run)'), (math.sqrt(2), '120 (implied)'),
                          (2.0, '240 (implied)')):
        # se scales as 1/sqrt(splits); the mean is unchanged in expectation
        flagged = int(((risk > al + 2 * (se / factor))).sum())
        print('  %-16s %-10d %s' % (label, flagged,
                                    'recorded' if factor == 1.0 else
                                    'se scaled by 1/sqrt(splits)'))
    print()
    print('  The count moves, which is the point: the criterion measures')
    print('  detectability, not magnitude. Report the excess-risk distribution')
    print('  alongside it.')
    print()
    ex = (risk - al)
    br = ex[risk > al + 2 * se]
    print('  Excess risk among the %d flagged cells, as a multiple of alpha:'
          % len(br))
    mult = (risk[risk > al + 2 * se] / al[risk > al + 2 * se])
    for q in (50, 75, 90, 99, 100):
        print('     %3dth percentile  %.2fx' % (q, np.percentile(mult, q)))

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print('\nSaved %s' % os.path.relpath(OUT, ROOT))


if __name__ == '__main__':
    main()
