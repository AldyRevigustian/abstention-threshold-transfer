"""Paired differences of the saturation ratio between risk levels.

Computed inside one bootstrap replicate, for all three pairs of levels.
"""
import math

import numpy as np
import pandas as pd

NB12 = 'results_tydi/nb12tydi_label_frontier.csv'
LANGS = ['english', 'indonesian', 'finnish', 'swahili', 'russian', 'arabic',
         'thai', 'telugu', 'bengali', 'korean', 'japanese']
ALPHAS = [0.05, 0.10, 0.20]
BUDGETS = [10, 25, 50, 100, 200]
N_BOOT = 4000
SEED = 42


def k_of(n, alpha):
    return int(math.floor((n + 1) * alpha - 1.0))


def fit_rho(ks, covs):
    x = 1.0 / np.sqrt(np.asarray(ks, dtype=float))
    y = np.asarray(covs, dtype=float)
    if len(x) < 3 or not np.all(np.isfinite(y)):
        return np.nan
    A = np.vstack([np.ones_like(x), -x]).T
    (c_inf, a), *_ = np.linalg.lstsq(A, y, rcond=None)
    return a / c_inf if c_inf else np.nan


def main():
    d = pd.read_csv(NB12)
    d = d[d.kind == 'scratch'].copy()
    d['budget'] = pd.to_numeric(d.budget, errors='coerce')
    d = d[d.budget.isin(BUDGETS)]

    per = {}
    for (a, b, t), g in d.groupby(['alpha', 'budget', 'target']):
        per[(a, int(b), t)] = g['mean coverage'].values

    usable = {a: [(k_of(b, a), b) for b in BUDGETS if k_of(b, a) >= 1]
              for a in ALPHAS}

    def rho_for(alpha, drawn):
        ks = [k for k, _ in usable[alpha]]
        covs = []
        for _, b in usable[alpha]:
            vals = [per[(alpha, b, t)] for t in drawn if (alpha, b, t) in per]
            covs.append(np.concatenate(vals).mean() if vals else np.nan)
        return fit_rho(ks, covs)

    point = {a: rho_for(a, LANGS) for a in ALPHAS}
    print('=' * 74)
    print('  SATURATION RATIO, PAIRED DIFFERENCES BETWEEN RISK LEVELS')
    print('=' * 74)
    print('  point estimates: %s'
          % {a: round(point[a], 3) for a in ALPHAS})
    print()

    rng = np.random.default_rng(SEED)
    draws = [list(rng.choice(LANGS, size=len(LANGS), replace=True))
             for _ in range(N_BOOT)]
    boot = {a: [] for a in ALPHAS}
    for drawn in draws:
        for a in ALPHAS:
            boot[a].append(rho_for(a, drawn))
    for a in ALPHAS:
        boot[a] = np.array(boot[a])

    print('%-26s %9s %-22s %s' % ('difference', 'point', '95% interval',
                                  'verdict'))
    print('-' * 74)
    for i in range(len(ALPHAS)):
        for j in range(i + 1, len(ALPHAS)):
            a, b = ALPHAS[i], ALPHAS[j]
            diff = boot[a] - boot[b]
            diff = diff[np.isfinite(diff)]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            pt = point[a] - point[b]
            v = 'indistinguishable' if lo <= 0 <= hi else 'DIFFERENT'
            print('%-26s %+9.3f [%+7.3f, %+7.3f] %s'
                  % ('rho(%.2f) - rho(%.2f)' % (a, b), pt, lo, hi, v))
    print()
    print('  Paired inside each replicate, so the shared pools cancel. This is')
    print('  the paired statement, rather than noting that')
    print('  three marginal intervals happen to overlap.')


if __name__ == '__main__':
    main()
