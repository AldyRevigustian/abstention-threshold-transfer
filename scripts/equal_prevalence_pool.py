"""The equal-prevalence control under the pool-aware verdict.

Both language pools are bootstrapped class by class. A cell breaches only if its
mean risk exceeds alpha plus two pool-aware standard errors.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from iw_conformal import load_cq, crc_threshold  # noqa: E402

VARIANTS = ['B0', 'B1', 'B-sm', 'M-0.1', 'M-0.2', 'M-0.5']
LANGS = ['english', 'indonesian', 'finnish', 'swahili', 'russian', 'arabic',
         'thai', 'telugu', 'bengali', 'korean', 'japanese']
N_TAKE = 110
B = 25
S_SPLITS = 20
OUT = 'results_tydi/r9_equal_pool_aware.csv'


def cell(sp, sn, tp, tn, a, rng, n_splits):
    r = np.empty(n_splits)
    lab = np.r_[np.ones(N_TAKE), np.zeros(N_TAKE)]
    for i in range(n_splits):
        cs = np.r_[rng.choice(sp, N_TAKE, replace=False),
                   rng.choice(sn, N_TAKE, replace=False)]
        ct = np.r_[rng.choice(tp, N_TAKE, replace=False),
                   rng.choice(tn, N_TAKE, replace=False)]
        lam = crc_threshold(cs, lab, a)
        r[i] = np.mean((ct >= lam) & (lab == 0))
    return r


def main():
    data = {(v, l): load_cq(v, l) for v in VARIANTS for l in LANGS}
    eq = pd.read_csv('results_tydi/nb10tydi_equal_prevalence.csv')
    eq = eq[eq['pi star'] == 0.5]
    rows = []
    for k, (_, row) in enumerate(eq.iterrows()):
        v, s_l, t_l, a = row['Variant'], row['source'], row['target'], row['alpha']
        s, y = data[(v, s_l)]
        t, z = data[(v, t_l)]
        sp, sn, tp, tn = s[y == 1], s[y == 0], t[z == 1], t[z == 0]
        rng = np.random.default_rng([VARIANTS.index(v), LANGS.index(s_l),
                                     LANGS.index(t_l), int(a * 100), 11])
        means, within = np.empty(B), np.empty(B)
        for b in range(B):
            bsp = sp[rng.integers(0, len(sp), len(sp))]
            bsn = sn[rng.integers(0, len(sn), len(sn))]
            btp = tp[rng.integers(0, len(tp), len(tp))]
            btn = tn[rng.integers(0, len(tn), len(tn))]
            r = cell(bsp, bsn, btp, btn, a, rng, S_SPLITS)
            means[b] = r.mean()
            within[b] = r.var(ddof=1) / S_SPLITS
        pv = max(0.0, means.var(ddof=1) - within.mean())
        rows.append({'Variant': v, 'source': s_l, 'target': t_l, 'alpha': a,
                     'mean risk': row['mean risk'], 'MC se': row['MC se'],
                     'pool var': pv})
        if k % 300 == 0:
            print('  cell %d / %d' % (k, len(eq)), flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT, index=False)
    d['split'] = d['mean risk'] > d.alpha + 2 * d['MC se']
    d['pool'] = d['mean risk'] > d.alpha + 2 * np.sqrt(d['pool var'] + d['MC se'] ** 2)
    print('equal prevalence 0.5: split-only %d, pool-aware %d of %d'
          % (d.split.sum(), d.pool.sum(), len(d)))
    br = d[d.pool]
    print('overshoot among pool-aware breaches: median %.2f p90 %.2f'
          % ((br['mean risk'] / br.alpha).median(),
             (br['mean risk'] / br.alpha).quantile(0.9)))

    rng = np.random.default_rng(42)
    per = {k: g.pool.values.astype(float) for k, g in d.groupby(['source', 'target'])}
    bs = []
    for _ in range(4000):
        dr = [str(x) for x in rng.choice(LANGS, size=11, replace=True)]
        v = np.concatenate([per[(s_, t_)] for s_ in dr for t_ in dr if s_ != t_])
        bs.append(v.sum() * 1980 / len(v))
    print('pool-aware clustered interval [%.0f, %.0f]'
          % tuple(np.percentile(bs, [2.5, 97.5])))


if __name__ == '__main__':
    main()
