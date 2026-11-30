"""Matched control for the prevalence contrast.

NB10 Section B draws 220 queries per language at a fixed prevalence. Here the
same protocol runs with the prevalence left free, so prevalence is the only
difference between the two runs.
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
ALPHAS = [0.05, 0.10, 0.20]
SPLIT_SEED = 42
EQ_N = 220
EQ_SPLITS = 100
N_BOOT = 4000
OUT = 'results_tydi/r8_natural_n220.csv'


def run_natural():
    data = {(v, l): load_cq(v, l) for v in VARIANTS for l in LANGS}
    rows = []
    for v in VARIANTS:
        for src in LANGS:
            for tgt in LANGS:
                if src == tgt:
                    continue
                s_s, y_s = data[(v, src)]
                s_t, y_t = data[(v, tgt)]
                for a in ALPHAS:
                    rs = np.random.default_rng(SPLIT_SEED)
                    risks = []
                    for _ in range(EQ_SPLITS):
                        si = rs.choice(len(y_s), EQ_N, replace=False)
                        ti = rs.choice(len(y_t), EQ_N, replace=False)
                        lam = crc_threshold(s_s[si], y_s[si], a)
                        ans = s_t[ti] >= lam
                        risks.append(float(np.mean(ans & (y_t[ti] == 0))))
                    r = np.asarray(risks)
                    rows.append({'Variant': v, 'source': src, 'target': tgt,
                                 'alpha': a, 'mean risk': float(r.mean()),
                                 'MC se': float(r.std(ddof=1) / np.sqrt(len(r))),
                                 'excess': float(r.mean()) - a})
        print('  %s done' % v)
    d = pd.DataFrame(rows)
    d.to_csv(OUT, index=False)
    return d


def main():
    nat = pd.read_csv(OUT) if os.path.exists(OUT) else run_natural()
    eq = pd.read_csv('results_tydi/nb10tydi_equal_prevalence.csv')
    for d in (nat, eq):
        d['b'] = (d['mean risk'] > d['alpha'] + 2 * d['MC se']).astype(float)
    key = ['Variant', 'source', 'target', 'alpha']
    e5 = eq[eq['pi star'] == 0.5].set_index(key)
    n5 = nat.set_index(key).loc[e5.index]
    print('\ncells matched: %d' % len(e5))
    print('natural n=220 : breaches %4d  mean excess %.4f  mean positive '
          'excess %.4f' % (n5.b.sum(), n5.excess.mean(),
                          n5.excess.clip(lower=0).mean()))
    print('equal   pi=0.5: breaches %4d  mean excess %.4f  mean positive '
          'excess %.4f' % (e5.b.sum(), e5.excess.mean(),
                          e5.excess.clip(lower=0).mean()))

    rng = np.random.default_rng(42)
    idx = e5.reset_index()
    groups = {k: g.index.values for k, g in idx.groupby(['source', 'target'])}
    nb, eb = n5.b.values, e5.b.values
    nx, ex = n5.excess.values, e5.excess.values
    dB, dX, rX = [], [], []
    for _ in range(N_BOOT):
        dr = [str(x) for x in rng.choice(LANGS, size=len(LANGS), replace=True)]
        sel = np.concatenate([groups[(s, t)] for s in dr for t in dr
                              if s != t and (s, t) in groups])
        dB.append((eb[sel].sum() - nb[sel].sum()) * 1980 / len(sel))
        dX.append(ex[sel].mean() - nx[sel].mean())
        rX.append(1 - np.clip(ex[sel], 0, None).mean()
                  / max(1e-12, np.clip(nx[sel], 0, None).mean()))
    print('breaches, equal minus natural : %+.1f  [%+.1f, %+.1f]'
          % (eb.sum() - nb.sum(), *np.percentile(dB, [2.5, 97.5])))
    print('mean excess, equal minus natural: %+.4f  [%+.4f, %+.4f]'
          % (ex.mean() - nx.mean(), *np.percentile(dX, [2.5, 97.5])))
    pt = 1 - np.clip(ex, 0, None).mean() / np.clip(nx, 0, None).mean()
    print('share of positive excess removed: %.3f  [%.3f, %.3f]'
          % (pt, *np.percentile(rX, [2.5, 97.5])))


if __name__ == '__main__':
    main()
