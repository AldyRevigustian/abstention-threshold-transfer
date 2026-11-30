"""Smaller numbers reported in the paper.

The oracle-minus-estimate prevalence difference, the coverage of the prevalence
correction and of the frozen threshold on both benchmarks, and the labeled
budgets' share of the 200-label coverage.
"""
import numpy as np
import pandas as pd

LANGS = ['english', 'indonesian', 'finnish', 'swahili', 'russian', 'arabic',
         'thai', 'telugu', 'bengali', 'korean', 'japanese']
rng = np.random.default_rng(42)
keysets = []
for _ in range(4000):
    dr = [str(x) for x in rng.choice(LANGS, size=len(LANGS), replace=True)]
    keysets.append([(s, t) for s in dr for t in dr if s != t])
base = [(s, t) for s in LANGS for t in LANGS if s != t]


def per_pair(d, arm):
    g = d[d.arm == arm]
    return {(str(s), str(t)): v['b'].values
            for (s, t), v in g.groupby(['source', 'target'])}


def cnt(per, keys):
    v = [per[k] for k in keys if k in per]
    v = np.concatenate(v)
    return v.sum() * 1980 / len(v)


a = pd.read_csv('results_tydi/nb10tydi_constant_frontier.csv')
a['b'] = (a['mean risk'] > a['alpha'] + 2 * a['MC se']).astype(float)
pm, po = per_pair(a, 'prev_mixture'), per_pair(a, 'prev_oracle')
pt = cnt(po, base) - cnt(pm, base)
bs = [cnt(po, k) - cnt(pm, k) for k in keysets]
print('oracle minus estimate: %+.1f [%+.1f, %+.1f]'
      % (pt, *np.percentile(bs, [2.5, 97.5])))

m = pd.read_csv('results_miracl/nb3miracl_replication.csv')
m['b'] = (m['mean risk'] > m['alpha'] + 2 * m['MC se']).astype(int)
print()
for ds in ('tydi', 'miracl'):
    g = m[m.dataset == ds]
    for arm in ('const_1.0', 'corrected_0', 'const_0.1'):
        h = g[g.arm == arm]
        print('%-7s %-12s breaches %3d  coverage %.3f'
              % (ds, arm, h.b.sum(), h['mean coverage'].mean()))
print()
for ds in ('tydi', 'miracl'):
    g = m[m.dataset == ds]
    ref = {al: g[(g.arm == 'scratch_200') & (g.alpha == al)]['mean coverage'].mean()
           for al in (0.05, 0.10, 0.20)}
    parts = []
    for al in (0.05, 0.10, 0.20):
        for n in (25, 50, 100):
            c = g[(g.arm == 'scratch_%d' % n) & (g.alpha == al)]['mean coverage'].mean()
            parts.append('a%.2f n%d %.1f' % (al, n, 100 * c / ref[al]))
    print('%-7s share of 200-label coverage: %s' % (ds, '; '.join(parts)))
