"""Intervals for the two reweighted corrections.

First checks that the reweighting run matches the run of Section IV-C, then
gives both corrections the same clustered intervals as the rest of Table I.
"""
import numpy as np
import pandas as pd

LANGS = ['english', 'indonesian', 'finnish', 'swahili', 'russian', 'arabic',
         'thai', 'telugu', 'bengali', 'korean', 'japanese']
N_BOOT = 4000
SEED = 42
N_CELLS = 1980

new = pd.read_csv('results_tydi/nb15tydi_reweighted.csv')
nb12 = pd.read_csv('results_tydi/nb12tydi_label_frontier.csv')
for d in (new, nb12):
    d['breach'] = (d['mean risk'] > d['alpha'] + 2 * d['MC se']).astype(float)

key = ['Variant', 'source', 'target', 'alpha']
a = new[new.arm == 'const_1.0'].set_index(key)
b = nb12[nb12.arm == 'const_1.0'].set_index(key)
common = a.index.intersection(b.index)
dr = (a.loc[common, 'mean risk'] - b.loc[common, 'mean risk']).abs()
dc = (a.loc[common, 'mean coverage'] - b.loc[common, 'mean coverage']).abs()
print('=' * 74)
print('  HARNESS AGREEMENT WITH THE RUN OF SECTION IV-C')
print('=' * 74)
print('  shared cells                : %d' % len(common))
print('  largest risk disagreement   : %.3g' % dr.max())
print('  largest coverage disagreement: %.3g' % dc.max())
print('  breach verdicts identical   : %s'
      % bool((a.loc[common, 'breach'] == b.loc[common, 'breach']).all()))
print()
print('  So the constant-shrinkage frontier of that run is this run\'s frontier')
print('  too, and the reweighted arms can be read against it.')


def by_pair(d, arm):
    g = d[d.arm == arm]
    return {(str(s), str(t)): v['breach'].values
            for (s, t), v in g.groupby(['source', 'target'])}


def cov_by_pair(d, arm):
    g = d[d.arm == arm]
    return {(str(s), str(t)): v['mean coverage'].values
            for (s, t), v in g.groupby(['source', 'target'])}


rng = np.random.default_rng(SEED)
keysets = []
for _ in range(N_BOOT):
    dr_ = [str(x) for x in rng.choice(LANGS, size=len(LANGS), replace=True)]
    keysets.append([(s, t) for s in dr_ for t in dr_ if s != t])
base = [(s, t) for s in LANGS for t in LANGS if s != t]

consts = {arm: (by_pair(nb12, arm), cov_by_pair(nb12, arm))
          for arm in nb12.arm.unique() if str(arm).startswith('const_')}
frozen = by_pair(new, 'const_1.0')


def agg(per, keys):
    v = [per[k] for k in keys if k in per]
    if not v:
        return None
    return np.concatenate(v)


def count(per, keys):
    v = agg(per, keys)
    return np.nan if v is None else v.sum() * N_CELLS / len(v)


def frontier(keys):
    pts = []
    for arm, (pb, pc) in consts.items():
        b_ = agg(pb, keys)
        c_ = agg(pc, keys)
        if b_ is None:
            continue
        pts.append((c_.mean(), b_.sum() * N_CELLS / len(b_)))
    pts.sort()
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


print()
print('=' * 74)
print('  THE TWO REWEIGHTED ARMS')
print('=' * 74)
print('%-14s %6s %8s  %-22s %-22s'
      % ('arm', 'count', 'coverage', 'minus frozen', 'minus frontier'))
print('-' * 74)
for arm in ('iw_marginal', 'iw_classcond'):
    per = by_pair(new, arm)
    perc = cov_by_pair(new, arm)

    def stats(keys):
        n_arm = count(per, keys)
        n_fro = count(frozen, keys)
        c_ = agg(perc, keys)
        if c_ is None or not np.isfinite(n_arm):
            return np.nan, np.nan, np.nan
        cov = c_.mean()
        gc, gb = frontier(keys)
        return n_arm - n_fro, n_arm - np.interp(cov, gc, gb), cov

    d_fr, d_fo, cov = stats(base)
    bf, bo = [], []
    for ks in keysets:
        x, y, _ = stats(ks)
        if np.isfinite(x):
            bf.append(x)
        if np.isfinite(y):
            bo.append(y)
    lo1, hi1 = np.percentile(bf, [2.5, 97.5])
    lo2, hi2 = np.percentile(bo, [2.5, 97.5])
    print('%-14s %6.0f %8.4f  %+6.0f [%+5.0f, %+5.0f]  %+6.0f [%+5.0f, %+5.0f]'
          % (arm, count(per, base), cov, d_fr, lo1, hi1, d_fo, lo2, hi2))

gc, gb = frontier(base)
print()
print('  frontier coverage range: %.3f to %.3f' % (gc.min(), gc.max()))
print('  Negative means fewer breaches than the comparator.')
