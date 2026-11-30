"""Table I intervals with the vertex bootstrap.

Languages are resampled and every ordered pair between the drawn copies is
kept, so a language changes in both roles at once. Self-pairs are excluded and
counts are rescaled to 1980 cells. Also gives intervals for the two
residual-mechanism correlations.
"""
import numpy as np
import pandas as pd
from scipy import stats

LANGS = ['english', 'indonesian', 'finnish', 'swahili', 'russian', 'arabic',
         'thai', 'telugu', 'bengali', 'korean', 'japanese']
N_BOOT = 4000
SEED = 42
N_CELLS = 1980

ARMS = [
    ('prev_mixture', 'results_tydi/nb10tydi_constant_frontier.csv',
     'prevalence, point estimate'),
    ('prev_oracle', 'results_tydi/nb10tydi_constant_frontier.csv',
     'prevalence, true pi_T'),
    ('prev_guaranteed', 'results_tydi/nb13tydi_guaranteed_rotation.csv',
     'prevalence, CP lower bound'),
    ('cov_anchor', 'results_tydi/nb11tydi_invariance_arms.csv',
     'coverage-anchored'),
    ('cov_anchor_dkw', 'results_tydi/nb11tydi_invariance_arms.csv',
     'coverage-anchored, DKW slack'),
    ('conservative', 'results_tydi/nb11tydi_invariance_arms.csv',
     'conservative maximum'),
]


def load(path):
    d = pd.read_csv(path)
    d['breach'] = (d['mean risk'] > d['alpha'] + 2 * d['MC se']).astype(float)
    return d


def by_pair(d, arm):
    """{(source, target): (breach array, coverage array)} for one arm."""
    g = d[d.arm == arm]
    return {k: (v['breach'].values, v['mean coverage'].values)
            for k, v in g.groupby(['source', 'target'])}


def gather(per, keys):
    b = [per[k][0] for k in keys if k in per]
    c = [per[k][1] for k in keys if k in per]
    if not b:
        return None, None
    return np.concatenate(b), np.concatenate(c)


def frontier(pers, keys):
    pts = []
    for arm, per in pers.items():
        b, c = gather(per, keys)
        if b is None:
            continue
        pts.append((c.mean(), b.sum() * N_CELLS / len(b)))
    pts.sort()
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


def main():
    rng = np.random.default_rng(SEED)
    keysets = []
    for _ in range(N_BOOT):
        drawn = rng.choice(LANGS, size=len(LANGS), replace=True)
        keysets.append([(s, t) for s in drawn for t in drawn if s != t])
    base_keys = [(s, t) for s in LANGS for t in LANGS if s != t]

    cache = {}
    print('=' * 78)
    print('  TABLE I, RECOMPUTED ON THE VERTEX BOOTSTRAP USED ELSEWHERE')
    print('=' * 78)
    print('%-30s %8s %-22s %s' % ('arm', 'point', '95% interval', 'verdict'))
    print('-' * 78)
    rows = []
    for arm, path, label in ARMS:
        if path not in cache:
            d = load(path)
            cache[path] = (d, {a: by_pair(d, a) for a in d.arm.unique()
                               if a.startswith('const_')})
        d, consts = cache[path]
        per = by_pair(d, arm)

        def stat(keys):
            b, c = gather(per, keys)
            if b is None:
                return np.nan, np.nan, False
            cov = c.mean()
            n_br = b.sum() * N_CELLS / len(b)
            gc, gb = frontier(consts, keys)
            return (n_br - np.interp(cov, gc, gb), cov,
                    bool(gc.min() <= cov <= gc.max()))

        point, cov, inside = stat(base_keys)
        boot = np.array([stat(k)[0] for k in keysets])
        boot = boot[np.isfinite(boot)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        if not inside:
            v = 'OFF-CURVE'
        elif hi < 0:
            v = 'beats frontier'
        elif lo > 0:
            v = 'WORSE than frontier'
        else:
            v = 'not separable'
        print('%-30s %+8.1f [%+7.1f, %+7.1f] %s' % (label, point, lo, hi, v))
        rows.append({'arm': arm, 'label': label, 'coverage': cov,
                     'diff': point, 'lo': lo, 'hi': hi, 'inside': inside,
                     'verdict': v})
    pd.DataFrame(rows).to_csv('results_miracl/frontier_intervals_by_language.csv',
                              index=False)

    print()
    print('=' * 78)
    print('  RESIDUAL-MECHANISM CORRELATIONS, WITH INTERVALS')
    print('=' * 78)
    r = pd.read_csv('results_tydi/nb10tydi_residual_factors.csv')
    agg = (r.groupby(['source', 'target'])
             .agg(excess=('excess', 'mean'), d_auroc=('d_auroc', 'mean'),
                  d_score=('d_score', 'mean')))
    per_pair = {k: v for k, v in agg.iterrows()}
    for col in ('d_auroc', 'd_score'):
        pt = stats.pearsonr(agg[col], agg['excess'])[0]
        bs = []
        for keys in keysets:
            sel = [per_pair[k] for k in keys if k in per_pair]
            if len(sel) < 4:
                continue
            x = np.array([v[col] for v in sel])
            y = np.array([v['excess'] for v in sel])
            if x.std() > 0 and y.std() > 0:
                bs.append(stats.pearsonr(x, y)[0])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print('  excess risk vs %-9s  r = %+.2f  95%% interval [%+.2f, %+.2f]'
              % (col, pt, lo, hi))
    print()
    print('  Pairs used: %d; replicates: %d' % (len(agg), N_BOOT))


if __name__ == '__main__':
    main()
