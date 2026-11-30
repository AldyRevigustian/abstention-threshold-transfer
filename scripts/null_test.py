"""Two checks on the stored scores.

A threshold can breach in at most one direction of a language pair, so this
counts the pairs where both directions breach. The null test halves each
language's pool at random and carries the threshold between the halves. It
shows how often the fixed-pool verdict trips with no shift, and it gives the
pool-aware verdict.

Run:  python scripts/null_test.py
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
N_SPLITS = 60
CAL_FRACTION = 0.5
N_UNLABELLED = 500
N_HALVINGS = 5
B = 25
S_SPLITS = 20
OUT_NULL = 'results_tydi/r9_null_halves.csv'
OUT_REAL = 'results_tydi/r9_pool_aware_run4.csv'


def one_cell(s_s, y_s, s_t, y_t, a, rng, n_splits):
    n_s, n_t = len(y_s), len(y_t)
    n_cal = int(CAL_FRACTION * n_s)
    n_unlab = min(N_UNLABELLED, n_t // 3)
    risks = np.empty(n_splits)
    for i in range(n_splits):
        ps = rng.permutation(n_s)[:n_cal]
        pt = rng.permutation(n_t)[n_unlab:]
        lam = crc_threshold(s_s[ps], y_s[ps], a)
        risks[i] = np.mean((s_t[pt] >= lam) & (y_t[pt] == 0))
    return risks


def pool_variance(s_s, y_s, s_t, y_t, a, rng):
    means, within = np.empty(B), np.empty(B)
    for b in range(B):
        bs = rng.integers(0, len(y_s), len(y_s))
        bt = rng.integers(0, len(y_t), len(y_t))
        r = one_cell(s_s[bs], y_s[bs], s_t[bt], y_t[bt], a, rng, S_SPLITS)
        means[b] = r.mean()
        within[b] = r.var(ddof=1) / S_SPLITS
    return max(0.0, means.var(ddof=1) - within.mean())


def run_null(data):
    rows = []
    for h in range(N_HALVINGS):
        for v in VARIANTS:
            for li, l in enumerate(LANGS):
                s, y = data[(v, l)]
                perm = np.random.default_rng(1000 + 17 * h + li).permutation(len(y))
                halves = (perm[:len(y) // 2], perm[len(y) // 2:])
                for d in (0, 1):
                    src, tgt = halves[d], halves[1 - d]
                    for a in ALPHAS:
                        rng = np.random.default_rng(
                            [h, VARIANTS.index(v), li, d, int(a * 100)])
                        r = one_cell(s[src], y[src], s[tgt], y[tgt], a, rng,
                                     N_SPLITS)
                        mean = r.mean()
                        se = r.std(ddof=1) / np.sqrt(N_SPLITS)
                        pv = pool_variance(s[src], y[src], s[tgt], y[tgt], a,
                                           rng)
                        rows.append({'halving': h, 'Variant': v, 'language': l,
                                     'direction': d, 'alpha': a,
                                     'n_pool': len(tgt), 'mean risk': mean,
                                     'MC se': se, 'pool var': pv})
            print('  null halving %d / %s done' % (h, v), flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT_NULL, index=False)
    return d


def run_real(data):
    nb12 = pd.read_csv('results_tydi/nb12tydi_label_frontier.csv')
    fro = nb12[nb12.arm == 'const_1.0']
    rows = []
    for k, (_, r) in enumerate(fro.iterrows()):
        v, s_l, t_l, a = r['Variant'], r['source'], r['target'], r['alpha']
        s_s, y_s = data[(v, s_l)]
        s_t, y_t = data[(v, t_l)]
        rng = np.random.default_rng([VARIANTS.index(v), LANGS.index(s_l),
                                     LANGS.index(t_l), int(a * 100), 7])
        pv = pool_variance(s_s, y_s, s_t, y_t, a, rng)
        rows.append({'Variant': v, 'source': s_l, 'target': t_l, 'alpha': a,
                     'mean risk': r['mean risk'], 'MC se': r['MC se'],
                     'pool var': pv})
        if k % 200 == 0:
            print('  real cell %d / %d' % (k, len(fro)), flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT_REAL, index=False)
    return d


def verdicts(d):
    d = d.copy()
    d['split_breach'] = d['mean risk'] > d['alpha'] + 2 * d['MC se']
    d['pool_breach'] = d['mean risk'] > d['alpha'] + 2 * np.sqrt(
        d['pool var'] + d['MC se'] ** 2)
    d['ratio'] = d['mean risk'] / d['alpha']
    return d


def main():
    data = {(v, l): load_cq(v, l) for v in VARIANTS for l in LANGS}
    null = verdicts(pd.read_csv(OUT_NULL) if os.path.exists(OUT_NULL)
                    else run_null(data))
    real = verdicts(pd.read_csv(OUT_REAL) if os.path.exists(OUT_REAL)
                    else run_real(data))

    print('\n' + '=' * 74)
    print('  ONE BREACHING DIRECTION PER UNORDERED PAIR')
    print('=' * 74)
    runs = {'run 1': 'results_tydi/nb10tydi_constant_frontier.csv',
            'run 2': 'results_tydi/nb11tydi_invariance_arms.csv',
            'run 3': 'results_tydi/nb13tydi_guaranteed_rotation.csv',
            'run 4': 'results_tydi/nb12tydi_label_frontier.csv'}
    for name, path in runs.items():
        g = pd.read_csv(path)
        g = g[g.arm == 'const_1.0'].copy()
        g['b'] = g['mean risk'] > g['alpha'] + 2 * g['MC se']
        idx = g.set_index(['Variant', 'alpha', 'source', 'target'])['b']
        both = slots = with_one = 0
        for (v, a, s, t), bst in idx.items():
            if LANGS.index(s) < LANGS.index(t):
                bts = idx.get((v, a, t, s), False)
                slots += 1
                both += int(bst and bts)
                with_one += int(bst or bts)
        print('  %s  breaches %4d  slots %d  both directions %d  slots with '
              'a breaching direction %d (%.1f%%)'
              % (name, g.b.sum(), slots, both, with_one, 100 * with_one / slots))
    m = pd.read_csv('results_miracl/nb3miracl_replication.csv')
    for ds in ('tydi', 'miracl'):
        g = m[(m.dataset == ds) & (m.arm == 'const_1.0')].copy()
        g['b'] = g['mean risk'] > g['alpha'] + 2 * g['MC se']
        g['ratio'] = g['mean risk'] / g['alpha']
        idx = g.set_index(['alpha', 'source', 'target'])['b']
        both = sum(int(b and idx.get((a, t, s), False))
                   for (a, s, t), b in idx.items()
                   if LANGS.index(s) < LANGS.index(t))
        br = g[g.b]
        print('  %-6s B0  breaches %3d of 330, both directions %d, '
              'overshoot median %.2f p90 %.2f'
              % (ds, g.b.sum(), both, br.ratio.median(),
                 br.ratio.quantile(0.9)))

    print('\n' + '=' * 74)
    print('  NULL WITH NO SHIFT, RUN-4 PROTOCOL, HALVED POOLS')
    print('=' * 74)
    print('  cells %d' % len(null))
    print('  split-only verdict flags %4d (%.1f%%)'
          % (null.split_breach.sum(), 100 * null.split_breach.mean()))
    print('  pool-aware verdict flags %4d (%.1f%%)'
          % (null.pool_breach.sum(), 100 * null.pool_breach.mean()))
    fl = null[null.split_breach]
    print('  overshoot among split-only flags: median %.2f  p90 %.2f  max %.2f'
          % (fl.ratio.median(), fl.ratio.quantile(0.9), fl.ratio.max()))
    for a in ALPHAS:
        g = null[null.alpha == a]
        print('    alpha %.2f  split-only %.1f%%  pool-aware %.1f%%'
              % (a, 100 * g.split_breach.mean(), 100 * g.pool_breach.mean()))

    print('\n' + '=' * 74)
    print('  THE REAL 1980 RUN-4 CELLS')
    print('=' * 74)
    print('  split-only breaches %d' % real.split_breach.sum())
    print('  pool-aware breaches %d' % real.pool_breach.sum())
    br = real[real.pool_breach]
    print('  overshoot among pool-aware breaches: median %.2f  p90 %.2f'
          % (br.ratio.median(), br.ratio.quantile(0.9)))
    for a in ALPHAS:
        g = real[real.alpha == a]
        print('    alpha %.2f  split-only %d  pool-aware %d'
              % (a, g.split_breach.sum(), g.pool_breach.sum()))

    rng = np.random.default_rng(42)
    keysets = []
    for _ in range(4000):
        dr = [str(x) for x in rng.choice(LANGS, size=len(LANGS), replace=True)]
        keysets.append([(s, t) for s in dr for t in dr if s != t])
    per = {k: g.pool_breach.values.astype(float)
           for k, g in real.groupby(['source', 'target'])}
    bs = []
    for ks in keysets:
        v = np.concatenate([per[k] for k in ks if k in per])
        bs.append(v.sum() * 1980 / len(v))
    print('  pool-aware count clustered interval [%.0f, %.0f]'
          % tuple(np.percentile(bs, [2.5, 97.5])))
    idx = real.set_index(['Variant', 'alpha', 'source', 'target'])['pool_breach']
    slots = with_one = 0
    for (v, a, s, t), b in idx.items():
        if LANGS.index(s) < LANGS.index(t):
            slots += 1
            with_one += int(b or idx.get((v, a, t, s), False))
    print('  pool-aware slots with a breaching direction %d of %d (%.1f%%)'
          % (with_one, slots, 100 * with_one / slots))


if __name__ == '__main__':
    main()
