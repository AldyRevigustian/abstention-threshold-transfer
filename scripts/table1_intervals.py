"""Intervals for the Table I rows above the original grid.

Uses the constant-alpha grid extended to c > 1, and adds the oracle-prevalence
reweighting row. Same vertex bootstrap as the rest of the paper.
"""
import numpy as np
import pandas as pd

LANGS = ['english', 'indonesian', 'finnish', 'swahili', 'russian', 'arabic',
         'thai', 'telugu', 'bengali', 'korean', 'japanese']
N_BOOT = 4000
SEED = 42
N_CELLS = 1980


def load(path):
    d = pd.read_csv(path)
    d['breach'] = (d['mean risk'] > d['alpha'] + 2 * d['MC se']).astype(float)
    d['arm'] = d['arm'].astype(str)
    return d


def by_pair(d, arm):
    g = d[d.arm == arm]
    return {(str(s), str(t)): (v['breach'].values, v['mean coverage'].values)
            for (s, t), v in g.groupby(['source', 'target'])}


def gather(per, keys):
    b = [per[k][0] for k in keys if k in per]
    c = [per[k][1] for k in keys if k in per]
    if not b:
        return None, None
    return np.concatenate(b), np.concatenate(c)


def cval(arm):
    return float(arm.split('_')[1])


def build(low, high):
    consts = {}
    for a in low.arm.unique():
        if a.startswith('const_') and cval(a) <= 1.0:
            consts[a] = by_pair(low, a)
    for a in high.arm.unique():
        if a.startswith('const_') and cval(a) > 1.0:
            consts['hi_' + a] = by_pair(high, a)
    return consts


def frontier(consts, keys):
    pts = []
    for per in consts.values():
        b, c = gather(per, keys)
        if b is None:
            continue
        pts.append((c.mean(), b.sum() * N_CELLS / len(b)))
    pts.sort()
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


def place(label, per, frozen, consts, base, keysets):
    def stat(keys):
        b, c = gather(per, keys)
        bf, _ = gather(frozen, keys)
        if b is None or bf is None:
            return np.nan, np.nan, np.nan, False
        cov = c.mean()
        n = b.sum() * N_CELLS / len(b)
        gc, gb = frontier(consts, keys)
        inside = bool(gc.min() <= cov <= gc.max())
        return (n - np.interp(cov, gc, gb),
                n - bf.sum() * N_CELLS / len(bf), cov, inside)

    d_fr, d_fz, cov, inside = stat(base)
    b, _ = gather(per, base)
    bo, bz, outside = [], [], 0
    for ks in keysets:
        x, z, _, ins = stat(ks)
        if np.isfinite(x):
            bo.append(x)
            outside += int(not ins)
        if np.isfinite(z):
            bz.append(z)
    lo, hi = np.percentile(bo, [2.5, 97.5])
    zl, zh = np.percentile(bz, [2.5, 97.5])
    print('  %-26s %4.0f  cov %.3f  inside %-5s  minus frontier %+6.1f '
          '[%+6.1f, %+6.1f]  minus frozen %+6.1f [%+6.1f, %+6.1f]  '
          '(replicates off-grid %d)'
          % (label, b.sum() * N_CELLS / len(b), cov, inside, d_fr, lo, hi,
             d_fz, zl, zh, outside))


def main():
    rng = np.random.default_rng(SEED)
    keysets = []
    for _ in range(N_BOOT):
        dr = [str(x) for x in rng.choice(LANGS, size=len(LANGS), replace=True)]
        keysets.append([(s, t) for s in dr for t in dr if s != t])
    base = [(s, t) for s in LANGS for t in LANGS if s != t]

    print('=' * 78)
    print('  RUN A, FRONTIER EXTENDED TO c = 1.5')
    print('=' * 78)
    a_low = load('results_tydi/nb10tydi_constant_frontier.csv')
    a_high = load('results_tydi/run_a_extended_grid.csv')
    ca = build(a_low, a_high)
    gc, gb = frontier(ca, base)
    print('  frontier:', ', '.join('(%.3f, %.0f)' % p for p in zip(gc, gb)))
    froz_a = by_pair(a_low, 'const_1.0')
    for arm, lab in (('prev_mixture', 'prevalence, estimated'),
                     ('prev_oracle', 'prevalence, oracle'),
                     ('prev_gated', 'gated')):
        if arm in set(a_low.arm):
            place(lab, by_pair(a_low, arm), froz_a, ca, base, keysets)

    print()
    print('=' * 78)
    print('  RUN D, FRONTIER EXTENDED TO c = 1.25')
    print('=' * 78)
    d_low = load('results_tydi/nb12tydi_label_frontier.csv')
    d_high = load('results_tydi/r8_iw_oracle.csv')
    cd = build(d_low, d_high)
    gc, gb = frontier(cd, base)
    print('  frontier:', ', '.join('(%.3f, %.0f)' % p for p in zip(gc, gb)))
    froz_d = by_pair(d_high, 'const_1.0')
    for arm, lab in (('iw_marginal', 'reweighted, marginal'),
                     ('iw_classcond', 'reweighted, negative class'),
                     ('iw_classcond_oracle', 'reweighted, neg. class, oracle')):
        place(lab, by_pair(d_high, arm), froz_d, cd, base, keysets)


if __name__ == '__main__':
    main()
