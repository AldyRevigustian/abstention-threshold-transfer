"""Corrections against the frontier, measured by overshoot.

Overshoot per cell is max(mean risk / alpha - 1, 0). The frontier is read at
each correction's coverage, inside the same vertex bootstrap as the rest of the
paper.
"""
import numpy as np
import pandas as pd

LANGS = ['english', 'indonesian', 'finnish', 'swahili', 'russian', 'arabic',
         'thai', 'telugu', 'bengali', 'korean', 'japanese']
N_BOOT = 4000
SEED = 42
MARGIN = 0.10


def load(path):
    d = pd.read_csv(path)
    d['arm'] = d['arm'].astype(str)
    d['e'] = np.maximum(d['mean risk'] / d['alpha'] - 1.0, 0.0)
    return d


def per_pair(d, arm):
    g = d[d.arm == arm]
    return {(str(s), str(t)): (v['e'].values, v['mean coverage'].values)
            for (s, t), v in g.groupby(['source', 'target'])}


def gated(d):
    key = ['Variant', 'source', 'target', 'alpha']
    p = d[d.arm == 'prev_mixture'].set_index(key)
    f = d[d.arm == 'const_1.0'].set_index(key)
    idx = p.index.intersection(f.index)
    p, f = p.loc[idx], f.loc[idx]
    fire = (p['pi target'] < p['pi source']).values
    out = f.copy()
    for col in ('e', 'mean coverage'):
        out[col] = np.where(fire, p[col].values, f[col].values)
    out = out.reset_index()
    out['arm'] = 'gated'
    return out


def gather(per, keys):
    e = [per[k][0] for k in keys if k in per]
    c = [per[k][1] for k in keys if k in per]
    return np.concatenate(e), np.concatenate(c)


def cval(a):
    return float(a.split('_')[1])


def consts(low, high=None):
    out = {a: per_pair(low, a) for a in low.arm.unique()
           if a.startswith('const_') and cval(a) <= 1.0}
    if high is not None:
        for a in high.arm.unique():
            if a.startswith('const_') and cval(a) > 1.0:
                out['hi_' + a] = per_pair(high, a)
    return out


def frontier(cs, keys):
    pts = sorted((gather(p, keys)[1].mean(), gather(p, keys)[0].mean())
                 for p in cs.values())
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


def place(label, per, cs, keysets, base):
    def stat(keys):
        e, c = gather(per, keys)
        gc, ge = frontier(cs, keys)
        f = float(np.interp(c.mean(), gc, ge))
        return e.mean() - f, f, e.mean(), c.mean()

    d, f, e, cov = stat(base)
    bs = np.array([stat(k)[0] for k in keysets])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    worst = max(0.0, -lo) / f
    tag = 'NEGATIVE' if worst < MARGIN else 'INCONCLUSIVE'
    print('  %-30s cov %.3f  E %.3f  frontier %.3f  diff %+.3f [%+.3f, %+.3f]'
          '  largest compatible reduction %3.0f%%  %s'
          % (label, cov, e, f, d, lo, hi, 100 * worst, tag))


def main():
    rng = np.random.default_rng(SEED)
    keysets = []
    for _ in range(N_BOOT):
        dr = [str(x) for x in rng.choice(LANGS, size=len(LANGS), replace=True)]
        keysets.append([(s, t) for s in dr for t in dr if s != t])
    base = [(s, t) for s in LANGS for t in LANGS if s != t]

    r1 = load('results_tydi/nb10tydi_constant_frontier.csv')
    r1h = load('results_tydi/run_a_extended_grid.csv')
    c1 = consts(r1, r1h)
    print('run 1')
    place('prevalence, estimated', per_pair(r1, 'prev_mixture'), c1, keysets, base)
    place('prevalence, true pi_T', per_pair(r1, 'prev_oracle'), c1, keysets, base)
    place('gated prevalence', per_pair(gated(r1), 'gated'), c1, keysets, base)

    r2 = load('results_tydi/nb11tydi_invariance_arms.csv')
    c2 = consts(r2)
    print('run 2')
    for a, lab in (('cov_anchor', 'coverage-anchored'),
                   ('cov_anchor_dkw', 'coverage-anchored + DKW'),
                   ('conservative', 'conservative maximum')):
        place(lab, per_pair(r2, a), c2, keysets, base)

    r3 = load('results_tydi/nb13tydi_guaranteed_rotation.csv')
    c3 = consts(r3)
    print('run 3')
    place('prevalence, CP bound', per_pair(r3, 'prev_guaranteed'), c3, keysets, base)

    r4 = load('results_tydi/nb12tydi_label_frontier.csv')
    r4h = load('results_tydi/r10_iw_prior.csv')
    c4 = consts(r4, r4h)
    print('run 4')
    for a, lab in (('iw_marginal', 'reweighted, marginal'),
                   ('iw_prior', 'reweighted, negative class'),
                   ('iw_prior_oracle', 'reweighted, neg., true pi_T')):
        place(lab, per_pair(r4h, a), c4, keysets, base)

    po, pe = per_pair(r4h, 'iw_prior_oracle'), per_pair(r4h, 'iw_prior')

    def md(keys):
        eo, co = gather(po, keys)
        ee, ce = gather(pe, keys)
        gc, ge = frontier(c4, keys)
        return ((eo.mean() - np.interp(co.mean(), gc, ge))
                - (ee.mean() - np.interp(ce.mean(), gc, ge)))

    bs = [md(k) for k in keysets]
    print('  neg. class, true minus estimated, both against the frontier: '
          '%+.3f [%+.3f, %+.3f]' % (md(base), *np.percentile(bs, [2.5, 97.5])))


if __name__ == '__main__':
    main()
