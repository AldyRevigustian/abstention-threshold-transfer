"""Gated prevalence correction and the judge rule by benchmark.

The gated correction gets the same language-clustered frontier interval as the
other corrections. The judge rule's results are split by benchmark.
"""
import numpy as np
import pandas as pd

LANGS = ['english', 'indonesian', 'finnish', 'swahili', 'russian', 'arabic',
         'thai', 'telugu', 'bengali', 'korean', 'japanese']
N_BOOT = 2000
SEED = 42
NB10 = 'results_tydi/nb10tydi_constant_frontier.csv'


def prep(path):
    d = pd.read_csv(path)
    d['breach'] = (d['mean risk'] > d['alpha'] + 2 * d['MC se'])
    return d


def gated_frame(d):
    """Fire the prevalence correction only where target prevalence falls."""
    key = ['Variant', 'source', 'target', 'alpha']
    prev = d[d.arm == 'prev_mixture'].set_index(key)
    froz = d[d.arm == 'const_1.0'].set_index(key)
    common = prev.index.intersection(froz.index)
    prev, froz = prev.loc[common], froz.loc[common]
    fire = (prev['pi target'] < prev['pi source']).values
    out = froz.copy()
    for col in ('breach', 'mean coverage'):
        out[col] = np.where(fire, prev[col].values, froz[col].values)
    return out.reset_index()


def frontier(d, drawn):
    pts = []
    for arm in sorted(a for a in d.arm.unique() if a.startswith('const_')):
        g = d[d.arm == arm]
        per = {t: (gg['breach'].values.astype(float),
                   gg['mean coverage'].values.astype(float))
               for t, gg in g.groupby('target')}
        b = [per[t][0] for t in drawn if t in per]
        c = [per[t][1] for t in drawn if t in per]
        if not b:
            continue
        b, c = np.concatenate(b), np.concatenate(c)
        pts.append((c.mean(), b.sum() * (1980.0 / len(b))))
    pts.sort()
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


def main():
    d = prep(NB10)
    gate = gated_frame(d)
    per = {t: (gg['breach'].values.astype(float),
               gg['mean coverage'].values.astype(float))
           for t, gg in gate.groupby('target')}

    def stat(drawn):
        b = [per[t][0] for t in drawn if t in per]
        c = [per[t][1] for t in drawn if t in per]
        if not b:
            return np.nan, np.nan, False
        b, c = np.concatenate(b), np.concatenate(c)
        cov = c.mean()
        n_br = b.sum() * (1980.0 / len(b))
        gc, gb = frontier(d, drawn)
        return n_br - np.interp(cov, gc, gb), cov, gc.min() <= cov <= gc.max()

    point, cov, inside = stat(LANGS)
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(N_BOOT):
        v, _, _ = stat(list(rng.choice(LANGS, size=len(LANGS), replace=True)))
        if np.isfinite(v):
            boot.append(v)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print('=' * 74)
    print('  THE GATED PREVALENCE ARM, THE ONE CLAIMED TO WIN')
    print('=' * 74)
    print('  breaches          : %.0f at coverage %.3f' % (
        np.concatenate([per[t][0] for t in LANGS]).sum()
        * 1980.0 / len(np.concatenate([per[t][0] for t in LANGS])), cov))
    print('  minus frontier    : %+.1f  95%% interval [%+.1f, %+.1f]'
          % (point, lo, hi))
    print('  inside grid range : %s' % inside)
    print('  verdict           : %s'
          % ('not separable' if lo <= 0 <= hi else
             ('beats the frontier' if hi < 0 else 'loses')))

    print()
    print('=' * 74)
    print('  THE JUDGE RULE, PER BENCHMARK')
    print('=' * 74)
    err = pd.concat([
        pd.read_csv('results_miracl/judge_error_profile_%s.csv' % m).assign(model=m)
        for m in ('gemini-3.5-flash-lite', 'gemini-3.1-flash-lite')])
    e2e = pd.concat([
        pd.read_csv('results_miracl/judge_end_to_end_%s.csv' % m).assign(model=m)
        for m in ('gemini-3.5-flash-lite', 'gemini-3.1-flash-lite')])
    j = e2e[e2e.labels == 'judge'].merge(
        err[['model', 'dataset', 'language', 'judge FPR']],
        on=['model', 'dataset', 'language'])
    j['cleared'] = j['judge FPR'] < j.alpha
    for ds, g in j.groupby('dataset'):
        print('  %-8s cells %3d   cleared %3d (breaches %d)   '
              'rejected %3d (breaches %2d)'
              % (ds, len(g), g.cleared.sum(), (g.cleared & g.breach).sum(),
                 (~g.cleared).sum(), (~g.cleared & g.breach).sum()))
    print()
    print('  So within TyDi QA the contrast is 0 against 0, and the whole')
    print('  discriminating power sits in MIRACL, where the cleared set is small.')


if __name__ == '__main__':
    main()
