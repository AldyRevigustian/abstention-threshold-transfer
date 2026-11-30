"""Constant-alpha frontier sweeps and two related numbers.

Gives the frontier for every run used in Table I, the paired interval of the
oracle against doing nothing, and the certification cost in the most
answerable language.
"""
import numpy as np
import pandas as pd

LANGS = ['english', 'indonesian', 'finnish', 'swahili', 'russian', 'arabic',
         'thai', 'telugu', 'bengali', 'korean', 'japanese']
N_BOOT = 4000
SEED = 42
N_CELLS = 1980

RUNS = [
    ('A', 'results_tydi/nb10tydi_constant_frontier.csv'),
    ('B', 'results_tydi/nb11tydi_invariance_arms.csv'),
    ('C', 'results_tydi/nb13tydi_guaranteed_rotation.csv'),
    ('D', 'results_tydi/nb15tydi_reweighted.csv'),
]


def load(path):
    d = pd.read_csv(path)
    d['breach'] = (d['mean risk'] > d['alpha'] + 2 * d['MC se']).astype(float)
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


def main():
    rng = np.random.default_rng(SEED)
    keysets = []
    for _ in range(N_BOOT):
        dr = [str(x) for x in rng.choice(LANGS, size=len(LANGS), replace=True)]
        keysets.append([(s, t) for s in dr for t in dr if s != t])
    base = [(s, t) for s in LANGS for t in LANGS if s != t]

    print('=' * 74)
    print('  THE CONSTANT-SHRINKAGE FRONTIER, RUN BY RUN')
    print('=' * 74)
    for tag, path in RUNS:
        d = load(path)
        arms = sorted(a for a in d.arm.unique() if str(a).startswith('const_'))
        print('  run %s  %s' % (tag, path))
        pts = []
        for a in arms:
            per = by_pair(d, a)
            b, c = gather(per, base)
            if b is None:
                continue
            pts.append((float(a.split('_')[1]), c.mean(),
                        b.sum() * N_CELLS / len(b)))
        pts.sort(key=lambda p: -p[0])
        print('      %-8s %-10s %s' % ('c', 'coverage', 'breaches/1980'))
        for c_val, cov, nb in pts:
            print('      %-8.2f %-10.3f %.0f' % (c_val, cov, nb))
        print()

    print('=' * 74)
    print('  ORACLE AGAINST DOING NOTHING, PAIRED')
    print('=' * 74)
    d = load('results_tydi/nb10tydi_constant_frontier.csv')
    froz = by_pair(d, 'const_1.0')
    for arm in ('prev_mixture', 'prev_oracle'):
        per = by_pair(d, arm)

        def diff(keys):
            ba, _ = gather(per, keys)
            bf, _ = gather(froz, keys)
            if ba is None or bf is None:
                return np.nan
            return (ba.sum() * N_CELLS / len(ba)
                    - bf.sum() * N_CELLS / len(bf))

        pt = diff(base)
        boot = np.array([diff(k) for k in keysets])
        boot = boot[np.isfinite(boot)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        b, c = gather(per, base)
        print('  %-14s %4.0f at coverage %.3f  minus frozen %+6.1f '
              '[%+7.1f, %+7.1f]'
              % (arm, b.sum() * N_CELLS / len(b), c.mean(), pt, lo, hi))
    bf, cf = gather(froz, base)
    print('  %-14s %4.0f at coverage %.3f'
          % ('const_1.0', bf.sum() * N_CELLS / len(bf), cf.mean()))

    print()
    print('=' * 74)
    print('  CERTIFICATION COST IN THE MOST ANSWERABLE LANGUAGE')
    print('=' * 74)
    prof = pd.concat([
        pd.read_csv('results_miracl/judge_error_profile_%s.csv' % m)
        for m in ('gemini-3.5-flash-lite', 'gemini-3.1-flash-lite')])
    pi = prof.groupby(['dataset', 'language'])['prevalence'].mean()
    fac = 1.0 / (1.0 - pi)
    per_lang = float(fac.mean())
    top = fac.idxmax()
    print('  per-language mean of 1/(1-pi) : %.2f' % per_lang)
    print('  59 * that                     : %.0f  -> /99 = %.2f'
          % (59 * per_lang, 59 * per_lang / 99))
    print('  largest 1/(1-pi)              : %.2f  (%s, prevalence %.3f)'
          % (fac.max(), top, pi.max()))
    print('  59 * that                     : %.0f  -> /99 = %.2f'
          % (59 * fac.max(), 59 * fac.max() / 99))
    print('  top five languages by 1/(1-pi):')
    for k, v in fac.sort_values(ascending=False).head(5).items():
        print('      %-28s %.2f  (prevalence %.3f)' % (str(k), v, pi[k]))


if __name__ == '__main__':
    main()
