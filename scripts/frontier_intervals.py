"""Language-clustered intervals for Table I.

In each replicate the languages are resampled, and the correction and the whole
constant-alpha frontier are recomputed. The frontier is read at the
correction's coverage. A negative difference means the correction beats the
frontier.
"""
import numpy as np
import pandas as pd

LANGS = ['english', 'indonesian', 'finnish', 'swahili', 'russian', 'arabic',
         'thai', 'telugu', 'bengali', 'korean', 'japanese']
N_BOOT = 2000
SEED = 42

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


def breach(g):
    return (g['mean risk'] > g['alpha'] + 2 * g['MC se']).values


def load(path):
    d = pd.read_csv(path)
    d['breach'] = breach(d)
    return d


def per_target(d, arm):
    """{target language: (breach array, coverage array)} for one arm."""
    g = d[d.arm == arm]
    out = {}
    for t, gg in g.groupby('target'):
        out[t] = (gg['breach'].values.astype(float),
                  gg['mean coverage'].values.astype(float))
    return out


def frontier_points(d, drawn):
    """(coverage, breaches) for every constant arm on the drawn languages."""
    pts = []
    for arm in sorted(a for a in d.arm.unique() if a.startswith('const_')):
        per = per_target(d, arm)
        b, c = [], []
        for t in drawn:
            if t in per:
                b.append(per[t][0])
                c.append(per[t][1])
        if not b:
            continue
        b = np.concatenate(b)
        c = np.concatenate(c)
        pts.append((c.mean(), b.sum() * (1980.0 / len(b))))
    pts.sort()
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


def main():
    rng = np.random.default_rng(SEED)
    cache = {}
    print('=' * 78)
    print('  ARM MINUS FRONTIER AT THE ARM\'S OWN COVERAGE, LANGUAGE-CLUSTERED')
    print('=' * 78)
    print('%-30s %9s %-22s %s' % ('arm', 'point', '95% interval', 'verdict'))
    print('-' * 78)

    rows = []
    for arm, path, label in ARMS:
        if path not in cache:
            cache[path] = load(path)
        d = cache[path]
        per = per_target(d, arm)
        fc, fb = frontier_points(d, LANGS)

        def stat(drawn):
            b, c = [], []
            for t in drawn:
                if t in per:
                    b.append(per[t][0])
                    c.append(per[t][1])
            if not b:
                return np.nan, np.nan, False
            b = np.concatenate(b)
            c = np.concatenate(c)
            cov = c.mean()
            n_br = b.sum() * (1980.0 / len(b))
            gc, gb = frontier_points(d, drawn)
            inside = gc.min() <= cov <= gc.max()
            base = np.interp(cov, gc, gb)
            return n_br - base, cov, inside

        point, cov, inside = stat(LANGS)
        boot = []
        for _ in range(N_BOOT):
            drawn = list(rng.choice(LANGS, size=len(LANGS), replace=True))
            v, _, _ = stat(drawn)
            if np.isfinite(v):
                boot.append(v)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        if not inside:
            verdict = 'OFF-CURVE (extrapolated)'
        elif lo <= 0 <= hi:
            verdict = 'not separable'
        elif hi < 0:
            verdict = 'beats the frontier'
        else:
            verdict = 'loses'
        print('%-30s %+9.1f [%+7.1f, %+7.1f] %s'
              % (label, point, lo, hi, verdict))
        rows.append({'arm': arm, 'label': label, 'coverage': cov,
                     'diff': point, 'lo': lo, 'hi': hi,
                     'inside frontier range': inside, 'verdict': verdict})

    print()
    print('  Coverage reached by the constant grid, per run:')
    for path in cache:
        gc, gb = frontier_points(cache[path], LANGS)
        print('    %-46s %.3f to %.3f' % (path.split('/')[-1], gc.min(), gc.max()))

    out = 'results_miracl/frontier_intervals.csv'
    pd.DataFrame(rows).to_csv(out, index=False)
    print('\nSaved %s' % out)


if __name__ == '__main__':
    main()
