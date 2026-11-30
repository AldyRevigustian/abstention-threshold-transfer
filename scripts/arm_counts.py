"""Intervals on each correction's own breach count.

Also gives the detection floor for the low-coverage corrections. The floor is
recomputed per correction, because a rule that answers few queries has a lower
false-positive floor.
"""
import numpy as np
import pandas as pd

LANGS = ['english', 'indonesian', 'finnish', 'swahili', 'russian', 'arabic',
         'thai', 'telugu', 'bengali', 'korean', 'japanese']
N_BOOT = 4000
SEED = 42
N_CELLS = 1980

ARMS = [
    ('const_1.0', 'results_tydi/nb10tydi_constant_frontier.csv',
     'leave the threshold alone'),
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


def main():
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(N_BOOT):
        dr = [str(x) for x in rng.choice(LANGS, size=len(LANGS), replace=True)]
        draws.append([(s, t) for s in dr for t in dr if s != t])
    base = [(s, t) for s in LANGS for t in LANGS if s != t]

    print('=' * 78)
    print('  BREACH COUNT PER ARM, WITH A LANGUAGE-CLUSTERED INTERVAL')
    print('=' * 78)
    print('%-30s %7s %-20s %8s' % ('arm', 'count', '95% interval', 'floor'))
    print('-' * 78)

    cache = {}
    rows = []
    for arm, path, label in ARMS:
        if path not in cache:
            d = pd.read_csv(path)
            d['breach'] = (d['mean risk'] > d['alpha'] + 2 * d['MC se']).astype(float)
            # one-sided 2-SE false-positive rate for a cell sitting exactly at
            # alpha, estimated per cell from its own Monte-Carlo error
            d['at_floor'] = (d['mean risk'] <= d['alpha']).astype(float)
            cache[path] = d
        d = cache[path]
        g = d[d.arm == arm]
        per = {(str(a), str(b)): (v['breach'].values, v['at_floor'].values)
               for (a, b), v in g.groupby(['source', 'target'])}

        def count(keys):
            b = [per[k][0] for k in keys if k in per]
            if not b:
                return np.nan
            b = np.concatenate(b)
            return b.sum() * N_CELLS / len(b)

        pt = count(base)
        boot = np.array([count(k) for k in draws])
        boot = boot[np.isfinite(boot)]
        lo, hi = np.percentile(boot, [2.5, 97.5])

        # cells sitting at or below alpha are the ones a false positive could
        # come from; 0.0228 is the one-sided 2-SE rate under the null
        at = np.concatenate([per[k][1] for k in base if k in per])
        floor = 0.0228 * at.sum() * N_CELLS / len(at)

        print('%-30s %7.0f [%6.0f, %6.0f] %8.0f' % (label, pt, lo, hi, floor))
        rows.append({'arm': arm, 'label': label, 'count': pt, 'lo': lo,
                     'hi': hi, 'floor': floor})

    pd.DataFrame(rows).to_csv('results_miracl/arm_counts.csv', index=False)
    print()
    print('  "floor" is the expected number of false detections if every cell')
    print('  at or below alpha sat exactly at alpha: 0.0228 times that many')
    print('  cells. It is an upper bound, since conformal risk control is')
    print('  conservative and most such cells sit well below alpha.')
    print('\nSaved results_miracl/arm_counts.csv')


if __name__ == '__main__':
    main()
