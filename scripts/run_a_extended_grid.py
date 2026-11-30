"""Extends run A's constant-alpha grid above c = 1.

Two rows of Table I have coverage above the top of the original grid, so the
frontier there was clamped. The extra multipliers use NB10's protocol and seeds,
so every split matches the original run.

Run:  python scripts/run_a_extended_grid.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from iw_conformal import load_cq, crc_threshold, prior_mixture  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'results_tydi', 'run_a_extended_grid.csv')

VARIANTS = ['B0', 'B1', 'B-sm', 'M-0.1', 'M-0.2', 'M-0.5']
LANGUAGES = ['english', 'indonesian', 'finnish', 'swahili', 'russian', 'arabic',
             'thai', 'telugu', 'bengali', 'korean', 'japanese']
ALPHAS = [0.05, 0.10, 0.20]
SPLIT_SEED = 42
CAL_FRACTION = 0.5
N_SPLITS = 100
N_UNLABELLED = 500
EXT_GRID = [1.0, 1.05, 1.1, 1.25, 1.5]


def adjusted_alpha(alpha, pi_src, pi_tgt):
    return float(np.clip(alpha * (1.0 - pi_src) / max(1e-9, 1.0 - pi_tgt),
                         1e-6, 1.0))


def main():
    data = {}
    for v in VARIANTS:
        for l in LANGUAGES:
            d = load_cq(v, l)
            if d is not None:
                data[(v, l)] = d
    print('loaded %d (variant, language) pairs' % len(data))

    rows = []
    for v in VARIANTS:
        for src in LANGUAGES:
            for tgt in LANGUAGES:
                if src == tgt or (v, src) not in data or (v, tgt) not in data:
                    continue
                s_s, y_s = data[(v, src)]
                s_t, y_t = data[(v, tgt)]
                n_s, n_t = len(y_s), len(y_t)
                n_s_cal = int(CAL_FRACTION * n_s)
                pi_t_full = float(y_t.mean())
                n_unlab = min(N_UNLABELLED, n_t // 3)
                for alpha in ALPHAS:
                    acc = {'const_%g' % c: ([], []) for c in EXT_GRID}
                    acc['prev_mixture'] = ([], [])
                    acc['prev_oracle'] = ([], [])
                    rs = np.random.default_rng(SPLIT_SEED)
                    for _ in range(N_SPLITS):
                        ps = rs.permutation(n_s)[:n_s_cal]
                        pt = rs.permutation(n_t)
                        unlab, test = pt[:n_unlab], pt[n_unlab:]
                        sc, yc = s_s[ps], y_s[ps]
                        st, yt = s_t[test], y_t[test]
                        for c in EXT_GRID:
                            lam = crc_threshold(sc, yc, min(c * alpha, 1.0))
                            ans = st >= lam
                            acc['const_%g' % c][0].append(
                                float(np.mean(ans & (yt == 0))))
                            acc['const_%g' % c][1].append(float(np.mean(ans)))
                        pi_hat = prior_mixture(sc[yc == 1], sc[yc == 0],
                                               s_t[unlab])
                        for tag, pi_use in (('prev_mixture', pi_hat),
                                            ('prev_oracle', pi_t_full)):
                            lam = crc_threshold(sc, yc, adjusted_alpha(
                                alpha, float(yc.mean()), pi_use))
                            ans = st >= lam
                            acc[tag][0].append(float(np.mean(ans & (yt == 0))))
                            acc[tag][1].append(float(np.mean(ans)))
                    for arm, (risks, covs) in acc.items():
                        r = np.asarray(risks)
                        rows.append({
                            'Variant': v, 'source': src, 'target': tgt,
                            'alpha': alpha, 'arm': arm,
                            'mean risk': float(r.mean()),
                            'MC se': float(r.std(ddof=1) / np.sqrt(len(r))),
                            'mean coverage': float(np.mean(covs))})
        print('  %s done' % v)

    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    df['breach'] = df['mean risk'] > df['alpha'] + 2 * df['MC se']
    print()
    for arm, g in df.groupby('arm'):
        print('%-14s breaches %4d / %4d  coverage %.4f'
              % (arm, g.breach.sum(), len(g), g['mean coverage'].mean()))
    print('\nHarness: const_1 must be 944, prev_mixture 967, prev_oracle 968.')
    print('Saved %s' % os.path.relpath(OUT, ROOT))


if __name__ == '__main__':
    main()
