# -*- coding: utf-8 -*-
"""Clustered bootstrap for the breach counts.

The 1980 cells are not independent: each language appears in twenty ordered
pairs. Two schemes are compared: resampling pairs and resampling languages.

Run:  python scripts/bootstrap_breaches.py
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB12 = os.path.join(ROOT, 'results_tydi', 'nb12tydi_label_frontier.csv')
NB3 = os.path.join(ROOT, 'results_miracl', 'nb3miracl_replication.csv')
OUT_DIR = os.path.join(ROOT, 'results_miracl')
OUT_CSV = os.path.join(OUT_DIR, 'bootstrap_breaches.csv')

LANGS = ['english', 'indonesian', 'finnish', 'swahili', 'russian', 'arabic',
         'thai', 'telugu', 'bengali', 'korean', 'japanese']
N_BOOT = 4000
SEED = 42


def breach_table(df):
    """(source, target) -> breach indicator array, one entry per cell."""
    d = df.assign(v=df.guarantee.eq('VIOLATED').astype(float))
    return {k: g.v.values for k, g in d.groupby(['source', 'target'])}


def rate(cells, keys):
    vals = [cells[k] for k in keys if k in cells]
    if not vals:
        return np.nan
    return float(np.concatenate(vals).mean())


def boot_pair(cells, rng, n=N_BOOT):
    keys = sorted(cells)
    idx = np.arange(len(keys))
    out = np.empty(n)
    for b in range(n):
        pick = rng.choice(idx, size=len(keys), replace=True)
        out[b] = rate(cells, [keys[i] for i in pick])
    return out


def boot_language(cells, rng, n=N_BOOT):
    """Vertex bootstrap: resample languages, keep every ordered pair between the
    drawn copies. A language drawn twice contributes its pairs twice, which is
    what carries the dependence induced by a shared calibration language."""
    out = np.empty(n)
    for b in range(n):
        drawn = rng.choice(LANGS, size=len(LANGS), replace=True)
        keys = [(s, t) for s in drawn for t in drawn if s != t]
        out[b] = rate(cells, keys)
    return out


def ci(samples, lo=2.5, hi=97.5):
    return float(np.percentile(samples, lo)), float(np.percentile(samples, hi))


def describe(name, cells, n_cells, rng, rows):
    point = rate(cells, sorted(cells))
    bp = boot_pair(cells, rng)
    bl = boot_language(cells, rng)
    p_lo, p_hi = ci(bp)
    l_lo, l_hi = ci(bl)
    rows.append({'quantity': name, 'cells': n_cells,
                 'point rate': point, 'point count': point * n_cells,
                 'pair lo': p_lo, 'pair hi': p_hi,
                 'pair width (counts)': (p_hi - p_lo) * n_cells,
                 'lang lo': l_lo, 'lang hi': l_hi,
                 'lang width (counts)': (l_hi - l_lo) * n_cells})
    print('%-34s %6.1f   [%5.1f, %5.1f]   [%5.1f, %5.1f]'
          % (name, point * n_cells, p_lo * n_cells, p_hi * n_cells,
             l_lo * n_cells, l_hi * n_cells))


def diff_ci(cells_a, cells_b, n_cells, rng, n=N_BOOT):
    """Paired language bootstrap on the difference between two arms measured on
    the same cells, so the languages drawn are shared between the two."""
    out = np.empty(n)
    for b in range(n):
        drawn = rng.choice(LANGS, size=len(LANGS), replace=True)
        keys = [(s, t) for s in drawn for t in drawn if s != t]
        out[b] = rate(cells_a, keys) - rate(cells_b, keys)
    lo, hi = ci(out)
    return out.mean() * n_cells, lo * n_cells, hi * n_cells


def main():
    rng = np.random.default_rng(SEED)
    rows = []

    print('=' * 78)
    print('  BREACH COUNTS WITH CLUSTERED 95% INTERVALS')
    print('=' * 78)
    print('%-34s %6s   %-16s %-16s' % ('', 'point', 'pair bootstrap',
                                       'language bootstrap'))

    nb12 = pd.read_csv(NB12)
    frozen12 = nb12[nb12.arm == 'const_1.0']
    describe('TyDi frozen, 6 variants (of 1980)', breach_table(frozen12),
             len(frozen12), rng, rows)

    nb3 = pd.read_csv(NB3)
    t_frozen = nb3[(nb3.dataset == 'tydi') & (nb3.arm == 'const_1.0')]
    m_frozen = nb3[(nb3.dataset == 'miracl') & (nb3.arm == 'const_1.0')]
    ct, cm = breach_table(t_frozen), breach_table(m_frozen)
    describe('TyDi frozen, B0 only (of 330)', ct, len(t_frozen), rng, rows)
    describe('MIRACL frozen, B0 only (of 330)', cm, len(m_frozen), rng, rows)

    t_corr = breach_table(nb3[(nb3.dataset == 'tydi') & (nb3.arm == 'corrected_0')])
    m_corr = breach_table(nb3[(nb3.dataset == 'miracl') & (nb3.arm == 'corrected_0')])
    describe('TyDi prevalence correction', t_corr, len(t_frozen), rng, rows)
    describe('MIRACL prevalence correction', m_corr, len(m_frozen), rng, rows)

    # budget is read back as a float, so compare numerically: a string test
    # lets budget 0, which is the frozen threshold under another name, survive.
    budget = pd.to_numeric(nb3.budget, errors='coerce')
    for ds, tag in (('tydi', 'TyDi'), ('miracl', 'MIRACL')):
        sc = nb3[(nb3.dataset == ds) & (nb3.kind == 'scratch') & (budget >= 10)]
        describe('%s labelled budget n>=10' % tag, breach_table(sc), len(sc),
                 rng, rows)

    print()
    print('=' * 78)
    print('  DIFFERENCES THE ARGUMENT RESTS ON (language bootstrap, paired)')
    print('=' * 78)
    diffs = []
    for name, a, b, n in [
            ('MIRACL minus TyDi, frozen', cm, ct, 330),
            ('TyDi: correction minus frozen', t_corr, ct, 330),
            ('MIRACL: correction minus frozen', m_corr, cm, 330)]:
        m, lo, hi = diff_ci(a, b, n, rng)
        verdict = 'includes zero' if lo <= 0 <= hi else 'excludes zero'
        diffs.append({'comparison': name, 'mean diff (counts)': m,
                      'lo': lo, 'hi': hi, 'verdict': verdict})
        print('%-34s %+6.1f   [%+6.1f, %+6.1f]   %s' % (name, m, lo, hi, verdict))

    os.makedirs(OUT_DIR, exist_ok=True)
    pd.concat([pd.DataFrame(rows), pd.DataFrame(diffs)],
              axis=0, ignore_index=True).to_csv(OUT_CSV, index=False)
    print('\nSaved %s' % os.path.relpath(OUT_CSV, ROOT))


if __name__ == '__main__':
    main()
