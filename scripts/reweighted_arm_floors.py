"""Detection floors and two fits.

Intervals and detection floors for the two reweighted corrections, the residual
of the 1/k fit, and the certification factor averaged per language.
"""
import math

import numpy as np
import pandas as pd

LANGS = ['english', 'indonesian', 'finnish', 'swahili', 'russian', 'arabic',
         'thai', 'telugu', 'bengali', 'korean', 'japanese']
N_BOOT = 4000
SEED = 42
N_CELLS = 1980

# --------------------------------------------------------------------------------
new = pd.read_csv('results_tydi/nb15tydi_reweighted.csv')
new['breach'] = (new['mean risk'] > new['alpha'] + 2 * new['MC se']).astype(float)
new['at_floor'] = (new['mean risk'] <= new['alpha']).astype(float)

rng = np.random.default_rng(SEED)
keysets = []
for _ in range(N_BOOT):
    dr = [str(x) for x in rng.choice(LANGS, size=len(LANGS), replace=True)]
    keysets.append([(s, t) for s in dr for t in dr if s != t])
base = [(s, t) for s in LANGS for t in LANGS if s != t]

print('=' * 72)
print('  THE TWO REWEIGHTED ARMS, COUNT AND FLOOR')
print('=' * 72)
for arm in ('iw_marginal', 'iw_classcond'):
    g = new[new.arm == arm]
    per = {(str(s), str(t)): v['breach'].values
           for (s, t), v in g.groupby(['source', 'target'])}
    fl = {(str(s), str(t)): v['at_floor'].values
          for (s, t), v in g.groupby(['source', 'target'])}

    def count(keys, d):
        v = [d[k] for k in keys if k in d]
        if not v:
            return np.nan
        v = np.concatenate(v)
        return v.sum() * N_CELLS / len(v)

    pt = count(base, per)
    boot = np.array([count(k, per) for k in keysets])
    boot = boot[np.isfinite(boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    floor = 0.0228 * count(base, fl)
    print('  %-13s %4.0f [%4.0f, %4.0f]  floor %.0f'
          % (arm, pt, lo, hi, floor))

# -------------------------------------------------------------------------------
print()
print('=' * 72)
print('  1/sqrt(k) AGAINST 1/k, LARGEST RESIDUAL')
print('=' * 72)
d = pd.read_csv('results_tydi/nb12tydi_label_frontier.csv')
d = d[d.kind == 'scratch'].copy()
d['budget'] = pd.to_numeric(d.budget, errors='coerce')
BUD = [10, 25, 50, 100, 200]
worst = {}
for alpha in (0.05, 0.10, 0.20):
    ks, cov = [], []
    for b in BUD:
        k = int(math.floor((b + 1) * alpha - 1.0))
        if k < 1:
            continue
        g = d[(d.alpha == alpha) & (d.budget == b)]
        if not len(g):
            continue
        ks.append(k)
        cov.append(g['mean coverage'].mean())
    ks = np.asarray(ks, float)
    y = np.asarray(cov)
    for name, x in (('1/sqrt(k)', 1.0 / np.sqrt(ks)), ('1/k', 1.0 / ks)):
        A = np.vstack([np.ones_like(x), -x]).T
        beta, *_ = np.linalg.lstsq(A, y, rcond=None)
        res = np.abs(y - A @ beta).max()
        worst[(alpha, name)] = res
        print('  alpha %.2f  %-10s largest residual %.4f' % (alpha, name, res))
print()
print('  worst over the three levels: 1/sqrt(k) %.4f, 1/k %.4f'
      % (max(v for (a, n), v in worst.items() if n == '1/sqrt(k)'),
         max(v for (a, n), v in worst.items() if n == '1/k')))

# -------------------------------------------------------------------------------
print()
print('=' * 72)
print('  CERTIFICATION FACTOR, PER LANGUAGE VS AT THE MEAN')
print('=' * 72)
prof = pd.concat([
    pd.read_csv('results_miracl/judge_error_profile_%s.csv' % m)
    for m in ('gemini-3.5-flash-lite', 'gemini-3.1-flash-lite')])
pi = prof.groupby(['dataset', 'language'])['prevalence'].mean()
mean_pi = float(pi.mean())
at_mean = 1.0 / (1.0 - mean_pi)
per_lang = float((1.0 / (1.0 - pi)).mean())
print('  mean prevalence            : %.3f' % mean_pi)
print('  1/(1 - mean prevalence)    : %.2f   <- what the paper quotes' % at_mean)
print('  mean of 1/(1 - prevalence) : %.2f   <- the per-language average'
      % per_lang)
print('  needed at alpha 0.05: %.0f against 99 -> factor %.1f'
      % (59 * per_lang, 59 * per_lang / 99))
print('  highest single language    : %.2f (prevalence %.3f)'
      % ((1.0 / (1.0 - pi)).max(), pi.max()))
