"""Checks on stored data.

How often an answerable query's top passage is not the gold one, judge error
rates against a top-1 label, the make-up of the English-source grid, verdict
agreement between runs, and the unrounded recovery ratios.
"""
import pickle
import sqlite3

import numpy as np
import pandas as pd

LANGS = ['english', 'indonesian', 'finnish', 'swahili', 'russian', 'arabic',
         'thai', 'telugu', 'bengali', 'korean', 'japanese']


def load(p):
    return pickle.load(open(p, 'rb'))


def breach(d):
    return (d['mean risk'] > d['alpha'] + 2 * d['MC se']).astype(int)


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe), po


print('=' * 74)
print('  TOP-1 PASSAGE IS NOT GOLD, ANSWERABLE QUERIES, B0')
print('=' * 74)
top1 = {}
for ds in ('tydi', 'miracl'):
    for l in LANGS:
        try:
            sp = load('candidates/abstention_split_%s_%s.pkl' % (ds, l))
            sc = load('scores/scores/B0_%s_%s.pkl' % (ds, l))['scores']
        except FileNotFoundError:
            continue
        miss = tot = 0
        for e in sp['answerable']:
            q = str(e['query_id'])
            if q not in sc or not sc[q]:
                continue
            best = max(sc[q], key=sc[q].get)
            idx = int(best.rsplit('_p', 1)[1])
            gold = e.get('is_selected') or []
            tot += 1
            miss += int(idx >= len(gold) or gold[idx] != 1)
            top1[(ds, q)] = int(idx < len(gold) and gold[idx] == 1)
        if tot:
            print('  %-7s %-11s answerable %5d  top-1 not gold %5.1f%%'
                  % (ds, l, tot, 100.0 * miss / tot))

print()
print('  judge error rates against the set label y and against a top-1 label')
db = sqlite3.connect('judgements/judge.db')
cols = [r[1] for r in db.execute('PRAGMA table_info(judgement)')]
print('  judgement columns:', cols)

print()
print('=' * 74)
print('  MIRACL CONSTANT SHRINKAGE COVERAGE')
print('=' * 74)
m = pd.read_csv('results_miracl/nb3miracl_replication.csv')
print('  columns:', list(m.columns))
print('  arms:', sorted(m['arm'].astype(str).unique()) if 'arm' in m else '')

print()
print('=' * 74)
print('  THE ENGLISH-SOURCE GRID')
print('=' * 74)
for f in ('nb5tydi_alignment_arms.csv', 'nb9tydi_residual_arms.csv',
          'nb6tydi_prevalence_arms.csv'):
    d = pd.read_csv('results_tydi/' + f)
    print('  %-28s variants %s  languages %d  alphas %s  rows/arm %d'
          % (f, sorted(d.Variant.unique()), d.Language.nunique(),
             sorted(d.alpha.unique()), len(d) // d.Arm.nunique()))

print()
print('=' * 74)
print('  SAME BENCHMARK, DIFFERENT RUNS, FROZEN VERDICTS PER CELL')
print('=' * 74)
key = ['Variant', 'source', 'target', 'alpha']
runs = {
    'A': pd.read_csv('results_tydi/nb10tydi_constant_frontier.csv'),
    'B': pd.read_csv('results_tydi/nb11tydi_invariance_arms.csv'),
    'C': pd.read_csv('results_tydi/nb13tydi_guaranteed_rotation.csv'),
    'D': pd.read_csv('results_tydi/nb12tydi_label_frontier.csv'),
}
fro = {}
for k, d in runs.items():
    g = d[d.arm == 'const_1.0'].copy()
    g['b'] = breach(g)
    fro[k] = g.set_index(key)['b']
for a, b in (('A', 'B'), ('B', 'C'), ('B', 'D'), ('C', 'D'), ('A', 'D')):
    idx = fro[a].index.intersection(fro[b].index)
    kap, po = kappa(fro[a].loc[idx], fro[b].loc[idx])
    print('  %s vs %s  cells %4d  agreement %.3f  kappa %.3f'
          % (a, b, len(idx), po, kap))
gB0 = {k: v[v.index.get_level_values('Variant') == 'B0'] for k, v in fro.items()}
for a, b in (('B', 'C'), ('B', 'D'), ('C', 'D')):
    idx = gB0[a].index.intersection(gB0[b].index)
    kap, po = kappa(gB0[a].loc[idx], gB0[b].loc[idx])
    print('  B0 only %s vs %s  cells %3d  agreement %.3f  kappa %.3f'
          % (a, b, len(idx), po, kap))

print()
print('=' * 74)
print('  RECOVERY RATIOS, UNROUNDED')
print('=' * 74)
d = pd.read_csv('results_tydi/nb12tydi_label_frontier.csv')
d['budget'] = pd.to_numeric(d.budget, errors='coerce')
for a in (0.05, 0.10, 0.20):
    fz = d[(d.arm == 'const_1.0') & (d.alpha == a)]['mean coverage'].mean()
    parts = ['frozen %.4f' % fz]
    for b in (25, 50, 100, 200):
        g = d[(d.kind == 'scratch') & (d.alpha == a) & (d.budget == b)]
        if len(g):
            parts.append('n=%d %.4f (%.2f%%)'
                         % (b, g['mean coverage'].mean(),
                            100 * g['mean coverage'].mean() / fz))
    print('  alpha %.2f  ' % a + '  '.join(parts))

print()
print('=' * 74)
print('  JUDGE CELLS BY (ALPHA, n)')
print('=' * 74)
frames = []
for mdl in ('gemini-3.5-flash-lite', 'gemini-3.1-flash-lite'):
    e = pd.read_csv('results_miracl/judge_end_to_end_%s.csv' % mdl)
    p = pd.read_csv('results_miracl/judge_error_profile_%s.csv' % mdl)
    e = e[e.labels == 'judge'].merge(
        p[['dataset', 'language', 'judge FPR']], on=['dataset', 'language'])
    e['model'] = mdl
    frames.append(e)
j = pd.concat(frames)
j['cleared'] = j['judge FPR'] < j['alpha']
j['k'] = np.floor((j.n_cal + 1) * j.alpha - 1).astype(int)
j['tight'] = ((j.k + 1) / (j.n_cal + 1)).round(4) == j.alpha.round(4)
print(j.groupby(['alpha', 'n_cal', 'k', 'tight'])
       .apply(lambda g: pd.Series({
           'cells': len(g), 'cleared': int(g.cleared.sum()),
           'cleared_breach': int((g.cleared & g.breach).sum()),
           'rejected_breach': int((~g.cleared & g.breach).sum())}))
       .to_string())
