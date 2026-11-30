"""Judge error rates and two grid checks.

Judge error rates against the set label and against a top-1 label, MIRACL
frontier coverage on the B0 grid, and the English-source corrections recounted
on the six variants of the paper (B2 equals B1 and is left out).
"""
import pickle
import sqlite3

import numpy as np
import pandas as pd

LANGS = ['english', 'indonesian', 'finnish', 'swahili', 'russian', 'arabic',
         'thai', 'telugu', 'bengali', 'korean', 'japanese']
SEED_ROWS = {}


def load(p):
    return pickle.load(open(p, 'rb'))


def breach(d):
    return (d['mean risk'] > d['alpha'] + 2 * d['MC se']).astype(int)


print('=' * 74)
print('  JUDGE ERROR RATES, SET LABEL VS TOP-1 LABEL')
print('=' * 74)
db = sqlite3.connect('judgements/judge.db')
out = []
for mdl in ('gemini-3.5-flash-lite', 'gemini-3.1-flash-lite'):
    for ds in ('tydi', 'miracl'):
        fpr_l, fnr_y_l, fnr_t_l = [], [], []
        for l in LANGS:
            sp = load('candidates/abstention_split_%s_%s.pkl' % (ds, l))
            sc = load('scores/scores/B0_%s_%s.pkl' % (ds, l))['scores']
            truth = {}
            for y, grp in ((1, 'answerable'), (0, 'unanswerable')):
                for e in sp[grp]:
                    q = str(e['query_id'])
                    if q not in sc or not sc[q]:
                        continue
                    best = max(sc[q], key=sc[q].get)
                    idx = int(best.rsplit('_p', 1)[1])
                    gold = e.get('is_selected') or []
                    t1 = int(y == 1 and idx < len(gold) and gold[idx] == 1)
                    truth[q] = (y, t1)
            v = dict(db.execute('SELECT qid, verdict FROM judgement WHERE '
                                'model=? AND dataset=? AND lang=?',
                                (mdl, ds, l)).fetchall())
            rows = [(truth[q][0], truth[q][1], int(x))
                    for q, x in v.items() if q in truth and x in (0, 1)]
            if not rows:
                continue
            a = np.array(rows)
            y, t, j = a[:, 0], a[:, 1], a[:, 2]
            fpr_l.append(j[y == 0].mean())
            fnr_y_l.append(1 - j[y == 1].mean())
            fnr_t_l.append(1 - j[t == 1].mean())
        print('  %-22s %-7s FPR %.3f   FNR vs y %.3f   FNR vs top-1 %.3f'
              % (mdl, ds, np.mean(fpr_l), np.mean(fnr_y_l), np.mean(fnr_t_l)))

print()
print('=' * 74)
print('  MIRACL CONSTANT SHRINKAGE (B0 grid, 330 cells)')
print('=' * 74)
m = pd.read_csv('results_miracl/nb3miracl_replication.csv')
m = m[m.dataset == 'miracl'].copy()
m['b'] = breach(m)
t = pd.read_csv('results_tydi/nb12tydi_label_frontier.csv')
t['b'] = breach(t)
t0 = t[t.Variant == 'B0']
for arm in ('const_1.0', 'const_0.5', 'const_0.25', 'const_0.1'):
    g = m[m.arm == arm]
    h = t0[t0.arm == arm]
    ha = t[t.arm == arm]
    print('  %-11s MIRACL B0 cov %.3f breaches %3d/%d | TyDi B0 cov %.3f '
          'breaches %3d | TyDi six-variant cov %.3f'
          % (arm, g['mean coverage'].mean(), g.b.sum(), len(g),
             h['mean coverage'].mean(), h.b.sum(),
             ha['mean coverage'].mean()))
for arm in sorted(m.arm.astype(str).unique()):
    if arm.startswith('corrected') or arm.startswith('scratch'):
        g = m[m.arm == arm]
        print('  %-11s MIRACL cov %.3f breaches %3d/%d'
              % (arm, g['mean coverage'].mean(), g.b.sum(), len(g)))

print()
print('=' * 74)
print('  ENGLISH-SOURCE ARMS ON THE SIX VARIANTS (B2 DROPPED)')
print('=' * 74)
for f, arms in (('nb5tydi_alignment_arms.csv', ['frozen', 'moment', 'quantile']),
                ('nb9tydi_residual_arms.csv', ['frozen', 'weighted',
                                               'weighted_prev']),
                ('nb6tydi_prevalence_arms.csv', ['frozen', 'prev_bbse'])):
    d = pd.read_csv('results_tydi/' + f)
    d = d[d.Variant != 'B2']
    d['b'] = breach(d)
    for a in arms:
        g = d[d.Arm == a]
        print('  %-28s %-14s breaches %3d / %3d  coverage %.3f'
              % (f, a, g.b.sum(), len(g), g['mean coverage'].mean()))
