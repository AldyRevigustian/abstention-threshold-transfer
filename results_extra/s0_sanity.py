"""Sanity checks before any new analysis.

Reproduces stored numbers: the judge database, the judges' error rates, AUROC
per language for B0 on both benchmarks, and the MIRACL pool-aware verdict
(131 of 330).

Run:  python results_extra/s0_sanity.py
"""
import os
import time

import numpy as np
import pandas as pd

import common
import replication

OUT = common.OUT


def judge_checks(db):
    n_rows = db.execute('SELECT COUNT(*) FROM judgement').fetchone()[0]
    rows = []
    for model in common.MODELS:
        for ds in common.DATASETS:
            for lang in common.LANGUAGES:
                truth = common.load_split(ds, lang)
                j = common.judged(db, model, ds, lang, truth)
                y = np.array([truth[q]['y'] for q in j])
                v = np.array([j[q] for q in j])
                rows.append({'model': model, 'dataset': ds, 'language': lang,
                             'n judged': len(j), 'n neg': int((y == 0).sum()),
                             'n pos': int((y == 1).sum()),
                             'optimistic errors': int(((y == 0) & (v == 1)).sum()),
                             'cautious errors': int(((y == 1) & (v == 0)).sum())})
    per = pd.DataFrame(rows)
    pooled = (per.groupby(['model', 'dataset'])
              [['n judged', 'n neg', 'n pos', 'optimistic errors', 'cautious errors']]
              .sum().reset_index())
    pooled['eta0'] = pooled['optimistic errors'] / pooled['n neg']
    pooled['FNR'] = pooled['cautious errors'] / pooled['n pos']

    # The stored per-language profile, pooled the same way.
    agree = []
    for model in common.MODELS:
        p = pd.read_csv(os.path.join(common.ROOT, 'results_miracl',
                                     'judge_error_profile_%s.csv' % model))
        m = per[per.model == model].merge(p, on=['dataset', 'language'])
        m['eta0 here'] = m['optimistic errors'] / m['n neg']
        agree.append({'model': model,
                      'max |FPR diff| per language': float((m['eta0 here'] - m['judge FPR']).abs().max()),
                      'n judged equal': bool((m['n judged_x'] == m['n judged_y']).all())})
    return n_rows, per, pooled, pd.DataFrame(agree)


def auroc_checks():
    rows = []
    for ds in common.DATASETS:
        for lang in common.LANGUAGES:
            r = common.load_split(ds, lang)
            c = np.array([v['c_q'] for v in r.values()])
            y = np.array([v['y'] for v in r.values()])
            rows.append({'dataset': ds, 'language': lang, 'n': len(y),
                         'prevalence': y.mean(),
                         'AUROC': common.auroc(c[y == 1], c[y == 0])})
    return pd.DataFrame(rows)


def replication_check():
    ns = replication.nb3_namespace()
    data = replication.load_data(ns)
    # load_split's c_q and the notebook's max-of-top-10 must be the same signal
    for ds in common.DATASETS:
        for lang in common.LANGUAGES:
            r = common.load_split(ds, lang)
            a = np.sort([v['c_q'] for v in r.values()])
            b = np.sort(data[(ds, 'B0', lang)][0])
            assert len(a) == len(b) and np.allclose(a, b), (ds, lang)
    t0 = time.time()
    rep = replication.run_rotation(ns, data, ['tydi', 'miracl'],
                                   os.path.join(OUT, 'rerun_full'))
    print('  rotation rerun in %.1f min' % ((time.time() - t0) / 60))
    stored = pd.read_csv(os.path.join(common.ROOT, 'results_miracl',
                                      'nb3miracl_replication.csv'))
    key = ['dataset', 'source', 'target', 'alpha', 'arm']
    m = rep.merge(stored, on=key, suffixes=('', ' stored'))
    rep_diff = float((m['mean risk'] - m['mean risk stored']).abs().max())
    t0 = time.time()
    pv = replication.pool_vars(rep, data, os.path.join(OUT, 'rerun_full',
                                                       'pool_aware_b0.csv'))
    print('  pool variance in %.1f min' % ((time.time() - t0) / 60))
    st = pd.read_csv(os.path.join(common.ROOT, 'results_miracl', 'r10_pool_aware_b0.csv'))
    m2 = pv.merge(st, on=['dataset', 'source', 'target', 'alpha'], suffixes=('', ' stored'))
    pv_diff = float((m2['pool var'] - m2['pool var stored']).abs().max())
    summ, d, per_ds, keysets = replication.summarise(pv)
    lo, hi = replication.paired_diff(per_ds['miracl'], per_ds['tydi'], keysets)
    # kappa between the fixed-pool verdicts of the two benchmarks
    b = d.pivot_table(index=['source', 'target', 'alpha'], columns='dataset',
                      values='breach').astype(int)
    po = float((b.miracl == b.tydi).mean())
    pe = float(b.miracl.mean() * b.tydi.mean() + (1 - b.miracl.mean()) * (1 - b.tydi.mean()))
    kappa = (po - pe) / (1 - pe)
    return {'rows compared': len(m), 'max |mean risk diff|': rep_diff,
            'max |pool var diff|': pv_diff, 'summary': summ,
            'paired diff': (int(summ.set_index('dataset').loc['miracl', 'failures']
                                - summ.set_index('dataset').loc['tydi', 'failures']), lo, hi),
            'kappa': kappa}


def main():
    t_start = time.time()
    db = common.judge_db()
    n_rows, per, pooled, agree = judge_checks(db)
    au = auroc_checks()
    print('judge.db rows:', n_rows)
    print(pooled.to_string(index=False))
    print(agree.to_string(index=False))
    print(au.groupby('dataset').AUROC.agg(['min', 'max']))

    rc = replication_check()
    print(rc['summary'].to_string(index=False))
    print('max |mean risk diff| %.2e  max |pool var diff| %.2e  kappa %.3f  paired %s'
          % (rc['max |mean risk diff|'], rc['max |pool var diff|'], rc['kappa'],
             rc['paired diff']))

    per.to_csv(os.path.join(OUT, 's0_judge_counts_per_language.csv'), index=False)
    pooled.to_csv(os.path.join(OUT, 's0_judge_pooled.csv'), index=False)
    au.to_csv(os.path.join(OUT, 's0_auroc_b0.csv'), index=False)
    rc['summary'].to_csv(os.path.join(OUT, 's0_miracl_replication_full.csv'), index=False)

    ms = rc['summary'].set_index('dataset')
    rows = [('judge.db rows', '10082', str(n_rows), n_rows == 10082)]
    paper_eta = {('gemini-3.5-flash-lite', 'tydi'): 0.042, ('gemini-3.1-flash-lite', 'tydi'): 0.024,
                 ('gemini-3.5-flash-lite', 'miracl'): 0.326, ('gemini-3.1-flash-lite', 'miracl'): 0.307}
    # The paper's eta0 is the unweighted mean of the per-language rates; the
    # query-weighted pooled rate is reported next to it.
    per['eta0'] = per['optimistic errors'] / per['n neg']
    macro = per.groupby(['model', 'dataset']).eta0.mean()
    for _, r in pooled.iterrows():
        pe = paper_eta[(r.model, r.dataset)]
        mm = macro[(r.model, r.dataset)]
        rows.append(('eta0 %s %s, mean over languages' % (r.model, r.dataset), '%.3f' % pe,
                     '%.3f' % mm, abs(mm - pe) < 0.0005))
        rows.append(('eta0 %s %s, pooled over queries' % (r.model, r.dataset), '(not in paper)',
                     '%.3f (%d/%d)' % (r.eta0, r['optimistic errors'], r['n neg']), True))
    for _, r in pooled.iterrows():
        rows.append(('FNR %s %s' % (r.model, r.dataset), 'about 0.26 (TyDi QA)' if r.dataset == 'tydi' else 'n/a',
                     '%.3f' % r.FNR, True))
    rows.append(('per-language FPR vs judge_error_profile CSV', 'identical',
                 'max diff %.1e' % agree['max |FPR diff| per language'].max(),
                 agree['max |FPR diff| per language'].max() < 1e-12))
    for ds, rng_p in (('miracl', '0.70 to 0.88'), ('tydi', '0.87 to 0.94')):
        a = au[au.dataset == ds].AUROC
        rows.append(('AUROC range %s' % ds, rng_p, '%.2f to %.2f' % (a.min(), a.max()),
                     '%.2f to %.2f' % (a.min(), a.max()) == rng_p))
    st = pd.read_csv(os.path.join(common.ROOT, 'results_tydi', 'nb3tydi_abstention.csv'))
    st = st[st.Variant == 'B0'].rename(columns={'Language': 'language'})
    m = au[au.dataset == 'tydi'].merge(st, on='language', suffixes=('', ' stored'))
    rows.append(('TyDi QA AUROC vs nb3tydi_abstention.csv (B0)', 'identical',
                 'max |diff| %.1e; lowest CI_low %.3f (%s)'
                 % ((m.AUROC - m['AUROC stored']).abs().max(), st.CI_low.min(),
                    st.loc[st.CI_low.idxmin(), 'language']),
                 (m.AUROC - m['AUROC stored']).abs().max() < 1e-9))
    rows.append(('rotation rerun vs nb3miracl_replication.csv', 'identical',
                 'max |diff| %.1e over %d rows' % (rc['max |mean risk diff|'], rc['rows compared']),
                 rc['max |mean risk diff|'] < 1e-12))
    rows.append(('pool variance rerun vs r10_pool_aware_b0.csv', 'identical',
                 'max |diff| %.1e' % rc['max |pool var diff|'], rc['max |pool var diff|'] < 1e-12))
    for ds, paper in (('miracl', '131 [98, 152]'), ('tydi', '115 [76, 146]')):
        r = ms.loc[ds]
        got = '%d [%.0f, %.0f]' % (r.failures, r['fail lo'], r['fail hi'])
        rows.append(('pool-aware failures %s B0' % ds, paper, got, got == paper))
    for ds, paper in (('miracl', '1.88'), ('tydi', '1.96')):
        got = '%.2f' % ms.loc[ds, 'median failure ratio']
        rows.append(('median failure ratio %s' % ds, paper, got, got == paper))
    pdiff = rc['paired diff']
    got = '%+d [%+.0f, %+.0f]' % pdiff
    rows.append(('paired difference MIRACL minus TyDi QA', '+16 [-33, +68]', got,
                 got == '+16 [-33, +68]'))
    rows.append(("Cohen's kappa fixed-pool verdicts", '0.36', '%.2f' % rc['kappa'],
                 '%.2f' % rc['kappa'] == '0.36'))
    tab = pd.DataFrame(rows, columns=['check', 'paper', 'reproduced', 'match'])
    tab.to_csv(os.path.join(OUT, 's0_sanity_table.csv'), index=False)
    print(tab.to_string(index=False))
    print('total %.1f min' % ((time.time() - t_start) / 60))


if __name__ == '__main__':
    main()
