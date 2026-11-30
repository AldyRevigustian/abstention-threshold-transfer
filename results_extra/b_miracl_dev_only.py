"""Does the reranker's exposure to MIRACL training data change the MIRACL results?

Compares train-origin and dev-origin queries per language, then reruns the B0
replication on dev queries only. Train-only and full-pool samples of the same
size serve as controls.

Run:  python results_extra/b_miracl_dev_only.py
"""
import os
import pickle
import random

import numpy as np
import pandas as pd

import common
import replication

OUT = common.OUT
NB1 = 'miracl/NB1_miracl_build.ipynb'
N_BOOT = 2000
SEEDS = [0, 1, 2, 3, 4]


def tydi_prevalence():
    ns = {'random': random, 'np': np}
    common.nb_config(NB1, ns)
    return ns['TYDI_PREVALENCE']


def loader_qids(lang):
    """Query ids in the order NB3's load_cq returns (s, y)."""
    sp = pickle.load(open(os.path.join(common.CANDIDATES,
                                       'abstention_split_miracl_%s.pkl' % lang), 'rb'))
    sc = pickle.load(open(os.path.join(common.SCORES, 'B0_miracl_%s.pkl' % lang), 'rb'))['scores']
    label = {str(e['query_id']) for g in ('answerable', 'unanswerable') for e in sp.get(g, [])}
    return [str(q) for q, pm in sc.items() if str(q) in label and pm]


def origin_arrays(ns, prov):
    out = {}
    for lang in common.LANGUAGES:
        s, y = ns['load_cq']('miracl', 'B0', lang)
        q = loader_qids(lang)
        p = prov[prov.language == lang].set_index('query_id').loc[q]
        assert np.allclose(p.c_q.values, s) and (p.y.values == y).all(), lang
        out[lang] = (s, y, p.origin.values)
    return out


def compare_origins(arr):
    rows = []
    for k, lang in enumerate(common.LANGUAGES):
        s, y, o = arr[lang]
        rng = np.random.default_rng([k, 7])
        idx = {(org, c): np.nonzero((o == org) & (y == c))[0]
               for org in ('train', 'dev') for c in (0, 1)}

        def stats_of(sel):
            out = {}
            for org in ('train', 'dev'):
                pos, neg = s[sel[(org, 1)]], s[sel[(org, 0)]]
                out[org] = (common.auroc(pos, neg), pos.mean(), neg.mean())
            return out

        base = stats_of(idx)
        bs = []
        for _ in range(N_BOOT):
            sel = {kk: rng.choice(v, size=len(v), replace=True) for kk, v in idx.items()}
            st = stats_of(sel)
            bs.append([st['dev'][i] - st['train'][i] for i in range(3)])
        bs = np.array(bs)
        n_dev = sum(len(idx[('dev', c)]) for c in (0, 1))
        small = n_dev < 300 or min(len(idx[('dev', c)]) for c in (0, 1)) < 50
        row = {'language': lang,
               'train ans': len(idx[('train', 1)]), 'train unans': len(idx[('train', 0)]),
               'dev ans': len(idx[('dev', 1)]), 'dev unans': len(idx[('dev', 0)]),
               'dev small': small}
        for i, name in enumerate(['AUROC', 'mean c_q ans', 'mean c_q unans']):
            row['%s train' % name] = base['train'][i]
            row['%s dev' % name] = base['dev'][i]
            row['%s dev-train' % name] = base['dev'][i] - base['train'][i]
            row['%s diff lo' % name], row['%s diff hi' % name] = np.percentile(bs[:, i], [2.5, 97.5])
        rows.append(row)
    return pd.DataFrame(rows)


def subsample(arr, which, prev, seed):
    """Per language: indices (loader order) of a pool at the TyDi prevalence.
    which = 'dev': all dev queries, the surplus class subsampled away.
    which = 'train' / 'mixed': the same class counts as the dev pool, drawn
    without replacement from train-origin queries / from the full pool."""
    out, sizes = {}, []
    for k, lang in enumerate(common.LANGUAGES):
        s, y, o = arr[lang]
        rng = np.random.default_rng([seed, k, 11])
        pi = prev[lang]
        a_d, u_d = int(((o == 'dev') & (y == 1)).sum()), int(((o == 'dev') & (y == 0)).sum())
        if a_d / (a_d + u_d) > pi:
            n_u, n_a = u_d, int(round(pi * u_d / (1 - pi)))
        else:
            n_a, n_u = a_d, int(round(a_d * (1 - pi) / pi))
        src = {'dev': o == 'dev', 'train': o == 'train', 'mixed': np.ones(len(y), bool)}[which]
        # Arabic train holds fewer answerable queries than the dev pool keeps,
        # so a train pool is shrunk at the same prevalence where it must be.
        have_a, have_u = int((src & (y == 1)).sum()), int((src & (y == 0)).sum())
        if n_a > have_a or n_u > have_u:
            f = min(have_a / n_a, have_u / n_u)
            n_a, n_u = int(np.floor(n_a * f)), int(np.floor(n_u * f))
        ia = rng.choice(np.nonzero(src & (y == 1))[0], size=n_a, replace=False)
        iu = rng.choice(np.nonzero(src & (y == 0))[0], size=n_u, replace=False)
        sel = np.sort(np.concatenate([ia, iu]))
        out[lang] = sel
        sizes.append({'pool': which, 'seed': seed, 'language': lang, 'n': len(sel),
                      'answerable': n_a, 'unanswerable': n_u,
                      'prevalence': n_a / len(sel), 'tydi prevalence': pi,
                      'n full pool': len(y)})
    return out, sizes


def main():
    prov = pd.read_csv(os.path.join(OUT, 'miracl_provenance.csv'))
    ns = replication.nb3_namespace()
    arr = origin_arrays(ns, prov)

    cmp_ = compare_origins(arr)
    cmp_.to_csv(os.path.join(OUT, 'b_origin_comparison.csv'), index=False)
    pd.set_option('display.width', 250)
    print(cmp_.to_string(index=False, float_format=lambda x: '%.3f' % x))

    prev = tydi_prevalence()
    summaries, sizes, cells = [], [], []
    for which in ('dev', 'train', 'mixed'):
        for seed in SEEDS:
            sel, sz = subsample(arr, which, prev, seed)
            sizes += sz
            data = {('miracl', 'B0', l): (arr[l][0][sel[l]], arr[l][1][sel[l]])
                    for l in common.LANGUAGES}
            tag = 'rerun_%s_seed%d' % (which, seed)
            rep = replication.run_rotation(ns, data, ['miracl'], os.path.join(OUT, tag))
            pv = replication.pool_vars(rep, data, os.path.join(OUT, tag, 'pool_aware_b0.csv'))
            summ, d, _, _ = replication.summarise(pv)
            summ.insert(0, 'pool', which)
            summ.insert(1, 'seed', seed)
            summaries.append(summ)
            d.insert(0, 'pool', which)
            d.insert(1, 'seed', seed)
            cells.append(d)
            print('  %s seed %d: %d failures, %d breaches' % (
                which, seed, summ.failures.iloc[0], summ.breaches.iloc[0]), flush=True)
    full = pd.read_csv(os.path.join(OUT, 's0_miracl_replication_full.csv'))
    full = full[full.dataset == 'miracl'].copy()
    full.insert(0, 'pool', 'full')
    full.insert(1, 'seed', -1)
    summ = pd.concat([full] + summaries, ignore_index=True)
    summ.to_csv(os.path.join(OUT, 'b_replication_by_pool.csv'), index=False)
    pd.DataFrame(sizes).to_csv(os.path.join(OUT, 'b_pool_sizes.csv'), index=False)
    pd.concat(cells).to_csv(os.path.join(OUT, 'b_replication_cells.csv'), index=False)
    agg = (summ.groupby('pool')
           .agg(runs=('seed', 'size'), failures_mean=('failures', 'mean'),
                failures_min=('failures', 'min'), failures_max=('failures', 'max'),
                breaches_mean=('breaches', 'mean'),
                median_ratio_mean=('median failure ratio', 'mean'))
           .reset_index())
    agg.to_csv(os.path.join(OUT, 'b_replication_summary.csv'), index=False)
    print(summ.to_string(index=False, float_format=lambda x: '%.2f' % x))
    print(agg.to_string(index=False, float_format=lambda x: '%.2f' % x))


if __name__ == '__main__':
    main()
