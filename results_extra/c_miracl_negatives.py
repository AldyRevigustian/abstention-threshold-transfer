"""What the constructed MIRACL negatives look like.

Reports the share of distractors that are judged negatives, the scores of
unanswerable queries on MIRACL and TyDi QA, and the judges' error rate by the
kind of top-scored passage. Needs miracl_provenance.csv and
a1_judged_queries.csv.

Run:  python results_extra/c_miracl_negatives.py
"""
import os

import numpy as np
import pandas as pd

import common

OUT = common.OUT
N_BOOT = 2000


def boot_diff(a, b, rng, n=N_BOOT):
    d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n)]
    return np.percentile(d, [2.5, 97.5])


def main():
    prov = pd.read_csv(os.path.join(OUT, 'miracl_provenance.csv'))
    u = prov[prov.y == 0].copy()
    u['all judged'] = u['n unjudged distractors'] == 0
    a = prov[prov.y == 1]

    # 1. distractor composition
    c1 = (u.groupby('language')
          .agg(unanswerable=('query_id', 'size'),
               judged_share=('n judged distractors', lambda x: x.mean() / 10),
               all_ten_judged=('all judged', 'mean'),
               mean_unjudged=('n unjudged distractors', 'mean'))
          .reindex(common.LANGUAGES).reset_index())
    tot = {'language': 'all', 'unanswerable': len(u),
           'judged_share': u['n judged distractors'].sum() / (10 * len(u)),
           'all_ten_judged': u['all judged'].mean(),
           'mean_unjudged': u['n unjudged distractors'].mean()}
    c1 = pd.concat([c1, pd.DataFrame([tot])], ignore_index=True)
    c1.to_csv(os.path.join(OUT, 'c1_distractor_composition.csv'), index=False)

    # 2. near-miss: c_q of unanswerable queries, MIRACL vs TyDi QA
    rows = []
    for k, lang in enumerate(common.LANGUAGES):
        t = common.load_split('tydi', lang)
        tu = np.array([v['c_q'] for v in t.values() if v['y'] == 0])
        ta = np.array([v['c_q'] for v in t.values() if v['y'] == 1])
        mu = u[u.language == lang].c_q.values
        ma = a[a.language == lang].c_q.values
        lo, hi = boot_diff(mu, tu, np.random.default_rng([k, 3]))
        rows.append({'language': lang, 'n unans miracl': len(mu), 'n unans tydi': len(tu),
                     'mean c_q unans miracl': mu.mean(), 'mean c_q unans tydi': tu.mean(),
                     'diff miracl-tydi': mu.mean() - tu.mean(), 'diff lo': lo, 'diff hi': hi,
                     'median c_q unans miracl': np.median(mu), 'median c_q unans tydi': np.median(tu),
                     'share unans c_q>=0.5 miracl': (mu >= 0.5).mean(),
                     'share unans c_q>=0.5 tydi': (tu >= 0.5).mean(),
                     'mean c_q ans miracl': ma.mean(), 'mean c_q ans tydi': ta.mean()})
    c2 = pd.DataFrame(rows)
    c2.to_csv(os.path.join(OUT, 'c2_unanswerable_scores.csv'), index=False)

    # 3. AUROC by distractor type, and the kind of passage on top
    rows = []
    for lang in common.LANGUAGES:
        ul, al = u[u.language == lang], a[a.language == lang]
        aj, un = ul[ul['all judged']], ul[~ul['all judged']]
        top_u = ul['top passage'] == 'unjudged'
        rows.append({'language': lang, 'n ans': len(al),
                     'n unans all judged': len(aj), 'n unans with unjudged': len(un),
                     'AUROC all unans': common.auroc(al.c_q, ul.c_q),
                     'AUROC unans all judged': common.auroc(al.c_q, aj.c_q) if len(aj) >= 20 else np.nan,
                     'AUROC unans with unjudged': common.auroc(al.c_q, un.c_q) if len(un) >= 20 else np.nan,
                     'mean c_q unans all judged': aj.c_q.mean(),
                     'mean c_q unans with unjudged': un.c_q.mean(),
                     'share unans with unjudged where top is unjudged':
                         top_u[~ul['all judged']].mean() if len(un) else np.nan,
                     'mean unjudged share among their distractors':
                         (un['n unjudged distractors'] / 10).mean() if len(un) else np.nan})
    c3 = pd.DataFrame(rows)
    c3.to_csv(os.path.join(OUT, 'c3_auroc_by_distractor_type.csv'), index=False)

    # 4. judges on MIRACL by the provenance of the top passage
    j = pd.read_csv(os.path.join(OUT, 'a1_judged_queries.csv'))
    j = j[(j.dataset == 'miracl') & (j.y == 0)].merge(
        prov[['language', 'query_id', 'top passage', 'n unjudged distractors']],
        left_on=['language', 'qid'], right_on=['language', 'query_id'])
    rows = []
    for model, g in j.groupby('model'):
        for top in ('judged', 'unjudged'):
            for qset, h in (('all', g), ('top score quartile', g[g.quartile == 4])):
                part = h[h['top passage'] == top]
                k, n = int(part.verdict.sum()), len(part)
                lo, hi = common.clopper_pearson(k, n)
                rows.append({'model': model, 'top passage': top, 'queries': qset,
                             'n': n, 'judged answerable': k, 'eta0': k / n if n else np.nan,
                             'CI lo': lo, 'CI hi': hi})
    c4 = pd.DataFrame(rows)
    c4.to_csv(os.path.join(OUT, 'c4_judge_by_top_passage.csv'), index=False)

    pd.set_option('display.width', 250)
    f = lambda x: '%.3f' % x  # noqa: E731
    for t in (c1, c2, c3, c4):
        print(t.to_string(index=False, float_format=f))
        print()


if __name__ == '__main__':
    main()
