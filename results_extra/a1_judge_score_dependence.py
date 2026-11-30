"""Do the LLM judges' errors depend on the reranker score?

For the queries each judge labeled, this reports the false "answerable" rate
by score quartile, and above and below the calibrated threshold. It also fits a
logistic regression of judge errors on the score, with a language-clustered
bootstrap.

Run:  python results_extra/a1_judge_score_dependence.py
"""
import os

import numpy as np
import pandas as pd

import common

OUT = common.OUT
N_BOOT = 2000
SEED = 20261030


def collect(db):
    """One row per judged query, with the within-language standardised score
    and quartile (computed separately for each class and judge)."""
    rows, lam = [], []
    for ds in common.DATASETS:
        for lang in common.LANGUAGES:
            truth = common.load_split(ds, lang)
            c_all = np.array([v['c_q'] for v in truth.values()])
            y_all = np.array([v['y'] for v in truth.values()])
            lam_star = {a: common.crc_threshold(c_all, y_all, a) for a in common.ALPHAS}
            lam.append({'dataset': ds, 'language': lang, 'n pool': len(y_all),
                        **{'lambda* %.2f' % a: lam_star[a] for a in common.ALPHAS}})
            for model in common.MODELS:
                j = common.judged(db, model, ds, lang, truth)
                for q, v in j.items():
                    rows.append({'model': model, 'dataset': ds, 'language': lang,
                                 'qid': q, 'y': truth[q]['y'], 'verdict': v,
                                 'c_q': truth[q]['c_q'],
                                 **{'above %.2f' % a: truth[q]['c_q'] >= lam_star[a]
                                    for a in common.ALPHAS}})
    d = pd.DataFrame(rows)
    d['error'] = (d.verdict != d.y).astype(int)
    g = d.groupby(['model', 'dataset', 'language', 'y']).c_q
    d['z'] = (d.c_q - g.transform('mean')) / g.transform('std')
    # quartile by rank inside (judge, benchmark, language, class)
    r = g.rank(method='first')
    n = g.transform('size')
    d['quartile'] = np.minimum((4 * (r - 1) // n).astype(int) + 1, 4)
    return d, pd.DataFrame(lam)


def rate_row(part, **keys):
    k, n = int(part.error.sum()), len(part)
    lo, hi = common.clopper_pearson(k, n)
    return {**keys, 'n': n, 'errors': k, 'rate': k / n if n else np.nan,
            'CI lo': lo, 'CI hi': hi}


def by_quartile(d):
    out = []
    for (model, ds, y), g in d.groupby(['model', 'dataset', 'y']):
        for qt in (1, 2, 3, 4):
            out.append(rate_row(g[g.quartile == qt], model=model, dataset=ds, y=y,
                                quartile=qt))
        out.append(rate_row(g, model=model, dataset=ds, y=y, quartile='all'))
    return pd.DataFrame(out)


def by_quartile_language(d):
    out = []
    for (model, ds, y, lang), g in d.groupby(['model', 'dataset', 'y', 'language']):
        for qt in (1, 2, 3, 4):
            out.append(rate_row(g[g.quartile == qt], model=model, dataset=ds, y=y,
                                language=lang, quartile=qt))
    return pd.DataFrame(out)


def by_threshold(d):
    out = []
    for (model, ds, y), g in d.groupby(['model', 'dataset', 'y']):
        for a in common.ALPHAS:
            col = 'above %.2f' % a
            out.append(rate_row(g[g[col]], model=model, dataset=ds, y=y, alpha=a,
                                side='c_q >= lambda*'))
            out.append(rate_row(g[~g[col]], model=model, dataset=ds, y=y, alpha=a,
                                side='c_q < lambda*'))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- regression
def fit_fe_logit(err, z, groups, iters=50):
    """Unpenalised logistic regression with one intercept per group. Groups
    without variation in the outcome carry no information on the slope under
    fixed effects and are dropped. Returns the slope, or nan."""
    keep = np.zeros(len(err), bool)
    for gname in np.unique(groups):
        m = groups == gname
        if 0 < err[m].sum() < m.sum():
            keep |= m
    if keep.sum() == 0:
        return np.nan, 0
    e, x, gr = err[keep], z[keep], groups[keep]
    levels, gi = np.unique(gr, return_inverse=True)
    X = np.column_stack([x, np.eye(len(levels))[gi]])
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        eta = X @ beta
        p = 1 / (1 + np.exp(-eta))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None]) + 1e-9 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (e - p))
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return float(beta[0]), len(levels)


def regression(d, n_boot=N_BOOT, seed=SEED):
    out = []
    for (model, ds, y), g in d.groupby(['model', 'dataset', 'y']):
        langs = sorted(g.language.unique())
        by_lang = {l: g[g.language == l] for l in langs}
        err, z, grp = g.error.values, g.z.values, g.language.values
        slope, n_used = fit_fe_logit(err, z, grp)
        au = common.auroc(z[err == 1], z[err == 0])
        rng = np.random.default_rng([seed, int(ds == 'miracl'), int(y),
                                     common.MODELS.index(model)])
        bs, ba = [], []
        for _ in range(n_boot):
            pick = rng.choice(len(langs), size=len(langs), replace=True)
            parts = [by_lang[langs[i]] for i in pick]
            e = np.concatenate([p.error.values for p in parts])
            zz = np.concatenate([p.z.values for p in parts])
            gg = np.concatenate([np.full(len(p), k) for k, p in enumerate(parts)])
            s, _ = fit_fe_logit(e, zz, gg)
            bs.append(s)
            ba.append(common.auroc(zz[e == 1], zz[e == 0]))
        bs, ba = np.array(bs), np.array(ba)
        ok = np.isfinite(bs)
        out.append({'model': model, 'dataset': ds, 'y': y, 'n': len(g),
                    'errors': int(err.sum()), 'languages with variation': n_used,
                    'slope per SD': slope,
                    'slope lo': np.percentile(bs[ok], 2.5), 'slope hi': np.percentile(bs[ok], 97.5),
                    'odds ratio per SD': np.exp(slope),
                    'OR lo': np.exp(np.percentile(bs[ok], 2.5)),
                    'OR hi': np.exp(np.percentile(bs[ok], 97.5)),
                    'boot replicates used': int(ok.sum()),
                    'AUROC z (errors vs not)': au,
                    'AUROC lo': np.nanpercentile(ba, 2.5), 'AUROC hi': np.nanpercentile(ba, 97.5)})
    return pd.DataFrame(out)


def per_language_summary(d):
    """Appendix: optimistic errors per language, overall, in the top quartile,
    and above lambda*_0.10."""
    rows = []
    for (model, ds, lang), g in d[d.y == 0].groupby(['model', 'dataset', 'language']):
        q4, ab = g[g.quartile == 4], g[g['above 0.10']]
        rows.append({'model': model, 'dataset': ds, 'language': lang, 'n neg': len(g),
                     'flips': int(g.verdict.sum()), 'eta0': g.verdict.mean(),
                     'Q1-3 flips/n': '%d/%d' % (g[g.quartile < 4].verdict.sum(), (g.quartile < 4).sum()),
                     'Q4 flips/n': '%d/%d' % (q4.verdict.sum(), len(q4)),
                     'above lambda*0.10 flips/n': '%d/%d' % (ab.verdict.sum(), len(ab))})
    return pd.DataFrame(rows)


def main():
    db = common.judge_db()
    d, lam = collect(db)
    d.to_csv(os.path.join(OUT, 'a1_judged_queries.csv'), index=False)
    lam.to_csv(os.path.join(OUT, 'a1_population_thresholds.csv'), index=False)
    q = by_quartile(d)
    ql = by_quartile_language(d)
    t = by_threshold(d)
    reg = regression(d)
    q.to_csv(os.path.join(OUT, 'a1_rate_by_quartile.csv'), index=False)
    ql.to_csv(os.path.join(OUT, 'a1_rate_by_quartile_per_language.csv'), index=False)
    t.to_csv(os.path.join(OUT, 'a1_rate_by_threshold.csv'), index=False)
    reg.to_csv(os.path.join(OUT, 'a1_regression.csv'), index=False)
    per_language_summary(d).to_csv(os.path.join(OUT, 'a1_per_language_summary.csv'),
                                   index=False)
    pd.set_option('display.width', 200)
    f = lambda x: '%.3f' % x  # noqa: E731
    print(q.to_string(index=False, float_format=f))
    print(t.to_string(index=False, float_format=f))
    print(reg.to_string(index=False, float_format=f))


if __name__ == '__main__':
    main()
