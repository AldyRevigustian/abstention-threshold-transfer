"""Label noise that depends on the score.

Reruns the label-noise simulation of NB14 with the same budgets, variants,
splits and seeds. Besides uniform flips, it tests three schemes with the same
mean flip rate: flips weighted by score rank, flips in the top third only, and
flips that follow the real judge's error profile.

Run:  python results_extra/a2_score_noise.py
"""
import os
import pickle
import time

import numpy as np
import pandas as pd

import common

OUT = common.OUT
NB14 = 'tydiqa/NB14_tydi_automation.ipynb'
SCHEMES = ['uniform', 'top-heavy', 'top-only', 'judge-shaped']
CORR_EPS = [0.05, 0.10, 0.20]
MULTS = [1.0, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50,
         0.45, 0.40, 0.35, 0.30]


def nb14_namespace():
    ns = {'os': os, 'pickle': pickle, 'time': time, 'np': np, 'pd': pd}
    common.nb_config(NB14, ns)
    common.nb_exec(NB14, ['#@title Code: shared machinery',
                          '#@title Code: the simulated labeller',
                          '# Cell: Load every (variant, language) pair'], ns)
    return ns


def judge_profile():
    q = pd.read_csv(os.path.join(OUT, 'a1_rate_by_quartile.csv'))
    q = q[(q.model == 'gemini-3.5-flash-lite') & (q.dataset == 'tydi') & (q.y == 0)
          & (q.quartile.astype(str) != 'all')]
    r = q.sort_values('quartile').rate.values.astype(float)
    return r / r.mean()


def flip_probs(s, neg, scheme, eps, w_judge):
    """Per-negative flip probability, mean eps over the calibration negatives."""
    m = len(neg)
    if scheme == 'uniform' or m == 0:
        return np.full(m, eps)
    sc = s[neg]
    if scheme == 'top-heavy':
        from scipy.stats import rankdata
        rk = rankdata(sc)
        return eps * rk / rk.mean()
    order = np.argsort(sc, kind='mergesort')          # ascending score
    pos = np.empty(m, int)
    pos[order] = np.arange(m)                         # 0 = lowest
    if scheme == 'top-only':
        n_top = int(np.ceil(m / 3))
        p = np.zeros(m)
        p[pos >= m - n_top] = min(1.0, eps * m / n_top)
        return p
    if scheme == 'judge-shaped':
        qt = np.minimum(4 * pos // m, 3)
        w = w_judge[qt]                     # quartiles are uneven when m is small,
        return np.minimum(1.0, eps * w / w.mean())   # so renormalise to mean eps
    raise ValueError(scheme)


def corrupt(ns, y, s, scheme, eps, rng, w_judge):
    """Optimistic flips. Consumes the generator exactly as NB14's
    corrupt_labels(y, 'optimistic', eps, rng) does."""
    if scheme == 'uniform':
        return ns['corrupt_labels'](y, 'optimistic', eps, rng), np.full((y == 0).sum(), eps)
    y2 = np.asarray(y).copy()
    neg = np.nonzero(y == 0)[0]
    p = flip_probs(s, neg, scheme, eps, w_judge)
    if eps <= 0:
        return y2, p
    u = rng.random(len(neg))
    y2[neg[u < p]] = 1
    return y2, p


def run(ns, w_judge):
    data, USABLE, AVAIL = ns['data'], ns['USABLE'], ns['AVAIL']
    crc, evaluate = ns['crc_threshold'], ns['evaluate_threshold']
    rows, corr_rows = [], []
    t0 = time.time()
    for v in USABLE:
        for lang in AVAIL:
            if (v, lang) not in data:
                continue
            s_all, y_all = data[(v, lang)]
            n_all = len(y_all)
            for alpha in ns['ALPHAS']:
                n_lab = ns['BUDGET'][alpha]
                if n_all - n_lab < ns['MIN_TEST']:
                    continue
                for scheme in SCHEMES:
                    for eps in ns['NOISE_GRID']:
                        do_corr = eps in CORR_EPS
                        risks, covs, mean_p = [], [], []
                        cr = {k: [] for k in ['mean', 'above'] + ['m%.2f' % m for m in MULTS]}
                        eta_above = []
                        rs = np.random.default_rng(ns['stream_seed'](v, lang, alpha, 'A'))
                        for _ in range(ns['N_SPLITS']):
                            p = rs.permutation(n_all)
                            cal, test = p[:n_lab], p[n_lab:]
                            y_cal, s_cal = y_all[cal], s_all[cal]
                            y_noisy, pr = corrupt(ns, y_cal, s_cal, scheme, eps, rs, w_judge)
                            if len(pr):
                                mean_p.append(pr.mean())
                            lam = crc(s_cal, y_noisy, alpha)
                            if not np.isfinite(lam):
                                risks.append(0.0); covs.append(0.0)
                            else:
                                r = evaluate(s_all[test], y_all[test], lam)
                                risks.append(r['wrong_answer_rate'])
                                covs.append(r['coverage'])
                            if not do_corr:
                                continue
                            lam_clean = crc(s_cal, y_cal, alpha)
                            neg = np.nonzero(y_cal == 0)[0]
                            above = s_cal[neg] >= lam_clean
                            ea = float(pr[above].mean()) if above.any() else float(eps)
                            eta_above.append(ea)
                            todo = {'mean': alpha * (1 - eps), 'above': alpha * (1 - ea)}
                            todo.update({'m%.2f' % m: alpha * m for m in MULTS})
                            for k, a2 in todo.items():
                                l2 = crc(s_cal, y_noisy, a2)
                                cr[k].append(0.0 if not np.isfinite(l2) else
                                             evaluate(s_all[test], y_all[test], l2)['wrong_answer_rate'])
                        risks = np.asarray(risks)
                        rows.append({'Variant': v, 'Language': lang, 'alpha': alpha,
                                     'n_labels': n_lab, 'scheme': scheme, 'error rate': eps,
                                     'realised mean flip prob': float(np.mean(mean_p)) if mean_p else np.nan,
                                     'mean risk': float(risks.mean()),
                                     'MC se': float(risks.std(ddof=1) / np.sqrt(len(risks))),
                                     'mean coverage': float(np.mean(covs))})
                        if do_corr:
                            rec = {'Variant': v, 'Language': lang, 'alpha': alpha,
                                   'scheme': scheme, 'error rate': eps,
                                   'eta0 above clean threshold': float(np.mean(eta_above))}
                            for k, vals in cr.items():
                                rec['risk ' + k] = float(np.mean(vals))
                            corr_rows.append(rec)
        print('  %s done, %.1f min' % (v, (time.time() - t0) / 60), flush=True)
    return pd.DataFrame(rows), pd.DataFrame(corr_rows)


def main():
    ns = nb14_namespace()
    w = judge_profile()
    print('judge-shaped weights by quartile:', np.round(w, 3))
    noise, corr = run(ns, w)
    noise.to_csv(os.path.join(OUT, 'a2_noise_by_cell.csv'), index=False)
    corr.to_csv(os.path.join(OUT, 'a2_correction_by_cell.csv'), index=False)

    # Sanity: the uniform scheme must be the paper's NB14 optimistic run.
    st = pd.read_csv(os.path.join(common.ROOT, 'results_tydi', 'nb14tydi_label_noise.csv'))
    st = st[st['mode'] == 'optimistic']
    m = noise[noise.scheme == 'uniform'].merge(
        st, on=['Variant', 'Language', 'alpha', 'error rate'], suffixes=('', ' stored'))
    diff = float((m['mean risk'] - m['mean risk stored']).abs().max())
    print('uniform vs nb14tydi_label_noise.csv: %d rows, max |diff| %.1e' % (len(m), diff))

    cross = ns['crossing_point']
    summ = []
    for scheme in SCHEMES:
        for alpha in ns['ALPHAS']:
            g = (noise[(noise.scheme == scheme) & (noise.alpha == alpha)]
                 .groupby('error rate').agg(risk=('mean risk', 'mean'),
                                            cvg=('mean coverage', 'mean'),
                                            fp=('realised mean flip prob', 'mean'))
                 .reset_index().sort_values('error rate'))
            r0 = float(g.risk.iloc[0])
            row = {'scheme': scheme, 'alpha': alpha, 'cells': int(
                (noise[(noise.scheme == scheme) & (noise.alpha == alpha)]['error rate'] == 0).sum()),
                'risk at 0': r0,
                'eta0 where mean risk crosses alpha': cross(g['error rate'].values, g.risk.values, alpha)}
            for e in (0.05, 0.10, 0.20, 0.30):
                gg = g[np.isclose(g['error rate'], e)]
                row['ratio at %.2f' % e] = float(gg.risk.iloc[0]) / r0
                row['realised flip prob at %.2f' % e] = float(gg.fp.iloc[0])
            summ.append(row)
    summ = pd.DataFrame(summ)
    summ.to_csv(os.path.join(OUT, 'a2_summary.csv'), index=False)

    crow = []
    for (scheme, alpha, eps), g in corr.groupby(['scheme', 'alpha', 'error rate']):
        rec = {'scheme': scheme, 'alpha': alpha, 'error rate': eps, 'cells': len(g),
               'eta0 above clean threshold': g['eta0 above clean threshold'].mean(),
               'risk uncorrected': g['risk m1.00'].mean(),
               'risk with alpha(1-eta0 mean)': g['risk mean'].mean(),
               'risk with alpha(1-eta0 above)': g['risk above'].mean()}
        rec['mean ok'] = rec['risk with alpha(1-eta0 mean)'] <= alpha
        rec['above ok'] = rec['risk with alpha(1-eta0 above)'] <= alpha
        ok = [m for m in MULTS if g['risk m%.2f' % m].mean() <= alpha]
        rec['largest multiplier meeting alpha'] = max(ok) if ok else np.nan
        rec['1 - eta0'] = 1 - eps
        rec['cells above alpha, mean corr'] = int((g['risk mean'] > alpha).sum())
        rec['cells above alpha, above corr'] = int((g['risk above'] > alpha).sum())
        crow.append(rec)
    crow = pd.DataFrame(crow)
    crow.to_csv(os.path.join(OUT, 'a2_correction_summary.csv'), index=False)
    pd.set_option('display.width', 250)
    f = lambda x: '%.4f' % x  # noqa: E731
    print(summ.to_string(index=False, float_format=f))
    print(crow.to_string(index=False, float_format=f))
    pd.DataFrame([{'check': 'uniform scheme vs nb14tydi_label_noise.csv (optimistic)',
                   'rows': len(m), 'max abs diff': diff}]).to_csv(
        os.path.join(OUT, 'a2_sanity.csv'), index=False)


if __name__ == '__main__':
    main()
