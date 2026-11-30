"""Importance-weighted conformal risk control on stored scores.

Two label-free corrections: reweighting the source sample by the target/source
score ratio, and reweighting the negative class only.

Run:  python scripts/iw_conformal.py [--variants B0]
"""
import argparse
import os
import pickle

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAND = os.path.join(ROOT, 'candidates')
SCORES = os.path.join(ROOT, 'scores', 'scores')
OUT = os.path.join(ROOT, 'results_tydi', 'nb15tydi_reweighted.csv')

VARIANTS = ['B0', 'B1', 'B-sm', 'M-0.1', 'M-0.2', 'M-0.5']
LANGUAGES = ['english', 'indonesian', 'finnish', 'swahili', 'russian', 'arabic',
             'thai', 'telugu', 'bengali', 'korean', 'japanese']
ALPHAS = [0.05, 0.10, 0.20]
SPLIT_SEED = 42
CAL_FRACTION = 0.5
N_SPLITS = 60
N_UNLABELLED = 500
MIN_TEST = 50

N_BINS = 40
W_CLIP = 20.0
EPS = 1e-9


def load_cq(variant, lang):
    sp = os.path.join(CAND, 'abstention_split_tydi_%s.pkl' % lang)
    path = os.path.join(SCORES, '%s_tydi_%s.pkl' % (variant, lang))
    if not (os.path.exists(sp) and os.path.exists(path)):
        return None
    scores = pickle.load(open(path, 'rb'))['scores']
    split = pickle.load(open(sp, 'rb'))
    label = {}
    for e in split.get('answerable', []):
        label[str(e['query_id'])] = 1
    for e in split.get('unanswerable', []):
        label[str(e['query_id'])] = 0
    s, y = [], []
    for qid, pmap in scores.items():
        qid = str(qid)
        if qid not in label or not pmap:
            continue
        s.append(max(sorted(pmap.values(), reverse=True)[:10]))
        y.append(label[qid])
    return np.asarray(s, dtype=np.float64), np.asarray(y)


def stream_seed(v, lang, alpha, side):
    vi, li, ai = VARIANTS.index(v), LANGUAGES.index(lang), ALPHAS.index(alpha)
    return SPLIT_SEED + 1 + ((((vi * 100 + li) * 10 + ai) * 2)
                             + (0 if side == 'src' else 1))


def crc_threshold(s_cal, y_cal, alpha, w=None, B=1.0):
    """Smallest lambda with (n*R_hat_w(lambda) + B)/(n+1) <= alpha.

    With w=None this is the unweighted rule of the other notebooks. With weights
    the empirical risk is self-normalised, so the estimator stays a probability
    and the same (n+1) finite-sample correction applies.
    """
    s_cal = np.asarray(s_cal, dtype=np.float64)
    n = len(s_cal)
    if n == 0 or alpha <= 0:
        return float('inf')
    bound = ((n + 1) * alpha - B) / n
    if bound < 0:
        return float('inf')
    ww = np.ones(n) if w is None else np.asarray(w, dtype=np.float64)
    order = np.argsort(s_cal, kind='mergesort')
    s_sorted = s_cal[order]
    bad = ((y_cal[order] == 0) * ww[order]).astype(np.float64)
    total = ww.sum()
    if total <= 0:
        return float('inf')
    suffix = np.concatenate([np.cumsum(bad[::-1])[::-1], [0.0]])
    uniq = np.unique(s_sorted)
    idx = np.searchsorted(s_sorted, uniq, side='left')
    ok = np.nonzero(suffix[idx] / total <= bound)[0]
    return float(uniq[ok[0]]) if len(ok) else float('inf')


def hist_density(x, edges):
    h, _ = np.histogram(x, bins=edges)
    h = h.astype(np.float64) + 0.5          # Laplace smoothing
    return h / h.sum()


def prior_mixture(s_pos, s_neg, s_unlab, n_grid=200):
    """Least-squares CDF mixture matching, as in the prevalence arm."""
    lo = min(s_pos.min(), s_neg.min(), s_unlab.min())
    hi = max(s_pos.max(), s_neg.max(), s_unlab.max())
    grid = np.linspace(lo, hi, n_grid)
    F1 = np.searchsorted(np.sort(s_pos), grid, side='right') / len(s_pos)
    F0 = np.searchsorted(np.sort(s_neg), grid, side='right') / len(s_neg)
    FT = np.searchsorted(np.sort(s_unlab), grid, side='right') / len(s_unlab)
    den = float(np.sum((F1 - F0) ** 2))
    if den <= 1e-12:
        return 0.5
    return float(np.clip(np.sum((FT - F0) * (F1 - F0)) / den, 0.0, 1.0))


def weights_for(s_cal, y_cal, s_unlab, mode, pi_true=None):
    """Label-free importance weights for the source calibration points."""
    pooled = np.concatenate([s_cal, s_unlab])
    edges = np.linspace(pooled.min(), pooled.max(), N_BINS + 1)
    edges[-1] += 1e-9
    b_cal = np.clip(np.digitize(s_cal, edges) - 1, 0, N_BINS - 1)

    f_src = hist_density(s_cal, edges)
    f_tgt = hist_density(s_unlab, edges)

    if mode == 'marginal':
        ratio = f_tgt / np.maximum(f_src, EPS)
    else:
        pos, neg = s_cal[y_cal == 1], s_cal[y_cal == 0]
        if len(pos) < 5 or len(neg) < 5:
            return None
        pi = prior_mixture(pos, neg, s_unlab) if pi_true is None else pi_true
        if pi >= 0.999:
            return None
        f1 = hist_density(pos, edges)
        f0_src = hist_density(neg, edges)
        f0_tgt = np.maximum(f_tgt - pi * f1, 0.0)
        tot = f0_tgt.sum()
        if tot <= EPS:
            return None
        f0_tgt = f0_tgt / tot
        ratio = f0_tgt / np.maximum(f0_src, EPS)
        if mode == 'classcond_prior':
            pi_s = float(np.mean(y_cal))
            if not (0.0 < pi_s < 1.0):
                return None
            r0 = np.clip(ratio[b_cal], 1.0 / W_CLIP, W_CLIP)
            w = np.where(y_cal == 0, (1.0 - pi) / (1.0 - pi_s) * r0,
                         pi / pi_s)
            return w * (len(w) / w.sum())

    w = np.clip(ratio[b_cal], 1.0 / W_CLIP, W_CLIP)
    return w * (len(w) / w.sum())


def main():
    global N_BINS, W_CLIP
    ap = argparse.ArgumentParser()
    ap.add_argument('--variants', default=','.join(VARIANTS))
    ap.add_argument('--bins', type=int, default=N_BINS)
    ap.add_argument('--clip', type=float, default=W_CLIP)
    ap.add_argument('--out', default=OUT)
    args = ap.parse_args()
    N_BINS, W_CLIP = args.bins, args.clip
    out_path = args.out
    print('bins %d, clip %g -> %s' % (N_BINS, W_CLIP, out_path))
    use = [v.strip() for v in args.variants.split(',') if v.strip()]

    data = {}
    for v in use:
        for l in LANGUAGES:
            d = load_cq(v, l)
            if d is not None:
                data[(v, l)] = d
    print('loaded %d (variant, language) pairs' % len(data))
    if not data:
        raise SystemExit('no scores found under %s' % SCORES)

    src_cache, tgt_cache = {}, {}
    for (v, l) in data:
        n = len(data[(v, l)][1])
        for a in ALPHAS:
            rs = np.random.default_rng(stream_seed(v, l, a, 'src'))
            src_cache[(v, l, a)] = [rs.permutation(n)[:int(CAL_FRACTION * n)]
                                    for _ in range(N_SPLITS)]
            rt = np.random.default_rng(stream_seed(v, l, a, 'tgt'))
            tgt_cache[(v, l, a)] = [rt.permutation(n) for _ in range(N_SPLITS)]

    rows = []
    for v in use:
        for src in LANGUAGES:
            if (v, src) not in data:
                continue
            s_s, y_s = data[(v, src)]
            for tgt in LANGUAGES:
                if tgt == src or (v, tgt) not in data:
                    continue
                s_t, y_t = data[(v, tgt)]
                n_unlab = min(N_UNLABELLED, len(y_t) // 3)
                if (len(y_t) - n_unlab) < MIN_TEST:
                    continue
                for a in ALPHAS:
                    acc = {k: ([], []) for k in
                           ('const_1.0', 'iw_marginal', 'iw_classcond',
                            'iw_classcond_oracle', 'const_1.05', 'const_1.1',
                            'const_1.25', 'iw_prior', 'iw_prior_oracle')}
                    for i in range(N_SPLITS):
                        ps = src_cache[(v, src, a)][i]
                        pt = tgt_cache[(v, tgt, a)][i]
                        sc, yc = s_s[ps], y_s[ps]
                        unlab, rest = pt[:n_unlab], pt[n_unlab:]
                        su = s_t[unlab]

                        lam = crc_threshold(sc, yc, a)
                        ans = s_t[rest] >= lam
                        acc['const_1.0'][0].append(
                            float(np.mean(ans & (y_t[rest] == 0))))
                        acc['const_1.0'][1].append(float(np.mean(ans)))
                        for c_up in (1.05, 1.1, 1.25):
                            lu = crc_threshold(sc, yc, c_up * a)
                            au = s_t[rest] >= lu
                            acc['const_%g' % c_up][0].append(
                                float(np.mean(au & (y_t[rest] == 0))))
                            acc['const_%g' % c_up][1].append(float(np.mean(au)))

                        for mode, name, pt_ in (
                                ('marginal', 'iw_marginal', None),
                                ('classcond', 'iw_classcond', None),
                                ('classcond', 'iw_classcond_oracle',
                                 float(y_t.mean())),
                                ('classcond_prior', 'iw_prior', None),
                                ('classcond_prior', 'iw_prior_oracle',
                                 float(y_t.mean()))):
                            w = weights_for(sc, yc, su, mode, pi_true=pt_)
                            if w is None:
                                continue
                            lw = crc_threshold(sc, yc, a, w=w)
                            aw = s_t[rest] >= lw
                            acc[name][0].append(
                                float(np.mean(aw & (y_t[rest] == 0))))
                            acc[name][1].append(float(np.mean(aw)))

                    for name, (risks, covs) in acc.items():
                        if len(risks) < 2:
                            continue
                        r = np.asarray(risks)
                        se = float(r.std(ddof=1) / np.sqrt(len(r)))
                        rows.append({
                            'Variant': v, 'source': src, 'target': tgt,
                            'alpha': a, 'arm': name,
                            'mean risk': float(r.mean()), 'MC se': se,
                            'mean coverage': float(np.mean(covs)),
                            'splits': len(r)})
            print('  %s / %s done' % (v, src))

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    df['breach'] = df['mean risk'] > df['alpha'] + 2 * df['MC se']

    print()
    print('=' * 70)
    print('  HARNESS CHECK AND RESULT')
    print('=' * 70)
    for arm, g in df.groupby('arm'):
        print('%-14s cells %4d  breaches %4d  mean coverage %.4f'
              % (arm, len(g), g.breach.sum(), g['mean coverage'].mean()))
    chk = df[df.arm == 'const_1.0']
    print()
    print('  const_1.0 must reproduce 938 breaches of 1980 to validate the')
    print('  harness; it gives %d of %d.' % (chk.breach.sum(), len(chk)))
    print("Saved %s" % os.path.relpath(out_path, ROOT))


if __name__ == '__main__':
    main()
