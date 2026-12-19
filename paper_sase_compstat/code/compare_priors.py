"""Head-to-head comparison of SASE with the closest prior corrections, for the Computational
Statistics submission.

Estimators of theta = mu[k_hat], the true gain of the configuration selected by its mean gain:
  naive      selected mean
  nested     leave-one-experiment-out nested validation (lower bound: t_{G-1})
  tt2009     Tibshirani & Tibshirani (2009), adapted to the gain matrix
  tweedie    Efron (2011) Tweedie empirical-Bayes correction
  ss_indep   Simon & Simon (2013) / Faye et al. (2011) style parametric bootstrap bias reduction
             with James-Stein-shrunken effects and INDEPENDENT normal errors per configuration
             (the prior method, which does not preserve dependence between configurations)
  bbc        BBC-CV (Tsamardinos et al. 2018) with the experiment as resampling unit
  mofn       m-out-of-N bootstrap winner correction (Xu et al. 2026)
  sase_t     SASE-T (experiment-level max statistic, soft threshold)
  sase_p     SASE-P (experiment-level parametric bias reduction)

Usage: python compare_priors.py sim  OUT.csv  [reps]
       python compare_priors.py lcdb OUT.csv  LCDB_DIR
"""
import sys, math, numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats

ALPHA = 0.05
B_SASE, B_BBC, B_MOFN = 1000, 500, 1000


def resid_boot(C, B, rs):
    G = C.shape[1]
    return C[:, rs.randint(0, G, size=(B, G))].mean(2)


def js_shrink(m, var_mean, K):
    gm = m.mean(); ss = ((m - gm) ** 2).sum()
    if ss <= 0 or K < 4:
        return np.full_like(m, gm)
    return gm + max(0.0, 1.0 - (K - 3) * var_mean / ss) * (m - gm)


def nested_vec(D):
    G = D.shape[1]
    return np.array([D[int(np.argmax(np.delete(D, g, 1).mean(1))), g] for g in range(G)])


def tibshirani2009(D):
    m = D.mean(1); k = int(m.argmax())
    return float(m[k] - (D.max(0) - D[k]).mean())


def tweedie(D):
    K, G = D.shape
    m = D.mean(1); se = D.std(1, ddof=1) / math.sqrt(G)
    se = np.where(se > 0, se, se[se > 0].mean() if (se > 0).any() else 1.0)
    z = m / se; k = int(m.argmax())
    if K < 5:
        return float(m[k])
    h = 1.06 * z.std() * K ** -0.2 + 1e-9
    d = z[k] - z; w = np.exp(-0.5 * (d / h) ** 2)
    return float((z[k] + (-(d / h ** 2) * w).sum() / w.sum()) * se[k])


def bbc(D, rs, B=None):
    B = B_BBC if B is None else B
    K, G = D.shape; vals = []
    for _ in range(B):
        idx = rs.randint(0, G, G); oob = np.setdiff1d(np.arange(G), idx)
        if len(oob) == 0:
            continue
        vals.append(D[int(D[:, idx].mean(1).argmax()), oob].mean())
    vals = np.array(vals)
    return float(vals.mean()), float(np.quantile(vals, ALPHA))


def m_out_of_n(D, rs, B=None, gamma=0.9):
    B = B_MOFN if B is None else B
    K, G = D.shape; m = max(2, int(np.floor(G ** gamma))); full = D.mean(1); exc = np.empty(B)
    for b in range(B):
        mb = D[:, rs.randint(0, G, m)].mean(1); k = int(mb.argmax()); exc[b] = mb[k] - full[k]
    return float(full.max() - math.sqrt(m / G) * exc.mean())


def estimates(D, seed):
    rs = np.random.RandomState(seed)
    K, G = D.shape
    m = D.mean(1); k = int(m.argmax()); naive = float(m[k]); C = D - m[:, None]
    Mb = resid_boot(C, B_SASE, rs)
    nm = Mb.max(0)
    o = dict(K=K, G=G, khat=k, naive=naive)
    # SASE-T
    o['sase_t'] = float(max(0.0, naive - nm.mean()))
    o['lo_sase_t'] = naive - float(np.quantile(nm, 1 - ALPHA))
    # SASE-P
    # plug-in variance of a row mean, as implied by resampling the G columns (divisor G, not G - 1)
    var_k = (C ** 2).sum(1) / G / G
    # configuration-specific variance: the experiment effect shared by all rows cannot change their ranking
    C2 = C - C.mean(0, keepdims=True)
    var_cc = (C2 ** 2).sum(1) / max(G - 1, 1) / G
    th = js_shrink(m, float(var_cc.mean()), K); star = th[:, None] + Mb
    bias = star.max(0) - th[star.argmax(0)]
    o['sase_p'] = naive - float(bias.mean()); o['lo_sase_p'] = naive - float(np.quantile(bias, 1 - ALPHA))
    # Simon & Simon / Faye style: same shrinkage, independent normal errors (no experiment-level dependence)
    Z = rs.randn(K, B_SASE) * np.sqrt(var_k)[:, None]
    star_i = th[:, None] + Z
    bias_i = star_i.max(0) - th[star_i.argmax(0)]
    o['ss_indep'] = naive - float(bias_i.mean()); o['lo_ss_indep'] = naive - float(np.quantile(bias_i, 1 - ALPHA))
    # nested
    v = nested_vec(D); o['nested'] = float(v.mean())
    o['lo_nested_t'] = float(v.mean() - stats.t.ppf(1 - ALPHA, G - 1) * v.std(ddof=1) / math.sqrt(G))
    o['tt2009'] = tibshirani2009(D); o['tweedie'] = tweedie(D)
    o['bbc'], o['lo_bbc'] = bbc(D, rs)
    o['mofn'] = m_out_of_n(D, rs)
    # independence-based bootstrap with the shared experiment effect removed (double-centred variances)
    Z2 = rs.randn(K, B_SASE) * np.sqrt((C2 ** 2).sum(1) / G / G)[:, None]
    star_c = th[:, None] + Z2
    bias_c = star_c.max(0) - th[star_c.argmax(0)]
    o['ss_cc'] = naive - float(bias_c.mean()); o['lo_ss_cc'] = naive - float(np.quantile(bias_c, 1 - ALPHA))
    # simple baselines: positive-part naive report, and James-Stein shrinkage of the row means read at the winner
    o['naive_pos'] = max(0.0, naive); o['js_sel'] = float(th[k])
    o['sase_p_bias_mean'] = float(bias.mean()); o['js_factor'] = float(0 if K < 4 else max(0.0, 1.0 - (K - 3) * float(var_cc.mean()) / max(((m - m.mean()) ** 2).sum(), 1e-300)))
    return o


def sim_cell(args):
    G, K, delta, reps, seed = args
    rs = np.random.RandomState(seed); rows = []
    theta = np.zeros(K); theta[:max(1, int(K * .05))] = delta
    for r in range(reps):
        D = theta[:, None] + rs.randn(1, G) * .12 * np.sqrt(.5) + rs.randn(K, G) * .12 * np.sqrt(.5)
        o = estimates(D, rs.randint(1 << 30)); o.update(target=float(theta[o['khat']]), G0=G, K0=K, delta=delta)
        rows.append(o)
    return rows


def sim2_cell(args):
    """Additional effect patterns: 'neg' all configurations 0.03 below the reference; 'dense' effects drawn
    N(0, 0.03^2) for every configuration; 'mixed' 5% of configurations +0.08 and 20% -0.08."""
    G, K, pat, reps, seed = args
    rs = np.random.RandomState(seed); rows = []
    for r in range(reps):
        if pat == 'neg':
            theta = np.full(K, -0.03)
        elif pat == 'dense':
            theta = rs.randn(K) * 0.03
        else:
            theta = np.zeros(K); n1 = max(1, int(K * .05)); n2 = max(1, int(K * .20)); theta[:n1] = 0.08; theta[n1:n1 + n2] = -0.08
        D = theta[:, None] + rs.randn(1, G) * .12 * np.sqrt(.5) + rs.randn(K, G) * .12 * np.sqrt(.5)
        o = estimates(D, rs.randint(1 << 30)); o.update(target=float(theta[o['khat']]), G0=G, K0=K, pattern=pat)
        rows.append(o)
    return rows


def lcdb_cell(args):
    path, metric, fold, Ks, Gs, reps, seed = args
    H = pd.read_csv(path, index_col=0).values.astype(float); K0, G0 = H.shape
    rs = np.random.RandomState(seed); rows = []
    for r in range(reps):
        ks = np.arange(K0) if Ks >= K0 else np.sort(rs.choice(K0, Ks, False))
        perm = rs.permutation(G0); a, h = perm[:Gs], perm[Gs:]
        D = H[np.ix_(ks, a)]; o = estimates(D, rs.randint(1 << 30))
        hv = H[ks[o['khat']], h]
        o.update(metric=metric, fold=fold, Ks=len(ks), Gs=Gs, proxy=float(hv.mean()),
                 proxy_var=float(hv.var(ddof=1) / len(h)))
        rows.append(o)
    return rows


if __name__ == '__main__':
    mode, out = sys.argv[1], sys.argv[2]
    jobs = []
    if mode == 'sim':
        reps = int(sys.argv[3]) if len(sys.argv) > 3 else 300; s = 1000
        for G in (4, 6, 8, 20, 50):
            for K in (32, 377):
                for delta in (0.0, 0.08):
                    s += 1; jobs.append((G, K, delta, reps, s))
        fn = sim_cell
    elif mode == 'sim2':
        reps = int(sys.argv[3]) if len(sys.argv) > 3 else 300; s = 3000
        for pat in ('neg', 'dense', 'mixed'):
            for G in (4, 6, 8, 20):
                for K in (32, 377):
                    s += 1; jobs.append((G, K, pat, reps, s))
        fn = sim2_cell
    else:
        d = sys.argv[3]; s = 5000
        for metric, pre in (('accuracy_split1', 'half_'), ('accuracy_split2', 's2_half_'), ('auroc', 'auc_half_')):
            for fold in 'AB':
                p = f'{d}/{pre}{fold}.csv'; K0 = pd.read_csv(p, index_col=0).shape[0]
                for Ks in sorted({8, K0}):
                    for Gs in (4, 6, 8, 12, 20):
                        s += 1; jobs.append((p, metric, fold, Ks, Gs, 150, s))
        fn = lcdb_cell
    with Pool(4) as pool:
        res = pool.map(fn, jobs, chunksize=1)
    pd.DataFrame([r for rr in res for r in rr]).to_csv(out, index=False)
    print('rows', sum(len(r) for r in res))
