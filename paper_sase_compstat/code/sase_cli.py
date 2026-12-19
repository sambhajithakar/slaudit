#!/usr/bin/env python3
"""sase_cli.py - selection-aware shrinkage estimator (SASE) for the gain of a selected configuration.

Input : a CSV gain matrix with one row per configuration and one column per experiment (site,
        institution, cohort, data set or screen study). Each cell is the gain of that configuration
        over a fixed reference on that held-out experiment, for example
        AUROC(configuration) - AUROC(baseline). The first column holds the configuration names.
Output: JSON with the selected configuration, the naive gain, the selection level of the family,
        SASE-T and SASE-P with one-sided lower bounds and tests, nested leave-one-experiment-out
        validation and the sign-test floor 2^-G.

Usage : python sase_cli.py gains.csv [--B 20000] [--alpha 0.05] [--seed 1] [--chunk 2000]

The estimators are identical to those in compare_priors.py, which produced the results of the paper.
Requires only numpy and pandas. Memory grows with K x chunk, not with B.
"""
import argparse, json, sys
import numpy as np, pandas as pd


def boot_means(C, B, rs, chunk=2000):
    """Row means of C for B resamples of its columns, generated in chunks: K x B array."""
    K, G = C.shape; out = np.empty((K, B))
    for s in range(0, B, chunk):
        b = min(chunk, B - s); idx = rs.randint(0, G, size=(b, G))
        out[:, s:s + b] = C[:, idx].mean(2)
    return out


def js_shrink(m, v, K):
    gm = m.mean(); ss = ((m - gm) ** 2).sum()
    if ss <= 0 or K < 4:
        return np.full_like(m, gm)
    return gm + max(0.0, 1.0 - (K - 3) * v / ss) * (m - gm)


def run(D, names, B=20000, alpha=0.05, seed=1, chunk=2000):
    D = np.asarray(D, float)
    if D.ndim != 2 or D.shape[1] < 3:
        raise ValueError("need a K x G matrix with at least 3 experiments")
    if np.isnan(D).any():
        raise ValueError("gain matrix contains missing values")
    K, G = D.shape; rs = np.random.RandomState(seed)
    m = D.mean(1); k = int(np.argmax(m)); naive = float(m[k]); C = D - m[:, None]
    Mb = boot_means(C, B, rs, chunk)
    nm = Mb.max(0); level = float(nm.mean())
    sase_t = dict(estimate=max(0.0, naive - level), lower_bound=naive - float(np.quantile(nm, 1 - alpha)))
    sase_t['certified'] = bool(sase_t['lower_bound'] > 0)
    C2 = C - C.mean(0, keepdims=True); v = float(((C2 ** 2).sum(1) / max(G - 1, 1) / G).mean())
    th = js_shrink(m, v, K); star = th[:, None] + Mb
    bias = star.max(0) - th[star.argmax(0)]
    sase_p = dict(estimate=naive - float(bias.mean()), lower_bound=naive - float(np.quantile(bias, 1 - alpha)))
    sase_p['certified'] = bool(sase_p['lower_bound'] > 0)
    nest = np.array([D[int(np.argmax(np.delete(D, g, 1).mean(1))), g] for g in range(G)])
    res = dict(K=K, G=G, selected=str(names[k]), naive=naive,
               improved_experiments=f"{int((D[k] > 0).sum())}/{G}", selection_level=level,
               sase_t=sase_t, sase_p=sase_p,
               nested_loeo=dict(estimate=float(nest.mean()), se=float(nest.std(ddof=1) / np.sqrt(G))),
               sign_test_floor=2.0 ** -G, alpha=alpha, B=B)
    if G < 8:
        res["warning"] = ("fewer than 8 experiments: the bootstrap over experiments is coarse "
                          "(only C(2G-1, G) distinct resamples); read a certification as approximate")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("csv"); ap.add_argument("--B", type=int, default=20000)
    ap.add_argument("--alpha", type=float, default=0.05); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=2000)
    a = ap.parse_args()
    df = pd.read_csv(a.csv, index_col=0)
    json.dump(run(df.values, list(df.index), a.B, a.alpha, a.seed, a.chunk), sys.stdout, indent=2); print()
