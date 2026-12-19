"""Null robustness study: false certification of every procedure under departures from the simulation model.
Usage: python robustness.py OUT_CSV"""
import sys, numpy as np, pandas as pd
from multiprocessing import Pool
import compare_priors as cp


def gen(rs, G, K, sc):
    sd = 0.12; rho = {'rho0.2': 0.2, 'rho0.8': 0.8}.get(sc, 0.5)
    if sc == 't3':
        u = rs.standard_t(3, (1, G)) / np.sqrt(3) * sd * np.sqrt(rho); e = rs.standard_t(3, (K, G)) / np.sqrt(3) * sd * np.sqrt(1 - rho)
    elif sc == 'hetero':
        s = np.linspace(0.5, 1.5, K)[:, None]
        u = rs.randn(1, G) * sd * np.sqrt(rho); e = rs.randn(K, G) * sd * np.sqrt(1 - rho) * s
    elif sc == 'block':  # four blocks of near-copies, within-block correlation about 0.9
        u = rs.randn(1, G) * sd * np.sqrt(rho); bl = rs.randn(4, G) * sd * np.sqrt((1 - rho) * 0.8)
        e = bl[np.arange(K) % 4] + rs.randn(K, G) * sd * np.sqrt((1 - rho) * 0.2)
    else:
        u = rs.randn(1, G) * sd * np.sqrt(rho); e = rs.randn(K, G) * sd * np.sqrt(1 - rho)
    return u + e


def cell(a):
    sc, G, K, N, seed = a
    rs = np.random.RandomState(seed); out = []
    for _ in range(N):
        o = cp.estimates(gen(rs, G, K, sc), rs.randint(1 << 30)); o.update(scenario=sc, G0=G, K0=K, target=0.0); out.append(o)
    return out


if __name__ == '__main__':
    jobs = []; s = 9000
    for sc in ('rho0.2', 'rho0.8', 't3', 'hetero', 'block'):
        for G in (4, 6, 8, 20):
            for K in (32, 377):
                s += 1; jobs.append((sc, G, K, 200, s))
    with Pool(4) as p:
        res = p.map(cell, jobs, chunksize=1)
    pd.DataFrame([r for rr in res for r in rr]).to_csv(sys.argv[1], index=False); print('done')
