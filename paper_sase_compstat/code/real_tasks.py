"""All nine estimators on the ten real gain matrices (eight TCGA prognostic tasks, the UCI heart-disease
task and the synthetic-lethality GNN family), and a split-institution test on the pan-cancer task
(select on Gs institutions, check against the remaining 43 - Gs)."""
import sys, glob, re, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
import compare_priors as cp
from multiprocessing import Pool
D_DIR, OUT = sys.argv[2], sys.argv[3]
cp.B_SASE = 20000; cp.B_BBC = 5000; cp.B_MOFN = 5000
rows = []
for f in sorted(glob.glob(f'{D_DIR}/gains*.csv')):
    name = re.sub(r'^gains(full)?_', '', f.split('/')[-1])[:-4]
    D = pd.read_csv(f, index_col=0).values.astype(float)
    o = cp.estimates(D, 20261219); o['task'] = name; o['improved'] = int((D[o['khat']] > 0).sum()); rows.append(o)
pd.DataFrame(rows).to_csv(f'{OUT}/real_tasks_full.csv', index=False)

def split(args):
    Gs, seed = args
    cp.B_SASE = 1000; cp.B_BBC = 500; cp.B_MOFN = 1000
    D0 = pd.read_csv(f'{D_DIR}/gains_pan-cancer.csv', index_col=0).values.astype(float); K, G = D0.shape
    rs = np.random.RandomState(seed); out = []
    for r in range(300):
        perm = rs.permutation(G); a, h = perm[:Gs], perm[Gs:]
        o = cp.estimates(D0[:, a], rs.randint(1 << 30)); hv = D0[o['khat'], h]
        o.update(Gs=Gs, proxy=float(hv.mean()), proxy_var=float(hv.var(ddof=1) / len(h))); out.append(o)
    return out
with Pool(4) as p:
    res = p.map(split, [(g, 77 + g) for g in (4, 6, 8, 12, 20)])
pd.DataFrame([r for rr in res for r in rr]).to_csv(f'{OUT}/real_split_pancancer.csv', index=False)
print('done')
