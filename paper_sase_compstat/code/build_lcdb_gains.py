"""Rebuild the LCDB gain matrices used in the benchmark (Mohr et al. 2022, LCDB 1.0, PyPI sdist lcdb-0.1.0).
Gain = mean test score of a learner minus that of logistic regression, at the largest training size
available for the data set, averaged over outer and inner seeds. Only data sets on which every learner
and the reference have a score at that size are kept."""
import sys, pandas as pd
src, metric, out = sys.argv[1], sys.argv[2], sys.argv[3]
d = pd.read_csv(f'{src}/database-{metric}.csv')
d['learner'] = d.learner.str.split('.').str[-1]
ref = 'LogisticRegression'
keep = None if len(sys.argv) < 5 else sys.argv[4].split(',')
rows = {}
for oid, g in d.groupby('openmlid'):
    s = g[g.size_train == g.size_train.max()]
    m = s.groupby('learner').score_test.mean()
    rows[oid] = m
M = pd.DataFrame(rows)
if keep is None:
    keep = [l for l in M.index if l != ref]
M = M.loc[[ref] + keep].dropna(axis=1)
G = M.loc[keep] - M.loc[ref]
G.index.name = 'learner'; G.to_csv(out); print(G.shape)
