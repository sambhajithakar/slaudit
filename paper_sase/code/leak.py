"""Does the graph-neural transfer survive removal of pairs the models were trained on?
Re-scores the screens, then evaluates only on pairs absent from the curated SL set."""
import json, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch_geometric.nn import GCNConv, SAGEConv, GATConv
M = pd.read_csv("../exp/ext_meta.csv")
z = np.load("../exp/inputs.npz", allow_pickle=True)
gene_ids = z["gene_ids"]; gidx = {int(g): i for i, g in enumerate(gene_ids)}
tr = np.stack([[gidx[int(a)] for a in z["train"][:, 0]], [gidx[int(b)] for b in z["train"][:, 1]]], 1)
te = np.stack([[gidx[int(a)] for a in z["test"][:, 0]], [gidx[int(b)] for b in z["test"][:, 1]]], 1)
seen = set(map(tuple, np.sort(np.vstack([tr, te]), 1)))
key = list(map(tuple, np.sort(M[["i", "j"]].values, 1)))
M["seen"] = [k in seen for k in key]
M["screen"] = M.study_origin.astype(str) + "_" + M.cell_line_origin.astype(str)
print("screen rows also in the curated SL set:", int(M.seen.sum()), "of", len(M),
      "| of positives:", int(M[M.y == 1].seen.sum()), "of", int((M.y == 1).sum()))
Fz = np.load("../exp/ext_features.npz", allow_pickle=True); cols = [str(c) for c in Fz["cols"]]
M["popsc"] = Fz["F"][:, cols.index("pop_sum")]
rows = []
for name in ["popularity", "gcn", "sage", "gat"]:
    sc = pd.read_csv(f"screens_{name}.csv")       # per-screen AUROC on all rows (already have)
    rows.append({"model": name})
# unseen-only evaluation needs the raw scores: recompute popularity, and reuse saved GNN scores if present
def within_study(scores, mask):
    out = {}
    for st, g in M[mask].groupby("study_origin"):
        a = [roc_auc_score(h.y, scores[h.index]) for _, h in g.groupby("screen")
             if h.y.nunique() > 1 and min(h.y.sum(), (1 - h.y).sum()) >= 5]
        if a: out[str(st)] = float(np.mean(a))
    return pd.Series(out)
unseen = (~M.seen).values
res = {"rows_unseen": int(unseen.sum()), "pos_unseen": int(M[unseen].y.sum())}
pop_all = within_study(M.popsc.values, np.ones(len(M), bool))
pop_un = within_study(M.popsc.values, unseen)
res["popularity"] = {"all": float(pop_all.mean()), "unseen": float(pop_un.mean())}
if __name__ == "__main__":
    json.dump(res, open("leak_popularity.json", "w"), indent=1); print(json.dumps(res, indent=1))
