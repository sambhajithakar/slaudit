"""Re-implementations of published graph-neural SL predictors, evaluated under the
published curated-split protocol and under the real-screen protocol.
Usage: python gnn_published.py KGDIR EXPDIR OUTDIR
"""
import sys, json, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score
from torch_geometric.nn import GCNConv, SAGEConv, GATConv

KG, E, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
torch.manual_seed(0); np.random.seed(0)
dev = "cpu"

z = np.load(f"{E}/inputs.npz", allow_pickle=True)
gene_ids = z["gene_ids"]; X = z["X"]
gidx = {int(g): i for i, g in enumerate(gene_ids)}   # db_id -> 0..30851 (index space)
_tr = z["train"]; _te = z["test"]
train_pos = np.stack([[gidx[int(a)] for a in _tr[:, 0]], [gidx[int(b)] for b in _tr[:, 1]]], 1)
test = np.stack([[gidx[int(a)] for a in _te[:, 0]], [gidx[int(b)] for b in _te[:, 1]], _te[:, 2]], 1)
print("index space: train", train_pos.shape, "test", test.shape, flush=True)

kg = pd.read_csv(f"{KG}/kg_triplet.csv", encoding="utf-8-sig"); kg.columns = ["h", "r", "t"]
kg = kg[~kg.r.isin({"SL_GsG", "SR_GsrG", "NONSL_GnsG"})]
nodes = np.union1d(np.union1d(kg.h.values, kg.t.values), gene_ids)
nidx = {int(v): i for i, v in enumerate(nodes)}
N = len(nodes)
h = kg.h.map(nidx).values.astype(np.int64); t = kg.t.map(nidx).values.astype(np.int64)
ei = np.concatenate([np.stack([h, t]), np.stack([t, h])], 1)
edge_index = torch.from_numpy(ei)
# gene index (paper space) -> node index (graph space)
g2n = np.array([nidx[int(g)] for g in gene_ids], dtype=np.int64)
g2n_t = torch.from_numpy(g2n)
print(f"graph: {N} nodes, {ei.shape[1]} directed edges", flush=True)

# node features: KG embedding for genes, zeros elsewhere, plus a learnable table
F0 = np.zeros((N, X.shape[1]), np.float32); F0[g2n] = X   # genes carry their KG feature vector
F0 = F0 / (np.abs(F0).max() + 1e-8)
F0_t = torch.from_numpy(F0)

known = set(map(tuple, np.sort(train_pos, 1)))
known |= set(map(tuple, np.sort(test[:, :2], 1)))
NG = len(gene_ids)


def sample_neg(n, deg=None):
    """uniform (published protocol) or degree-matched negative gene pairs"""
    out = []
    while len(out) < n:
        if deg is None:
            a = np.random.randint(0, NG, n); b = np.random.randint(0, NG, n)
        else:
            p = deg / deg.sum()
            a = np.random.choice(NG, n, p=p); b = np.random.choice(NG, n, p=p)
        for x, y in zip(a, b):
            if x == y: continue
            k = (min(x, y), max(x, y))
            if k in known: continue
            out.append(k)
            if len(out) >= n: break
    return np.array(out)


class Enc(nn.Module):
    def __init__(self, kind, dim=64):
        super().__init__()
        self.lin = nn.Linear(F0.shape[1], dim)
        self.emb = nn.Embedding(N, dim); nn.init.normal_(self.emb.weight, 0, 0.1)
        C = {"gcn": GCNConv, "sage": SAGEConv, "gat": GATConv}[kind]
        self.c1 = C(dim, dim); self.c2 = C(dim, dim)
        self.w = nn.Parameter(torch.ones(dim))
        self.kind = kind

    def nodes_emb(self, ei):
        x = torch.relu(self.lin(F0_t) + self.emb.weight)
        x = torch.relu(self.c1(x, ei))
        return self.c2(x, ei)

    def score(self, H, pairs):
        a = H[g2n_t[pairs[:, 0]]]; b = H[g2n_t[pairs[:, 1]]]
        return (a * b * self.w).sum(1)


def evaluate(H, model, pairs, y):
    with torch.no_grad():
        s = model.score(H, torch.from_numpy(pairs)).numpy()
    return roc_auc_score(y, s), average_precision_score(y, s), s


# ---- popularity baseline in the same index space
deg = np.bincount(train_pos.ravel(), minlength=NG).astype(np.float64)  # index space
pop = lambda P: np.log1p(deg[P[:, 0]]) + np.log1p(deg[P[:, 1]])

ext = pd.read_csv(f"{E}/ext_meta.csv")
extP = ext[["i", "j"]].values.astype(np.int64)


def screen_eval(scores):
    """within-screen AUROC, then per-study mean (study = evaluation unit)"""
    df = ext.copy(); df["s"] = scores
    rows = []
    for (st, cl), g in df.groupby(["study_origin", "cell_line_origin"]):
        if g.y.nunique() < 2 or min(g.y.sum(), (1 - g.y).sum()) < 5: continue
        rows.append({"study": st, "cell": cl, "n": len(g), "pos": int(g.y.sum()),
                     "auroc": roc_auc_score(g.y, g.s)})
    r = pd.DataFrame(rows)
    per_study = r.groupby("study").auroc.mean()
    return r, per_study


res = {}
pop_test = pop(test[:, :2])
res["popularity"] = {"curated_auroc": roc_auc_score(test[:, 2], pop_test),
                     "curated_aupr": average_precision_score(test[:, 2], pop_test)}
rp, sp = screen_eval(pop(extP))
res["popularity"]["screen_auroc"] = float(sp.mean())
res["popularity"]["screen_studies"] = int(len(sp))
rp.to_csv(f"{OUT}/screens_popularity.csv", index=False)
print("popularity", res["popularity"], flush=True)

# degree-matched test set (same positives, degree-matched negatives)
pos_test = test[test[:, 2] == 1][:, :2]
neg_dm = sample_neg(len(pos_test), deg=deg + 1.0)
dm_P = np.vstack([pos_test, neg_dm]); dm_y = np.r_[np.ones(len(pos_test)), np.zeros(len(neg_dm))]
res["popularity"]["curated_auroc_degmatched"] = roc_auc_score(dm_y, pop(dm_P))

EPOCHS = int(len(sys.argv) > 4 and sys.argv[4] or 60)
# honest early stopping: 10% of the curated training positives held out as validation
rs = np.random.RandomState(1); perm = rs.permutation(len(train_pos))
nval = len(train_pos) // 10
val_pos = train_pos[perm[:nval]]; fit_pos = train_pos[perm[nval:]]
val_neg = sample_neg(nval)
val_P = np.vstack([val_pos, val_neg]); val_y = np.r_[np.ones(nval), np.zeros(len(val_neg))]
for kind in ["gcn", "sage", "gat"]:
    t0 = time.time()
    m = Enc(kind).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=0.01, weight_decay=5e-4)
    lossf = nn.BCEWithLogitsLoss()
    best = (-1, None, -1)
    for ep in range(EPOCHS):
        m.train(); opt.zero_grad()
        neg = sample_neg(len(fit_pos))
        P = torch.from_numpy(np.vstack([fit_pos, neg]))
        y = torch.cat([torch.ones(len(fit_pos)), torch.zeros(len(neg))])
        H = m.nodes_emb(edge_index)
        loss = lossf(m.score(H, P), y)
        loss.backward(); opt.step()
        if ep % 5 == 0 or ep == EPOCHS - 1:
            m.eval()
            with torch.no_grad():
                H = m.nodes_emb(edge_index)
                v, _, _ = evaluate(H, m, val_P, val_y)
                a, _, _ = evaluate(H, m, test[:, :2], test[:, 2])
            if v > best[0]:
                best = (v, {k: t.detach().clone() for k, t in m.state_dict().items()}, ep)
            print(f"{kind} ep{ep} loss {loss.item():.4f} val {v:.4f} test {a:.4f} ({time.time()-t0:.0f}s)", flush=True)
    m.load_state_dict(best[1]); m.eval()
    print(f"{kind}: best val {best[0]:.4f} at epoch {best[2]}", flush=True)
    with torch.no_grad():
        H = m.nodes_emb(edge_index)
    a, ap, _ = evaluate(H, m, test[:, :2], test[:, 2])
    adm, _, _ = evaluate(H, m, dm_P, dm_y)
    with torch.no_grad():
        s_ext = m.score(H, torch.from_numpy(extP)).numpy()
    r, ps = screen_eval(s_ext)
    r.to_csv(f"{OUT}/screens_{kind}.csv", index=False)
    res[kind] = {"curated_auroc": float(a), "curated_aupr": float(ap),
                 "curated_auroc_degmatched": float(adm),
                 "screen_auroc": float(ps.mean()), "screen_studies": int(len(ps)),
                 "screen_per_study": {str(k): float(v) for k, v in ps.items()},
                 "corr_with_popularity": float(np.corrcoef(s_ext, pop(extP))[0, 1]),
                 "best_epoch": best[2], "val_auroc": float(best[0]),
                 "seconds": time.time() - t0}
    print(kind, {k: v for k, v in res[kind].items() if k != "screen_per_study"}, flush=True)
    json.dump(res, open(f"{OUT}/gnn_results.json", "w"), indent=1)

json.dump(res, open(f"{OUT}/gnn_results.json", "w"), indent=1)
print("done")
