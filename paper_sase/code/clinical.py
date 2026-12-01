"""Clinically anchored evaluation: restrict to gene pairs in which at least one gene is
bound by a compound that is in clinical use (a DrugBank compound with a TREATS/PALLIATES
edge in the knowledge graph), and report held-out performance and named candidates there.
Usage: python clinical.py KGDIR EXPDIR OUTDIR
"""
import sys, json, warnings
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings("ignore")
KG, E, OUT = sys.argv[1], sys.argv[2], sys.argv[3]

# ---- features exactly as in the pre-specified SLX model
d = np.load(f"{E}/all_features.npz", allow_pickle=True)
F = d["F"].astype(np.float32); C = list(d["cols"])
for f in ["slx_features.npz", "hgnc_features.npz"]:
    s = np.load(f"{E}/{f}", allow_pickle=True)
    F = np.hstack([F, s["F"].astype(np.float32)]); C = C + list(s["cols"])
M = pd.read_csv(f"{E}/ext_meta.csv"); M["screen"] = M.study_origin.astype(str) + "_" + M.cell_line_origin.astype(str)
Q = np.empty_like(F)
for sc in M.screen.unique():
    m = (M.screen == sc).values; Q[m] = (rankdata(F[m], axis=0) - 0.5) / m.sum()
y = M.y.values.astype(int); screen = M.screen.values; study = M.study_origin.astype(str).values
ST = sorted(M.groupby("study_origin").y.sum()[lambda v: v > 20].index.astype(str))
POP = C.index("pop_sum")

def auroc(yy, ss):
    n1 = yy.sum(); n0 = len(yy) - n1
    if n1 == 0 or n0 == 0: return np.nan
    r = rankdata(ss); return (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def within(mask, ss, sub=None):
    num = den = 0.
    sel = mask if sub is None else (mask & sub)
    for k in pd.unique(screen[sel]):
        mm = screen[sel] == k; yy = y[sel][mm]; n1 = yy.sum(); n0 = mm.sum() - n1
        if n1 >= 3 and n0 >= 3:
            num += auroc(yy, ss[sel][mm]) * n1 * n0; den += n1 * n0
    return num / den if den else np.nan

def weights(m):
    w = np.zeros(m.sum())
    for k in pd.unique(screen[m]):
        mm = screen[m] == k; p = (y[m][mm] == 1); n = ~p
        if p.sum() and n.sum():
            w[np.where(mm)[0][p]] = 0.5 / p.sum(); w[np.where(mm)[0][n]] = 0.5 / n.sum()
    return w

# ---- held-out SLX scores for every row (leave-one-study-out)
IX = list(range(len(C)))
slx = np.full(len(M), np.nan)
for st in ST:
    tem = study == st; trm = (~tem) & np.isin(study, ST)
    w = weights(trm); k = w > 0
    mdl = LogisticRegression(C=0.5, max_iter=3000).fit(Q[trm][k], y[trm][k], sample_weight=w[k])
    slx[tem] = mdl.predict_proba(Q[tem])[:, 1]
    print("scored", st, flush=True)
np.save(f"{OUT}/slx_heldout_scores.npy", slx)

# ---- clinical annotation from the knowledge graph
z = np.load(f"{E}/inputs.npz", allow_pickle=True); gene_ids = z["gene_ids"]
name = pd.read_csv(f"{KG}/dbid2name.csv", index_col=1)["name"].to_dict()
sym = np.array([str(name.get(int(g), g)) for g in gene_ids])
kg = pd.read_csv(f"{KG}/kg_triplet.csv", encoding="utf-8-sig"); kg.columns = ["h", "r", "t"]
binds = kg[kg.r == "BINDS_CbG"]
clin_cmp = set(kg[kg.r.isin(["TREATS_CtD", "PALLIATES_CpD"])].h.unique())
gidx = {int(g): i for i, g in enumerate(gene_ids)}
tg, tg_all = {}, {}
for c, g in zip(binds.h.values, binds.t.values):
    i = gidx.get(int(g));
    if i is None: continue
    tg_all.setdefault(i, set()).add(int(c))
    if int(c) in clin_cmp: tg.setdefault(i, set()).add(int(c))
clin_gene = np.zeros(len(gene_ids), bool); clin_gene[list(tg)] = True
print(f"{clin_gene.sum()} of {len(gene_ids)} genes bound by a clinically used compound", flush=True)

act = (clin_gene[M.i.values] | clin_gene[M.j.values])
both = (clin_gene[M.i.values] & clin_gene[M.j.values])
M["actionable"] = act
rows = []
for st in ST:
    m = study == st
    rows.append({"study": st, "n": int(m.sum()), "n_actionable": int((m & act).sum()),
                 "sl_rate_all": float(y[m].mean()), "sl_rate_actionable": float(y[m & act].mean()),
                 "pop_all": within(m, Q[:, POP]), "slx_all": within(m, slx),
                 "pop_actionable": within(m, Q[:, POP], act), "slx_actionable": within(m, slx, act),
                 "pop_both": within(m, Q[:, POP], both), "slx_both": within(m, slx, both)})
    print(rows[-1], flush=True)
R = pd.DataFrame(rows)
R["gain_all"] = R.slx_all - R.pop_all
R["gain_actionable"] = R.slx_actionable - R.pop_actionable
R.to_csv(f"{OUT}/clinical_subset_loso.csv", index=False)

# ---- precision@k among actionable pairs, per screen
pk = []
for sc in M.screen.unique():
    m = (M.screen == sc).values & act
    if m.sum() < 50 or y[m].sum() < 3: continue
    o = np.argsort(-slx[m]); op = np.argsort(-Q[m, POP])
    for k in (10, 20, 50):
        if m.sum() < k: continue
        pk.append({"screen": sc, "k": k, "slx_prec": float(y[m][o[:k]].mean()),
                   "pop_prec": float(y[m][op[:k]].mean()), "rate": float(y[m].mean())})
P = pd.DataFrame(pk); P.to_csv(f"{OUT}/clinical_precision_at_k.csv", index=False)
print(P.groupby("k")[["slx_prec", "pop_prec", "rate"]].mean().round(3).to_string(), flush=True)

# ---- named candidates: top held-out actionable predictions per screen
cand = []
for sc in M.screen.unique():
    m = np.where((M.screen == sc).values & act)[0]
    if len(m) < 50: continue
    o = m[np.argsort(-slx[m])][:10]
    for r in o:
        i, j = M.i.values[r], M.j.values[r]
        drugs = sorted({str(name.get(c, c)) for g in (i, j) for c in tg.get(g, ())})[:4]
        cand.append({"screen": sc, "gene_a": sym[i], "gene_b": sym[j], "label": int(y[r]),
                     "score": float(slx[r]), "clinical_compounds": "; ".join(drugs)})
pd.DataFrame(cand).to_csv(f"{OUT}/clinical_top_candidates.csv", index=False)

# ---- the canonical BRCA / PARP case
look = {}
s2i = {s: i for i, s in enumerate(sym)}
for a in ("BRCA1", "BRCA2", "PALB2", "RAD51", "ATM"):
    for b in ("PARP1", "PARP2", "POLQ", "POLB"):
        ia, ib = s2i.get(a), s2i.get(b)
        if ia is None or ib is None: continue
        m = (((M.i.values == ia) & (M.j.values == ib)) | ((M.i.values == ib) & (M.j.values == ia)))
        if m.sum() == 0: continue
        for r in np.where(m)[0]:
            sc = M.screen.values[r]; ms = (M.screen.values == sc)
            look[f"{a}-{b}@{sc}"] = {"label": int(y[r]),
                "slx_percentile": float((slx[ms] < slx[r]).mean()),
                "pop_percentile": float((Q[ms, POP] < Q[r, POP]).mean())}
json.dump(look, open(f"{OUT}/clinical_brca_parp.json", "w"), indent=1)
print("BRCA/PARP rows found:", len(look), flush=True)
summ = {"genes_clinically_bound": int(clin_gene.sum()), "genes_any_compound": int(len(tg_all)),
        "rows_actionable": int(act.sum()), "rows_total": int(len(M)),
        "mean_pop_all": float(R.pop_all.mean()), "mean_slx_all": float(R.slx_all.mean()),
        "mean_pop_actionable": float(R.pop_actionable.mean()),
        "mean_slx_actionable": float(R.slx_actionable.mean()),
        "mean_gain_actionable": float(R.gain_actionable.mean()),
        "improved_actionable": f"{int((R.gain_actionable>0).sum())}/{len(R)}",
        "precision_at_20": P[P.k == 20][["slx_prec", "pop_prec", "rate"]].mean().round(4).to_dict()}
json.dump(summ, open(f"{OUT}/clinical_summary.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
