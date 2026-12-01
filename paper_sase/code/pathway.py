"""Which biology does the held-out ranking put at the top? Pathway/process enrichment
of the model's top predictions, computed inside each screen and pooled by study."""
import sys, json
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.stats import fisher_exact
KG, E, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
M = pd.read_csv(f"{E}/ext_meta.csv"); M["screen"] = M.study_origin.astype(str) + "_" + M.cell_line_origin.astype(str)
slx = np.load(f"{OUT}/slx_heldout_scores.npy"); y = M.y.values.astype(int)
z = np.load(f"{E}/inputs.npz", allow_pickle=True); gene_ids = z["gene_ids"]
gidx = {int(g): i for i, g in enumerate(gene_ids)}; N = len(gene_ids)
name = pd.read_csv(f"{KG}/dbid2name.csv", index_col=1)["name"].to_dict()
kg = pd.read_csv(f"{KG}/kg_triplet.csv", encoding="utf-8-sig"); kg.columns = ["h", "r", "t"]
rows = []
for rel in ("PARTICIPATES_GpPW", "PARTICIPATES_GpBP"):
    s = kg[kg.r == rel]
    gi = s.h.map(gidx); ok = gi.notna()
    rows.append(pd.DataFrame({"g": gi[ok].astype(int).values, "term": s.t[ok].values, "rel": rel}))
A = pd.concat(rows)
terms = {t: i for i, t in enumerate(A.term.unique())}
Mx = sp.csr_matrix((np.ones(len(A), np.float32), (A.g.values, A.term.map(terms).values)), shape=(N, len(terms)))
inv = {v: k for k, v in terms.items()}
I, J = M.i.values, M.j.values
top = np.zeros(len(M), bool)
for sc in M.screen.unique():
    m = np.where((M.screen == sc).values)[0]
    k = max(20, int(0.01 * len(m)))
    top[m[np.argsort(-slx[m])][:k]] = True
sh = Mx[I].multiply(Mx[J])                      # shared terms per pair
res = []
cs_top = np.asarray(sh[top].sum(0)).ravel(); cs_all = np.asarray(sh.sum(0)).ravel()
nt, na = int(top.sum()), len(M)
for j in np.argsort(-cs_top)[:400]:
    if cs_top[j] < 10: continue
    tab = [[cs_top[j], nt - cs_top[j]], [cs_all[j] - cs_top[j], (na - nt) - (cs_all[j] - cs_top[j])]]
    orr, p = fisher_exact(tab, alternative="greater")
    res.append({"term": str(name.get(int(inv[j]), inv[j])), "pairs_in_top": int(cs_top[j]),
                "pairs_overall": int(cs_all[j]), "odds_ratio": float(orr), "p": float(p)})
R = pd.DataFrame(res).sort_values("p")
R["p_bonferroni"] = (R.p * len(R)).clip(upper=1)
R.to_csv(f"{OUT}/pathway_enrichment.csv", index=False)
print(R.head(15).round(4).to_string(index=False))
print("terms tested:", len(R), "| significant after Bonferroni:", int((R.p_bonferroni < 0.05).sum()))
json.dump({"top_fraction_pairs": nt, "terms_tested": len(R),
           "significant_bonferroni": int((R.p_bonferroni < 0.05).sum()),
           "top_terms": R.head(10).to_dict("records")}, open(f"{OUT}/pathway_summary.json", "w"), indent=1)
