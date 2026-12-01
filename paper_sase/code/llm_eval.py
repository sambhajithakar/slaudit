"""Zero-shot language-model ratings of SL pairs, against the popularity shortcut."""
import numpy as np, pandas as pd, json
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
K=pd.read_csv("pairs_key.csv"); S=pd.read_csv("llm_scores.csv"); B=pd.read_csv("pairs_blinded.csv")
D=K.merge(S,on="pair_id").merge(B[["pair_id"]],on="pair_id")
M=pd.read_csv("../exp/ext_meta.csv"); M["screen"]=M.study_origin.astype(str)+"_"+M.cell_line_origin.astype(str)
Fz=np.load("../exp/ext_features.npz",allow_pickle=True); cols=[str(c) for c in Fz["cols"]]
z=np.load("../exp/inputs.npz",allow_pickle=True); gene_ids=z["gene_ids"]
name=pd.read_csv("../kg4sl/data/dbid2name.csv",index_col=1)["name"].to_dict()
sym=np.array([str(name.get(int(g),g)) for g in gene_ids])
M["ga"]=sym[M.i.values]; M["gb"]=sym[M.j.values]
M["pop"]=Fz["F"][:,cols.index("pop_sum")]
slx=np.load("slx_heldout_scores.npy"); M["slx"]=slx
key=lambda a,b: tuple(sorted((a,b)))
idx={ (r.screen,key(r.ga,r.gb)):i for i,r in zip(M.index,M.itertuples()) }
D["popv"]=[M["pop"].iloc[idx[(r.screen,key(r.gene_a,r.gene_b))]] for r in D.itertuples()]
D["slx"]=[M["slx"].iloc[idx[(r.screen,key(r.gene_a,r.gene_b))]] for r in D.itertuples()]
out={"n":len(D),"studies":int(D.study.nunique()),"positives":int(D.label.sum())}
per=[]
for st,g in D.groupby("study"):
    if g.label.nunique()<2: continue
    per.append({"study":st,"n":len(g),"pos":int(g.label.sum()),
        "llm":roc_auc_score(g.label,g.llm_score),
        "popularity":roc_auc_score(g.label,g.popv),
        "model":roc_auc_score(g.label,g.slx),
        "llm_vs_pop_spearman":float(spearmanr(g.llm_score,g.popv).statistic)})
P=pd.DataFrame(per); P.to_csv("llm_per_study.csv",index=False)
print(P.round(3).to_string(index=False))
rs=np.random.RandomState(0)
for a,b in [("llm","popularity"),("llm","model"),("model","popularity")]:
    d=(P[a]-P[b]).values; reps=[d[rs.randint(0,len(d),len(d))].mean() for _ in range(10000)]
    out[f"{a}_minus_{b}"]={"mean":float(d.mean()),
        "ci":[float(np.percentile(reps,2.5)),float(np.percentile(reps,97.5))],
        "improved":f"{int((d>0).sum())}/{len(d)}"}
out["mean_auroc"]={c:float(P[c].mean()) for c in ("llm","popularity","model")}
out["llm_pop_spearman_pooled"]=float(spearmanr(D.llm_score,D.popv).statistic)
out["llm_pop_spearman_per_study_mean"]=float(P.llm_vs_pop_spearman.mean())
# how much of the LLM's accuracy survives removing the popularity component?
resid=[]
for st,g in D.groupby("study"):
    x=np.c_[np.ones(len(g)),g.popv.values]; b_=np.linalg.lstsq(x,g.llm_score.values,rcond=None)[0]
    r=g.llm_score.values-x@b_
    if g.label.nunique()>1: resid.append(roc_auc_score(g.label,r))
out["llm_residualised_on_popularity_auroc"]=float(np.mean(resid))
print(json.dumps(out,indent=1)); json.dump(out,open("llm_summary.json","w"),indent=1)
