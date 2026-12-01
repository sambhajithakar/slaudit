"""Draw a blinded sample of gene pairs for a zero-shot language-model rating.
Writes pairs_blinded.csv (symbols only, shuffled) and pairs_key.csv (labels; NOT to be read
before the ratings are recorded)."""
import numpy as np, pandas as pd
E="../exp"; KG="../kg4sl/data"
M=pd.read_csv(f"{E}/ext_meta.csv"); M["screen"]=M.study_origin.astype(str)+"_"+M.cell_line_origin.astype(str)
z=np.load(f"{E}/inputs.npz",allow_pickle=True); gene_ids=z["gene_ids"]
name=pd.read_csv(f"{KG}/dbid2name.csv",index_col=1)["name"].to_dict()
sym=np.array([str(name.get(int(g),g)) for g in gene_ids])
rs=np.random.RandomState(42); rows=[]
for st,g in M.groupby("study_origin"):
    # the screen of this study with the most positives
    sc=g.groupby("screen").y.sum().idxmax(); h=g[g.screen==sc]
    pos=h[h.y==1]; neg=h[h.y==0]
    k=min(20,len(pos),len(neg))
    if k<8: continue
    take=pd.concat([pos.sample(k,random_state=1),neg.sample(k,random_state=1)])
    for r in take.itertuples():
        rows.append({"study":str(st),"screen":sc,"cell_line":sc.split("_",1)[1],
                     "gene_a":sym[r.i],"gene_b":sym[r.j],"label":int(r.y)})
D=pd.DataFrame(rows).sample(frac=1,random_state=7).reset_index(drop=True)
D["pair_id"]=["P%03d"%i for i in range(len(D))]
D[["pair_id","label","study","screen","gene_a","gene_b"]].to_csv("pairs_key.csv",index=False)
D[["pair_id","cell_line","gene_a","gene_b"]].to_csv("pairs_blinded.csv",index=False)
print(len(D),"pairs;",D.study.nunique(),"studies")
