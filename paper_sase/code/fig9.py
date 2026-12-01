import pandas as pd, numpy as np, json, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":8,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":300,"savefig.bbox":"tight"})
d=pd.read_csv("tcga_sase.csv"); h=json.load(open("clin_sase.json"))
rows=[dict(task="Heart disease (UCI)",G=h["n_sites"],naive=h["naive_gain"],sase=h["sase_t"],
           lo=h["sase_t_ci"][0],hi=h["sase_t_ci"][1],cert=True,slope=h["inflation_slope_per_doubling"])]
NAME={"lung":"Lung","breast":"Breast","headneck":"Head and neck","kidney":"Kidney",
      "glioma":"Glioma","ovary":"Ovary","pan-cancer (pooled)":"Pan-cancer (pooled)"}
for _,r in d.iterrows():
    rows.append(dict(task=NAME.get(r.cohort,r.cohort),G=r.n_sites,naive=r.naive,sase=r.sase,
                     lo=r.ci_lo,hi=r.ci_hi,cert=bool(r.certified),slope=r.inflation_slope))
D=pd.DataFrame(rows).sort_values("G")
fig,ax=plt.subplots(1,2,figsize=(7.2,3.0),gridspec_kw={"width_ratios":[2.1,1]})
y=np.arange(len(D))
ax[0].hlines(y,D.lo,D.hi,color="#4878a8",lw=1.4)
ax[0].scatter(D.naive,y,marker="o",s=26,facecolor="none",edgecolor="#c44e52",label="naive selected gain")
ax[0].scatter(D.sase,y,marker="D",s=26,color="#4878a8",label="SASE (95 % CI)")
for i,(_,r) in enumerate(D.iterrows()):
    ax[0].text(max(r.hi,r.naive)+0.012,i,("certified" if r.cert else "not certified"),va="center",fontsize=6,
               color=("#2d6a4f" if r.cert else "#888"))
ax[0].axvline(0,color="k",lw=.8,ls=":")
ax[0].set_yticks(y); ax[0].set_yticklabels([f"{t} (G={g})" for t,g in zip(D.task,D.G)])
ax[0].set_xlabel("gain over the clinical baseline (AUROC)")
ax[0].set_xlim(-0.2,0.47); ax[0].legend(fontsize=6,frameon=False,loc="lower right")
ax[1].barh(y,D.slope,color="#8c8c8c")
ax[1].axvline(0.0086,color="#c44e52",ls="--",lw=1)
ax[1].text(0.0088,len(D)-1.4,"0.0086\n(SL screens)",fontsize=6,color="#c44e52")
ax[1].set_yticks(y); ax[1].set_yticklabels([])
ax[1].set_xlabel("inflation per doubling of K")
for e in ("tif","png","eps","pdf"): fig.savefig(f"Figure9.{e}")
print(D.to_string(index=False))
