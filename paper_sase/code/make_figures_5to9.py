"""Regenerates Figures 5-9 from the released derived data (DATA/), at 1000 dpi, RGB, LZW TIFF.
Usage: python make_figures.py   (run inside a folder holding the DATA files)"""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.spines.top":False,"axes.spines.right":False,
                     "savefig.bbox":"tight","savefig.pad_inches":0.04})
DPI=1000
def save(fig, stem):
    fig.savefig(f"{stem}.png", dpi=DPI); fig.savefig(f"{stem}.pdf"); plt.close(fig)
    Image.open(f"{stem}.png").convert("RGB").save(f"{stem}.tif", compression="tiff_lzw", dpi=(DPI,DPI))

# Figure 5
g=json.load(open("gnn_results.json")); order=["popularity","gcn","sage","gat"]
lab={"popularity":"Gene popularity\n(no training)","gcn":"GCN encoder +\nbilinear decoder","sage":"GraphSAGE\nencoder","gat":"Graph-attention\nencoder"}
fig,ax=plt.subplots(figsize=(6.0,3.0)); x=np.arange(4); w=0.26
ax.bar(x-w,[g[k]["curated_auroc"] for k in order],w,label="Curated split (published protocol)",color="#1f4e79")
ax.bar(x,[g[k]["curated_auroc_degmatched"] for k in order],w,label="Curated split, degree-matched negatives",color="#8fb3d9")
ax.bar(x+w,[g[k]["screen_auroc"] for k in order],w,label="Combinatorial CRISPR screens (within-screen)",color="#c0392b")
ax.axhline(0.5,ls=":",c="k",lw=0.8); ax.set_xticks(x); ax.set_xticklabels([lab[k] for k in order])
ax.set_ylabel("AUROC"); ax.set_ylim(0.4,1.0)
ax.legend(fontsize=7,frameon=False,loc="upper center",bbox_to_anchor=(0.5,1.2),ncol=2)
save(fig,"Figure5")

# Figure 6
s=pd.read_csv("sase_p_simulation.csv"); nul=s[s.delta==0]
M=[("naive","#c0392b","Naive selected mean"),("nested","#e67e22","Nested leave-one-study-out"),("sase_t","#27ae60","SASE-T"),("sase_p","#1f4e79","SASE-P")]
fig,axes=plt.subplots(1,3,figsize=(7.4,2.6)); fig.subplots_adjust(wspace=0.45)
for ax,(col,ttl) in zip(axes[:2],[("bias","Bias under the null (AUROC)"),("rmse","RMSE under the null (AUROC)")]):
    for m,c,lb in M:
        for K,ls in [(32,"--"),(377,"-")]:
            d=nul[nul.K==K]; ax.plot(d.G,d[f"{col}_{m}"],ls,marker="o",ms=3,color=c,lw=1.2)
    ax.set_xlabel("Number of studies, G"); ax.set_ylabel(ttl); ax.set_xticks([8,20,50])
ax=axes[2]
for m,c,lb in [("cert_naive","#c0392b","Naive"),("cert_nested","#e67e22","Nested"),("cert_t","#27ae60","SASE-T"),("cert_p","#1f4e79","SASE-P")]:
    for K,ls in [(32,"--"),(377,"-")]:
        d=s[(s.delta==0)&(s.K==K)]; ax.plot(d.G,d[m],ls,marker="o",ms=3,color=c,lw=1.2)
ax.axhline(0.05,ls=":",c="k",lw=0.8); ax.set_xlabel("Number of studies, G"); ax.set_ylabel("Rate of certifying a null gain")
ax.set_xticks([8,20,50]); ax.set_ylim(0,1.05)
from matplotlib.lines import Line2D
h=[Line2D([],[],color=c,marker="o",ms=3,label=lb) for _,c,lb in M]+[Line2D([],[],color="grey",ls="-",label="K = 377"),Line2D([],[],color="grey",ls="--",label="K = 32")]
fig.legend(handles=h,loc="upper center",ncol=6,frameon=False,fontsize=7,bbox_to_anchor=(0.5,1.08))
save(fig,"Figure6")

# Figure 7
ci=json.load(open("clinical_precision_ci.json")); R=pd.read_csv("clinical_subset_loso.csv")
fig,axes=plt.subplots(1,2,figsize=(7.0,2.8)); fig.subplots_adjust(wspace=0.35); ax=axes[0]; ks=[10,20,50]
ax.bar(np.arange(3)-0.2,[ci[f"k={k}"]["slx"] for k in ks],0.4,label="Held-out model",color="#1f4e79")
ax.bar(np.arange(3)+0.2,[ci[f"k={k}"]["pop"] for k in ks],0.4,label="Popularity baseline",color="#c0392b")
for i,k in enumerate(ks): ax.hlines(ci[f"k={k}"]["base_rate"],i-0.42,i+0.42,color="k",ls=":",lw=1,label="Base rate" if i==0 else None)
ax.set_xticks(range(3)); ax.set_xticklabels([f"Top {k}" for k in ks]); ax.set_ylim(0,0.3)
ax.set_ylabel("Precision among drug-reachable pairs"); ax.legend(fontsize=7,frameon=False,loc="upper right",ncol=1)
ax.text(-0.12,1.02,"a",transform=ax.transAxes,fontweight="bold",fontsize=10)
ax=axes[1]; ax.scatter(R.pop_actionable,R.slx_actionable,s=20,color="#1f4e79")
lim=[0.25,0.95]; ax.plot(lim,lim,ls=":",c="k",lw=0.8); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("Popularity AUROC (drug-reachable pairs)"); ax.set_ylabel("Model AUROC (drug-reachable pairs)")
ax.text(-0.15,1.02,"b",transform=ax.transAxes,fontweight="bold",fontsize=10)
save(fig,"Figure7")

# Figure 8
P=pd.read_csv("conformal_per_study.csv"); P=P[P.score=="model"]; S=pd.read_csv("conformal_summary.csv"); S=S[S.score=="model"]
col={"pooled":"#c0392b","cluster-conservative":"#e67e22","cluster-adjusted":"#1f4e79"}
name={"pooled":"Pooled (standard split conformal)","cluster-conservative":"Cluster-conservative","cluster-adjusted":"Cluster-adjusted"}
fig,axes=plt.subplots(1,3,figsize=(7.4,2.7),sharey=True); fig.subplots_adjust(wspace=0.12)
for ax,a in zip(axes,[0.1,0.2,0.3]):
    for key,c in col.items():
        d=P[(P.alpha==a)&P.rule.str.startswith(key)]; m=S[(S.alpha==a)&S.rule.str.startswith(key)].iloc[0]
        ax.scatter(d.realised_fnr,d.shortlist_frac,s=14,color=c,alpha=0.75)
        ax.scatter(m.mean_fnr,m.mean_shortlist,s=60,marker="D",color=c,edgecolor="k",lw=0.6,zorder=3)
    ax.axvline(a,ls="--",c="k",lw=0.8); ax.axhline(1-a,ls=":",c="grey",lw=0.9)
    ax.set_title(f"Target miss rate α = {a}",fontsize=8); ax.set_xlabel("Realised miss rate")
axes[0].set_ylabel("Shortlist size (fraction of screen)")
h=[Line2D([],[],color=c,marker="o",ls="",label=name[k]) for k,c in col.items()]+[Line2D([],[],color="grey",ls=":",label="Random selection at 1 − α"),Line2D([],[],color="k",marker="D",ls="",mfc="w",label="Mean over studies")]
fig.legend(handles=h,loc="upper center",ncol=3,frameon=False,fontsize=7,bbox_to_anchor=(0.5,1.12))
save(fig,"Figure8")

# Figure 9
d=pd.read_csv("tcga_sase.csv"); h=json.load(open("clin_sase.json"))
rows=[dict(task="Heart disease (UCI)",G=h["n_sites"],naive=h["naive_gain"],sase=h["sase_t"],lo=h["sase_t_ci"][0],hi=h["sase_t_ci"][1],cert=bool(h["sase_t_certified"]),slope=h["inflation_slope_per_doubling"])]
NAME={"lung":"Lung","breast":"Breast","headneck":"Head and neck","kidney":"Kidney","glioma":"Glioma","ovary":"Ovary","pan-cancer (pooled)":"Pan-cancer (pooled)"}
for _,r in d.iterrows(): rows.append(dict(task=NAME.get(r.cohort,r.cohort),G=r.n_sites,naive=r.naive,sase=r.sase,lo=r.ci_lo,hi=r.ci_hi,cert=bool(r.certified),slope=r.inflation_slope))
D=pd.DataFrame(rows).sort_values("G").reset_index(drop=True)
fig,ax=plt.subplots(1,2,figsize=(7.4,3.3),gridspec_kw={"width_ratios":[2.2,1]}); fig.subplots_adjust(wspace=0.10); y=np.arange(len(D))
ax[0].hlines(y,D.lo,D.hi,color="#1f4e79",lw=1.4)
ax[0].scatter(D.naive,y,marker="o",s=30,facecolor="white",edgecolor="#c0392b",lw=1.2,label="Naive selected gain",zorder=3)
ax[0].scatter(D.sase,y,marker="D",s=28,color="#1f4e79",label="SASE-T estimate with 95% interval",zorder=3)
for i,r in D.iterrows():
    ax[0].text(max(r.hi,r.naive)+0.015,i,("certified" if r.cert else "not certified"),va="center",fontsize=7,color=("#145a32" if r.cert else "#555555"))
ax[0].axvline(0,color="k",lw=.8,ls=":"); ax[0].set_yticks(y); ax[0].set_yticklabels([f"{t} (G = {g})" for t,g in zip(D.task,D.G)])
ax[0].set_xlabel("Gain over the age-and-sex baseline (AUROC)"); ax[0].set_xlim(-0.2,0.48); ax[0].set_xticks([-0.2,-0.1,0,0.1,0.2,0.3,0.4])
ax[0].legend(fontsize=7,frameon=False,loc="upper center",bbox_to_anchor=(0.5,1.13),ncol=2)
ax[0].text(-0.02,1.10,"a",transform=ax[0].transAxes,fontweight="bold",fontsize=10,ha="right")
ax[1].barh(y,D.slope,color="#8c8c8c"); ax[1].axvline(0.0086,color="#c0392b",ls="--",lw=1)
ax[1].text(0.0089,-0.6,"0.0086\nSL screens",fontsize=7,color="#c0392b",va="bottom")
ax[1].set_xticks([0,0.005,0.010]); ax[1].set_xticklabels(["0","0.005","0.010"]); ax[1].set_yticks(y); ax[1].set_yticklabels([]); ax[1].set_xlabel("Inflation per doubling of K (AUROC)")
ax[1].text(-0.02,1.10,"b",transform=ax[1].transAxes,fontweight="bold",fontsize=10,ha="right")
save(fig,"Figure9")
print("ok")
