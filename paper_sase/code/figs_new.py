"""Figures 12-14 for the AIIM revision."""
import json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 300, "savefig.bbox": "tight"})

def save(fig, stem):
    for ext in ("tif", "png", "eps", "pdf"):
        fig.savefig(f"{stem}.{ext}")
    plt.close(fig)

# ---- Fig 12: curated split vs real screens, per model
g = json.load(open("gnn_results.json"))
order = [k for k in ["popularity", "gcn", "sage", "gat"] if k in g]
lab = {"popularity": "gene popularity\n(no training)", "gcn": "GCN encoder\n+ bilinear decoder",
       "sage": "GraphSAGE encoder", "gat": "graph-attention encoder"}
fig, ax = plt.subplots(figsize=(5.2, 2.6))
x = np.arange(len(order)); w = 0.26
ax.bar(x - w, [g[k]["curated_auroc"] for k in order], w, label="curated split (published protocol)", color="#4878a8")
ax.bar(x, [g[k].get("curated_auroc_degmatched", np.nan) for k in order], w, label="curated split, degree-matched negatives", color="#9ab8d4")
ax.bar(x + w, [g[k]["screen_auroc"] for k in order], w, label="real screens (within-screen)", color="#c44e52")
ax.axhline(0.5, ls=":", c="k", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels([lab[k] for k in order], fontsize=7)
ax.set_ylabel("AUROC"); ax.set_ylim(0.4, 1.0)
ax.legend(fontsize=6.5, frameon=False, loc="upper right")
save(fig, "Fig12")

# ---- Fig 13: estimator validation
s = pd.read_csv("sase_p_simulation.csv")
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
nul = s[s.delta == 0]
for ax, (col, ttl) in zip(axes[:2], [("bias", "bias under the null"), ("rmse", "RMSE under the null")]):
    for m, c, lb in [("naive", "#c44e52", "naive selected mean"), ("nested", "#dd8452", "nested LOSO"),
                     ("sase_t", "#55a868", "SASE-T"), ("sase_p", "#4878a8", "SASE-P")]:
        for K, ls in [(32, "--"), (377, "-")]:
            d = nul[nul.K == K]
            ax.plot(d.G, d[f"{col}_{m}"], ls, marker="o", ms=3, color=c,
                    label=f"{lb}, K={K}" if K == 377 else None)
    ax.set_xlabel("studies G"); ax.set_ylabel(ttl); ax.set_xticks([8, 20, 50])
axes[0].legend(fontsize=6, frameon=False)
ax = axes[2]
for m, c, lb in [("cert_naive", "#c44e52", "naive"), ("cert_nested", "#dd8452", "nested LOSO"),
                 ("cert_t", "#55a868", "SASE-T"), ("cert_p", "#4878a8", "SASE-P")]:
    if m not in s.columns: continue
    d = s[(s.delta == 0) & (s.K == 377)]
    ax.plot(d.G, d[m], marker="o", ms=3, color=c, label=lb)
ax.axhline(0.05, ls=":", c="k", lw=0.8)
ax.set_xlabel("studies G"); ax.set_ylabel("false certification rate\n(no true gain)")
ax.set_xticks([8, 20, 50]); ax.set_ylim(0, 1.05); ax.legend(fontsize=6, frameon=False)
save(fig, "Fig13")

# ---- Fig 14: clinically anchored evaluation
ci = json.load(open("clinical_precision_ci.json"))
R = pd.read_csv("clinical_subset_loso.csv")
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.4))
ax = axes[0]
ks = [10, 20, 50]
ax.bar(np.arange(3) - 0.2, [ci[f"k={k}"]["slx"] for k in ks], 0.4, label="held-out model", color="#4878a8")
ax.bar(np.arange(3) + 0.2, [ci[f"k={k}"]["pop"] for k in ks], 0.4, label="popularity", color="#c44e52")
for i, k in enumerate(ks):
    ax.hlines(ci[f"k={k}"]["base_rate"], i - 0.42, i + 0.42, color="k", ls=":", lw=1)
ax.set_xticks(range(3)); ax.set_xticklabels([f"top {k}" for k in ks])
ax.set_ylabel("precision among pairs with a\nclinically used compound")
ax.legend(fontsize=6.5, frameon=False)
ax = axes[1]
ax.scatter(R.pop_actionable, R.slx_actionable, s=18, color="#4878a8")
lim = [0.25, 0.95]; ax.plot(lim, lim, ls=":", c="k", lw=0.8)
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("popularity AUROC (actionable pairs)")
ax.set_ylabel("model AUROC (actionable pairs)")
save(fig, "Fig14")
print("figures written")
