"""Per-study screen gains of the re-implemented graph-neural predictors over the
popularity baseline, with study-level bootstrap intervals and the SASE correction
applied to the family of four candidate models."""
import json, numpy as np, pandas as pd
def resid_boot(C, B, rs):
    """B bootstrap means of the rule-centred matrix C (K x G): studies resampled."""
    G = C.shape[1]
    idx = rs.randint(0, G, size=(B, G))
    return C[:, idx].mean(2)          # K x B


def js_shrink(m, var_mean, K):
    """James-Stein shrinkage of the K rule means towards their grand mean."""
    gm = m.mean(); ss = ((m - gm) ** 2).sum()
    if ss <= 0 or K < 4: return np.full_like(m, gm)
    c = max(0.0, 1.0 - (K - 3) * var_mean / ss)
    return gm + c * (m - gm)


def sase_p(D, B=1000, alpha=0.05, rs=None):
    """Adaptive: estimate the bias of the selection step by parametric bootstrap
    from shrunken rule effects plus the data's own residual structure."""
    rs = rs or np.random.RandomState(0)
    K, G = D.shape
    m = D.mean(1); k_hat = int(np.argmax(m)); naive = float(m[k_hat])
    C = D - m[:, None]
    var_mean = float((C ** 2).sum(1).mean() / max(G - 1, 1) / G)   # var of a rule mean
    theta = js_shrink(m, var_mean, K)
    Mb = resid_boot(C, B, rs)                       # K x B null-centred means
    star = theta[:, None] + Mb                      # K x B simulated rule means
    ks = star.argmax(0)
    bias = star.max(0) - theta[ks]                  # selection bias in each replicate
    b = float(bias.mean())
    qhi = float(np.quantile(bias, 1 - alpha / 2)); qlo = float(np.quantile(bias, alpha / 2))
    q1 = float(np.quantile(bias, 1 - alpha))
    return dict(k_hat=k_hat, naive=naive, bias_hat=b, sase=float(naive - b),
                lo=float(naive - qhi), hi=float(naive - qlo),
                certified=bool(naive - q1 > 0), theta_hat=float(theta[k_hat]))


def sase_t(D, B=1000, alpha=0.05, rs=None):
    rs = rs or np.random.RandomState(0)
    m = D.mean(1); k = int(np.argmax(m)); naive = float(m[k])
    nm = resid_boot(D - m[:, None], B, rs).max(0)
    b = float(nm.mean()); q1 = float(np.quantile(nm, 1 - alpha))
    qhi = float(np.quantile(nm, 1 - alpha / 2)); qlo = float(np.quantile(nm, alpha / 2))
    return dict(naive=naive, sase=float(np.sign(naive) * max(0.0, abs(naive) - b)),
                lo=naive - qhi, hi=naive - qlo, certified=bool(naive - q1 > 0))


def nested(D):
    G = D.shape[1]; out = []
    for g in range(G):
        tr = [x for x in range(G) if x != g]
        k = int(np.argmax(D[:, tr].mean(1)))
        out.append(D[k, g])
    return float(np.mean(out)), float(np.std(out, ddof=1) / np.sqrt(G))




def per_study(f):
    d = pd.read_csv(f)
    return d.groupby("study").auroc.mean()

pop = per_study("screens_popularity.csv")
models = ["gcn", "sage", "gat"]
G = {m: per_study(f"screens_{m}.csv") for m in models}
studies = list(pop.index)
rows = []; rs = np.random.RandomState(0)
D = []
for m in models:
    g = (G[m] - pop).reindex(studies).values
    reps = [g[rs.randint(0, len(g), len(g))].mean() for _ in range(10000)]
    rows.append({"model": m, "screen_auroc": float(G[m].mean()), "baseline": float(pop.mean()),
                 "gain": float(g.mean()), "lo": float(np.percentile(reps, 2.5)),
                 "hi": float(np.percentile(reps, 97.5)),
                 "improved": f"{int((g>0).sum())}/{len(g)}"})
    D.append(g)
R = pd.DataFrame(rows); print(R.round(4).to_string(index=False))
D = np.array(D)
sp = sase_p(D, 20000, rs=np.random.RandomState(1))
st = sase_t(D, 20000, rs=np.random.RandomState(2))
nm, nse = nested(D)
out = {"per_model": rows, "family_size": len(models),
       "naive_best": sp["naive"], "selected_model": models[sp["k_hat"]],
       "sase_p": sp["sase"], "sase_p_ci": [sp["lo"], sp["hi"]], "certified": sp["certified"],
       "sase_t": st["sase"], "nested": nm, "nested_se": nse,
       "per_study_gain": {m: {s: float(v) for s, v in (G[m] - pop).items()} for m in models}}
print(json.dumps({k: v for k, v in out.items() if k != "per_study_gain"}, indent=1))
json.dump(out, open("gnn_sase.json", "w"), indent=1)
R.to_csv("gnn_per_study_gain.csv", index=False)
