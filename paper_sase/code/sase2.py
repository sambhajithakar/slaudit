"""SASE-P: adaptive selection-aware estimator (parametric-bootstrap bias correction).
Compared against the naive selected mean, nested leave-one-study-out, and the
fixed-threshold variant SASE-T. Usage: python sase2.py EXPDIR OUTDIR [NSIM]
"""
import sys, json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

E, OUT = sys.argv[1], sys.argv[2]
NSIM = int(sys.argv[3]) if len(sys.argv) > 3 else 300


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


def simulate(G, K, delta, frac=0.05, rho=0.5, sd=0.12, nsim=NSIM, seed=11):
    rs = np.random.RandomState(seed)
    theta = np.zeros(K); theta[:max(1, int(K * frac))] = delta
    rows = []
    for _ in range(nsim):
        u = rs.randn(1, G) * sd * np.sqrt(rho)
        e = rs.randn(K, G) * sd * np.sqrt(1 - rho)
        D = theta[:, None] + u + e
        m = D.mean(1); k = int(np.argmax(m)); tgt = theta[k]
        p = sase_p(D, 800, rs=np.random.RandomState(rs.randint(1 << 30)))
        t = sase_t(D, 800, rs=np.random.RandomState(rs.randint(1 << 30)))
        nmean, nse = nested(D)
        rows.append({"target": tgt, "naive": m[k], "sase_p": p["sase"], "sase_t": t["sase"],
                     "nested": nmean,
                     "cov_p": p["lo"] <= tgt <= p["hi"], "cov_t": t["lo"] <= tgt <= t["hi"],
                     "cov_nested": nmean - 1.96 * nse <= tgt <= nmean + 1.96 * nse,
                     "cert_p": p["certified"], "cert_t": t["certified"],
                     "cert_naive": m[k] > 0, "cert_nested": nmean - 1.96 * nse > 0})
    d = pd.DataFrame(rows)
    out = {"G": G, "K": K, "delta": delta, "nsim": nsim}
    for c in ("naive", "sase_p", "sase_t", "nested"):
        out[f"bias_{c}"] = float((d[c] - d.target).mean())
        out[f"rmse_{c}"] = float(np.sqrt(((d[c] - d.target) ** 2).mean()))
    out["cov_p"] = float(d.cov_p.mean()); out["cov_t"] = float(d.cov_t.mean())
    out["cov_nested"] = float(d.cov_nested.mean())
    for c in ("p", "t", "naive", "nested"):
        out[f"cert_{c}"] = float(d[f"cert_{c}"].mean())
    return out


sims = []
for G in (8, 20, 50):
    for K in (32, 377):
        for delta in (0.0, 0.03, 0.08):
            r = simulate(G, K, delta); sims.append(r)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
            pd.DataFrame(sims).to_csv(f"{OUT}/sase_p_simulation.csv", index=False)

# ---- real data
z = np.load(f"{E}/combo_matrix.npz", allow_pickle=True)
A = z["A"]; studies = [str(s) for s in z["studies"]]; combos = [str(c) for c in z["combos"]]
M = pd.read_csv(f"{E}/ext_meta.csv")
Fz = np.load(f"{E}/ext_features.npz", allow_pickle=True)
cols = [str(c) for c in Fz["cols"]]
M["popsc"] = Fz["F"][:, cols.index("pop_sum")]
M["screen"] = M.study_origin.astype(str) + "_" + M.cell_line_origin.astype(str)
base = {}
for st, g in M.groupby("study_origin"):
    a = [roc_auc_score(h.y, h.popsc) for _, h in g.groupby("screen")
         if h.y.nunique() > 1 and min(h.y.sum(), (1 - h.y).sum()) >= 5]
    if a: base[str(st)] = float(np.mean(a))
bvec = np.array([base[s] for s in studies]); D = A - bvec[None, :]
rp = sase_p(D, 20000, rs=np.random.RandomState(5))
rt = sase_t(D, 20000, rs=np.random.RandomState(6))
nm, nse = nested(D)
real = {"rule": combos[rp["k_hat"]], "baseline_mean": float(bvec.mean()),
        "naive": rp["naive"], "sase_p": rp["sase"], "sase_p_ci": [rp["lo"], rp["hi"]],
        "sase_p_certified": rp["certified"], "bias_hat": rp["bias_hat"],
        "sase_t": rt["sase"], "sase_t_ci": [rt["lo"], rt["hi"]], "sase_t_certified": rt["certified"],
        "nested": nm, "nested_se": nse, "studies": studies,
        "per_study_baseline": {s: float(b) for s, b in zip(studies, bvec)}}
print("REAL", json.dumps(real, indent=1), flush=True)
json.dump(real, open(f"{OUT}/sase_p_real.json", "w"), indent=1)
print("done")
