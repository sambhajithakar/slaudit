"""SASE: selection-aware shrinkage estimator for reported model gains.
Theory check, simulation validation, and application to the real 377-rule family.
Usage: python sase.py EXPDIR OUTDIR
"""
import sys, json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

E, OUT = sys.argv[1], sys.argv[2]
rng = np.random.RandomState(0)

# ---------------------------------------------------------------- estimator
def null_max(D, B=2000, mode="boot", rs=None):
    """Null distribution of max_k mean_g(gain) for THIS family of K rules.
    Each rule's own mean is removed first, so every true effect is zero; the
    remaining spread is the family's dispersion and between-rule correlation."""
    rs = rs or np.random.RandomState(0)
    C = D - D.mean(1, keepdims=True)
    G = D.shape[1]
    if mode == "boot":                       # cluster bootstrap over studies
        idx = rs.randint(0, G, size=(B, G))
        M = C[:, idx].mean(2)                # K x B
    else:                                    # study-level sign flips
        S = rs.choice([-1.0, 1.0], size=(B, G))
        M = (C @ S.T) / G
    return M.max(0)

def sase(D, B=2000, alpha=0.05, mode="boot", rs=None):
    """Selection-aware shrinkage estimator.
    point  : the selected mean soft-thresholded at the family's selection level
    L, U   : interval obtained by inverting the null max distribution
    certify: L > 0  (a one-sided max-statistic test at level alpha)"""
    rs = rs or np.random.RandomState(0)
    m = D.mean(1); k_hat = int(np.argmax(m)); naive = float(m[k_hat])
    nm = null_max(D, B, mode, rs)
    b = float(nm.mean()); qhi = float(np.quantile(nm, 1 - alpha / 2))
    qlo = float(np.quantile(nm, alpha / 2)); q1 = float(np.quantile(nm, 1 - alpha))
    point = float(np.sign(naive) * max(0.0, abs(naive) - b))
    return dict(k_hat=k_hat, naive=naive, selection_level=b, q95=q1, sase=point,
                lo=naive - qhi, hi=naive - qlo, certified=bool(naive - q1 > 0))

def nested(D):
    """leave-one-study-out: select on G-1 studies, report the held-out gain."""
    G = D.shape[1]; out = []
    for g in range(G):
        tr = [x for x in range(G) if x != g]
        k = int(np.argmax(D[:, tr].mean(1)))
        out.append(D[k, g])
    return float(np.mean(out)), np.array(out)

# ---------------------------------------------------------------- theory check
def growth(K_list, G=8, sd=0.12, rho=0.5, reps=400):
    rows = []
    for K in K_list:
        mx = []
        for _ in range(reps):
            u = rng.randn(1, G) * sd * np.sqrt(rho)
            e = rng.randn(K, G) * sd * np.sqrt(1 - rho)
            mx.append((u + e).mean(1).max())
        rows.append({"K": K, "log2K": np.log2(K), "E_max": np.mean(mx)})
    df = pd.DataFrame(rows)
    sl, ic = np.polyfit(df.log2K, df.E_max, 1)
    return df, float(sl), float(ic)

K_list = [2, 4, 8, 16, 32, 64, 128, 256, 377, 512, 1024, 1885]
gdf, slope, icpt = growth(K_list)
gdf.to_csv(f"{OUT}/sase_theory_growth.csv", index=False)
print(f"theory: E[max] grows {slope:.4f} AUROC per doubling (intercept {icpt:.4f})", flush=True)

# ---------------------------------------------------------------- simulation
def simulate(G, K, delta, rho=0.5, sd=0.12, nsim=300, seed=7):
    rs = np.random.RandomState(seed)
    theta = np.zeros(K)
    if delta > 0:
        theta[:max(1, K // 20)] = delta          # 5% of the family really helps
    rows = []
    for s in range(nsim):
        u = rs.randn(1, G) * sd * np.sqrt(rho)
        e = rs.randn(K, G) * sd * np.sqrt(1 - rho)
        D = theta[:, None] + u + e
        m = D.mean(1); k = int(np.argmax(m))
        r = sase(D, B=1000, rs=np.random.RandomState(rs.randint(1 << 30)))
        rf = sase(D, B=1000, mode="flip", rs=np.random.RandomState(rs.randint(1 << 30)))
        nst, _ = nested(D)
        rows.append({"naive": m[k], "sase": r["sase"], "nested": nst,
                     "target": theta[k], "lo": r["lo"], "hi": r["hi"],
                     "cover": r["lo"] <= theta[k] <= r["hi"], "certified": r["certified"],
                     "sase_flip": rf["sase"], "certified_flip": rf["certified"],
                     "cover_flip": rf["lo"] <= theta[k] <= rf["hi"]})
    df = pd.DataFrame(rows)
    return {"G": G, "K": K, "delta": delta, "rho": rho, "nsim": nsim,
            "bias_naive": float((df.naive - df.target).mean()),
            "bias_nested": float((df.nested - df.target).mean()),
            "bias_sase": float((df.sase - df.target).mean()),
            "rmse_naive": float(np.sqrt(((df.naive - df.target) ** 2).mean())),
            "rmse_nested": float(np.sqrt(((df.nested - df.target) ** 2).mean())),
            "rmse_sase": float(np.sqrt(((df.sase - df.target) ** 2).mean())),
            "coverage_sase": float(df.cover.mean()),
            "certify_rate": float(df.certified.mean()),
            "coverage_flip": float(df.cover_flip.mean()),
            "certify_rate_flip": float(df.certified_flip.mean()),
            "bias_flip": float((df.sase_flip - df.target).mean()),
            "rmse_flip": float(np.sqrt(((df.sase_flip - df.target) ** 2).mean()))}

sims = []
for G in (8, 20, 50):
    for K in (32, 377):
        for delta in (0.0, 0.03, 0.08):
            r = simulate(G, K, delta, nsim=200)
            sims.append(r); print(r, flush=True)
            pd.DataFrame(sims).to_csv(f"{OUT}/sase_simulation.csv", index=False)

# ---------------------------------------------------------------- real data
z = np.load(f"{E}/combo_matrix.npz", allow_pickle=True)
A = z["A"]; studies = [str(s) for s in z["studies"]]; combos = [str(c) for c in z["combos"]]
M = pd.read_csv(f"{E}/ext_meta.csv")
Fz = np.load(f"{E}/ext_features.npz", allow_pickle=True)
cols = [str(c) for c in Fz["cols"]]; pop = Fz["F"][:, cols.index("pop_sum")]
M["popsc"] = pop; M["screen"] = M.study_origin.astype(str) + "_" + M.cell_line_origin.astype(str)
base = {}
for st, g in M.groupby("study_origin"):
    a = [roc_auc_score(h.y, h.popsc) for _, h in g.groupby("screen")
         if h.y.nunique() > 1 and min(h.y.sum(), (1 - h.y).sum()) >= 5]
    if a: base[str(st)] = float(np.mean(a))
bvec = np.array([base[s] for s in studies])
D = A - bvec[None, :]
real = sase(D, B=20000, rs=np.random.RandomState(3))
real_flip = sase(D, B=20000, mode="flip", rs=np.random.RandomState(4))
real["rule"] = combos[real["k_hat"]]
real["nested_mean"] = nested(D)[0]
real["baseline_mean"] = float(bvec.mean())
print("real:", real, flush=True)
print("real flip:", real_flip, flush=True)

# published claims, corrected with the selection level implied by their own
# reported configuration count (metrics x variants x baselines)
lit = pd.read_csv(f"{E}/literature_audit.csv")
lit["selection_level_est"] = icpt + slope * np.log2(lit.configurations_lower_bound.clip(lower=1))
lit.to_csv(f"{OUT}/sase_published_correction.csv", index=False)

json.dump({"theory_slope_per_doubling": slope, "theory_intercept": icpt,
           "real": real, "real_flip": real_flip, "studies": studies}, open(f"{OUT}/sase_results.json", "w"), indent=1)
print("done")
