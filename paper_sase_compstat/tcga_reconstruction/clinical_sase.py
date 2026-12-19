"""SASE on a public multi-site clinical benchmark: UCI heart disease, 4 institutions.

Leave-one-site-out evaluation; a family of K configurations; naive vs nested vs SASE.
"""
import numpy as np, pandas as pd, json, itertools, warnings
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

COLS = ["age","sex","cp","trestbps","chol","fbs","restecg","thalach","exang","oldpeak","slope","ca","thal","num"]
SITES = {"cleveland":"Cleveland Clinic Foundation","hungarian":"Hungarian Institute of Cardiology",
         "switzerland":"University Hospitals Zurich and Basel","va":"VA Medical Center Long Beach"}

def load():
    fr = []
    for s in SITES:
        d = pd.read_csv(f"processed.{s}.data", header=None, names=COLS, na_values="?",
                        skiprows=1 if s == "hungarian" else 0)
        d = d.apply(pd.to_numeric, errors="coerce")
        d["site"] = s
        fr.append(d)
    d = pd.concat(fr, ignore_index=True)
    d["y"] = (d["num"] > 0).astype(int)
    return d.drop(columns=["num"])

FEATS = {
    "all13": COLS[:-1],
    "no_cath": [c for c in COLS[:-1] if c not in ("ca", "thal", "slope")],
    "bedside": ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang"],
}
MODELS = {
    "logreg_l2_C1":   lambda: LogisticRegression(max_iter=2000, C=1.0),
    "logreg_l2_C01":  lambda: LogisticRegression(max_iter=2000, C=0.1),
    "logreg_l1_C1":   lambda: LogisticRegression(max_iter=2000, C=1.0, penalty="l1", solver="liblinear"),
    "rf_200_d3":      lambda: RandomForestClassifier(n_estimators=200, max_depth=3, random_state=0),
    "rf_200_dNone":   lambda: RandomForestClassifier(n_estimators=200, random_state=0),
    "et_200_d5":      lambda: ExtraTreesClassifier(n_estimators=200, max_depth=5, random_state=0),
    "gb_lr01_d2":     lambda: GradientBoostingClassifier(learning_rate=0.1, max_depth=2, random_state=0),
    "gb_lr003_d3":    lambda: GradientBoostingClassifier(learning_rate=0.03, max_depth=3, random_state=0),
    "svm_rbf_C1":     lambda: SVC(probability=True, random_state=0),
    "svm_rbf_C10":    lambda: SVC(C=10, probability=True, random_state=0),
    "knn_15":         lambda: KNeighborsClassifier(15),
    "knn_35":         lambda: KNeighborsClassifier(35),
    "gnb":            lambda: GaussianNB(),
}
IMPUT = {"median": "median", "mean": "mean", "freq": "most_frequent"}


def pipe(mk, strategy):
    return Pipeline([("i", SimpleImputer(strategy=strategy, keep_empty_features=True)), ("s", StandardScaler()), ("m", mk())])


def auc(model, tr, te, cols):
    m = pipe(model, tr[1])
    m.fit(tr[0][cols], tr[0]["y"])
    p = m.predict_proba(te[cols])[:, 1]
    if te["y"].nunique() < 2:
        return np.nan
    return roc_auc_score(te["y"], p)


def main():
    d = load()
    sites = list(SITES)
    configs = [(f, m, im) for f in FEATS for m in MODELS for im in IMPUT]
    print(f"{len(d)} patients, {len(sites)} sites, K = {len(configs)} configurations")
    print(d.groupby("site").agg(n=("y", "size"), prevalence=("y", "mean")).round(3))

    # reference baseline: logistic regression on age + sex only
    base, gains = {}, np.zeros((len(configs), len(sites)))
    raw = np.zeros_like(gains)
    for g, s in enumerate(sites):
        tr, te = d[d.site != s], d[d.site == s]
        base[s] = auc("logreg_l2_C1" and (lambda: LogisticRegression(max_iter=2000)), (tr, "median"), te, ["age", "sex"])
    for k, (f, m, im) in enumerate(configs):
        for g, s in enumerate(sites):
            tr, te = d[d.site != s], d[d.site == s]
            a = auc(MODELS[m], (tr, IMPUT[im]), te, FEATS[f])
            raw[k, g] = a
            gains[k, g] = a - base[s]
    print("baseline (age+sex) AUROC per site:", {s: round(base[s], 3) for s in sites})

    np.save("clin_gains.npy", gains)
    pd.DataFrame(raw, columns=sites, index=[f"{f}|{m}|{im}" for f, m, im in configs]).to_csv("clin_auroc.csv")

    # ---- estimators -------------------------------------------------------
    rs = np.random.RandomState(0)
    K, G = gains.shape
    mean = gains.mean(1)
    khat = int(mean.argmax())
    C = gains - gains.mean(1, keepdims=True)
    B = 10000
    idx = rs.randint(0, G, size=(B, G))
    null_max = C[:, idx].mean(2).max(0)
    sel_level = float(null_max.mean())
    q95 = float(np.quantile(null_max, 0.95))
    naive = float(mean[khat])
    sase_t = float(max(0.0, naive - sel_level))
    certified_t = bool(naive > q95)
    ci = (naive - float(np.quantile(null_max, 0.975)), naive - float(np.quantile(null_max, 0.025)))

    # SASE-P: James-Stein shrunken effects + resampled centred residuals
    var_mean = float((gains.var(1, ddof=1) / G).mean())
    gm = mean.mean(); ss = float(((mean - gm) ** 2).sum())
    c = max(0.0, 1.0 - (K - 3) * var_mean / ss) if ss > 0 else 0.0
    theta = gm + c * (mean - gm)
    star = theta[:, None] + C[:, idx].mean(2)
    bias = star.max(0) - theta[star.argmax(0)]
    sase_p = float(naive - bias.mean())
    ci_p = (naive - float(np.quantile(bias, 0.975)), naive - float(np.quantile(bias, 0.025)))

    # nested leave-one-site-out: choose the configuration inside the training sites
    nested = []
    for g in range(G):
        inner = [j for j in range(G) if j != g]
        kk = int(gains[:, inner].mean(1).argmax())
        nested.append(gains[kk, g])
    nested = np.array(nested)

    # inflation law on this clinical corpus
    rows = []
    for Ks in [1, 2, 4, 8, 16, 32, 64, 117]:
        for rep in range(200):
            sub = rs.choice(K, size=min(Ks, K), replace=False)
            g_out = rs.randint(G)
            inner = [j for j in range(G) if j != g_out]
            kk = sub[gains[np.ix_(sub, inner)].mean(1).argmax()]
            rows.append(dict(k=Ks, reported=gains[np.ix_([kk], inner)].mean(),
                             realised=gains[kk, g_out]))
    inf = pd.DataFrame(rows)
    inf["inflation"] = inf.reported - inf.realised
    curve = inf.groupby("k")[["reported", "realised", "inflation"]].mean()
    slope = np.polyfit(np.log2(curve.index.values), curve["inflation"].values, 1)[0]
    curve.round(4).to_csv("clin_inflation.csv")

    out = dict(
        n_patients=int(len(d)), n_sites=G, K=K,
        baseline_auroc={s: round(base[s], 4) for s in sites},
        selected_config=[f"{configs[khat][0]}|{configs[khat][1]}|{configs[khat][2]}"],
        naive_gain=round(naive, 4), selection_level=round(sel_level, 4),
        sase_t=round(sase_t, 4), sase_t_certified=certified_t,
        sase_t_ci=[round(ci[0], 4), round(ci[1], 4)],
        sase_p=round(sase_p, 4), sase_p_ci=[round(ci_p[0], 4), round(ci_p[1], 4)],
        nested_mean=round(float(nested.mean()), 4),
        nested_se=round(float(nested.std(ddof=1) / np.sqrt(G)), 4),
        per_site_gain_selected={s: round(float(gains[khat, i]), 4) for i, s in enumerate(sites)},
        sites_improved=f"{int((gains[khat] > 0).sum())}/{G}",
        sign_test_floor=round(2.0 ** -G, 4),
        inflation_slope_per_doubling=round(float(slope), 4),
        inflation_at_K1=round(float(curve['inflation'].iloc[0]), 4),
        inflation_at_Kmax=round(float(curve['inflation'].iloc[-1]), 4),
    )
    json.dump(out, open("clin_sase.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
