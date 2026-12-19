"""SASE across several TCGA clinical cohorts; the cluster is the contributing institution."""
import json, re, numpy as np, pandas as pd, warnings, sys
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
from clinical_sase import MODELS, IMPUT, pipe  # reuse the same family

HORIZON = 1095  # 3-year mortality
SURV = json.load(open("tcga_survival.json"))

STAGE = {"Stage I":1,"Stage IA":1,"Stage IB":1,"Stage II":2,"Stage IIA":2,"Stage IIB":2,"Stage IIC":2,
         "Stage III":3,"Stage IIIA":3,"Stage IIIB":3,"Stage IIIC":3,"Stage IV":4,"Stage IVA":4,
         "Stage IVB":4,"Stage IVC":4,"Stage X":np.nan}
GRADE = {"G1":1,"G2":2,"G3":3,"G4":4,"GX":np.nan,"GB":np.nan,"High Grade":3,"Low Grade":1}


def ordinal(v, pref):
    if not isinstance(v, str):
        return np.nan
    m = re.match(pref + r"(\d)", v)
    return float(m.group(1)) if m else np.nan


def build(hits):
    rows = []
    for h in hits:
        dem = h.get("demographic") or {}
        sid = h.get("submitter_id")
        dgs = [d for d in (h.get("diagnoses") or []) if d.get("ajcc_pathologic_stage") or d.get("ajcc_pathologic_t")]
        dg = dgs[0] if dgs else ((h.get("diagnoses") or [{}])[0])
        ex = (h.get("exposures") or [{}])[0]
        tss = (h.get("tissue_source_site") or {}).get("code")
        t = SURV.get(sid)
        if t is None:
            continue
        time_d, censored = t
        if (not censored) and time_d <= HORIZON:
            y = 1
        elif time_d >= HORIZON:
            y = 0
        else:
            continue
        rows.append(dict(
            site=tss, project=(h.get("project") or {}).get("project_id"), y=y,
            age=dem.get("age_at_index"),
            male=1.0 if dem.get("sex_at_birth") == "male" else (0.0 if dem.get("sex_at_birth") == "female" else np.nan),
            white=1.0 if dem.get("race") == "white" else 0.0,
            black=1.0 if dem.get("race") == "black or african american" else 0.0,
            asian=1.0 if dem.get("race") == "asian" else 0.0,
            stage=STAGE.get(dg.get("ajcc_pathologic_stage"), np.nan),
            t=ordinal(dg.get("ajcc_pathologic_t"), "T"),
            n=ordinal(dg.get("ajcc_pathologic_n"), "N"),
            m=ordinal(dg.get("ajcc_pathologic_m"), "M"),
            grade=GRADE.get(dg.get("tumor_grade"), np.nan),
            prior=1.0 if dg.get("prior_malignancy") == "yes" else 0.0,
            packyears=ex.get("pack_years_smoked"),
        ))
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    for c in ["age","male","white","black","asian","stage","t","n","m","grade","prior","packyears"]:
        d[c] = pd.to_numeric(d[c], errors="coerce").astype(float)
    d["proj2"] = (d.project == sorted(d.project.dropna().unique())[-1]).astype(float) if d.project.nunique() > 1 else 0.0
    return d.dropna(subset=["site", "age", "male"])


FEATS = {
    "all": ["age","male","white","black","asian","stage","t","n","m","grade","prior","packyears","proj2"],
    "stage_demo": ["age","male","stage","t","n","m","proj2"],
    "demo": ["age","male","white","black","asian","prior","proj2"],
}


def auroc_or_nan(y, p):
    return roc_auc_score(y, p) if len(set(y)) > 1 else np.nan


def run_cohort(name, d, min_n=25, rs=None):
    counts = d.groupby("site").agg(n=("y", "size"), pos=("y", "sum"))
    keep = counts[(counts.n >= min_n) & (counts.pos >= 3) & (counts.n - counts.pos >= 3)].index.tolist()
    d = d[d.site.isin(keep)]
    G = len(keep)
    if G < 6:
        return None
    configs = [(f, m, im) for f in FEATS for m in MODELS for im in IMPUT]
    gains = np.full((len(configs), G), np.nan)
    base = {}
    for g, s in enumerate(keep):
        tr, te = d[d.site != s], d[d.site == s]
        from sklearn.linear_model import LogisticRegression
        mk = lambda: LogisticRegression(max_iter=2000)
        m = pipe(mk, "median"); m.fit(tr[["age", "male"]], tr.y)
        base[s] = auroc_or_nan(te.y, m.predict_proba(te[["age", "male"]])[:, 1])
    for k, (f, mm, im) in enumerate(configs):
        for g, s in enumerate(keep):
            tr, te = d[d.site != s], d[d.site == s]
            mdl = pipe(MODELS[mm], IMPUT[im]); mdl.fit(tr[FEATS[f]], tr.y)
            gains[k, g] = auroc_or_nan(te.y, mdl.predict_proba(te[FEATS[f]])[:, 1]) - base[s]
    ok = ~np.isnan(gains).any(0)
    gains, sites = gains[:, ok], [s for s, o in zip(keep, ok) if o]
    G = gains.shape[1]
    if G < 6:
        return None
    return estimate(name, gains, sites, configs, d, base, rs)


def estimate(name, gains, sites, configs, d, base, rs):
    pd.DataFrame(gains, index=['|'.join(c) for c in configs], columns=sites).to_csv(f'gains_{name.split()[0]}.csv')
    K, G = gains.shape
    mean = gains.mean(1); khat = int(mean.argmax())
    C = gains - gains.mean(1, keepdims=True)
    B = 10000; idx = rs.randint(0, G, size=(B, G))
    nm = C[:, idx].mean(2).max(0)
    sel = float(nm.mean()); q95 = float(np.quantile(nm, .95))
    naive = float(mean[khat])
    var_mean = float((gains.var(1, ddof=1) / G).mean())
    gm = mean.mean(); ss = float(((mean - gm) ** 2).sum())
    c = max(0.0, 1 - (K - 3) * var_mean / ss) if ss > 0 else 0.0
    theta = gm + c * (mean - gm)
    star = theta[:, None] + C[:, idx].mean(2)
    bias = star.max(0) - theta[star.argmax(0)]
    nested = np.array([gains[int(gains[:, [j for j in range(G) if j != g]].mean(1).argmax()), g] for g in range(G)])
    # inflation curve
    rows = []
    for Ks in [1, 2, 4, 8, 16, 32, 64, K]:
        for _ in range(150):
            sub = rs.choice(K, size=min(Ks, K), replace=False)
            go = rs.randint(G); inner = [j for j in range(G) if j != go]
            kk = sub[gains[np.ix_(sub, inner)].mean(1).argmax()]
            rows.append((Ks, gains[np.ix_([kk], inner)].mean(), gains[kk, go]))
    inf = pd.DataFrame(rows, columns=["k", "reported", "realised"])
    inf["inflation"] = inf.reported - inf.realised
    cur = inf.groupby("k")[["reported", "realised", "inflation"]].mean()
    slope = float(np.polyfit(np.log2(cur.index.values), cur["inflation"].values, 1)[0])
    return dict(cohort=name, n_patients=int(len(d)), n_sites=G, K=K,
                event_rate=round(float(d.y.mean()), 3),
                mean_baseline=round(float(np.mean(list(base.values()))), 3),
                selected="|".join(configs[khat]),
                naive=round(naive, 4), selection_level=round(sel, 4),
                sase=round(max(0.0, naive - sel), 4),
                certified=bool(naive > q95),
                ci_lo=round(naive - float(np.quantile(nm, .975)), 4),
                ci_hi=round(naive - float(np.quantile(nm, .025)), 4),
                sase_p=round(naive - float(bias.mean()), 4),
                nested=round(float(nested.mean()), 4),
                nested_se=round(float(nested.std(ddof=1) / np.sqrt(G)), 4),
                sites_improved=f"{int((gains[khat] > 0).sum())}/{G}",
                inflation_slope=round(slope, 4),
                inflation_K1=round(float(cur['inflation'].iloc[0]), 4),
                inflation_Kmax=round(float(cur['inflation'].iloc[-1]), 4)), cur


if __name__ == "__main__":
    raw = json.load(open("tcga_clinical.json"))
    rs = np.random.RandomState(0)
    res, curves, alld = [], {}, []
    for name, hits in raw.items():
        d = build(hits)
        if d.empty:
            continue
        d = d.copy(); d["cohort"] = name
        alld.append(d)
        try:
            out = run_cohort(name, d, min_n=15, rs=rs)
        except Exception as e:
            print(name, "failed:", e, flush=True); continue
        if out is None:
            print(f"{name}: fewer than 6 usable institutions", flush=True); continue
        r, cur = out
        res.append(r); curves[name] = cur
        print(json.dumps(r), flush=True)

    # pooled pan-cancer task: one model, many institutions
    P = pd.concat(alld, ignore_index=True)
    for c in sorted(P.cohort.unique())[1:]:
        P["c_" + c] = (P.cohort == c).astype(float)
    dum = [c for c in P.columns if c.startswith("c_")]
    for k in FEATS:
        FEATS[k] = FEATS[k] + dum
    out = run_cohort("pan-cancer (pooled)", P, min_n=25, rs=rs)
    if out is not None:
        r, cur = out
        res.append(r); curves["pan-cancer"] = cur
        print(json.dumps(r), flush=True)

    pd.DataFrame(res).to_csv("tcga_sase.csv", index=False)
    pd.concat(curves).to_csv("tcga_inflation.csv")
    print("tasks:", len(res), "institution-level evaluations:", sum(r["n_sites"] for r in res))
