"""Distribution-free shortlists for screen triage, and what happens to the guarantee
when the calibration data are other studies rather than other observations.

Task: from a new screen's ranking, return a shortlist that misses at most a fraction
alpha of its true SL pairs. The threshold is calibrated on the other studies only.
Usage: python conformal.py EXPDIR OUTDIR
"""
import sys, json
import numpy as np, pandas as pd
from scipy.stats import rankdata
E, OUT = sys.argv[1], sys.argv[2]

M = pd.read_csv(f"{E}/ext_meta.csv")
M["screen"] = M.study_origin.astype(str) + "_" + M.cell_line_origin.astype(str)
M["study"] = M.study_origin.astype(str)
y = M.y.values.astype(int)
slx = np.load(f"{OUT}/slx_heldout_scores.npy")           # leave-one-study-out scores
Fz = np.load(f"{E}/ext_features.npz", allow_pickle=True)
cols = [str(c) for c in Fz["cols"]]
pop = Fz["F"][:, cols.index("pop_sum")]

def pct(score):
    """within-screen percentile of the score, so thresholds transfer between screens"""
    p = np.empty(len(score))
    for sc in M.screen.unique():
        m = (M.screen == sc).values
        p[m] = (rankdata(score[m]) - 0.5) / m.sum()
    return p

SCORES = {"model": pct(slx), "popularity": pct(pop)}
STUDIES = sorted(M.study.unique())
ALPHAS = [0.1, 0.2, 0.3]

def study_quantile(p, st, alpha):
    """threshold that keeps 1-alpha of the positives of study st (screen-weighted)"""
    m = (M.study == st).values & (y == 1)
    return float(np.quantile(p[m], alpha)) if m.sum() >= 10 else np.nan

rows = []
for name, p in SCORES.items():
    for alpha in ALPHAS:
        for st in STUDIES:
            cal = [s for s in STUDIES if s != st]
            # (a) pooled: treat all calibration observations as exchangeable
            mcal = (M.study != st).values & (y == 1)
            t_pool = float(np.quantile(p[mcal], alpha))
            # (b) per-study quantiles, then the conservative cluster rule
            q = np.array([study_quantile(p, s, alpha) for s in cal], float)
            q = q[~np.isnan(q)]
            t_min = float(q.min())                      # worst calibration study
            t_jk = float(q.mean() - 1.96 * q.std(ddof=1) / 1.0)   # mean - 1.96 between-study SD
            for rule, t in [("pooled (observation-exchangeable)", t_pool),
                            ("cluster-conservative (min over studies)", t_min),
                            ("cluster-adjusted (mean - 1.96 SD)", t_jk)]:
                te = (M.study == st).values
                pos = te & (y == 1)
                if pos.sum() < 10: continue
                miss = float((p[pos] < t).mean())        # realised false-negative rate
                size = float((p[te] >= t).mean())        # shortlist as a fraction of the screen
                sel = te & (p >= t)
                prec = float(y[sel].mean()) if sel.sum() else np.nan
                rows.append({"score": name, "alpha": alpha, "study": st, "rule": rule,
                             "threshold": t, "realised_fnr": miss, "shortlist_frac": size,
                             "precision": prec, "n_pos": int(pos.sum())})
R = pd.DataFrame(rows)
R.to_csv(f"{OUT}/conformal_per_study.csv", index=False)

S = (R.groupby(["score", "alpha", "rule"])
       .apply(lambda g: pd.Series({
           "mean_fnr": g.realised_fnr.mean(),
           "studies_within_guarantee": f"{int((g.realised_fnr <= g.name[1]).sum())}/{len(g)}",
           "frac_within": float((g.realised_fnr <= g.name[1]).mean()),
           "worst_fnr": g.realised_fnr.max(),
           "mean_shortlist": g.shortlist_frac.mean(),
           "mean_precision": g.precision.mean()}), )
       .reset_index())
S.to_csv(f"{OUT}/conformal_summary.csv", index=False)
print(S.round(3).to_string(index=False))

# bootstrap over studies for the headline contrast at alpha = 0.2, model score
rs = np.random.RandomState(0)
h = {}
for rule in R.rule.unique():
    g = R[(R.score == "model") & (R.alpha == 0.2) & (R.rule == rule)]
    d = (g.realised_fnr.values <= 0.2).astype(float)
    reps = [d[rs.randint(0, len(d), len(d))].mean() for _ in range(10000)]
    h[rule] = {"frac_within": float(d.mean()),
               "ci": [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))],
               "mean_fnr": float(g.realised_fnr.mean()),
               "mean_shortlist": float(g.shortlist_frac.mean())}
json.dump(h, open(f"{OUT}/conformal_headline.json", "w"), indent=1)
print(json.dumps(h, indent=1))
