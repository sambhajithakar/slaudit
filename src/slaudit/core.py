"""Core computations of slaudit.

A benchmark is a table of unordered gene pairs with columns
    gene_a, gene_b, label (1 = synthetic lethal, 0 = not), split ("train" or "test")
and, optionally,
    score       a model's score for test rows (higher = more likely SL),
    study       the source study of the label (screen data),
    cell_model  the cell line / context of the label (screen data).

Nothing here uses biology. Every reference scorer reads training labels only.
"""
from __future__ import annotations

from collections import Counter
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

REQUIRED = ("gene_a", "gene_b", "label", "split")


# ----------------------------------------------------------------------------- input
def load_benchmark(path_or_df) -> pd.DataFrame:
    """Read and normalise a benchmark table (CSV path or DataFrame)."""
    d = pd.read_csv(path_or_df) if not isinstance(path_or_df, pd.DataFrame) else path_or_df.copy()
    miss = [c for c in REQUIRED if c not in d.columns]
    if miss:
        raise ValueError(f"benchmark is missing required column(s): {', '.join(miss)}")
    d["gene_a"] = d["gene_a"].astype(str)
    d["gene_b"] = d["gene_b"].astype(str)
    self_pairs = int((d.gene_a == d.gene_b).sum())
    if self_pairs:  # a gene cannot be synthetic lethal with itself; such rows are dropped and counted
        d = d[d.gene_a != d.gene_b].copy()
    a, b = d["gene_a"].to_numpy(), d["gene_b"].to_numpy()
    swap = a > b
    lo = pd.Series(np.where(swap, b, a), index=d.index)
    hi = pd.Series(np.where(swap, a, b), index=d.index)
    d["g1"], d["g2"] = lo, hi
    d["pair"] = lo + "|" + hi
    d["label"] = d["label"].astype(int)
    if not set(d.label.unique()) <= {0, 1}:
        raise ValueError("label must be 0/1")
    d["split"] = d["split"].str.lower().str.strip()
    if not set(d.split.unique()) <= {"train", "test"}:
        raise ValueError("split must be 'train' or 'test'")
    d.attrs["self_pairs_dropped"] = self_pairs
    return d


# ----------------------------------------------------------------------------- metrics
def auroc(y, s) -> float:
    """Rank-based AUROC (Mann-Whitney), ties counted one half."""
    y = np.asarray(y, int)
    s = np.asarray(s, float)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def aupr(y, s) -> float:
    y = np.asarray(y, int)
    if y.sum() == 0:
        return float("nan")
    return float(average_precision_score(y, np.asarray(s, float)))


def bootstrap_ci(y, s, fn, n_boot: int = 2000, seed: int = 20261129) -> List[float]:
    if n_boot <= 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    s = np.asarray(s)
    v = []
    for _ in range(n_boot):
        j = rng.integers(0, len(y), len(y))
        v.append(fn(y[j], s[j]))
    return [float(x) for x in np.nanpercentile(v, [2.5, 97.5])]


# ----------------------------------------------------------------------------- popularity
def train_degree(d: pd.DataFrame) -> Counter:
    """Number of distinct SL partners of each gene among training positives."""
    tr = d[(d.split == "train") & (d.label == 1)].drop_duplicates("pair")
    return Counter(list(tr.g1) + list(tr.g2))


def popularity_score(g1: Iterable[str], g2: Iterable[str], deg: Counter) -> np.ndarray:
    """(deg(a) + 1) * (deg(b) + 1): the parameter-free gene-popularity reference."""
    a = np.array([deg.get(x, 0) for x in g1], float)
    b = np.array([deg.get(x, 0) for x in g2], float)
    return (a + 1.0) * (b + 1.0)


def label_frequency_score(d: pd.DataFrame, g1, g2) -> np.ndarray:
    """Smoothed SL rate of each gene among its training records, summed over the pair.

    Useful when the benchmark has measured negatives (screens); equals popularity in spirit but also uses
    how often a gene was screened without being called SL.
    """
    tr = d[d.split == "train"]
    prev = tr.label.mean() if len(tr) else 0.0
    gl = pd.concat([tr[["g1", "label"]].rename(columns={"g1": "g"}), tr[["g2", "label"]].rename(columns={"g2": "g"})])
    gs = gl.groupby("g").label.agg(["sum", "count"])
    rate = ((gs["sum"] + prev) / (gs["count"] + 1)).to_dict()
    return np.array([rate.get(a, prev) + rate.get(b, prev) for a, b in zip(g1, g2)], float)


def explained_share(auc_reference: float, auc_model: float) -> float:
    """Popularity-explained share: (AUROC_pop - 0.5) / (AUROC_model - 0.5)."""
    if auc_model is None or not np.isfinite(auc_model) or auc_model <= 0.5:
        return float("nan")
    return float((auc_reference - 0.5) / (auc_model - 0.5))


def popularity_audit(d: pd.DataFrame, reported_auroc: Optional[float] = None, n_boot: int = 2000) -> Dict:
    te = d[d.split == "test"]
    deg = train_degree(d)
    s = popularity_score(te.g1, te.g2, deg)
    y = te.label.values
    out = dict(n_test=int(len(te)), n_test_positive=int(y.sum()),
               popularity_auroc=auroc(y, s), popularity_auroc_ci95=bootstrap_ci(y, s, auroc, n_boot),
               popularity_aupr=aupr(y, s), popularity_aupr_ci95=bootstrap_ci(y, s, aupr, n_boot))
    if (d.loc[d.split == "train", "label"] == 0).any():  # measured negatives available
        f = label_frequency_score(d, te.g1, te.g2)
        out["label_frequency_auroc"] = auroc(y, f)
        out["label_frequency_aupr"] = aupr(y, f)
    if "score" in te.columns and te["score"].notna().all():
        m = te["score"].values.astype(float)
        out["model_auroc"] = auroc(y, m)
        out["model_aupr"] = aupr(y, m)
        out["model_minus_popularity_auroc"] = out["model_auroc"] - out["popularity_auroc"]
        out["popularity_explained_share"] = explained_share(out["popularity_auroc"], out["model_auroc"])
    if reported_auroc is not None:
        out["reported_model_auroc"] = float(reported_auroc)
        out["popularity_explained_share_of_reported"] = explained_share(out["popularity_auroc"], reported_auroc)
    return out


# ----------------------------------------------------------------------------- leakage classes
def leakage_audit(d: pd.DataFrame) -> Dict:
    """Decompose the test set by what training already reveals about each pair.

    class C1: both genes seen in training (transductive);  C2: exactly one seen;  C3: neither seen.
    pair_in_train: the identical unordered pair carries a training label (any context).
    """
    tr = d[d.split == "train"]
    te = d[d.split == "test"].copy()
    seen = set(tr.g1) | set(tr.g2)
    k = te.g1.isin(seen).astype(int) + te.g2.isin(seen).astype(int)
    te["cls"] = np.select([k == 2, k == 1], ["C1", "C2"], "C3")
    te["pair_in_train"] = te.pair.isin(set(tr.pair))
    deg = train_degree(d)
    te["pop"] = popularity_score(te.g1, te.g2, deg)
    has_model = "score" in te.columns and te["score"].notna().all()
    classes = {}
    for c in ("C1", "C2", "C3"):
        g = te[te.cls == c]
        row = dict(n=int(len(g)), share=float(len(g) / max(len(te), 1)), n_positive=int(g.label.sum()),
                   popularity_auroc=auroc(g.label, g["pop"]))
        if has_model:
            row["model_auroc"] = auroc(g.label, g["score"])
        classes[c] = row
    return dict(n_test=int(len(te)), classes=classes,
                test_pairs_in_train=int(te.pair_in_train.sum()),
                test_positive_pairs_in_train=int((te.pair_in_train & (te.label == 1)).sum()),
                share_test_pairs_in_train=float(te.pair_in_train.mean()) if len(te) else float("nan"))


# ----------------------------------------------------------------------------- degree-preserving negatives
def degree_preserving_negatives(pos_g1, pos_g2, forbidden: set, seed: int = 20261129,
                                max_rounds: int = 500) -> Tuple[pd.DataFrame, int]:
    """Negatives in which every gene occurs exactly as often as among the given positives.

    The endpoint ('stub') list of the positives is shuffled and re-paired; pairs that are self-pairs, known
    positives (``forbidden``) or duplicates are returned to the pool and re-shuffled. Returns the negatives
    and the number of stubs that could not be paired (reported, normally 0 or very few).
    """
    rng = np.random.default_rng(seed)
    stubs = np.array(list(pos_g1) + list(pos_g2), dtype=object)
    made = set()
    out = []
    for _ in range(max_rounds):
        if len(stubs) < 2:
            break
        rng.shuffle(stubs)
        if len(stubs) % 2:
            left = stubs[-1:]
            pairs = stubs[:-1].reshape(-1, 2)
        else:
            left = stubs[:0]
            pairs = stubs.reshape(-1, 2)
        rest = list(left)
        for a, b in pairs:
            lo, hi = (a, b) if a < b else (b, a)
            key = lo + "|" + hi
            if a == b or key in forbidden or key in made:
                rest += [a, b]
            else:
                made.add(key)
                out.append((lo, hi))
        stubs = np.array(rest, dtype=object)
    neg = pd.DataFrame(out, columns=["gene_a", "gene_b"])
    return neg, int(len(stubs))


def degree_preserving_audit(d: pd.DataFrame, seed: int = 20261129) -> Dict:
    te = d[d.split == "test"]
    pos = te[te.label == 1].drop_duplicates("pair")
    forbidden = set(d.loc[d.label == 1, "pair"])
    neg, unpaired = degree_preserving_negatives(pos.g1, pos.g2, forbidden, seed)
    deg = train_degree(d)
    sp = popularity_score(pos.g1, pos.g2, deg)
    sn = popularity_score(neg.gene_a, neg.gene_b, deg)
    y = np.r_[np.ones(len(sp)), np.zeros(len(sn))]
    s = np.r_[sp, sn]
    return dict(n_positive=int(len(pos)), n_negative=int(len(neg)), unpaired_stubs=unpaired,
                popularity_auroc=auroc(y, s), popularity_aupr=aupr(y, s),
                note="Score these negatives with the model (slaudit negatives) to obtain its degree-preserving AUROC")


# ----------------------------------------------------------------------------- splits
def make_split(labels: pd.DataFrame, scheme: str, frac: float = 0.2, seed: int = 0,
               holdout: Optional[str] = None) -> pd.DataFrame:
    """Assign train/test to a labelled pair table under one of five schemes.

    random  : random records;          pair  : pair-disjoint (all records of a pair together);
    cv2     : test pairs have exactly one held-out gene;  cv3: both genes held out;
    context : all records of one study (``holdout``) or a random fraction of studies are held out.
    Pairs that belong to neither side under cv2/cv3 are dropped, as in the usual protocol.
    """
    d = load_benchmark(labels.assign(split="train")) if "split" not in labels else load_benchmark(labels)
    rng = np.random.default_rng(seed)
    if scheme == "random":
        t = rng.random(len(d)) < frac
    elif scheme == "pair":
        p = d.pair.unique()
        hold = set(rng.choice(p, max(1, int(frac * len(p))), replace=False))
        t = d.pair.isin(hold).values
    elif scheme in ("cv2", "cv3"):
        genes = pd.unique(pd.concat([d.g1, d.g2]))
        hold = set(rng.choice(genes, max(1, int(frac * len(genes))), replace=False))
        k = d.g1.isin(hold).astype(int) + d.g2.isin(hold).astype(int)
        need = 1 if scheme == "cv2" else 2
        d = d[(k == 0) | (k == need)].copy()
        t = (k[(k == 0) | (k == need)] == need).values
    elif scheme == "context":
        if "study" not in d.columns:
            raise ValueError("context split needs a 'study' column")
        st = d.study.astype(str)
        if holdout is not None:
            t = (st == str(holdout)).values
        else:
            u = st.unique()
            hold = set(rng.choice(u, max(1, int(round(frac * len(u)))), replace=False))
            t = st.isin(hold).values
    else:
        raise ValueError(f"unknown scheme: {scheme}")
    d["split"] = np.where(t, "test", "train")
    return d.drop(columns=["g1", "g2", "pair"])


# ----------------------------------------------------------------------------- resolution limit
def components(edges: Iterable[Tuple[str, str]]) -> int:
    """Connected components of the bipartite study x cell-model incidence graph."""
    parent: Dict = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for s, c in edges:
        a, b = find(("S", str(s))), find(("C", str(c)))
        if a != b:
            parent[a] = b
    return len({find(v) for v in list(parent)})


def resolution_audit(contexts: pd.DataFrame, alpha: float = 0.05,
                     added: Optional[pd.DataFrame] = None) -> Dict:
    """Resolution limit of a screen collection for any exact test at the level of independent units.

    G independent components allow at best a one-sided p of 2^-G and a two-sided p of 2^(1-G) for an
    exact sign-flip (or any exchangeability-based) test with components as units.
    """
    e = list(contexts[["study", "cell_model"]].astype(str).drop_duplicates().itertuples(index=False, name=None))
    G = components(e)
    out = dict(n_contexts=len(e), n_studies=len({s for s, _ in e}), n_cell_models=len({c for _, c in e}), G=G,
               min_one_sided_p=2.0 ** (-G), min_two_sided_p=2.0 ** (1 - G), alpha=alpha,
               G_needed_one_sided=int(np.ceil(-np.log2(alpha))),
               G_needed_two_sided=int(np.ceil(1 - np.log2(alpha))))
    out["can_reject_two_sided"] = out["min_two_sided_p"] <= alpha
    out["can_reject_one_sided"] = out["min_one_sided_p"] <= alpha
    if added is not None and len(added):
        e2 = e + list(added[["study", "cell_model"]].astype(str).itertuples(index=False, name=None))
        out["G_with_added_screens"] = components(e2)
        out["added_screens"] = int(len(added))
    return out
