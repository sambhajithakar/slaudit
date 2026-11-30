import json
from collections import Counter

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from slaudit.card import build_card, to_markdown
from slaudit.cli import main
from slaudit.core import (auroc, components, degree_preserving_negatives, explained_share, leakage_audit,
                          load_benchmark, make_split, popularity_audit, popularity_score, resolution_audit,
                          train_degree)


def toy():
    rows = [("A", "B", 1, "train"), ("A", "C", 1, "train"), ("A", "D", 1, "train"), ("B", "C", 0, "train"),
            ("A", "E", 1, "test"), ("B", "E", 0, "test"), ("F", "G", 0, "test"), ("C", "A", 1, "test")]
    return pd.DataFrame(rows, columns=["gene_a", "gene_b", "label", "split"])


def test_load_rejects_bad_input():
    d = load_benchmark(pd.DataFrame({"gene_a": ["A", "A"], "gene_b": ["A", "B"], "label": [1, 1], "split": ["train"] * 2}))
    assert len(d) == 1 and d.attrs["self_pairs_dropped"] == 1
    with pytest.raises(ValueError):
        load_benchmark(pd.DataFrame({"gene_a": ["A"], "gene_b": ["B"], "label": [1]}))
    with pytest.raises(ValueError):
        load_benchmark(pd.DataFrame({"gene_a": ["A"], "gene_b": ["B"], "label": [2], "split": ["train"]}))


def test_pairs_are_unordered():
    d = load_benchmark(toy())
    assert d.loc[7, "pair"] == "A|C"


def test_auroc_matches_sklearn():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    s = rng.normal(size=500) + y + rng.integers(0, 3, 500)  # ties included
    assert auroc(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)


def test_degree_counts_training_positives_only():
    deg = train_degree(load_benchmark(toy()))
    assert deg == Counter({"A": 3, "B": 1, "C": 1, "D": 1})


def test_popularity_score_formula():
    deg = Counter({"A": 3, "B": 1})
    assert list(popularity_score(["A", "X"], ["B", "Y"], deg)) == [8.0, 1.0]


def test_explained_share():
    assert explained_share(0.928, 0.947) == pytest.approx(0.428 / 0.447)
    assert np.isnan(explained_share(0.6, 0.5))


def test_popularity_audit_with_model_scores():
    d = toy()
    d["score"] = [np.nan] * 4 + [0.9, 0.1, 0.2, 0.8]
    p = popularity_audit(load_benchmark(d), n_boot=50)
    assert p["model_auroc"] == 1.0
    assert p["popularity_auroc"] == 1.0
    assert p["popularity_explained_share"] == pytest.approx(1.0)


def test_leakage_classes_exact():
    l = leakage_audit(load_benchmark(toy()))
    c = {k: v["n"] for k, v in l["classes"].items()}
    assert c == {"C1": 1, "C2": 2, "C3": 1}
    assert l["test_pairs_in_train"] == 1  # A-C


def test_degree_preserving_negatives_preserve_degree():
    rng = np.random.default_rng(0)
    genes = [f"g{i}" for i in range(60)]
    pos = set()
    while len(pos) < 150:
        a, b = rng.choice(genes, 2, replace=False)
        pos.add(tuple(sorted((a, b))))
    pos = sorted(pos)
    g1 = [a for a, _ in pos]
    g2 = [b for _, b in pos]
    forb = {a + "|" + b for a, b in pos}
    neg, left = degree_preserving_negatives(g1, g2, forb, seed=3)
    cp = Counter(g1 + g2)
    cn = Counter(list(neg.gene_a) + list(neg.gene_b))
    assert left <= 4
    assert sum((cp - cn).values()) == left
    assert not set(neg.gene_a + "|" + neg.gene_b) & forb
    assert (neg.gene_a != neg.gene_b).all()
    assert not neg.duplicated().any()


def test_popularity_cannot_separate_when_train_equals_test_degree():
    # if training degree equals test-positive degree, degree-preserving negatives give AUROC near 0.5
    rng = np.random.default_rng(5)
    genes = [f"g{i}" for i in range(200)]
    w = rng.pareto(1.5, 200) + 1
    w = w / w.sum()
    pos = set()
    while len(pos) < 2000:
        a, b = rng.choice(genes, 2, replace=False, p=w)
        pos.add(tuple(sorted((a, b))))
    pos = sorted(pos)
    g1 = [a for a, _ in pos]
    g2 = [b for _, b in pos]
    neg, _ = degree_preserving_negatives(g1, g2, {a + "|" + b for a, b in pos}, seed=1)
    deg = Counter(g1 + g2)
    s = np.r_[popularity_score(g1, g2, deg), popularity_score(neg.gene_a, neg.gene_b, deg)]
    y = np.r_[np.ones(len(g1)), np.zeros(len(neg))]
    assert abs(auroc(y, s) - 0.5) < 0.1


def test_components_and_resolution():
    assert components([("s1", "c1"), ("s1", "c2"), ("s2", "c2"), ("s3", "c3")]) == 2
    ctx = pd.DataFrame({"study": ["s1", "s2", "s3", "s4", "s5"], "cell_model": ["a", "b", "c", "d", "e"]})
    r = resolution_audit(ctx, 0.05)
    assert r["G"] == 5 and r["min_two_sided_p"] == 2 ** -4 and not r["can_reject_two_sided"]
    assert r["G_needed_two_sided"] == 6 and r["G_needed_one_sided"] == 5 and r["can_reject_one_sided"]
    add = pd.DataFrame({"study": ["s6"] * 3, "cell_model": ["a", "f", "g"]})
    assert resolution_audit(ctx, 0.05, add)["G_with_added_screens"] == 5  # shares a line: adds nothing


def test_splits():
    rng = np.random.default_rng(2)
    genes = [f"g{i}" for i in range(80)]
    rows = []
    for i in range(600):
        a, b = rng.choice(genes, 2, replace=False)
        rows.append((a, b, int(rng.random() < .3), f"st{i % 6}", f"c{i % 4}"))
    lab = pd.DataFrame(rows, columns=["gene_a", "gene_b", "label", "study", "cell_model"])
    for sch in ["random", "pair", "cv2", "cv3", "context"]:
        s = load_benchmark(make_split(lab, sch, seed=1))
        tr, te = s[s.split == "train"], s[s.split == "test"]
        assert len(te) > 0 and len(tr) > 0
        seen = set(tr.g1) | set(tr.g2)
        if sch == "pair":
            assert not set(tr.pair) & set(te.pair)
        if sch == "cv3":
            assert not (te.g1.isin(seen) | te.g2.isin(seen)).any()
        if sch == "cv2":
            assert ((te.g1.isin(seen).astype(int) + te.g2.isin(seen).astype(int)) == 1).all()
        if sch == "context":
            assert not set(tr.study) & set(te.study)


def test_card_and_cli(tmp_path):
    rng = np.random.default_rng(4)
    genes = [f"g{i}" for i in range(50)]
    rows = []
    for i in range(400):
        a, b = rng.choice(genes, 2, replace=False)
        rows.append((a, b, int(rng.random() < .5), "train" if i < 300 else "test", f"s{i % 3}", f"c{i % 5}"))
    df = pd.DataFrame(rows, columns=["gene_a", "gene_b", "label", "split", "study", "cell_model"])
    df = df.drop_duplicates(subset=["gene_a", "gene_b"])
    f = tmp_path / "b.csv"
    df.to_csv(f, index=False)
    card = build_card(str(f), reported_auroc=0.9, n_boot=20)
    assert {"popularity", "leakage", "degree_preserving", "resolution", "flags"} <= set(card)
    assert "Resolution limit" in to_markdown(card)
    assert main(["card", str(f), "--out", str(tmp_path / "c"), "--n-boot", "20"]) == 0
    assert json.load(open(tmp_path / "c.json"))["n_test"] > 0
    assert main(["negatives", str(f), "--out", str(tmp_path / "n.csv")]) == 0
    assert main(["split", str(f), "--scheme", "cv3", "--out", str(tmp_path / "s.csv")]) == 0
    df[["study", "cell_model"]].to_csv(tmp_path / "ctx.csv", index=False)
    assert main(["resolution", str(tmp_path / "ctx.csv")]) == 0


def test_label_frequency_score():
    from slaudit.core import label_frequency_score
    d = load_benchmark(toy())
    prev = 3 / 4
    # A: 3 SL of 3 records -> (3 + prev) / 4 ; E unseen -> prev
    v = label_frequency_score(d, ["A"], ["E"])[0]
    assert v == pytest.approx((3 + prev) / 4 + prev)
