"""Reproduce the case studies of the slaudit paper with the released tool.

Inputs (public, not redistributed; checksums in INPUT_SHA256.txt):
  KG4SL repository, commit be3626a6970479affb95fdf6b1d84a6244e52637:
      data/sl_data, results/test_data_mapping_final_1.csv
  SLKB 'rawSL' export SLKB_original_scores.csv (= table cdko_original_sl_results of the official SQL dump)
Usage:
  python -I reproduce_paper.py SL_DATA KG4SL_TEST_CSV SLKB_ORIGINAL_SCORES_CSV OUTDIR
"""
import json
import os
import sys

import pandas as pd

from slaudit.card import build_card, write_card
from slaudit.core import load_benchmark, make_split, popularity_audit, resolution_audit

sl_data, kg_test, slkb, out = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
res = {}

# ---- Case study 1: KG4SL published test split (SynLethDB) ------------------------------------
sl = pd.read_csv(sl_data, sep=r"\s+")
sl.columns = ["gene_a", "gene_b"]
te = pd.read_csv(kg_test)
te = pd.DataFrame({"gene_a": te.db_ida, "gene_b": te.db_idb, "label": te.label, "split": "test"})
key = lambda a, b: f"{min(a, b)}|{max(a, b)}"
test_pos = {key(a, b) for a, b, l in zip(te.gene_a, te.gene_b, te.label) if l == 1}
sl["k"] = [key(a, b) for a, b in zip(sl.gene_a, sl.gene_b)]
tr = sl[~sl.k.isin(test_pos)].drop_duplicates("k")[["gene_a", "gene_b"]].assign(label=1, split="train")
bench = pd.concat([tr, te], ignore_index=True)
bench.to_csv(f"{out}/kg4sl_benchmark.csv", index=False)
card = build_card(bench, reported_auroc=0.9470)  # KG4SL's own AUROC, Wang et al. 2021, Table 4
write_card(card, f"{out}/card_kg4sl")
res["kg4sl"] = card

# ---- Case study 2: SLKB combinatorial screens ----------------------------------------------
r = pd.read_csv(slkb)
lab = pd.DataFrame({"gene_a": r.gene_1, "gene_b": r.gene_2, "label": (r.SL_or_not == "SL").astype(int),
                    "study": r.study_origin.astype(str), "cell_model": r.cell_line_origin.astype(str)})
cards = {}
for sch in ["random", "context"]:
    s = make_split(lab, sch, frac=0.2, seed=0)
    c = build_card(s)
    write_card(c, f"{out}/card_slkb_{sch}")
    cards[sch] = c
res["slkb"] = cards
lso = []
for st in sorted(lab.study.unique()):
    d = load_benchmark(make_split(lab, "context", holdout=st))
    p = popularity_audit(d, n_boot=0)
    lso.append(dict(study=st, n_test=p["n_test"], popularity_auroc=p["popularity_auroc"],
                    label_frequency_auroc=p.get("label_frequency_auroc")))
lso = pd.DataFrame(lso)
lso.to_csv(f"{out}/slkb_leave_one_study_out.csv", index=False)
res["slkb_leave_one_study_out_median_auroc"] = float(lso.popularity_auroc.median())
res["slkb_leave_one_study_out_median_label_frequency_auroc"] = float(lso.label_frequency_auroc.median())

# ---- Case study 3: resolution limit, with the largest later screen (Harle et al. 2025) -------------
ctx = lab[["study", "cell_model"]].drop_duplicates()
eligible = {"26864203_OVCAR8", "28319085_K562", "28319113_293T", "28319113_A549", "28319113_HELA",
            "29452643_A549", "29452643_HELA", "30033366_JURKAT", "30033366_K562", "33956155_RPE1", "36060092_22RV1"}
el = ctx[(ctx.study + "_" + ctx.cell_model).isin(eligible)]
harle = pd.DataFrame({"study": ["HARLE2025"] * 27, "cell_model": ["A549"] + [f"NEWLINE_{i:02d}" for i in range(1, 27)]})
res["resolution_all"] = resolution_audit(ctx, 0.05, harle)
res["resolution_eligible"] = resolution_audit(el, 0.05, harle)
json.dump(res, open(f"{out}/reproduce_paper_results.json", "w"), indent=1, default=float)
print(json.dumps({"kg4sl_flags": card["flags"], "kg4sl_popularity": {k: card["popularity"][k] for k in
                  ("popularity_auroc", "popularity_auroc_ci95", "popularity_aupr", "popularity_explained_share_of_reported")},
                  "kg4sl_leakage": card["leakage"], "kg4sl_degree_preserving": card["degree_preserving"],
                  "slkb_flags": {k: v["flags"] for k, v in cards.items()},
                  "slkb_lso_median": res["slkb_leave_one_study_out_median_auroc"],
                  "slkb_lso_median_labelfreq": res["slkb_leave_one_study_out_median_label_frequency_auroc"],
                  "slkb_random_pop": {k: v["popularity"] for k, v in cards.items()},
                  "resolution_all": res["resolution_all"], "resolution_eligible": res["resolution_eligible"]},
                 indent=1, default=float))
