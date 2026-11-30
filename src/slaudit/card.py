"""The SL benchmark audit card: all checks in one JSON + Markdown report with explicit flags."""
from __future__ import annotations

import json
from typing import Dict, Optional

import numpy as np
import pandas as pd

from . import __version__
from .core import (degree_preserving_audit, leakage_audit, load_benchmark, popularity_audit,
                   resolution_audit)

# Documented thresholds for the flags. They are conventions, not statistical tests.
THRESH = dict(explained_share=0.80, transductive_share=0.90, pair_overlap=0.0)


def build_card(bench, reported_auroc: Optional[float] = None, contexts: Optional[pd.DataFrame] = None,
               alpha: float = 0.05, n_boot: int = 2000, seed: int = 20261129) -> Dict:
    d = load_benchmark(bench)
    sp = int(d.attrs.get("self_pairs_dropped", 0))
    card = dict(slaudit_version=__version__, seed=seed,
                n_train=int((d.split == "train").sum()), n_test=int((d.split == "test").sum()),
                self_pairs_dropped=sp)
    card["popularity"] = popularity_audit(d, reported_auroc, n_boot)
    card["leakage"] = leakage_audit(d)
    card["degree_preserving"] = degree_preserving_audit(d, seed)
    if contexts is None and {"study", "cell_model"} <= set(d.columns):
        contexts = d[["study", "cell_model"]]
    if contexts is not None:
        card["resolution"] = resolution_audit(contexts, alpha)
    card["flags"] = flags(card)
    return card


def flags(card: Dict) -> Dict[str, str]:
    f = {}
    p = card["popularity"]
    share = p.get("popularity_explained_share", p.get("popularity_explained_share_of_reported"))
    if share is not None and np.isfinite(share):
        f["popularity"] = ("WARN" if share >= THRESH["explained_share"] else "OK") + \
            f": gene popularity explains {100 * share:.0f}% of the model's margin over chance"
    else:
        f["popularity"] = f"INFO: popularity reference AUROC {p['popularity_auroc']:.3f} (no model score given)"
    c1 = card["leakage"]["classes"]["C1"]["share"]
    f["transductive"] = ("WARN" if c1 >= THRESH["transductive_share"] else "OK") + \
        f": {100 * c1:.0f}% of test pairs have both genes seen in training (C1)"
    ov = card["leakage"]["share_test_pairs_in_train"]
    f["pair_overlap"] = ("WARN" if ov > THRESH["pair_overlap"] else "OK") + \
        f": {100 * ov:.1f}% of test pairs carry a training label"
    f["degree_preserving"] = f"INFO: popularity AUROC with degree-preserving negatives " \
        f"{card['degree_preserving']['popularity_auroc']:.3f}; report the model on the same negatives"
    if "resolution" in card:
        r = card["resolution"]
        f["resolution"] = ("OK" if r["can_reject_two_sided"] else "FAIL") + \
            f": G = {r['G']} independent components; smallest attainable two-sided p = {r['min_two_sided_p']:.3g}" \
            f" (needs G >= {r['G_needed_two_sided']} for alpha = {r['alpha']})"
    return f


def to_markdown(card: Dict) -> str:
    p, l, g = card["popularity"], card["leakage"], card["degree_preserving"]
    L = [f"# SL benchmark audit card (slaudit {card['slaudit_version']})", "",
         f"Train rows {card['n_train']:,}; test rows {card['n_test']:,}.", "", "## Flags", ""]
    L += [f"- **{k}** {v}" for k, v in card["flags"].items()]
    L += ["", "## Popularity reference", "",
          f"AUROC {p['popularity_auroc']:.3f} (95% CI {p['popularity_auroc_ci95'][0]:.3f}-{p['popularity_auroc_ci95'][1]:.3f}); "
          f"AUPR {p['popularity_aupr']:.3f}."]
    if "label_frequency_auroc" in p:
        L.append(f"Label-frequency reference (uses measured negatives): AUROC {p['label_frequency_auroc']:.3f}; "
                 f"AUPR {p['label_frequency_aupr']:.3f}.")
    if "model_auroc" in p:
        L.append(f"Model AUROC {p['model_auroc']:.3f}; model minus popularity {p['model_minus_popularity_auroc']:+.3f}.")
    L += ["", "## Test composition", "", "| class | meaning | n | share | popularity AUROC |" +
          (" model AUROC |" if "model_auroc" in l["classes"]["C1"] else ""),
          "|---|---|---|---|---|" + ("---|" if "model_auroc" in l["classes"]["C1"] else "")]
    mean = {"C1": "both genes seen", "C2": "one gene seen", "C3": "no gene seen"}
    for c, r in l["classes"].items():
        row = f"| {c} | {mean[c]} | {r['n']:,} | {r['share']:.3f} | {r['popularity_auroc']:.3f} |"
        if "model_auroc" in r:
            row += f" {r['model_auroc']:.3f} |"
        L.append(row)
    L += ["", f"Test pairs that also carry a training label: {l['test_pairs_in_train']:,} "
          f"({100 * l['share_test_pairs_in_train']:.1f}%).", "",
          "## Degree-preserving negatives", "",
          f"{g['n_negative']:,} negatives for {g['n_positive']:,} positives (unpaired stubs {g['unpaired_stubs']}); "
          f"popularity AUROC {g['popularity_auroc']:.3f}."]
    if "resolution" in card:
        r = card["resolution"]
        L += ["", "## Resolution limit", "",
              f"{r['n_contexts']} contexts, {r['n_studies']} studies, {r['n_cell_models']} cell models form "
              f"G = {r['G']} independent components. Smallest attainable p: one-sided {r['min_one_sided_p']:.3g}, "
              f"two-sided {r['min_two_sided_p']:.3g}."]
    return "\n".join(L) + "\n"


def write_card(card: Dict, prefix: str) -> None:
    with open(prefix + ".json", "w") as fh:
        json.dump(card, fh, indent=1, default=float)
    with open(prefix + ".md", "w") as fh:
        fh.write(to_markdown(card))
