"""Command-line interface:  slaudit <command> ...

  card        full audit card (JSON + Markdown) for a benchmark
  negatives   write degree-preserving negatives for the test positives (to be scored by a model)
  split       write a train/test assignment under random | pair | cv2 | cv3 | context
  resolution  independent components and attainable p-values of a screen collection
"""
from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from . import __version__
from .card import build_card, write_card
from .core import degree_preserving_negatives, load_benchmark, make_split, resolution_audit


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="slaudit", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"slaudit {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("card", help="full audit card")
    c.add_argument("benchmark", help="CSV with gene_a, gene_b, label, split [, score, study, cell_model]")
    c.add_argument("--out", required=True, help="output prefix; writes PREFIX.json and PREFIX.md")
    c.add_argument("--reported-auroc", type=float, help="AUROC the model reported on this test split")
    c.add_argument("--contexts", help="CSV with study, cell_model for the resolution check")
    c.add_argument("--alpha", type=float, default=0.05)
    c.add_argument("--n-boot", type=int, default=2000)
    c.add_argument("--seed", type=int, default=20261129)

    n = sub.add_parser("negatives", help="degree-preserving negatives for the test positives")
    n.add_argument("benchmark")
    n.add_argument("--out", required=True)
    n.add_argument("--seed", type=int, default=20261129)

    s = sub.add_parser("split", help="assign train/test")
    s.add_argument("labels", help="CSV with gene_a, gene_b, label [, study, cell_model]")
    s.add_argument("--scheme", required=True, choices=["random", "pair", "cv2", "cv3", "context"])
    s.add_argument("--frac", type=float, default=0.2)
    s.add_argument("--holdout", help="study to hold out (context scheme)")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", required=True)

    r = sub.add_parser("resolution", help="resolution limit of a screen collection")
    r.add_argument("contexts", help="CSV with study, cell_model (one row per screen)")
    r.add_argument("--add", help="CSV of planned/new screens (study, cell_model)")
    r.add_argument("--alpha", type=float, default=0.05)

    a = ap.parse_args(argv)
    if a.cmd == "card":
        ctx = pd.read_csv(a.contexts) if a.contexts else None
        card = build_card(a.benchmark, a.reported_auroc, ctx, a.alpha, a.n_boot, a.seed)
        write_card(card, a.out)
        print("\n".join(f"{k}: {v}" for k, v in card["flags"].items()))
    elif a.cmd == "negatives":
        d = load_benchmark(a.benchmark)
        pos = d[(d.split == "test") & (d.label == 1)].drop_duplicates("pair")
        neg, left = degree_preserving_negatives(pos.g1, pos.g2, set(d.loc[d.label == 1, "pair"]), a.seed)
        neg.to_csv(a.out, index=False)
        print(f"{len(neg)} degree-preserving negatives written to {a.out}; unpaired stubs: {left}")
    elif a.cmd == "split":
        out = make_split(pd.read_csv(a.labels), a.scheme, a.frac, a.seed, a.holdout)
        out.to_csv(a.out, index=False)
        print(out.split.value_counts().to_string())
    elif a.cmd == "resolution":
        add = pd.read_csv(a.add) if a.add else None
        print(json.dumps(resolution_audit(pd.read_csv(a.contexts), a.alpha, add), indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
