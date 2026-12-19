# slaudit

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24684064.svg)](https://doi.org/10.5281/zenodo.24684064)

**Audit cards for synthetic-lethality (SL) prediction benchmarks.**

Published SL predictors report AUROC values near 0.95, but the usual benchmarks let a model score well
without learning anything about pairs: well-studied genes have many known partners, test pairs reuse
training genes, and screens from the same study or cell line are not independent. `slaudit` measures
each of these in one command, before or after a model is trained, and writes a short report (the
*audit card*) that can be attached to any SL benchmark result.

| check | what it reports | why it matters |
|---|---|---|
| popularity reference | AUROC/AUPR of the parameter-free score (deg(a)+1)(deg(b)+1) from training positives, with bootstrap CI; share of a model's margin over chance it explains | a model that does not beat this has not shown pair-level learning |
| label-frequency reference | smoothed SL rate of each gene, when measured negatives exist (screens) | the screen-data analogue of popularity |
| leakage classes | share of test pairs with both (C1), one (C2) or no (C3) gene seen in training; per-class AUROC; test pairs that carry a training label | random splits are almost entirely C1 |
| degree-preserving negatives | negatives in which each gene occurs as often as among test positives; popularity AUROC on them; file for scoring a model | removes the popularity signal from the evaluation |
| splits | random, pair-disjoint, CV2, CV3 and context (study)-held-out assignments | reproducible inductive splits |
| resolution limit | independent components G of the study x cell-model graph; smallest attainable one- and two-sided p; G needed for a given alpha; effect of planned screens | tells you whether a screen collection can support a significance claim at all |

## Paper code: selection-aware shrinkage estimator (v1.1.0)

The folder [`paper_sase/`](paper_sase/) holds the analysis code and derived data for the manuscript *Machine-learning model selection when the sampling unit is the experiment: a selection-aware shrinkage estimator, with an application to synthetic-lethality prediction in cancer*. The SASE-T and SASE-P estimators are in `paper_sase/code/sase2.py`. See `paper_sase/README.md` for the full contents.

The folder [`paper_sase_compstat/`](paper_sase_compstat/) (added in v1.2.0) holds the code and data for *SASE: A Selection-Aware Shrinkage Estimator for Model-Selection Bias When Machine-Learning Configurations Are Compared on Few Experiments*. The stand-alone estimator is `paper_sase_compstat/code/sase_cli.py`; `paper_sase_compstat/README.md` lists how to reproduce every table and figure.

## Install

```bash
pip install git+https://github.com/sambhajithakar/slaudit
# or, from a clone:  pip install .
```

Python >= 3.9; depends on numpy, pandas, scipy and scikit-learn only.

## Input

A CSV with one row per labelled gene pair:

| column | required | meaning |
|---|---|---|
| `gene_a`, `gene_b` | yes | gene identifiers (any consistent namespace; order ignored) |
| `label` | yes | 1 = SL, 0 = not SL |
| `split` | yes | `train` or `test` |
| `score` | no | a model's score for test rows |
| `study`, `cell_model` | no | label provenance (screen data), enables the resolution check |

## Use

```bash
slaudit card benchmark.csv --out card --reported-auroc 0.947   # card.json + card.md
slaudit negatives benchmark.csv --out dp_negatives.csv          # score these with your model
slaudit split labels.csv --scheme context --holdout 30033366 --out split.csv
slaudit resolution contexts.csv --add planned_screens.csv --alpha 0.05
```

The card flags results as `OK`, `WARN`, `FAIL` or `INFO`. Thresholds (popularity-explained share >= 0.80;
>= 90% of test pairs in class C1; any test pair with a training label) are conventions, documented in
`src/slaudit/card.py`; the numbers behind every flag are in the JSON.

From Python:

```python
from slaudit.card import build_card, to_markdown
card = build_card("benchmark.csv", reported_auroc=0.947)
print(to_markdown(card))
```

## Reproducing the case studies

`examples/reproduce_paper.py` rebuilds the three case studies of the accompanying article from public
inputs (KG4SL repository commit `be3626a6970479affb95fdf6b1d84a6244e52637`; SLKB `rawSL` export;
checksums in `examples/INPUT_SHA256.txt`):

```bash
python -I examples/reproduce_paper.py sl_data test_data_mapping_final_1.csv SLKB_original_scores.csv out/
```

## Tests

```bash
pip install pytest && pytest -q
```

## Citation

See `CITATION.cff`. Version 1.0.0 is archived at Zenodo, doi:10.5281/zenodo.24684065 (all versions: doi:10.5281/zenodo.24684064).

## License

MIT.
