# Provenance scripts for the inputs that are archived as derived data

These scripts produced three archived inputs of the paper. They are given for transparency. Only the first one runs from this archive alone.

| Script | Produces | Runs from this archive? |
|---|---|---|
| `theory_growth.py` | `data/supplement/sase_theory_growth.csv`: the selection-only reference growth of 0.0084 AUROC per doubling (Section 6.2). | Yes. `python theory_growth.py out.csv` reproduces the archived file exactly (checked 19 Dec 2026). |
| `inflation_curve.py` | `data/supplement/inflation_curve.csv`: the training-minus-held-out AUROC of the best of *K* scoring rules (Table S5). | No. It needs `all_features.npz` and `ext_meta.csv`. These are a pair-level feature matrix built from SLKB, SynLethKG, DepMap 24Q2 and HGNC. The feature-building step was not archived with this paper. The resulting curve is archived. |
| `gnn_published.py`, `gnn_sase.py` | The per-study AUROCs of the three re-implemented graph neural networks and the popularity score on eight SLKB studies. These give the synthetic-lethality gain matrix `data/clinical_gain_matrices/gains_slgnn.csv`. | No. They need PyTorch Geometric, the SLKB and SynLethKG downloads, and absolute paths from the original environment. `gnn_sase.py` also applies an earlier SASE version to a family of four candidates including the baseline. The paper uses only the 3 × 8 gain matrix, re-analysed with `code/real_tasks.py`. |

All primary sources are public and cited in the article. If anything here cannot be reproduced, the archived derived files are the reference.
