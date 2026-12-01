# Supplementary code and data

This archive accompanies the manuscript "Machine-learning model selection when the sampling unit is the experiment: a selection-aware shrinkage estimator, with an application to synthetic-lethality prediction in cancer".

| Folder | Contents |
|---|---|
| `code/sase2.py` | The SASE-T and SASE-P estimators, the nested comparator and the 18-setting simulation (Table 2, Fig. 1). |
| `code/gnn_sase.py`, `code/gnn_published.py` | The graph-neural re-implementations and their selection correction (Table 4, Fig. 4). |
| `code/clinical_sase.py`, `code/tcga_sase.py`, `code/fetch_tcga.py` | The clinical multi-institution tasks (Tables 6–7, Fig. 7). |
| `code/conformal.py`, `code/pathway.py`, `code/clinical.py`, `code/llm_sample.py`, `code/llm_eval.py`, `code/leak.py` | Screen triage, pathway control, the drug-reachable subset, the language-model test and the leakage check. |
| `code/make_figures_5to9.py` | Regeneration of Figs 1, 4, 7, 8 and 9 (old numbering 6, 5, 9, 8, 7) from `data/`. |
| `robustness/` | The null robustness study (Supplementary Table S1). |
| `tcga_reconstruction/` | The survival-label step for TCGA, reconstructed from the GDC API: vital status, days to death, otherwise the maximum follow-up. The original label-building script was not archived. The reconstruction reproduces the reported results closely, with the same certification decisions. |
| `data/` | Derived gain matrices, per-study results, and the source data of every table and figure. It includes the blinded language-model sample (`pairs_blinded.csv`) and its key (`pairs_key.csv`). |

Some scripts contain absolute input paths from the original computing environment. Change them to local paths before running. The primary inputs (SLKB, SynLethKG, DepMap 24Q2, HGNC, UCI heart disease, TCGA through the GDC API) are public. They are cited in the manuscript and are not redistributed here.
