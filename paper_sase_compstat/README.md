# Online Resource 2: code and data for "SASE: A Selection-Aware Shrinkage Estimator for Model-Selection Bias When Machine-Learning Configurations Are Compared on Few Experiments"

Authors: Sambhaji Balaso Thakar (corresponding, drsambhajithakar@adityabionova.com) and Pradnya Namdev Ghorpade. Journal: Computational Statistics.

Requirements: Python 3.10 or later, numpy, pandas, scipy, matplotlib (figures), python-docx (manuscript build).

## Use SASE on your own results
    python code/sase_cli.py my_gains.csv --B 20000
`my_gains.csv`: one row per configuration (first column = name), one column per experiment; each cell is the
gain of the configuration over a fixed reference on that held-out experiment. Output: JSON with the naive gain,
the selection level, SASE-T and SASE-P with one-sided 95% lower bounds, nested leave-one-experiment-out
validation and the sign-test floor 2^-G. Example: `python code/sase_cli.py data/clinical_gain_matrices/gains_pan-cancer.csv`.

## Reproduce the paper (about 10 minutes on 4 cores)
    cd code
    python compare_priors.py sim ../data/sim_compare.csv                 # Section 4, Tables 2-3, S1, S3
    python compare_priors.py lcdb ../data/lcdb_compare.csv ../data       # Section 5, Table 4
    python robustness.py ../data/robustness_null.csv                     # Table S2
    python real_tasks.py . ../data/clinical_gain_matrices ../data        # Section 6, Table 5, S4
    python figures.py ../data FIG_DIR                                    # Figs 1-5
`build_lcdb_gains.py` rebuilds the LCDB gain matrices (data/lcdb_gains_*.csv, data/*half_*.csv) from the
lcdb 0.1.0 package on PyPI. Each run uses fixed seeds and reproduces the archived CSVs exactly.

## Data
- `data/clinical_gain_matrices/`: the ten real K x G gain matrices (8 TCGA tasks, UCI heart disease, synthetic-lethality GNN family).
- `data/lcdb_gains_accuracy_16learners.csv`, `data/lcdb_gains_auroc_8learners.csv` and the half splits used for selection and checking.
- `data/sim_compare.csv`, `lcdb_compare.csv`, `robustness_null.csv`, `real_tasks_full.csv`, `real_split_pancancer.csv`: per-replicate results of every estimator.
- `data/supplement/`: inflation curve (Table S5), the selection-only reference growth and the 377-rule result of Section 6.2.
- `tcga_reconstruction/`: scripts that download TCGA clinical records from the NCI GDC API and build the clinical gain matrices.
- `manuscript_build/`: scripts that compute every table from the CSVs and build the manuscript and Online Resource 1.

All primary data are public (LCDB 1.0, NCI GDC, UCI Machine Learning Repository, SLKB). Licence: MIT for code; derived data CC BY 4.0.
