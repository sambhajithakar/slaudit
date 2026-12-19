# Online Resource 2: code and data for "Machine Learning Model-Selection Bias with Few Experiments: A Selection-Aware Shrinkage Estimator (SASE)"

Authors: Sambhaji Balaso Thakar (corresponding author, drsambhajithakar@adityabionova.com) and Pradnya Namdev Ghorpade. Journal: Computational Statistics.

## Requirements
Python 3.10 or later, numpy, pandas and scipy. Figures also need matplotlib and Pillow. The manuscript build needs python-docx.
The archived results were produced and re-checked with Python 3.13.18, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, matplotlib 3.11.2 and Pillow 13.0.0.
A fresh virtual environment with newer releases (numpy 2.5.5, pandas 3.1.2) reproduced every archived CSV exactly, except 47 BBC-CV and m-out-of-N values in real_split_pancancer.csv that differ by at most 0.00015 (checked 19 December 2026). See `REPRODUCIBILITY_CHECK.txt`.

## Use SASE on your own results
    python code/sase_cli.py my_gains.csv --B 20000
`my_gains.csv` has one row per configuration (the first column is the name) and one column per experiment.
Each cell is the gain of the configuration over a fixed reference on that held-out experiment.
The output is a JSON record with:
- the naive gain and the selection level;
- SASE-T and SASE-P with approximate one-sided 95% lower bounds;
- nested leave-one-experiment-out validation;
- the sign-test floor 2^-G.

A warning is printed when G < 8.
Example: `python code/sase_cli.py data/clinical_gain_matrices/gains_pan-cancer.csv`.

## Reproduce the paper (about 15 minutes on 4 cores)
    cd code
    python compare_priors.py sim  ../data/sim_compare.csv               # Section 4; Tables 2, 3, S1 and S3; seeds 1001-1020
    python compare_priors.py sim2 ../data/sim_effect_patterns.csv       # Section 4.2; Table S7; seeds 3001-3024
    python compare_priors.py lcdb ../data/lcdb_compare.csv ../data      # Section 5; Table 4; seeds from 5001
    python robustness.py ../data/robustness_null.csv                    # Table S2; seeds from 9001
    python real_tasks.py . ../data/clinical_gain_matrices ../data       # Section 6; Tables 5 and S4; seed 20261219
    python figures.py ../data FIG_DIR                                   # Figs 1-5
    python ../provenance/theory_growth.py out.csv                       # Section 6.2 reference growth
Each job uses its own fixed seed, so the results do not depend on the number of cores.
`build_lcdb_gains.py` rebuilds the LCDB gain matrices (`data/lcdb_gains_*.csv` and `data/*half_*.csv`) from the lcdb 0.1.0 package on PyPI.
`manuscript_build/` computes every table from the CSVs and builds the manuscript and Online Resource 1 (the manuscript text itself, ms_src.md, is in the journal submission and is not kept in this public repository):

    python build_docx.py . ../data FIG_DIR OUT_DIR
    python build_or1.py . ../data FIG_DIR OUT_DIR

## Data and provenance
- `data/clinical_gain_matrices/`: the ten real K x G gain matrices. They cover 8 TCGA tasks, the UCI heart-disease task and the synthetic-lethality GNN family.
- `tcga_reconstruction/`: scripts that download TCGA clinical records from the NCI GDC API and build the clinical gain matrices. The survival-label step was reconstructed from the GDC API because the original label script was not archived. The colorectal counts were recomputed on 19 December 2026.
- `data/lcdb_gains_accuracy_16learners.csv`, `data/lcdb_gains_auroc_8learners.csv` and the half splits: the LCDB 1.0 matrices.
- `data/sim_compare.csv`, `sim_effect_patterns.csv`, `lcdb_compare.csv`, `robustness_null.csv`, `real_tasks_full.csv` and `real_split_pancancer.csv`: per-replicate results of every estimator. These include the two simple baselines `naive_pos` (the naive report floored at zero) and `js_sel` (the James-Stein-shrunk mean of the selected configuration).
- `data/supplement/`: the inflation curve (Table S5), the selection-only reference growth and the 377-rule result of Section 6.2.
- `provenance/`: the scripts that produced the supplement files and the synthetic-lethality gain matrix. Their README says which of them run from this archive and which need inputs that are not redistributed.

All primary data are public: LCDB 1.0, NCI GDC, the UCI Machine Learning Repository, SLKB, SynLethKG, DepMap and HGNC.
Licence: MIT for the code and CC BY 4.0 for the derived data.
Software archive: GitHub sambhajithakar/slaudit (folder `paper_sase_compstat`), Zenodo concept DOI 10.5281/zenodo.24684064. The version DOI is added when release v1.2.0 is published.
