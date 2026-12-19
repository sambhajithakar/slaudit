"""Online Resource 1 (Tables S1-S7 and the reconstruction of the clinical gain matrices).
Usage: python build_or1.py BUILD_DIR DATA_DIR FIG_DIR OUT_DIR"""
import sys, numpy as np, pandas as pd
import build_docx as BD
from docx.shared import Pt
D, O = BD.D, BD.O
S = pd.read_csv(f'{D}/sim_compare.csv')
d = BD.base(line_numbers=False)
BD.para(d, '**Online Resource 1**', size=12)
BD.para(d, BD.TITLE, size=12, bold=True)
BD.para(d, 'Computational Statistics. Sambhaji Balaso Thakar (corresponding author, drsambhajithakar@adityabionova.com) and Pradnya Namdev Ghorpade, Aditya BioNova Analytics, Kolhapur, India', size=11)
BD.heading(d, 'S1 Simulation results for K = 32 configurations', 1)
(h2, r2), _ = BD.T.sim_tables(D, 32)
BD.table(d, 'Table S1 Root-mean-square error of nine estimators under the null, *K* = 32 configurations', h2, r2, 'The lowest value in each row is in bold. 300 replicates per row. Abbreviations as in Table 2 of the article.', size=8)
BD.heading(d, 'S2 Robustness of false certification', 1)
R = pd.read_csv(f'{D}/robustness_null.csv')
lab = {'rho0.2': 'Correlation 0.2', 'rho0.8': 'Correlation 0.8', 't3': 'Student t3 errors', 'hetero': 'Heteroscedastic', 'block': 'Near-copy blocks'}
rows = []
for (sc, G, K), g in R.groupby(['scenario', 'G0', 'K0'], sort=False):
    rows.append([lab[sc], str(G), str(K), str(len(g))] + [f"{100 * (g['lo_' + c] > 0).mean():.1f}" for c in ('sase_t', 'sase_p', 'nested_t', 'bbc', 'ss_cc')])
BD.table(d, 'Table S2 False-certification rate (%) under departures from the simulation model (no true gain)', ['Scenario', 'G', 'K', 'Replicates', 'SASE-T', 'SASE-P', 'Nested (t)', 'BBC-CV', 'Indep. (c)'], rows, 'Correlation 0.5 unless stated; standard deviation 0.12 between experiments. Heteroscedastic: configuration noise scaled from 0.5 to 1.5. Near-copy blocks: four blocks with within-block correlation about 0.9. Same estimators and resample numbers as in the main simulation; nominal level 5%, Monte Carlo standard error about 1.5 points.', size=8)
BD.heading(d, 'S3 Raw certification rates of all procedures', 1)
E = [('lo_nested_t', 'Nested (t)'), ('lo_bbc', 'BBC-CV'), ('lo_ss_indep', 'Indep.'), ('lo_ss_cc', 'Indep. (c)'), ('lo_sase_t', 'SASE-T'), ('lo_sase_p', 'SASE-P')]
rows = []
for K in (32, 377):
    for dl in (0.0, 0.08):
        for G in sorted(S.G0.unique()):
            g = S[(S.K0 == K) & (S.G0 == G) & (S.delta == dl)]
            rows.append([str(K), f'{dl:.2f}', str(G)] + [f'{100*(g[c] > 0).mean():.1f}' for c, _ in E])
BD.table(d, 'Table S3 Percentage of replicates certified by each one-sided 95% lower bound (raw rates, not size-adjusted)', ['K', 'Δ', 'G'] + [h for _, h in E], rows, 'With Δ = 0.08, the raw rate includes certifications of a selected configuration that carries no true gain (possible when *K* = 32, where one configuration carries the gain). 300 replicates per row.', size=8)
BD.heading(d, 'S4 All estimators on the ten real tasks', 1)
T4 = pd.read_csv(f'{D}/real_tasks_full.csv')
names = {'pan-cancer': 'Pan-cancer', 'lung': 'Lung', 'glioma': 'Glioma', 'ovary': 'Ovary', 'kidney': 'Kidney', 'slgnn': 'SL, three GNNs', 'breast': 'Breast', 'colorectal': 'Colorectal', 'headneck': 'Head and neck', 'heart': 'Heart disease'}
cols = [('naive', 'Naive'), ('nested', 'Nested'), ('tt2009', 'TT2009'), ('tweedie', 'Tweedie'), ('mofn', 'm-out-of-N'), ('bbc', 'BBC-CV'), ('ss_indep', 'Indep.'), ('ss_cc', 'Indep. (c)'), ('sase_t', 'SASE-T'), ('sase_p', 'SASE-P')]
rows = [[names[r['task']], str(int(r['G']))] + [f"{r[c]:+.3f}" for c, _ in cols] for _, r in T4.sort_values('G', ascending=False).iterrows()]
BD.table(d, 'Table S4 Point estimates of the selected gain from all estimators on the ten real tasks', ['Task', 'G'] + [h for _, h in cols], rows, 'AUROC gain over the reference. Lower bounds for the procedures with a one-sided test are in Table 5 of the article; the centred variant certified colorectal, head and neck, kidney, lung, pan-cancer, heart disease and the synthetic-lethality family.', size=7.5)
BD.heading(d, 'S5 Selection inflation against the number of scoring rules', 1)
I = pd.read_csv(f'{D}/supplement/inflation_curve.csv')
g = I.groupby('k').inflation.agg(['mean', 'median', 'count'])
rows = [[str(k), f"{r['mean']:+.4f}", f"{r['median']:+.4f}", str(int(r['count']))] for k, r in g.iterrows()]
BD.table(d, 'Table S5 Training-minus-held-out AUROC of the best of *K* scoring rules on the synthetic-lethality corpus', ['K', 'Mean', 'Median', 'Draws'], rows, 'Rules were drawn at random from the 377 rules built from 13 features; at *K* = 377 all rules are used, so there is one draw. The selection-only reference slope (0.0084 per doubling) is the expected maximum of *K* null configurations with the same dispersion, *K* = 2 to 1,885, in supplement/sase_theory_growth.csv of Online Resource 2.', size=8)
BD.heading(d, 'S6 Reconstruction of the clinical gain matrices', 1)
BD.para(d, 'Clinical records of The Cancer Genome Atlas were retrieved from the NCI Genomic Data Commons API (cases endpoint; demographic, diagnosis, exposure and follow-up fields). The outcome was death within three years (1,095 days) of diagnosis. Patients who died within three years were cases; patients followed for at least three years were controls; patients censored before three years were excluded. The experiment was the tissue source site. A site was kept if it contributed at least 15 eligible patients with at least three cases and three controls (25 patients for the pooled pan-cancer task, which combines ten TCGA cohorts). For each held-out site, each of the 117 configurations (13 classifiers, 3 feature sets and 3 imputation strategies) was fitted on all other sites and scored by AUROC on the held-out site; the gain is the difference from logistic regression on age and sex fitted in the same way. The UCI heart-disease task uses the four contributing institutions (Cleveland, Hungary, Switzerland and Long Beach VA) and the same family. The synthetic-lethality family compares three re-implemented graph neural networks with a gene-popularity score on eight independent combinatorial CRISPR screen studies from SLKB. The scripts are in Online Resource 2.', size=11)
tc = [('Pan-cancer (10 TCGA cohorts)', '2,349', '43', '0.46'), ('Lung (LUAD, LUSC)', '388', '16', '0.49'), ('Glioma (LGG, GBM)', '499', '10', '0.72'), ('Ovary (OV)', '403', '9', '0.39'), ('Kidney (KIRC, KIRP)', '400', '8', '0.28'), ('Breast (BRCA)', '378', '7', '0.14'), ('Colorectal (COAD, READ)', '169', '6', '0.39'), ('Head and neck (HNSC)', '267', '6', '0.55'), ('Heart disease (UCI)', '920', '4', '–')]
BD.table(d, 'Table S6 Patients, institutions and event rates of the nine clinical tasks', ['Task', 'Patients', 'Institutions', 'Event rate'], [list(t) for t in tc], 'Counts are those of the archived gain matrices; the colorectal counts were recomputed from the GDC API on 19 December 2026 with the same rules (every colorectal site had at least four deaths). Heart disease: 303, 294, 123 and 200 patients; the outcome is angiographic coronary disease, not death, and its event rate is not used here.', size=8)
BD.heading(d, 'S7 Negative, dense and mixed effects, and two simple baselines', 1)
BD.para(d, 'Three further effect patterns were simulated with the design of Section 4.1 (300 replicates per row, seeds 3001 onwards): every configuration 0.03 AUROC below the reference (negative), configuration effects drawn from N(0, 0.03^2^) (dense), and 5% of configurations at +0.08 with 20% at −0.08 (mixed). Two simple baselines were added: the naive report floored at zero, and the James–Stein-shrunk row mean of the selected configuration (step 1 of SASE-P, without the bootstrap bias correction). The share of replicates in which the selected configuration had a true gain at or below zero was 100% (negative), 2.4% (dense) and 17.8% (mixed).', size=11)
P = pd.read_csv(f'{D}/sim_effect_patterns.csv')
EP = [('naive', 'Naive'), ('naive_pos', 'Naive+'), ('js_sel', 'JS'), ('bbc', 'BBC-CV'), ('mofn', 'm/N'), ('ss_cc', 'Indep. (c)'), ('sase_t', 'SASE-T'), ('sase_p', 'SASE-P')]
rows = []
for (pat, G, K), g in P.groupby(['pattern', 'G0', 'K0'], sort=False):
    v = [float(np.sqrt(((g[e] - g.target) ** 2).mean())) for e, _ in EP]; j = int(np.argmin(v))
    fc = 100 * float(((g.lo_sase_t > 0) & (g.target <= 0)).mean()); fb = 100 * float(((g.lo_bbc > 0) & (g.target <= 0)).mean())
    rows.append([{'neg': 'Neg.', 'dense': 'Dense', 'mixed': 'Mixed'}[pat], str(G), str(K)] + [('**%.3f**' if i == j else '%.3f') % x for i, x in enumerate(v)] + ['%.1f' % fc, '%.1f' % fb])
BD.table(d, 'Table S7 Root-mean-square error against the true gain of the selected configuration, and the percentage of replicates in which a gain was certified although the selected configuration had none', ['Pattern', 'G', 'K'] + [h for _, h in EP] + ['Cert. SASE-T', 'Cert. BBC'], rows, 'Neg., all configurations 0.03 below the reference. Naive+: naive report floored at zero. JS: James–Stein-shrunk mean of the selected configuration. The lowest RMSE in each row is in bold. Cert.: one-sided 95% lower bound above zero while the selected configuration\'s true gain was at or below zero, as a percentage of all replicates.', size=7)
d.save(f'{O}/Online_Resource_1.docx'); print('ok')
