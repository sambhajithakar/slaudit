"""Builds the data for Tables 1-5 (main) and S1-S4 (Online Resource 1) from the archived CSVs.
Every number in a table is computed here from analysis/data; nothing is typed by hand except Table 1."""
import numpy as np, pandas as pd, json

E9 = ['naive', 'nested', 'tt2009', 'tweedie', 'mofn', 'bbc', 'ss_indep', 'sase_t', 'sase_p']
H9 = ['Naive', 'Nested', 'TT2009', 'Tweedie', 'm-out-of-N', 'BBC-CV', 'Indep.', 'SASE-T', 'SASE-P']


def f3(x): return f'{x:.3f}'.replace('-', '−')
def pct(x): return f'{100 * x:.1f}'


def table1():
    head = ['Approach', 'Resampled or modelled unit', 'Dependence between candidates', 'Designed for few experiments', 'Refits models', 'Output']
    rows = [
        ['Nested cross-validation (Varma and Simon 2006)', 'Observations or experiments', 'Ignored in the variance', 'No', 'Yes', 'Estimate; naive interval'],
        ['Tibshirani and Tibshirani (2009); Bernau et al. (2013)', 'Observations in one data set', 'Implicit', 'No', 'No / Yes', 'Bias-corrected estimate'],
        ['BBC-CV (Tsamardinos et al. 2018)', 'Out-of-sample predictions', 'Preserved', 'No', 'No', 'Estimate; percentile interval'],
        ['Ranked-winner bootstrap (Sun and Bull 2005; Faye et al. 2011; Simon and Simon 2013)', 'Subjects, or independent normal errors', 'Assumed independent', 'No', 'No', 'Bias-reduced estimate; interval'],
        ['Tweedie / empirical Bayes (Efron 2011; Mudd et al. 2026)', 'Candidate estimates', 'Assumed independent', 'No', 'No', 'Shrunken estimate'],
        ['Inference on winners (Andrews et al. 2024; Zrnic and Fithian 2024; Bakshi et al. 2026)', 'Asymptotic normal model', 'Modelled (known covariance)', 'No', 'No', 'Conditional / hybrid intervals'],
        ['m-out-of-N bootstrap (Xu et al. 2026)', 'Benchmark tasks', 'Preserved', 'No (many tasks)', 'No', 'Bias-corrected scores'],
        ['SIREN (Zhang et al. 2026); dependent binomials (Painsky 2026)', 'Benchmark items', 'Preserved', 'No (many items)', 'No / Yes', 'Intervals; confidence sets'],
        ['SASE (this work)', 'Whole experiments', 'Preserved', 'Yes (about 4–6)', 'No', 'Estimate, one-sided lower bound and test'],
    ]
    return head, rows


def sim_tables(D, K):
    S = pd.read_csv(f'{D}/sim_compare.csv')
    rm = lambda g, e: float(np.sqrt(((g[e] - g.target) ** 2).mean()))
    t2, t3 = [], []
    for G in sorted(S.G0.unique()):
        g = S[(S.G0 == G) & (S.K0 == K) & (S.delta == 0)]; r = [rm(g, e) for e in E9]; best = int(np.argmin(r))
        t2.append([str(G)] + [('**' if i == best else '') + f3(v) + ('**' if i == best else '') for i, v in enumerate(r)])
        g1 = S[(S.G0 == G) & (S.K0 == K) & (S.delta == 0.08)]
        E5 = ('nested_t', 'bbc', 'ss_indep', 'ss_cc', 'sase_t')
        adj = [((g1['lo_' + e] - np.quantile(g['lo_' + e], 0.95) > 0) & (g1.target > 0)).mean() for e in E5]
        t3.append([str(G)] + [pct((g['lo_' + e] > 0).mean()) for e in E5] + [f'{100 * v:.0f}' for v in adj])
    return (['G'] + H9, t2), (['G', 'Nested (t)', 'BBC-CV', 'Indep.', 'Indep. (c)', 'SASE-T', 'Nested (t)', 'BBC-CV', 'Indep.', 'Indep. (c)', 'SASE-T'], t3)


def lcdb_table(D):
    L = pd.read_csv(f'{D}/lcdb_compare.csv')
    L['set'] = L.metric.map({'accuracy_split1': 'Accuracy', 'accuracy_split2': 'Accuracy', 'auroc': 'AUROC'})
    rm = lambda g, e: float(np.sqrt(max(1e-12, ((g[e] - g.proxy) ** 2).mean() - g.proxy_var.mean())))
    rows = []
    lab = {'accuracy_split1': 'Acc. 1', 'accuracy_split2': 'Acc. 2', 'auroc': 'AUROC'}
    for m, K in (('accuracy_split1', 16), ('accuracy_split1', 8), ('accuracy_split2', 16), ('accuracy_split2', 8), ('auroc', 8)):
        for G in (4, 6, 8, 12, 20):
            g = L[(L.metric == m) & (L.Ks == K) & (L.Gs == G)]; st = lab[m]
            r = [rm(g, e) for e in E9]; best = int(np.argmin(r))
            rows.append([f'{st}, {K}', str(G)] + [('**' if i == best else '') + f3(v) + ('**' if i == best else '') for i, v in enumerate(r)]
                        + [f'{r[7] / r[0]:.2f}'])
    return ['Set, K', 'G'] + H9 + ['SASE-T / naive'], rows


def real_table(D):
    R = pd.read_csv(f'{D}/real_tasks_full.csv')
    names = {'pan-cancer': 'Pan-cancer', 'lung': 'Lung', 'glioma': 'Glioma', 'ovary': 'Ovary', 'kidney': 'Kidney',
             'slgnn': 'SL, three GNNs', 'breast': 'Breast', 'colorectal': 'Colorectal', 'headneck': 'Head and neck', 'heart': 'Heart disease'}
    R = R.sort_values('G', ascending=False)
    def cell(r, e, lo):
        lb = f"{r[lo]:+.4f}" if abs(r[lo]) < 0.01 else f"{r[lo]:+.3f}"   # small bounds need four decimals
        s = f"{r[e]:+.3f} ({lb})".replace("-", "−")
        return s + ('*' if r[lo] > 0 else '')
    rows = []
    for _, r in R.iterrows():
        rows.append([names[r.task], str(int(r.K)), str(int(r.G)), f"{int(r.improved)}/{int(r.G)}", f"{r.naive:+.3f}".replace("-", "−"),
                     cell(r, 'nested', 'lo_nested_t'), cell(r, 'bbc', 'lo_bbc'), cell(r, 'ss_indep', 'lo_ss_indep'),
                     cell(r, 'sase_t', 'lo_sase_t'), cell(r, 'sase_p', 'lo_sase_p')])
    return ['Task', 'K', 'G', 'Improved', 'Naive', 'Nested (t)', 'BBC-CV', 'Indep.', 'SASE-T', 'SASE-P'], rows


def robustness(path):
    d = pd.read_csv(path)
    return d


if __name__ == '__main__':
    import sys
    D = sys.argv[1]
    print(table1()[1][0]); print(sim_tables(D, 377)[0][1][:2]); print(lcdb_table(D)[1][:2]); print(real_table(D)[1][:2])
