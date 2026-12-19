"""Figures 1-5 for the Computational Statistics manuscript. Usage: python figures.py DATA_DIR OUT_DIR"""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
from matplotlib.ticker import NullFormatter
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

D, O = sys.argv[1], sys.argv[2]
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 8, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'legend.frameon': False,
                     'axes.spines.top': False, 'axes.spines.right': False})
ST = {'naive': ('Naive', '#9e9e9e', 'o', ':'), 'nested': ('Nested', '#6a3d9a', 'v', '-'),
      'nested_t': ('Nested (t test)', '#6a3d9a', 'v', '-'), 'bbc': ('BBC-CV', '#1f78b4', 's', '-'),
      'ss_indep': ('Indep. bootstrap', '#e6a100', 'D', '-'), 'ss_cc': ('Indep. bootstrap (centred)', '#8c510a', 'D', '--'), 'mofn': ('m-out-of-N', '#33a02c', '^', '-'),
      'sase_t': ('SASE-T', '#b2182b', 'o', '-'), 'sase_p': ('SASE-P', '#f4a582', 'o', '--')}
MM = 1 / 25.4


def save(fig, n):
    fig.savefig(f'{O}/Fig{n}.png', dpi=1200); from PIL import Image; Image.open(f'{O}/Fig{n}.png').convert('RGB').save(f'{O}/Fig{n}.tif', compression='tiff_lzw', dpi=(1200, 1200))
    fig.savefig(f'{O}/Fig{n}.pdf'); fig.savefig(f'{O}/Fig{n}.png', dpi=200); plt.close(fig)


def letter(ax, s):
    ax.text(-0.16, 1.04, s, transform=ax.transAxes, fontweight='bold', fontsize=9)


# ---------- Fig 1: workflow ----------
fig, ax = plt.subplots(figsize=(174 * MM, 52 * MM)); ax.set_xlim(0, 100); ax.set_ylim(0, 30); ax.axis('off')
boxes = [(1, 'Gain matrix $D$\n$K$ configurations $\\times$\n$G$ experiments\n$d_{kg}$: gain over\nthe reference'),
         (21, 'Row-centre\n$c_{kg}=d_{kg}-\\bar d_k$\nremoves true\neffects, keeps\ndependence'),
         (41, 'Resample whole\nexperiments $B$ times\n(columns of $C$)'),
         (61, 'Selection level\n$m_b=\\max_k \\bar c^{*}_{k,b}$\nnull law of the winner'),
         (81, 'SASE-T: subtract\nthe level; one-sided\nmax-statistic bound\nSASE-P: shrink, then\nsubtract the bias')]
for x, t in boxes:
    ax.add_patch(FancyBboxPatch((x, 5), 17.5, 20, boxstyle='round,pad=0.4', fc='white', ec='black', lw=0.7))
    ax.text(x + 8.75, 15, t, ha='center', va='center', fontsize=7)
for x in (19.2, 39.2, 59.2, 79.2):
    ax.annotate('', xy=(x + 1.6, 15), xytext=(x - 0.6, 15), arrowprops=dict(arrowstyle='->', lw=0.8))
ax.text(50, 1.5, 'No model is refitted; input is the matrix a multi-site study already reports.', ha='center', fontsize=7.2, style='italic')
fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01); save(fig, 1)

# ---------- Fig 2: simulation under the null ----------
S = pd.read_csv(f'{D}/sim_compare.csv')
def rmse(g, e): return float(np.sqrt(((g[e] - g.target) ** 2).mean()))
fig, axs = plt.subplots(1, 2, figsize=(174 * MM, 64 * MM))
for K, ls in ((377, '-'), (32, '--')):
    sub = S[(S.K0 == K) & (S.delta == 0)]
    Gs = sorted(sub.G0.unique())
    for e in ('naive', 'nested', 'bbc', 'ss_indep', 'sase_p', 'sase_t'):
        lab, c, mk, _ = ST[e]
        axs[0].plot(Gs, [rmse(sub[sub.G0 == G], e) for G in Gs], ls=ls, color=c, marker=mk, ms=3, lw=1,
                    label=lab if K == 377 else None)
    for e in ('nested_t', 'bbc', 'ss_indep', 'ss_cc', 'sase_p', 'sase_t'):
        lab, c, mk, _ = ST[e]
        axs[1].plot(Gs, [(sub[sub.G0 == G]['lo_' + e] > 0).mean() for G in Gs], ls=ls, color=c, marker=mk, ms=3,
                    lw=1, label=lab if K == 377 else None)
axs[1].axhline(0.05, color='black', lw=0.6, ls=':')
for a in axs:
    a.set_xscale('log'); a.xaxis.set_minor_formatter(NullFormatter()); a.set_xticks([4, 6, 8, 20, 50]); a.set_xticklabels(['4', '6', '8', '20', '50'])
    a.set_xlabel('Number of experiments $G$')
axs[0].set_ylabel('Root-mean-square error (AUROC)'); axs[1].set_ylabel('False certification rate')
axs[0].legend(fontsize=6.5, ncol=2, loc='upper right'); axs[1].set_ylim(-0.01, 0.40); axs[1].legend(fontsize=6.5, ncol=2, loc='upper left')
letter(axs[0], 'a'); letter(axs[1], 'b'); fig.tight_layout(); save(fig, 2)

# ---------- Fig 3: size-adjusted power with a true gain ----------
fig, axs = plt.subplots(1, 2, figsize=(174 * MM, 60 * MM), sharey=True)
for a, K in zip(axs, (32, 377)):
    Gs = sorted(S.G0.unique())
    for e in ('nested_t', 'bbc', 'ss_indep', 'ss_cc', 'sase_t'):
        lab, c, mk, ls = ST[e]; ys = []
        for G in Gs:
            n0 = S[(S.K0 == K) & (S.delta == 0) & (S.G0 == G)]['lo_' + e]
            a1 = S[(S.K0 == K) & (S.delta == 0.08) & (S.G0 == G)]
            thr = np.quantile(n0, 0.95); ys.append(((a1['lo_' + e] - thr > 0) & (a1.target > 0)).mean())
        a.plot(Gs, ys, color=c, marker=mk, ms=3, lw=1, ls=ls, label=lab)
    a.set_xscale('log'); a.xaxis.set_minor_formatter(NullFormatter()); a.set_xticks([4, 6, 8, 20, 50]); a.set_xticklabels(['4', '6', '8', '20', '50'])
    a.set_xlabel('Number of experiments $G$'); a.text(0.03, 0.95, f'$K$ = {K}', transform=a.transAxes, va='top')
axs[0].set_ylabel('Size-adjusted power ($\\Delta$ = 0.08)'); axs[1].legend(fontsize=6.5, loc='lower right')
letter(axs[0], 'a'); letter(axs[1], 'b'); fig.tight_layout(); save(fig, 3)

# ---------- Fig 4: LCDB / OpenML benchmark ----------
L = pd.read_csv(f'{D}/lcdb_compare.csv')
L['setting'] = L.metric.map({'accuracy_split1': 'Accuracy', 'accuracy_split2': 'Accuracy', 'auroc': 'AUROC'})
panels = [('Accuracy', 16, 'Accuracy, 16 learners'), ('Accuracy', 8, 'Accuracy, 8 learners'), ('AUROC', 8, 'AUROC, 8 learners')]
fig, axs = plt.subplots(1, 3, figsize=(174 * MM, 66 * MM), sharey=True)
def rm(g, e):
    return np.sqrt(max(1e-12, ((g[e] - g.proxy) ** 2).mean() - g.proxy_var.mean()))
for a, (st, K, title), l in zip(axs, panels, 'abc'):
    sub = L[(L.setting == st) & (L.Ks == K)]; Gs = sorted(sub.Gs.unique())
    for e in ('nested', 'bbc', 'ss_indep', 'ss_cc', 'sase_p', 'sase_t'):
        lab, c, mk, ls = ST[e]
        a.plot(Gs, [rm(sub[sub.Gs == G], e) / rm(sub[sub.Gs == G], 'naive') for G in Gs], color=c, marker=mk, ms=3,
               lw=1, ls=ls, label=lab)
    a.axhline(1, color='black', lw=0.6, ls=':'); a.set_xscale('log'); a.xaxis.set_minor_formatter(NullFormatter()); a.set_xticks(Gs); a.set_xticklabels([str(g) for g in Gs])
    a.set_xlabel('Data sets used for selection $G$'); a.set_title(title, fontsize=8); letter(a, l)
axs[0].set_ylabel('RMSE relative to the naive report')
h, lb = axs[0].get_legend_handles_labels(); fig.legend(h, lb, loc='lower center', ncol=6, fontsize=6.5)
fig.tight_layout(rect=(0, 0.08, 1, 1)); save(fig, 4)

# ---------- Fig 5: real tasks ----------
R = pd.read_csv(f'{D}/real_tasks_full.csv')
names = {'pan-cancer': 'Pan-cancer (43)', 'lung': 'Lung (16)', 'glioma': 'Glioma (10)', 'ovary': 'Ovary (9)',
         'kidney': 'Kidney (8)', 'slgnn': 'SL, 3 GNNs (8)', 'breast': 'Breast (7)', 'colorectal': 'Colorectal (6)',
         'headneck': 'Head and neck (6)', 'heart': 'Heart disease (4)'}
R['lab'] = R.task.map(names); R = R.sort_values('G').reset_index(drop=True)
P = pd.read_csv(f'{D}/real_split_pancancer.csv')
fig, axs = plt.subplots(1, 2, figsize=(174 * MM, 72 * MM), gridspec_kw={'width_ratios': [1.35, 1]})
a = axs[0]; y = np.arange(len(R))
for e, off in (('naive', 0.24), ('bbc', 0.08), ('ss_indep', -0.08), ('sase_t', -0.24)):
    lab, c, mk, _ = ST[e]
    a.scatter(R[e], y + off, color=c, marker=mk, s=10, label=lab, zorder=3)
    if e != 'naive':
        a.hlines(y + off, R['lo_' + e], R[e], color=c, lw=0.8)
a.axvline(0, color='black', lw=0.6, ls=':'); a.set_yticks(y); a.set_yticklabels(R.lab)
a.set_xlabel('Gain in AUROC (point; line to one-sided 95% lower bound)'); a.legend(fontsize=6.3, loc='upper center', bbox_to_anchor=(0.5, 1.12), ncol=4); letter(a, 'a')
a = axs[1]; Gs = sorted(P.Gs.unique())
for e in ('naive', 'nested', 'mofn', 'bbc', 'ss_indep', 'sase_t', 'sase_p'):
    lab, c, mk, ls = ST[e]
    a.plot(Gs, [rm(P[P.Gs == G], e) for G in Gs], color=c, marker=mk, ms=3, lw=1, ls=ls if e in ('naive', 'sase_p') else '-', label=lab)
a.set_xscale('log'); a.xaxis.set_minor_formatter(NullFormatter()); a.set_xticks(Gs); a.set_xticklabels([str(g) for g in Gs]); a.set_xlabel('Institutions used for selection $G$')
a.set_ylabel('RMSE against held-out institutions'); a.legend(fontsize=6.3, loc='upper right'); letter(a, 'b')
fig.tight_layout(); save(fig, 5)
print('ok')
