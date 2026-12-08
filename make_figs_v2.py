import os as _os; _CODE = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # the code/ folder
"""Revised paper figures: 10 seeds, dense baselines, typo family, calibration with own-plant samples."""
import json, numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R, O2 = _os.path.join(_CODE, 'out'), _os.path.join(_CODE, 'out2')
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'Times New Roman'], 'font.size': 8,
                     'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6',
                     'grid.linewidth': .6, 'axes.edgecolor': '#888888', 'mathtext.fontset': 'stix'})
SYS = ['BM25', 'CharTF', 'Dense', 'Dense+BM25', 'BM25-T', 'Hybrid-R', 'CAR', 'CAR-v2']
COL = dict(zip(SYS, ['#257de0', '#f47230', '#8a6bbe', '#5a3d8f', '#00b894', '#d6457a', '#008a17', '#0b5d2a']))
MRK = dict(zip(SYS, ['o', 's', 'x', 'X', 'D', 'v', 'P', '*']))
DN = dict(pi='Paraphrase rate', nu='Tag-noise rate', alpha='Ambiguous or absent share', sigma='Graph staleness', delta='Distractors per failure')

e1 = pd.read_pickle(f'{R}/e1.pkl'); e1['dial'] = e1.exp.str.split(':').str[1]
e1['level'] = [row[row['dial']] for _, row in e1.iterrows()]
sw = e1.groupby(['plant', 'dial', 'level', 'system']).complete.mean().reset_index()
S2 = ['BM25', 'CharTF', 'Dense', 'Dense+BM25', 'BM25-T', 'Hybrid-R', 'CAR']
fig, axes = plt.subplots(2, 5, figsize=(7.0, 3.4), sharey=True)
for i, pl in enumerate('AB'):
    for j, d in enumerate(['pi', 'nu', 'alpha', 'sigma', 'delta']):
        ax = axes[i, j]
        for s in S2:
            z = sw[(sw.plant == pl) & (sw.dial == d) & (sw.system == s)].sort_values('level')
            ax.plot(z.level, z.complete, color=COL[s], marker=MRK[s], ms=3, lw=1.2, label=s)
        ax.set_ylim(0, 1.04)
        if i == 1: ax.set_xlabel(DN[d])
        if j == 0: ax.set_ylabel(f'Plant {pl}: complete rate')
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=7, frameon=False, bbox_to_anchor=(0.5, 1.0), columnspacing=1.0, handlelength=1.6)
fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=0.6, h_pad=0.6); fig.savefig('fig2_sweeps.png', dpi=600); plt.close(fig)

# Fig. 3: two held-out noise families, both plants pooled
e5 = pd.read_pickle(f'{R}/e5.pkl'); e8 = pd.read_pickle(f'{R}/e8.pkl'); v2 = pd.read_pickle(f'{R}/e8v2.pkl')
t5 = e5.groupby(['ocr', 'system'])[['complete', 'wrong_asset']].mean().reset_index().rename(columns={'ocr': 'x'})
t8 = pd.concat([e8[e8.exp == 'e8:typo'], v2[(v2.exp == 'e8v2:typo') & (v2.system == 'CAR-v2')]]).groupby(['typo', 'system'])[['complete', 'wrong_asset']].mean().reset_index().rename(columns={'typo': 'x'})
fig, axes = plt.subplots(2, 2, figsize=(3.35, 3.5), sharex=True, sharey=True)
for i, (t, name, systems) in enumerate([(t5, 'OCR', ['BM25', 'Dense+BM25', 'Hybrid-R', 'CAR']), (t8, 'Typo', ['BM25', 'Dense+BM25', 'Hybrid-R', 'CAR', 'CAR-v2'])]):
    for j, (met, title) in enumerate([('complete', 'complete evidence'), ('wrong_asset', 'wrong-asset answers')]):
        ax = axes[i, j]
        for s in systems:
            z = t[t.system == s].sort_values('x'); ax.plot(z.x, z[met], color=COL[s], marker=MRK[s], ms=3, lw=1.2, label=s)
        ax.set_ylim(0, 1.04); ax.set_title(f'{name}: {title}')
        if i == 1: ax.set_xlabel(f'Noise rate')
h, l = axes[1, 0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=1.3, columnspacing=0.6, fontsize=7)
fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=0.6, h_pad=0.5); fig.savefig('fig3_heldout.png', dpi=600); plt.close(fig)

# Fig. 4: predicted against observed
e2 = pd.read_csv(f'{O2}/e2_points.csv'); cp = pd.read_csv(f'{O2}/calib_points_own.csv')
from analysis_core_path import naive_points
fig, ax = plt.subplots(figsize=(3.35, 2.7))
ax.plot([0, 1], [0, 1], color='#9c9c9c', lw=.8, ls='--')
ax.scatter(e2.pred, e2.complete, s=6, color=COL['Hybrid-R'], marker='o', edgecolors='none', alpha=.6, label=f'Hybrid-R, designed dials ({len(e2)})')
a = cp[cp.case == 'ocr|CAR']; b = cp[cp.case == 'typo|CAR-v2']
ax.scatter(a.pred, a.complete, s=16, color=COL['CAR'], marker='P', edgecolors='white', linewidths=.3, label=f'CAR, OCR, calibrated ({len(a)})')
ax.scatter(b.pred, b.complete, s=16, color='#257de0', marker='s', edgecolors='white', linewidths=.3, label=f'CAR-v2, typo, calibrated ({len(b)})')
nv = naive_points()
ax.scatter(nv.naive, nv.complete, s=14, facecolors='none', edgecolors='#b23a3a', marker='o', linewidths=.8, label=f'CAR-v2, typo, uncalibrated ({len(nv)})')
ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02); ax.set_xlabel('Predicted complete-evidence rate'); ax.set_ylabel('Observed complete-evidence rate')
ax.legend(frameon=False, loc='upper left', handletextpad=0.3, borderaxespad=0.2, fontsize=7)
fig.tight_layout(); fig.savefig('fig4_prediction.png', dpi=600); plt.close(fig)
print('ok')
