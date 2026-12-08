import os as _os; _CODE = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # the code/ folder
"""Second-round figures: held-out noise (three families, wide), risk-coverage, predicted against observed."""
import json, sys, numpy as np, pandas as pd
sys.path.insert(0, _CODE)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R, O2 = _os.path.join(_CODE, 'out'), _os.path.join(_CODE, 'out2')
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'Times New Roman'], 'font.size': 8,
                     'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6',
                     'grid.linewidth': .6, 'axes.edgecolor': '#888888'})
COL = {'BM25': '#257de0', 'CharTF': '#f47230', 'Dense+BM25': '#5a3d8f', 'BM25-T': '#00b894', 'Hybrid-R': '#d6457a', 'CAR': '#008a17', 'CAR-v2': '#0b5d2a', 'CAR-v3': '#8a6d00'}
MRK = {'BM25': 'o', 'CharTF': 's', 'Dense+BM25': 'X', 'BM25-T': 'D', 'Hybrid-R': 'v', 'CAR': 'P', 'CAR-v2': '*', 'CAR-v3': '^'}
e5 = pd.read_pickle(f'{R}/e5.pkl'); e8 = pd.read_pickle(f'{R}/e8.pkl'); v2 = pd.read_pickle(f'{R}/e8v2.pkl'); e9 = pd.read_pickle(f'{R}/e9.pkl'); v3 = pd.read_pickle(f'{R}/v3chk.pkl')
ocr = pd.concat([e5, v3[(v3.exp == 'v3:ocr') & (v3.system == 'CAR-v3')]])
typo = pd.concat([e8[e8.exp == 'e8:typo'], v2[(v2.exp == 'e8v2:typo') & (v2.system == 'CAR-v2')], v3[(v3.exp == 'v3:typo') & (v3.system == 'CAR-v3')]])
real = e9[e9.exp == 'e9:real']
S = ['BM25', 'Dense+BM25', 'Hybrid-R', 'CAR', 'CAR-v2', 'CAR-v3']
fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.45), sharex=True, sharey=True)
for j, (d, col, name) in enumerate([(ocr, 'ocr', 'OCR confusions'), (typo, 'typo', 'Keyboard typos'), (real, 'real', 'Real maintenance text')]):
    t = d.groupby([col, 'system'])[['complete', 'wrong_asset']].mean().reset_index()
    for i, (met, lab) in enumerate([('complete', 'complete evidence'), ('wrong_asset', 'wrong-asset answers')]):
        ax = axes[i, j]
        for s in S:
            if name == 'OCR confusions' and s == 'CAR-v2': continue
            if name == 'Real maintenance text' and s == 'CAR-v2': continue
            z = t[t.system == s].sort_values(col)
            if len(z): ax.plot(z[col], z[met], color=COL[s], marker=MRK[s], ms=3, lw=1.2, label=s)
        ax.set_ylim(0, 1.04); ax.set_title(f'{name}: {lab}')
        if i == 1: ax.set_xlabel('Noise rate')
h, l = axes[1, 1].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=0.6, h_pad=0.6); fig.savefig('fig3_heldout.png', dpi=600); plt.close(fig)

# Fig. 5 risk-coverage
RC = pd.read_csv(f'{O2}/risk_coverage.csv'); C = json.load(open(f'{O2}/coverage.json'))
fig, ax = plt.subplots(figsize=(3.35, 2.45))
b = RC[RC.system == 'BM25-T'].sort_values('coverage')
ax.plot(b.coverage, b.sel_wrong, color=COL['BM25-T'], lw=1.4, label='BM25-T, threshold swept (designed dials)')
c = RC[RC.system == 'CAR-v3 (three families pooled)'].sort_values('coverage')
ax.plot(c.coverage, c.sel_wrong, color=COL['CAR-v3'], marker='^', ms=4, lw=1.4, label='CAR-v3, fuzzy cutoff 70 to 100 (held-out noise)')
for x, y, k in zip(c.coverage, c.sel_wrong, c.knob):
    off = {70: (3, 3), 90: (-4, -10), 100: (-16, 4)}
    if int(k) in off: ax.annotate(str(int(k)), (x, y), textcoords='offset points', xytext=off[int(k)], fontsize=7)
for s in ['BM25', 'Dense+BM25', 'Hybrid-R', 'CAR']:
    p = C['E3'][s]; ax.scatter([p['coverage']], [p['sel_wrong']], color=COL[s], marker=MRK[s], s=22, zorder=3, label=f'{s} (designed dials)')
ax.set_xlabel('Coverage (answerable questions answered)'); ax.set_ylabel('Wrong asset among answered'); ax.set_xlim(0, 1.03); ax.set_ylim(0, 0.42)
ax.legend(frameon=False, fontsize=6.3, loc='upper left', handletextpad=0.3, borderaxespad=0.1)
fig.tight_layout(); fig.savefig('fig5_risk.png', dpi=600); plt.close(fig)

# Fig. 4 predicted against observed
from analysis_core_path import naive_points
e2 = pd.read_csv(f'{O2}/e2_points.csv'); cp = pd.read_csv(f'{O2}/calib_points_own.csv'); c3 = pd.read_csv(f'{O2}/calib_points_rev2.csv')
fig, ax = plt.subplots(figsize=(3.35, 2.6))
ax.plot([0, 1], [0, 1], color='#9c9c9c', lw=.8, ls='--')
ax.scatter(e2.pred, e2.complete, s=6, color=COL['Hybrid-R'], marker='o', edgecolors='none', alpha=.55, label=f'Hybrid-R, designed dials ({len(e2)})')
a = cp[cp.case == 'ocr|CAR']; b = cp[cp.case == 'typo|CAR-v2']; r = c3[(c3.case == 'real|Hybrid-R') & (c3['mode'] == 'all')]
ax.scatter(a.pred, a.complete, s=16, color=COL['CAR'], marker='P', edgecolors='white', linewidths=.3, label=f'CAR, OCR, calibrated ({len(a)})')
ax.scatter(b.pred, b.complete, s=14, color='#257de0', marker='s', edgecolors='white', linewidths=.3, label=f'CAR-v2, typos, calibrated ({len(b)})')
ax.scatter(r.pred, r.complete, s=16, color='#f47230', marker='D', edgecolors='white', linewidths=.3, label=f'Hybrid-R, real text, calibrated ({len(r)})')
nv = naive_points()
ax.scatter(nv.naive, nv.complete, s=13, facecolors='none', edgecolors='#b23a3a', marker='o', linewidths=.8, label=f'CAR-v2, typos, uncalibrated ({len(nv)})')
ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02); ax.set_xlabel('Predicted complete-evidence rate'); ax.set_ylabel('Observed complete-evidence rate')
ax.legend(frameon=False, loc='upper left', handletextpad=0.3, borderaxespad=0.2, fontsize=6.8)
fig.tight_layout(); fig.savefig('fig4_prediction.png', dpi=600); plt.close(fig)
print('ok')
