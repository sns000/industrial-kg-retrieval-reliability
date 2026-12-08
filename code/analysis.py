"""Analyse E1 (sweeps), E2 (reliability model), E3 (router vs best fixed), E4 (ablations)."""
import json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import binomtest

OUT = 'out'
MAIN = ['BM25', 'CharTF', 'BM25-T', 'TF-IDF+EF', 'Hybrid-R', 'CAR']
FIXED = ['BM25', 'TF-IDF', 'CharTF', 'BM25-T', 'TF-IDF+EF', 'Hybrid-R']
COL = dict(zip(MAIN, ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17']))
MRK = dict(zip(MAIN, ['o', 's', 'D', '^', 'v', 'P']))
DIAL_NAME = dict(pi='Paraphrase rate', nu='Tag-noise rate', alpha='Ambiguous or absent share', sigma='Graph staleness', delta='Distractors per failure')
ANS = ['direct', 'entity', 'relationship', 'multihop']
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': .6, 'axes.edgecolor': '#888888'})

dev = pd.read_pickle(f'{OUT}/dev.pkl'); e1 = pd.read_pickle(f'{OUT}/e1.pkl'); e3 = pd.read_pickle(f'{OUT}/e3.pkl')
report = {}

# ---------------------------------------------------------------- E1 sweeps
e1['dial'] = e1.exp.str.split(':').str[1]
e1['level'] = [r[r['dial']] for _, r in e1.iterrows()]
sw = e1.groupby(['plant', 'dial', 'level', 'system']).complete.mean().reset_index()
fig, axes = plt.subplots(2, 5, figsize=(7.0, 3.3), sharey=True)
for i, pl in enumerate('AB'):
    for j, d in enumerate(['pi', 'nu', 'alpha', 'sigma', 'delta']):
        ax = axes[i, j]
        for s in MAIN:
            z = sw[(sw.plant == pl) & (sw.dial == d) & (sw.system == s)].sort_values('level')
            ax.plot(z.level, z.complete, color=COL[s], marker=MRK[s], ms=3.2, lw=1.4, label=s)
        ax.set_ylim(0, 1.02)
        if i == 1: ax.set_xlabel(DIAL_NAME[d], fontsize=7)
        if j == 0: ax.set_ylabel(f'Plant {pl}\ncomplete-evidence rate', fontsize=7)
        ax.tick_params(labelsize=6.5)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=6, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(f'{OUT}/fig_e1_sweeps.png', dpi=300); plt.close(fig)

cross = {}
for pl in 'AB':
    for d in ['pi', 'nu', 'sigma', 'delta', 'alpha']:
        z = sw[(sw.plant == pl) & (sw.dial == d)].pivot(index='level', columns='system', values='complete').sort_index()
        lex = z[['BM25', 'TF-IDF', 'CharTF']].max(axis=1); hy = z['Hybrid-R']; gap = hy - lex
        lv = list(z.index); x = None
        for a, b in zip(range(len(lv) - 1), range(1, len(lv))):
            if gap.iloc[a] > 0 >= gap.iloc[b]:
                x = lv[a] + (lv[b] - lv[a]) * gap.iloc[a] / (gap.iloc[a] - gap.iloc[b]); break
        cross[f'{pl}:{d}'] = dict(crossover=None if x is None else round(float(x), 3), gap_at_0=round(float(gap.iloc[0]), 3),
                                  gap_at_max=round(float(gap.iloc[-1]), 3),
                                  car_minus_best_fixed_at_max=round(float(z['CAR'].iloc[-1] - z[FIXED].iloc[-1].max()), 3))
report['E1_crossovers_hybridR_vs_best_lexical'] = cross
sw.pivot_table(index=['plant', 'dial', 'level'], columns='system', values='complete').round(3).to_csv(f'{OUT}/e1_table.csv')

# ---------------------------------------------------------------- E2 reliability model
def fit_components(d, system):
    z = d[d.system == system].copy(); c = {}
    z['R'] = (z.status == 'answered') & (z.entity == 1) & (z.res_status == 'resolved')
    z['U'] = z.res_status == 'unresolved'
    z['I'] = z.intent == z.family
    for f in ANS:
        q = z[z.family == f]
        for tag, sub in [('clean', q[~q.noisy]), ('noisy', q[q.noisy])]:
            c[(f, 'r', tag)] = sub.R.mean() if len(sub) else q.R.mean()
            c[(f, 'u', tag)] = sub.U.mean() if len(sub) else q.U.mean()
        c[(f, 'phi')] = q[q.U].complete.mean() if q.U.any() else 0.0
        rr = q[q.R]
        for tag, sub in [('canon', rr[~rr.para]), ('para', rr[rr.para])]:
            c[(f, 'i', tag)] = sub.I.mean() if len(sub) else rr.I.mean()
        ri = rr[rr.I]
        c[(f, 'c')] = ri[ri.edge_ok == 1].complete.mean() if (ri.edge_ok == 1).any() else 0.0
        c[(f, 'rho')] = ri[ri.edge_ok == 0].complete.mean() if (ri.edge_ok == 0).any() else 0.0
        c[(f, 'kappa')] = rr[~rr.I].complete.mean() if (~rr.I).any() else 0.0
        nus = q.nu.values
        c[(f, 'eta')] = q.noisy.mean() / max(nus.mean(), 1e-9)
    for kind in ['ambiguous', 'absent']:
        c[(kind, 'ab')] = z[z.family == kind].complete.mean()
    return {k: (0.0 if pd.isna(v) else float(v)) for k, v in c.items()}

def predict(c, pi, nu, alpha, sigma):
    total = 0.0
    for f in ANS:
        pn = min(1.0, nu * c[(f, 'eta')])
        r = (1 - pn) * c[(f, 'r', 'clean')] + pn * c[(f, 'r', 'noisy')]
        u = (1 - pn) * c[(f, 'u', 'clean')] + pn * c[(f, 'u', 'noisy')]
        pp = pi if f in ('relationship', 'multihop') else 0.0
        i = (1 - pp) * c[(f, 'i', 'canon')] + pp * c[(f, 'i', 'para')]
        m = 1 if f in ('relationship', 'multihop') else 0
        E = (1 - sigma) ** m
        Pf = r * (i * (E * c[(f, 'c')] + (1 - E) * c[(f, 'rho')]) + (1 - i) * c[(f, 'kappa')]) + u * c[(f, 'phi')]
        total += (1 - alpha) / 4 * Pf
    return total + alpha / 2 * c[('ambiguous', 'ab')] + alpha / 2 * c[('absent', 'ab')]

test = pd.concat([e1, e3])
obs = test.groupby(['exp', 'plant', 'seed', 'pi', 'nu', 'alpha', 'sigma', 'delta', 'system']).complete.mean().reset_index()
e2 = {}
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
for k, sysname in enumerate(['Hybrid-R', 'CAR']):
    ax = axes[k]; preds = []
    for pl in 'AB':
        comp = fit_components(dev[dev.plant == pl], sysname)
        o = obs[(obs.system == sysname) & (obs.plant == pl)].copy()
        o['pred'] = [predict(comp, r.pi, r.nu, r.alpha, r.sigma) for r in o.itertuples()]
        preds.append(o)
        ax.scatter(o.pred, o.complete, s=9, alpha=.7, color=COL[sysname] if pl == 'A' else '#257de0',
                   marker='o' if pl == 'A' else 's', label=f'Plant {pl}', edgecolors='white', linewidths=.3)
    P = pd.concat(preds); err = P.complete - P.pred
    mae = float(err.abs().mean()); r2 = float(1 - (err ** 2).sum() / ((P.complete - P.complete.mean()) ** 2).sum())
    e2[sysname] = dict(n_configs=len(P), mae=round(mae, 4), r2=round(r2, 4), max_abs_err=round(float(err.abs().max()), 4),
                       bias=round(float(err.mean()), 4))
    ax.plot([0, 1], [0, 1], color='#9c9c9c', lw=.8, ls='--')
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02); ax.set_xlabel('Predicted complete-evidence rate'); ax.set_ylabel('Observed')
    ax.set_title(f'{sysname}: MAE {mae:.3f}, R² {r2:.2f}', fontsize=8); ax.legend(frameon=False, fontsize=7, loc='upper left')
fig.tight_layout(); fig.savefig(f'{OUT}/fig_e2_model.png', dpi=300); plt.close(fig)
report['E2_reliability_model'] = e2

# ---------------------------------------------------------------- E3 router vs best fixed system per configuration
rows = []
for (exp, pl), z in e3.groupby(['exp', 'plant']):
    piv = z.pivot(index='qid', columns='system', values='complete')
    best = piv[FIXED].mean().idxmax()
    a, b = piv['CAR'], piv[best]
    x, y = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    p = binomtest(min(x, y), x + y, .5).pvalue if x + y else 1.0
    rows.append(dict(exp=exp, plant=pl, best_fixed=best, car=a.mean(), best=b.mean(), diff=a.mean() - b.mean(), car_only=x, best_only=y, p=p,
                     car_wrong=z[z.system == 'CAR'].wrong_asset.mean(), best_wrong=z[z.system == best].wrong_asset.mean(),
                     **{k: z[k].iloc[0] for k in ['pi', 'nu', 'alpha', 'sigma', 'delta']}))
E3 = pd.DataFrame(rows); E3.to_csv(f'{OUT}/e3_table.csv', index=False)
report['E3_router_vs_best_fixed'] = dict(
    configs=len(E3), car_ge_best=int((E3['diff'] >= -1e-9).sum()), car_sig_better=int(((E3['diff'] > 0) & (E3.p < .05)).sum()),
    car_sig_worse=int(((E3['diff'] < 0) & (E3.p < .05)).sum()), mean_diff=round(float(E3['diff'].mean()), 4),
    min_diff=round(float(E3['diff'].min()), 4), best_fixed_counts=E3.best_fixed.value_counts().to_dict(),
    by_plant={pl: dict(car=round(float(g.car.mean()), 3), best=round(float(g.best.mean()), 3), car_wrong=round(float(g.car_wrong.mean()), 3),
                       best_wrong=round(float(g.best_wrong.mean()), 3)) for pl, g in E3.groupby('plant')})

# ---------------------------------------------------------------- E4 ablations on E3 configurations
abl = e3.groupby(['plant', 'system'])[['complete', 'score', 'wrong_asset', 'lookups', 'ms']].mean().round(3)
abl.to_csv(f'{OUT}/e4_ablation.csv')
report['E4_ablation'] = {f'{pl}|{s}': v for (pl, s), v in abl.to_dict('index').items() if s.startswith('CAR') or s in FIXED}
report['overall_e3'] = e3.groupby('system')[['complete', 'wrong_asset']].mean().round(3).to_dict('index')
json.dump(report, open(f'{OUT}/report.json', 'w'), indent=1, default=str)
print(json.dumps(report, indent=1, default=str))

# ---------------------------------------------------------------- E5 held-out noise family (systems frozen)
import os
if os.path.exists(f'{OUT}/e5.pkl'):
    e5 = pd.read_pickle(f'{OUT}/e5.pkl')
    t5 = e5.groupby(['plant', 'ocr', 'system'])[['complete', 'wrong_asset']].mean().reset_index()
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.1), sharex=True)
    for i, pl in enumerate('AB'):
        for j, met in enumerate(['complete', 'wrong_asset']):
            ax = axes[i * 2 + j]
            for s in MAIN:
                z = t5[(t5.plant == pl) & (t5.system == s)].sort_values('ocr')
                ax.plot(z.ocr, z[met], color=COL[s], marker=MRK[s], ms=3, lw=1.3, label=s)
            ax.set_ylim(0, 1.02); ax.set_title(f'Plant {pl}: ' + ('complete evidence' if met == 'complete' else 'wrong-asset answers'), fontsize=7)
            ax.set_xlabel('OCR-noise rate (held out)', fontsize=7); ax.tick_params(labelsize=6.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=6, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(f'{OUT}/fig_e5_ocr.png', dpi=300); plt.close(fig)
    report['E5_heldout_ocr'] = t5[t5.system.isin(MAIN)].pivot_table(index=['plant', 'ocr'], columns='system', values=['complete', 'wrong_asset']).round(3).to_dict()
    report['E5_heldout_ocr'] = {f'{m}|{s}|{pl}|{o}': v for (m, s), d in report['E5_heldout_ocr'].items() for (pl, o), v in d.items()}
    json.dump(report, open(f'{OUT}/report.json', 'w'), indent=1, default=str)
