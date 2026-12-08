"""Revision analysis (after review). Reads out/*.pkl from the rerun (10 seeds for E1/E5, dense baselines added)
and the new stages (cutoff, E7 coupled failures, E8 typo noise with repeated calibration). Writes out2/.

Experiment numbering in the revised paper:
  E1 single-dial sweeps          E2 reliability-model prediction (on E1 + E3 runs)
  E3 random multi-dial configs   E4 ablations (on E3 runs)
  E5 held-out OCR noise          E6 calibration on OCR (50 questions, repeated)
  E7 coupled failures            E8 partial degradation: keyboard typos, calibration
"""
import json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from analysis_core import fit_components, predict, ANS, flags, dev_components, calib_components, predict_cal

OUT, O2 = 'out', 'out2'; os.makedirs(O2, exist_ok=True)
FIXED = ['BM25', 'TF-IDF', 'CharTF', 'BM25-T', 'TF-IDF+EF', 'Hybrid-R', 'Dense', 'Dense+BM25']
SIM = ['BM25', 'TF-IDF', 'CharTF', 'Dense', 'Dense+BM25']
rng = np.random.default_rng(12345)
F = {}

def boot_mae(err, groups=None, B=4000):
    """95% percentile interval for MAE, resampling configurations (or groups of them)."""
    err = np.asarray(err)
    if groups is None:
        idx = rng.integers(0, len(err), (B, len(err))); m = np.abs(err[idx]).mean(1)
    else:
        g = pd.Series(np.abs(err)).groupby(np.asarray(groups)); sums, cnt = g.sum().values, g.count().values
        idx = rng.integers(0, len(sums), (B, len(sums))); m = sums[idx].sum(1) / cnt[idx].sum(1)
    return [round(float(np.percentile(m, 2.5)), 6), round(float(np.percentile(m, 97.5)), 6)]

dev = pd.read_pickle(f'{OUT}/dev.pkl'); e1 = pd.read_pickle(f'{OUT}/e1.pkl'); e3 = pd.read_pickle(f'{OUT}/e3.pkl')
e5 = pd.read_pickle(f'{OUT}/e5.pkl')

# ---------------------------------------------------------------- counts
F['counts'] = dict(e1_runs=int(e1.groupby(['exp', 'plant', 'seed', 'pi', 'nu', 'alpha', 'sigma', 'delta']).ngroups),
                   e1_seeds=int(e1.seed.nunique()), e3_runs=int(e3.groupby(['exp', 'plant']).ngroups),
                   e5_runs=int(e5.groupby(['plant', 'seed', 'ocr']).ngroups), questions_per_run=200)

# ---------------------------------------------------------------- E1 sweeps (now with dense baselines)
e1['dial'] = e1.exp.str.split(':').str[1]; e1['level'] = [r[r['dial']] for _, r in e1.iterrows()]
sw = e1.groupby(['plant', 'dial', 'level', 'system']).complete.mean().reset_index()
cross = {}
for pl in 'AB':
    for d in ['pi', 'nu', 'sigma', 'delta', 'alpha']:
        z = sw[(sw.plant == pl) & (sw.dial == d)].pivot(index='level', columns='system', values='complete').sort_index()
        lex = z[SIM].max(axis=1); hy = z['Hybrid-R']; gap = hy - lex; lv = list(z.index); x = None
        for a in range(len(lv) - 1):
            if gap.iloc[a] > 0 >= gap.iloc[a + 1]:
                x = lv[a] + (lv[a + 1] - lv[a]) * gap.iloc[a] / (gap.iloc[a] - gap.iloc[a + 1]); break
        cross[f'{pl}:{d}'] = dict(crossover=None if x is None else round(float(x), 6), gap_at_0=round(float(gap.iloc[0]), 6),
                                  gap_at_max=round(float(gap.iloc[-1]), 6), best_sim_at_0=z[SIM].iloc[0].idxmax())
F['cross'] = cross
base = e1[(e1.pi == 0) & (e1.nu == 0) & (e1.alpha == 0) & (e1.sigma == 0) & (e1.delta == 2)]
F['clean'] = {pl: g.groupby('system').complete.mean().round(6).to_dict() for pl, g in base.groupby('plant')}
F['clean_fam'] = {s: g.groupby('family').complete.mean().round(6).to_dict() for s, g in base.groupby('system')
                  if s in ('BM25', 'CharTF', 'Dense', 'Dense+BM25', 'Hybrid-R', 'CAR')}
sw.pivot_table(index=['plant', 'dial', 'level'], columns='system', values='complete').round(6).to_csv(f'{O2}/e1_table.csv')

# ---------------------------------------------------------------- E2 reliability model, with bootstrap intervals
test = pd.concat([e1, e3])
obs = test.groupby(['exp', 'plant', 'seed', 'pi', 'nu', 'alpha', 'sigma', 'delta', 'system']).complete.mean().reset_index()
P = []; comps = {}
for pl in 'AB':
    comp = fit_components(dev[dev.plant == pl], 'Hybrid-R'); comps[pl] = comp
    o = obs[(obs.system == 'Hybrid-R') & (obs.plant == pl)].copy()
    o['pred'] = [predict(comp, r.pi, r.nu, r.alpha, r.sigma) for r in o.itertuples()]; P.append(o)
P = pd.concat(P); err = P.complete - P.pred
P['grp'] = np.where(P.exp.str.startswith('e1'), P.plant + P.exp + P.seed.astype(str), P.plant + P.exp)
mae = float(err.abs().mean()); r2 = float(1 - (err ** 2).sum() / ((P.complete - P.complete.mean()) ** 2).sum())
per_seed = P[P.exp.str.startswith('e1')].assign(ae=err.abs()).groupby('seed').ae.mean()
F['e2'] = dict(n_configs=len(P), mae=round(mae, 6), mae_ci=boot_mae(err.values), mae_ci_seedblock=boot_mae(err.values, P.grp.values),
               r2=round(r2, 6), max_abs_err=round(float(err.abs().max()), 4), bias=round(float(err.mean()), 6),
               mae_e1=round(float(err[P.exp.str.startswith('e1')].abs().mean()), 6), mae_e3=round(float(err[P.exp.str.startswith('e3')].abs().mean()), 6),
               mae_per_seed_range=[round(float(per_seed.min()), 6), round(float(per_seed.max()), 6)])
P.to_csv(f'{O2}/e2_points.csv', index=False)
F['m_f'] = {f: (1 if f in ('relationship', 'multihop') else 0) for f in ANS}
F['components'] = {pl: {'|'.join(map(str, k)): round(v, 6) for k, v in c.items()} for pl, c in comps.items()}

# ---------------------------------------------------------------- E3 router vs best fixed system (dense now among fixed)
rows = []
for (exp, pl), z in e3.groupby(['exp', 'plant']):
    piv = z.pivot(index='qid', columns='system', values='complete'); best = piv[FIXED].mean().idxmax()
    a, b = piv['CAR'], piv[best]; x, y = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    p = binomtest(min(x, y), x + y, .5).pvalue if x + y else 1.0
    rows.append(dict(exp=exp, plant=pl, best_fixed=best, car=a.mean(), best=b.mean(), diff=a.mean() - b.mean(), p=p,
                     car_wrong=z[z.system == 'CAR'].wrong_asset.mean(), best_wrong=z[z.system == best].wrong_asset.mean()))
E3 = pd.DataFrame(rows); E3.to_csv(f'{O2}/e3_table.csv', index=False)
F['e3'] = dict(configs=len(E3), car_ge_best=int((E3['diff'] >= -1e-9).sum()), car_sig_better=int(((E3['diff'] > 0) & (E3.p < .05)).sum()),
               mean_diff=round(float(E3['diff'].mean()), 6), min_diff=round(float(E3['diff'].min()), 6), p_max=float(E3.p.max()),
               best_fixed_counts=E3.best_fixed.value_counts().to_dict(),
               by_plant={pl: dict(car=round(float(g.car.mean()), 6), best=round(float(g.best.mean()), 6), car_wrong=round(float(g.car_wrong.mean()), 6),
                                  best_wrong=round(float(g.best_wrong.mean()), 6)) for pl, g in E3.groupby('plant')})
abl = e3.groupby(['plant', 'system'])[['complete', 'score', 'wrong_asset', 'lookups', 'ms']].mean().round(6)
F['abl'] = {f'{s}|{pl}': v for (pl, s), v in abl.to_dict('index').items()}
F['e3_overall'] = e3.groupby('system')[['complete', 'wrong_asset', 'score', 'lookups', 'ms']].mean().round(6).to_dict('index')

# ---------------------------------------------------------------- E5 OCR (10 seeds)
t5 = e5.groupby(['plant', 'ocr', 'system'])[['complete', 'wrong_asset']].mean().reset_index()
F['e5p'] = {f'{r.plant}|{r.system}|{r.ocr}': dict(complete=round(r.complete, 6), wrong_asset=round(r.wrong_asset, 6)) for r in t5.itertuples()}
t5b = e5.groupby(['ocr', 'system'])[['complete', 'wrong_asset']].mean().reset_index()
F['e5'] = {f'{r.system}|{r.ocr}': dict(complete=round(r.complete, 6), wrong_asset=round(r.wrong_asset, 6)) for r in t5b.itertuples()}

# ---------------------------------------------------------------- E6 / E8 calibration with repeated samples
e8 = pd.read_pickle(f'{OUT}/e8.pkl')
obs5 = e5.groupby(['plant', 'seed', 'ocr', 'system']).complete.mean().reset_index().rename(columns={'ocr': 'x'})
e8t = e8[e8.exp == 'e8:typo']; obs8 = e8t.groupby(['plant', 'seed', 'typo', 'system']).complete.mean().reset_index().rename(columns={'typo': 'x'})
t8 = e8t.groupby(['plant', 'typo', 'system'])[['complete', 'wrong_asset']].mean().reset_index()
F['e8p'] = {f'{r.plant}|{r.system}|{r.typo}': dict(complete=round(r.complete, 6), wrong_asset=round(r.wrong_asset, 6)) for r in t8.itertuples()}
t8b = e8t.groupby(['typo', 'system'])[['complete', 'wrong_asset']].mean().reset_index()
F['e8'] = {f'{r.system}|{r.typo}': dict(complete=round(r.complete, 6), wrong_asset=round(r.wrong_asset, 6)) for r in t8b.itertuples()}

def calib_study(obs, calrows, tag, n_list=(25, 50, 100), reps=200):
    """For each system, plant used for calibration (cal_plant) and sample size n: draw n calibration questions from the
    pooled 20 x 100-question calibration runs of that plant, re-measure the resolver, predict every test run of both plants."""
    res, pts = {}, []
    for s in ['Hybrid-R', 'CAR']:
        dc = {pl: dev_components(dev[(dev.plant == pl) & (dev.system == s)]) for pl in 'AB'}
        pool = {pl: calrows[(calrows.system == s) & (calrows.plant == pl)].reset_index(drop=True) for pl in 'AB'}
        for cal_pl in 'AB':
            for n in n_list:
                maes = []; naive = None
                for k in range(reps):
                    smp = pool[cal_pl].iloc[rng.choice(len(pool[cal_pl]), n, replace=False)]
                    cal = calib_components(smp)
                    errs = []
                    for pl in 'AB':
                        o = obs[(obs.system == s) & (obs.plant == pl)]
                        pr = np.array([predict_cal(dc[pl], cal, x) for x in o.x])
                        errs.append(o.complete.values - pr)
                        if naive is None or len(naive) < 2:
                            nv = np.array([predict_cal(dc[pl], cal, x, naive=True) for x in o.x])
                            naive = (naive or []) + [o.complete.values - nv]
                        if k == 0 and n == 50: pts.append(o.assign(pred=pr, system_=s, cal_plant=cal_pl, family_=tag))
                    maes.append(float(np.abs(np.concatenate(errs)).mean()))
                maes = np.array(maes)
                res[f'{s}|cal{cal_pl}|n{n}'] = dict(mae_median=round(float(np.median(maes)), 6),
                                                   mae_p2_5=round(float(np.percentile(maes, 2.5)), 6), mae_p97_5=round(float(np.percentile(maes, 97.5)), 6),
                                                   naive_mae=round(float(np.abs(np.concatenate(naive)).mean()), 6))
        full = {pl: calib_components(pool[pl]) for pl in 'AB'}
        res[f'{s}|resolver_rates'] = {pl: dict(r=round(c['r'], 6), u=round(c['u'], 6), n=c['n']) for pl, c in full.items()}
    return res, pd.concat(pts)

cal6 = e8[e8.exp == 'e6cal']; cal8 = e8[e8.exp == 'e8cal']
F['e6rep'], pts6 = calib_study(obs5, cal6, 'ocr')
F['e8cal'], pts8 = calib_study(obs8, cal8, 'typo')
pd.concat([pts6, pts8]).to_csv(f'{O2}/calib_points.csv', index=False)
# original single 50-question OCR calibration, now evaluated on 10 seeds
if os.path.exists(f'{OUT}/e6cal_orig.pkl'):
    co = pd.read_pickle(f'{OUT}/e6cal_orig.pkl'); out = []
    for s in ['Hybrid-R', 'CAR']:
        cal = calib_components(co[co.system == s])
        for pl in 'AB':
            c = dev_components(dev[(dev.plant == pl) & (dev.system == s)]); o = obs5[(obs5.system == s) & (obs5.plant == pl)]
            out.append(pd.DataFrame(dict(e=o.complete.values - [predict_cal(c, cal, x) for x in o.x],
                                         n=o.complete.values - [predict_cal(c, cal, x, naive=True) for x in o.x], s=s)))
    o = pd.concat(out)
    F['e6'] = dict(mae=round(float(o.e.abs().mean()), 6), mae_ci=boot_mae(o.e.values), naive_mae=round(float(o.n.abs().mean()), 6),
                   naive_mae_car=round(float(o[o.s == 'CAR'].n.abs().mean()), 6), n=len(o))

# ---------------------------------------------------------------- E7 coupled failures
e7 = pd.read_pickle(f'{OUT}/e7.pkl'); e7['rho'] = e7.exp.str.split(':').str[1].astype(float)
e7['kind'] = np.where(e7.exp.str.startswith('e7cal'), 'cal', 'test')
o7 = e7.groupby(['kind', 'rho', 'plant', 'seed', 'pi', 'nu', 'alpha', 'sigma', 'system']).complete.agg(['mean', 'sum', 'count']).reset_index()
rows = []
for r in o7[o7.system == 'Hybrid-R'].itertuples():
    pr = predict(comps[r.plant], r.pi, r.nu, r.alpha, r.sigma)
    rows.append(dict(kind=r.kind, rho=r.rho, plant=r.plant, seed=r.seed, obs=r.mean, k=r.sum, n=r.count, pred=pr))
R7 = pd.DataFrame(rows); R7['err'] = R7.obs - R7.pred
F['e7'] = {}
for rho, g in R7[R7.kind == 'test'].groupby('rho'):
    cal = R7[(R7.kind == 'cal') & (R7.rho == rho)]
    flagged = [binomtest(int(c.k), int(c.n), min(max(c.pred, 1e-6), 1 - 1e-6)).pvalue < .05 for c in cal.itertuples()]
    F['e7'][str(rho)] = dict(mae=round(float(g.err.abs().mean()), 6), mae_ci=boot_mae(g.err.values), bias=round(float(g.err.mean()), 6),
                             max_err=round(float(g.err.abs().max()), 4), n=len(g), flag_rate_50q=round(float(np.mean(flagged)), 6))
R7.to_csv(f'{O2}/e7_points.csv', index=False)
# how strongly coupling links the failures (share of noisy-tag questions that are also paraphrased, multihop+relationship)
mm = e7[(e7.kind == 'test') & (e7.system == 'Hybrid-R') & e7.family.isin(['relationship', 'multihop'])]
F['e7_link'] = {str(rho): dict(p_para_given_noisy=round(float(g[g.noisy].para.mean()), 6), p_para_given_clean=round(float(g[~g.noisy].para.mean()), 6))
                for rho, g in mm.groupby('rho')}
F['e7_systems'] = e7[e7.kind == 'test'].groupby(['rho', 'system']).complete.mean().round(6).unstack().to_dict()

# ---------------------------------------------------------------- fuzzy cutoff sensitivity (dev seeds)
cu = pd.read_pickle(f'{OUT}/cutoff.pkl')
F['cutoff'] = {str(c): dict(complete=round(float(g.complete.mean()), 6), wrong_asset=round(float(g.wrong_asset.mean()), 6),
                            score=round(float(g.score.mean()), 6)) for c, g in cu.groupby('cutoff')}
F['cutoff_plant'] = {f'{c}|{pl}': dict(complete=round(float(g.complete.mean()), 6), wrong_asset=round(float(g.wrong_asset.mean()), 6))
                     for (c, pl), g in cu.groupby(['cutoff', 'plant'])}
F['corpus'] = {'A': 700, 'B': 1400}
json.dump(F, open(f'{O2}/paper_facts.json', 'w'), indent=1, default=str)
print(json.dumps({k: F[k] for k in ['counts', 'e2', 'e3', 'e6', 'e7', 'e7_link', 'cutoff', 'e6rep', 'e8cal'] if k in F}, indent=1, default=str))

# ---------------------------------------------------------------- E8 with the corrected span rule (CAR-v2), fresh seeds
v2 = pd.read_pickle(f'{OUT}/e8v2.pkl')
tv = v2[v2.exp == 'e8v2:typo']
F['e8v2'] = {f'{r.system}|{r.typo}': dict(complete=round(r.complete, 6), wrong_asset=round(r.wrong_asset, 6))
             for r in tv.groupby(['typo', 'system'])[['complete', 'wrong_asset']].mean().reset_index().itertuples()}
F['e3v2'] = v2[v2.exp.str.startswith('e3v2')].groupby('system')[['complete', 'wrong_asset']].mean().round(6).to_dict('index')
F['e5v2'] = {f'{r.system}|{r.ocr}': dict(complete=round(r.complete, 6), wrong_asset=round(r.wrong_asset, 6))
             for r in v2[v2.exp == 'e5v2:ocr'].groupby(['ocr', 'system'])[['complete', 'wrong_asset']].mean().reset_index().itertuples()}
# calibration for CAR-v2: dev components come from CAR (the change touches only the fuzzy fallback, unused on dev questions)
obsv = tv.groupby(['plant', 'seed', 'typo', 'system']).complete.mean().reset_index().rename(columns={'typo': 'x'})
calv = v2[v2.exp == 'e8v2cal'].copy()
res, ptsv = {}, []
for cal_pl in 'AB':
    pool = calv[(calv.system == 'CAR-v2') & (calv.plant == cal_pl)].reset_index(drop=True)
    for n in (25, 50, 100):
        maes = []; naive = []
        for k in range(200):
            cal = calib_components(pool.iloc[rng.choice(len(pool), n, replace=False)]); errs = []
            for pl in 'AB':
                c = dev_components(dev[(dev.plant == pl) & (dev.system == 'CAR')]); o = obsv[(obsv.system == 'CAR-v2') & (obsv.plant == pl)]
                pr = np.array([predict_cal(c, cal, x) for x in o.x]); errs.append(o.complete.values - pr)
                if k == 0:
                    naive.append(o.complete.values - np.array([predict_cal(c, cal, x, naive=True) for x in o.x]))
                    if n == 50: ptsv.append(o.assign(pred=pr, cal_plant=cal_pl))
            maes.append(float(np.abs(np.concatenate(errs)).mean()))
        res[f'cal{cal_pl}|n{n}'] = dict(mae_median=round(float(np.median(maes)), 6), mae_p2_5=round(float(np.percentile(maes, 2.5)), 6),
                                        mae_p97_5=round(float(np.percentile(maes, 97.5)), 6), naive_mae=round(float(np.abs(np.concatenate(naive)).mean()), 6))
res['resolver_rates'] = {pl: {k: (round(v, 6) if isinstance(v, float) else v) for k, v in calib_components(calv[(calv.system == 'CAR-v2') & (calv.plant == pl)]).items() if k in ('r', 'u', 'n')} for pl in 'AB'}
F['e8v2cal'] = res
pd.concat(ptsv).to_csv(f'{O2}/calib_points_v2.csv', index=False)
json.dump(F, open(f'{O2}/paper_facts.json', 'w'), indent=1, default=str)
print(json.dumps({k: F[k] for k in ['e8v2', 'e3v2', 'e5v2', 'e8v2cal']}, indent=1))
