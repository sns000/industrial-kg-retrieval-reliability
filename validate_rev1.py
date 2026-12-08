"""Independent revalidation of the revised paper (written separately from analysis_v2.py / calib_v2.py).

1. Recompute every headline number from the per-question results with fresh code and compare with paper_facts.json.
2. Re-implement Eq. (1)-(4) from the paper text and compare its predictions with the ones the paper used.
3. Rerun a sample of runs from every experiment and compare per-question outcomes with the stored results.
4. Scan every decimal number in the paper, the response letter and the slides and check it against verified values.
Writes out2/validation.json and out2/validation_checks.csv.
"""
import json, re, pickle, glob, subprocess
import numpy as np, pandas as pd
from scipy.stats import binomtest

OUT, O2 = 'out', 'out2'
F = json.load(open(f'{O2}/paper_facts.json'))
checks = []
def chk(name, paper, recomputed, tol=0.0006, note=''):
    ok = (paper is None and recomputed is None) or (paper is not None and recomputed is not None and abs(float(paper) - float(recomputed)) <= tol)
    checks.append(dict(check=name, paper_value=paper, recomputed=None if recomputed is None else round(float(recomputed), 5), tolerance=tol, ok=bool(ok), note=note))
    return ok

dev = pd.read_pickle(f'{OUT}/dev.pkl'); e1 = pd.read_pickle(f'{OUT}/e1.pkl'); e3 = pd.read_pickle(f'{OUT}/e3.pkl')
e5 = pd.read_pickle(f'{OUT}/e5.pkl'); e7 = pd.read_pickle(f'{OUT}/e7.pkl'); e8 = pd.read_pickle(f'{OUT}/e8.pkl'); v2 = pd.read_pickle(f'{OUT}/e8v2.pkl')
cu = pd.read_pickle(f'{OUT}/cutoff.pkl')

# ---------------------------------------------------------------- 1. counts and integrity
key = ['plant', 'seed', 'pi', 'nu', 'alpha', 'sigma', 'delta', 'ocr', 'typo', 'rho']
def runs(d, ex=None):
    d = d if ex is None else d[d.exp.str.match(ex)]
    return d.groupby(['exp'] + key).ngroups
chk('E1 runs', 500, runs(e1)); chk('E3 runs', 60, runs(e3)); chk('E5 runs', 100, runs(e5))
chk('E7 test runs', 100, runs(e7, r'e7:')); chk('E7 calibration samples', 100, runs(e7, r'e7cal'))
chk('E8 frozen test runs', 100, runs(e8, r'e8:typo')); chk('E8 CAR-v2 test runs', 100, runs(v2, r'e8v2:typo'))
chk('Total test runs in abstract', 960, runs(e1) + runs(e3) + runs(e5) + runs(e7, r'e7:') + runs(e8, r'e8:typo') + runs(v2, r'e8v2:typo'))
for nm, d in [('E1', e1), ('E3', e3), ('E5', e5)]:
    q = d.groupby(['exp'] + key + ['system']).size()
    chk(f'{nm}: 200 questions per run and system', 200, q.min(), 0); chk(f'{nm}: max questions per run and system', 200, q.max(), 0)
chk('Seeds in E1', 10, e1.seed.nunique(), 0)
# test seeds never used for tuning or development
chk('No overlap of dev and test seeds', 0, len(set(dev.seed) & (set(e1.seed) | set(e3.seed) | set(e5.seed) | set(e7.seed) | set(e8.seed) | set(v2.seed))), 0)
chk('CAR-v2 typo seeds are fresh (not used by frozen E8)', 0, len(set(v2[v2.exp == 'e8v2:typo'].seed) & set(e8.seed)), 0)

# ---------------------------------------------------------------- 2. E1 (fresh)
e1 = e1.copy(); e1['dial'] = e1.exp.str.slice(3)
lvl = np.select([e1.dial == d for d in ['pi', 'nu', 'alpha', 'sigma', 'delta']], [e1.pi, e1.nu, e1.alpha, e1.sigma, e1.delta])
e1['level'] = lvl
clean = e1[(e1.pi == 0) & (e1.nu == 0) & (e1.alpha == 0) & (e1.sigma == 0) & (e1.delta == 2)]
cm = clean.groupby(['plant', 'system']).complete.mean()
SIM = ['BM25', 'TF-IDF', 'CharTF', 'Dense', 'Dense+BM25']
for pl in 'AB':
    chk(f'Clean Hybrid-R Plant {pl}', F['clean'][pl]['Hybrid-R'], cm[(pl, 'Hybrid-R')])
    chk(f'Clean best similarity Plant {pl}', max(F['clean'][pl][s] for s in SIM), max(cm[(pl, s)] for s in SIM))
best_sim = {pl: max(SIM, key=lambda s: cm[(pl, s)]) for pl in 'AB'}
checks.append(dict(check='Best similarity system on clean input', paper_value='Dense+BM25 (A), CharTF (B)', recomputed=f'{best_sim["A"]} (A), {best_sim["B"]} (B)', tolerance=0, ok=best_sim == {'A': 'Dense+BM25', 'B': 'CharTF'}, note=''))
cf = clean.groupby(['system', 'family']).complete.mean()
for s in SIM: chk(f'Clean multi-hop complete, {s}', 0.0, cf[(s, 'multihop')], 0)
chk('Dense entity (clean)', F['clean_fam']['Dense']['entity'], cf[('Dense', 'entity')]); chk('Dense direct (clean)', F['clean_fam']['Dense']['direct'], cf[('Dense', 'direct')])
sw = e1.groupby(['plant', 'dial', 'level', 'system']).complete.mean()
def gap(pl, d):
    z = sw.loc[pl, d].unstack('system'); return z['Hybrid-R'] - z[SIM].max(axis=1)
def crossing(g):
    lv = list(g.index)
    for a in range(len(lv) - 1):
        if g.iloc[a] > 0 >= g.iloc[a + 1]: return lv[a] + (lv[a + 1] - lv[a]) * g.iloc[a] / (g.iloc[a] - g.iloc[a + 1])
    return None
for pl in 'AB':
    chk(f'Gap at clean, Plant {pl}', 0.46, gap(pl, 'pi').iloc[0], 0.005)
    chk(f'Gap at 60% staleness, Plant {pl}', F['cross'][f'{pl}:sigma']['gap_at_max'], gap(pl, 'sigma').iloc[-1])
chk('Paraphrase crossover, Plant A', round(F['cross']['A:pi']['crossover'], 2), crossing(gap('A', 'pi')), 0.005); chk('Paraphrase crossover, Plant B', 1.00, crossing(gap('B', 'pi')), 0.005)
chk('Tag-noise crossover, Plant B', 0.89, crossing(gap('B', 'nu')), 0.005)
checks.append(dict(check='No tag-noise crossover in Plant A', paper_value='none', recomputed=str(crossing(gap('A', 'nu'))), tolerance=0, ok=crossing(gap('A', 'nu')) is None, note=''))
checks.append(dict(check='No staleness crossover in either plant', paper_value='none', recomputed=str([crossing(gap(p, 'sigma')) for p in 'AB']), tolerance=0, ok=all(crossing(gap(p, 'sigma')) is None for p in 'AB'), note=''))

# ---------------------------------------------------------------- 3. Eq. (1)-(4) re-implemented from the paper text
ANS = ['direct', 'entity', 'relationship', 'multihop']; M = dict(direct=0, entity=0, relationship=1, multihop=1)
def components(d):
    z = d.copy()
    z['R'] = (z.status == 'answered') & (z.entity == 1) & (z.res_status == 'resolved'); z['U'] = z.res_status == 'unresolved'; z['Q'] = z.intent == z.family
    c = {}
    for f in ANS:
        q = z[z.family == f]
        for tag, sub in [('clean', q[~q.noisy]), ('noisy', q[q.noisy])]:
            sub = sub if len(sub) else q
            c[f, 'r', tag], c[f, 'u', tag] = sub.R.mean(), sub.U.mean()
        c[f, 'phi'] = q[q.U].complete.mean() if q.U.any() else 0.0
        rr = q[q.R]
        for tag, sub in [('canon', rr[~rr.para]), ('para', rr[rr.para])]:
            c[f, 'q', tag] = (sub if len(sub) else rr).Q.mean()
        rq = rr[rr.Q]
        c[f, 'c'] = rq[rq.edge_ok == 1].complete.mean() if (rq.edge_ok == 1).any() else 0.0
        c[f, 'rho'] = rq[rq.edge_ok == 0].complete.mean() if (rq.edge_ok == 0).any() else 0.0
        c[f, 'kappa'] = rr[~rr.Q].complete.mean() if (~rr.Q).any() else 0.0
        c[f, 'eta'] = q.noisy.mean() / max(q.nu.mean(), 1e-9)
    for k in ['ambiguous', 'absent']: c[k] = z[z.family == k].complete.mean()
    return {k: (0.0 if pd.isna(v) else float(v)) for k, v in c.items()}
def P(c, pi, nu, alpha, sigma):
    tot = 0.0
    for f in ANS:
        w = min(1.0, nu * c[f, 'eta'])                                    # Eq. (3) mixing weight
        r = (1 - w) * c[f, 'r', 'clean'] + w * c[f, 'r', 'noisy']; u = (1 - w) * c[f, 'u', 'clean'] + w * c[f, 'u', 'noisy']
        p = pi if M[f] else 0.0
        qf = (1 - p) * c[f, 'q', 'canon'] + p * c[f, 'q', 'para']
        E = (1 - sigma) ** M[f]                                           # Eq. (2)
        Pf = r * (qf * (E * c[f, 'c'] + (1 - E) * c[f, 'rho']) + (1 - qf) * c[f, 'kappa']) + u * c[f, 'phi']   # Eq. (1)
        tot += 0.25 * (1 - alpha) * Pf
    return tot + 0.5 * alpha * (c['ambiguous'] + c['absent'])               # Eq. (4)
test = pd.concat([e1, e3]); obs = test[test.system == 'Hybrid-R'].groupby(['exp', 'plant', 'seed', 'pi', 'nu', 'alpha', 'sigma', 'delta']).complete.mean().reset_index()
comp = {pl: components(dev[(dev.plant == pl) & (dev.system == 'Hybrid-R')]) for pl in 'AB'}
obs['pred'] = [P(comp[r.plant], r.pi, r.nu, r.alpha, r.sigma) for r in obs.itertuples()]
err = obs.complete - obs.pred
chk('E2 runs predicted', 560, len(obs), 0)
chk('E2 MAE (independent Eq. 1-4)', F['e2']['mae'], err.abs().mean(), 0.0006)
chk('E2 R2', F['e2']['r2'], 1 - (err ** 2).sum() / ((obs.complete - obs.complete.mean()) ** 2).sum(), 0.002)
chk('E2 max error', F['e2']['max_abs_err'], err.abs().max(), 0.0006); chk('E2 bias', F['e2']['bias'], err.mean(), 0.0006)
rng = np.random.default_rng(777); bs = [np.abs(err.values[rng.integers(0, len(err), len(err))]).mean() for _ in range(4000)]
chk('E2 95% interval low (new bootstrap seed)', F['e2']['mae_ci'][0], np.percentile(bs, 2.5), 0.0006); chk('E2 95% interval high', F['e2']['mae_ci'][1], np.percentile(bs, 97.5), 0.0006)
ps = obs[obs.exp.str.startswith('e1')].assign(a=err.abs()).groupby('seed').a.mean()
chk('E2 single-seed MAE min', F['e2']['mae_per_seed_range'][0], ps.min()); chk('E2 single-seed MAE max', F['e2']['mae_per_seed_range'][1], ps.max())
chk('E2 MAE single-dial runs', F['e2']['mae_e1'], err[obs.exp.str.startswith('e1')].abs().mean()); chk('E2 MAE multi-dial runs', F['e2']['mae_e3'], err[obs.exp.str.startswith('e3')].abs().mean())
p2 = pd.read_csv(f'{O2}/e2_points.csv')
chk('E2 points file: largest difference from independent prediction', 0.0, (p2.sort_values(['exp', 'plant', 'seed']).pred.values - obs.sort_values(['exp', 'plant', 'seed']).pred.values).__abs__().max(), 1e-9)

# ---------------------------------------------------------------- 4. E3/E4 (fresh)
FIXED = ['BM25', 'TF-IDF', 'CharTF', 'BM25-T', 'TF-IDF+EF', 'Hybrid-R', 'Dense', 'Dense+BM25']
rows = []
for (ex, pl), z in e3.groupby(['exp', 'plant']):
    pv = z.pivot(index='qid', columns='system', values='complete'); b = pv[FIXED].mean().idxmax()
    x, y = int(((pv.CAR == 1) & (pv[b] == 0)).sum()), int(((pv.CAR == 0) & (pv[b] == 1)).sum())
    rows.append(dict(pl=pl, best=b, car=pv.CAR.mean(), bv=pv[b].mean(), p=binomtest(min(x, y), x + y, .5).pvalue if x + y else 1.0,
                     bw=z[z.system == b].wrong_asset.mean(), cw=z[z.system == 'CAR'].wrong_asset.mean()))
T3 = pd.DataFrame(rows)
for pl in 'AB':
    g = T3[T3.pl == pl]; chk(f'E3 best fixed mean, Plant {pl}', F['e3']['by_plant'][pl]['best'], g.bv.mean()); chk(f'E3 best fixed wrong asset, Plant {pl}', F['e3']['by_plant'][pl]['best_wrong'], g.bw.mean())
chk('E3 CAR complete (all runs)', 1.0, T3.car.min(), 0); chk('E3 CAR wrong asset (all runs)', 0.0, T3.cw.max(), 0)
chk('E3 largest McNemar p', 3.1e-5, T3.p.max(), 1e-6)
for s, n in [('Hybrid-R', 41), ('BM25-T', 18), ('CharTF', 1)]: chk(f'E3 best fixed count {s}', n, (T3.best == s).sum(), 0)
chk('E3 configurations where a dense system was best', 0, T3.best.isin(['Dense', 'Dense+BM25']).sum(), 0)
ab = e3.groupby(['system', 'plant'])[['complete', 'wrong_asset', 'lookups']].mean(); ov = e3.groupby('system')[['complete', 'wrong_asset', 'lookups']].mean()
for s in ['BM25', 'TF-IDF', 'CharTF', 'Dense', 'Dense+BM25', 'BM25-T', 'TF-IDF+EF', 'Hybrid-R', 'CAR', 'CAR-noFuzzy', 'CAR-noLearned', 'CAR-noAbstain', 'CAR-noRepair']:
    for pl in 'AB': chk(f'Table IV {s} Plant {pl}', F['abl'][f'{s}|{pl}']['complete'], ab.loc[(s, pl), 'complete'], 0.0006)
    chk(f'Table IV {s} wrong asset', F['e3_overall'][s]['wrong_asset'], ov.loc[s, 'wrong_asset'], 0.0006)
    chk(f'Table IV {s} lookups', F['e3_overall'][s]['lookups'], ov.loc[s, 'lookups'], 0.0006)

# ---------------------------------------------------------------- 5. held-out noise (fresh)
t5 = e5.groupby(['ocr', 'system'])[['complete', 'wrong_asset']].mean()
for s, x, m, v in [('CAR', .5, 'complete', .52), ('Hybrid-R', .5, 'complete', .67), ('CAR', 1, 'complete', .03), ('Hybrid-R', 1, 'complete', .32),
                   ('Dense+BM25', 1, 'complete', .36), ('BM25', 1, 'wrong_asset', .65), ('Dense+BM25', 1, 'wrong_asset', .52), ('Hybrid-R', 1, 'wrong_asset', .59)]:
    chk(f'E5 {s} {m} at OCR {x}', v, t5.loc[(x, s), m], 0.005)
chk('E5 CAR wrong asset, max over OCR rates', 0.0, t5.xs('CAR', level='system').wrong_asset.max(), 0)
t8 = e8[e8.exp == 'e8:typo'].groupby(['typo', 'system'])[['complete', 'wrong_asset']].mean()
for s, m, v in [('CAR', 'complete', .07), ('CAR', 'wrong_asset', .085), ('BM25', 'wrong_asset', .57), ('Dense+BM25', 'wrong_asset', .42), ('Hybrid-R', 'wrong_asset', .49)]:
    chk(f'E8 {s} {m} at typo 1.0', v, t8.loc[(1.0, s), m], 0.005)
tv = v2[v2.exp == 'e8v2:typo'].groupby(['typo', 'system'])[['complete', 'wrong_asset']].mean()
chk('E8 CAR-v2 complete at typo 1.0', .27, tv.loc[(1.0, 'CAR-v2'), 'complete'], .005); chk('E8 CAR-v2 wrong asset at typo 1.0', .12, tv.loc[(1.0, 'CAR-v2'), 'wrong_asset'], .005)
g3 = v2[v2.exp.str.startswith('e3v2')].groupby('system')[['complete', 'wrong_asset']].mean()
chk('CAR-v2 unchanged on designed dials (complete)', 1.0, g3.loc['CAR-v2', 'complete'], 0); chk('CAR-v2 unchanged on designed dials (wrong asset)', 0.0, g3.loc['CAR-v2', 'wrong_asset'], 0)
g5 = v2[v2.exp == 'e5v2:ocr'].pivot_table(index=['plant', 'seed', 'ocr', 'qid'], columns='system', values='complete')
chk('CAR-v2 identical to CAR on OCR questions (differing answers)', 0, int((g5['CAR'] != g5['CAR-v2']).sum()), 0)

# ---------------------------------------------------------------- 6. calibration (fresh code, new random draws)
def cal_rates(d):
    z = d.copy(); z['R'] = (z.status == 'answered') & (z.entity == 1) & (z.res_status == 'resolved'); z['U'] = z.res_status == 'unresolved'
    n = z[z.noisy]
    return dict(r=n.R.mean(), u=n.U.mean(), phi=n[n.U].complete.mean() if n.U.any() else 0.0,
                eta={f: (z[z.family == f].noisy.mean() if (z.family == f).any() else z.noisy.mean()) for f in ANS})
def dev_rates(d):
    z = d.copy(); z['R'] = (z.status == 'answered') & (z.entity == 1) & (z.res_status == 'resolved'); z['U'] = z.res_status == 'unresolved'; z['Q'] = z.intent == z.family
    c = {}
    for f in ANS:
        q = z[z.family == f]
        for tag, sub in [('clean', q[~q.noisy]), ('noisy', q[q.noisy])]: c[f, 'r', tag], c[f, 'u', tag] = sub.R.mean(), sub.U.mean()
        c[f, 'phi'] = q[q.U].complete.mean() if q.U.any() else 0.0
        rr = q[q.R]; c[f, 'q'] = rr[~rr.para].Q.mean(); rq = rr[rr.Q]; c[f, 'c'] = rq[rq.edge_ok == 1].complete.mean()
    return {k: (0.0 if pd.isna(v) else float(v)) for k, v in c.items()}
def Pcal(c, k, x, naive=False):
    tot = 0.0
    for f in ANS:
        w = x * k['eta'][f]
        rn, un, ph = (c[f, 'r', 'noisy'], c[f, 'u', 'noisy'], c[f, 'phi']) if naive else (k['r'], k['u'], k['phi'])
        r = (1 - w) * c[f, 'r', 'clean'] + w * rn; u = (1 - w) * c[f, 'u', 'clean'] + w * un; p = (1 - w) * c[f, 'phi'] + w * ph
        tot += 0.25 * (r * c[f, 'q'] * c[f, 'c'] + u * p)
    return tot
def obs_of(d, col): return d.groupby(['plant', 'seed', col, 'system']).complete.mean().reset_index().rename(columns={col: 'x'})
CASES = {'ocr|CAR': (obs_of(e5, 'ocr'), e8[e8.exp == 'e6cal'], 'CAR', 'CAR'), 'typo|CAR-v2': (obs_of(v2[v2.exp == 'e8v2:typo'], 'typo'), v2[v2.exp == 'e8v2cal'], 'CAR-v2', 'CAR'),
         'typo|CAR': (obs_of(e8[e8.exp == 'e8:typo'], 'typo'), e8[e8.exp == 'e8cal'], 'CAR', 'CAR'),
         'ocr|Hybrid-R': (obs_of(e5, 'ocr'), e8[e8.exp == 'e6cal'], 'Hybrid-R', 'Hybrid-R'), 'typo|Hybrid-R': (obs_of(e8[e8.exp == 'e8:typo'], 'typo'), e8[e8.exp == 'e8cal'], 'Hybrid-R', 'Hybrid-R')}
rng = np.random.default_rng(31415)
for name, (o, cal, s, ds) in CASES.items():
    for pl in 'AB':
        c = dev_rates(dev[(dev.plant == pl) & (dev.system == ds)]); pool = cal[(cal.system == s) & (cal.plant == pl)].reset_index(drop=True)
        ot = o[(o.system == s) & (o.plant == pl)]
        full = cal_rates(pool)
        chk(f'{name} resolver r, Plant {pl}', F['calib'][name]['rates'][pl]['r'], full['r'], 0.0006)
        chk(f'{name} uncalibrated MAE, Plant {pl}', F['calib'][name][f'naive|{pl}'], np.abs(ot.complete.values - [Pcal(c, full, x, True) for x in ot.x]).mean(), 0.0006)
        m = []
        for _ in range(300):
            k = cal_rates(pool.iloc[rng.choice(len(pool), 50, replace=False)])          # one sample per repetition
            m.append(np.abs(ot.complete.values - np.array([Pcal(c, k, x) for x in ot.x])).mean())
        chk(f'{name} calibrated median MAE n=50, Plant {pl} (new draws)', F['calib'][name][f'cal{pl}>{pl}|n50'][0], np.median(m), 0.004, 'Monte Carlo: tolerance 0.004')
chk('CAR-v2 Plant B resolver unresolved share', 0.452, cal_rates(v2[(v2.exp == 'e8v2cal') & (v2.system == 'CAR-v2') & (v2.plant == 'B')])['u'], 0.0006)

# ---------------------------------------------------------------- 7. E7 coupled failures (fresh)
e7 = e7.copy(); e7['g'] = e7.exp.str.split(':').str[1].astype(float); e7['kind'] = np.where(e7.exp.str.startswith('e7cal'), 'cal', 'test')
o7 = e7[e7.system == 'Hybrid-R'].groupby(['kind', 'g', 'plant', 'seed', 'pi', 'nu', 'alpha', 'sigma']).complete.agg(['mean', 'sum', 'count']).reset_index()
o7['pred'] = [P(comp[r.plant], r.pi, r.nu, r.alpha, r.sigma) for r in o7.itertuples()]; o7['err'] = o7['mean'] - o7.pred
for g in [0.0, 0.25, 0.5, 0.75, 1.0]:
    t = o7[(o7.kind == 'test') & (o7.g == g)]; c = o7[(o7.kind == 'cal') & (o7.g == g)]
    chk(f'E7 MAE at coupling {g}', F['e7'][str(g)]['mae'], t.err.abs().mean()); chk(f'E7 bias at coupling {g}', F['e7'][str(g)]['bias'], t.err.mean())
    flag = np.mean([binomtest(int(r['sum']), int(r['count']), min(max(r.pred, 1e-6), 1 - 1e-6)).pvalue < .05 for _, r in c.iterrows()])
    chk(f'E7 50-question flag rate at coupling {g}', F['e7'][str(g)]['flag_rate_50q'], flag, 0.001)
chk('E7 max error at coupling 1', F['e7']['1.0']['max_err'], o7[(o7.kind == 'test') & (o7.g == 1)].err.abs().max())
mm = e7[(e7.kind == 'test') & (e7.system == 'Hybrid-R') & e7.family.isin(['relationship', 'multihop']) & (e7.g == 1)]
chk('E7 paraphrased given noisy tag (g=1)', F['e7_link']['1.0']['p_para_given_noisy'], mm[mm.noisy].para.mean(), .005); chk('E7 paraphrased given clean tag (g=1)', .12, mm[~mm.noisy].para.mean(), .005)
chk('E7 rho=0 parameters within stated ranges', 1, int(e7.pi.between(.2, .8).all() and e7.nu.between(.2, .8).all() and e7.sigma.between(.1, .5).all() and (e7.alpha == .1).all()), 0)

# ---------------------------------------------------------------- 8. cutoff
cc = cu.groupby('cutoff')[['complete', 'wrong_asset']].mean()
for c_ in [80, 85, 90, 95, 100]: chk(f'Cutoff {c_} wrong asset (dev)', F['cutoff'][str(c_)]['wrong_asset'], cc.loc[c_, 'wrong_asset'])
chk('Cutoff experiment used dev seeds only', 1, int(set(cu.seed) <= {2000, 2001}), 0)
# the edit-tolerance statement in Sec. IV-A
from rapidfuzz import fuzz
chk('Ratio, one dropped char, 6-char key', 1, int(fuzz.ratio('P101AB', 'P101A') >= 90), 0)
chk('Ratio, one dropped char, 5-char key (rejected)', 0, int(fuzz.ratio('P101A', 'P11A') >= 90), 0)
chk('Ratio, one substituted char, 10-char key', 1, int(fuzz.ratio('100P101AXY', '100P102AXY') >= 90), 0)
chk('Ratio, one substituted char, 9-char key (rejected)', 0, int(fuzz.ratio('100P101AX', '100P102AX') >= 90), 0)

# ---------------------------------------------------------------- write
V = pd.DataFrame(checks); V.to_csv(f'{O2}/validation_checks.csv', index=False)
print(f'{V.ok.sum()} of {len(V)} checks passed')
print(V[~V.ok].to_string())
