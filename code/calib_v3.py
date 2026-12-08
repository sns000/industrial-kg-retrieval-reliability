"""Calibration on the second-round held-out tests: OCR for CAR-v3 (partial failure after the fix) and real maintenance-text
noise (E9) for CAR, CAR-v3 and Hybrid-R. Two calibration modes:
  resolver-only : re-measure r, u and the fallback rate on the sample; keep every other factor at its development value (as E6).
  all factors   : re-measure every factor of Eq. (1) on the sample (r, u, fallback, intent q_f and path coverage c_f per family).
Samples of 25, 50 or 100 questions are drawn 300 times from 20 separate runs of 100 questions per plant."""
import json, numpy as np, pandas as pd
from analysis_core import dev_components, ANS
OUT, O2 = 'out', 'out2'; rng = np.random.default_rng(99)

def flags(z, dmg):
    z = z.copy(); z['R'] = (z.status == 'answered') & (z.entity == 1) & (z.res_status == 'resolved'); z['U'] = z.res_status == 'unresolved'
    z['I'] = z.intent == z.family; z['D'] = z[dmg].astype(bool); return z

def sample_rates(d, dmg):
    z = flags(d, dmg); n = z[z.D]; out = dict(r=n.R.mean(), u=n.U.mean(), phi=n[n.U].complete.mean() if n.U.any() else 0.0,
                                               eta={f: (z[z.family == f].D.mean() if (z.family == f).any() else z.D.mean()) for f in ANS})
    for f in ANS:                       # per-family factors on damaged questions, for the all-factor mode
        q = n[n.family == f]; rr = q[q.R]
        out[f, 'q'] = rr.I.mean() if len(rr) else np.nan
        ri = rr[rr.I]; out[f, 'c'] = ri.complete.mean() if len(ri) else np.nan
        out[f, 'rf'] = q.R.mean() if len(q) else np.nan; out[f, 'uf'] = q.U.mean() if len(q) else np.nan
    return out

def predict(c, k, x, mode):
    tot = 0.0
    for f in ANS:
        w = x * k['eta'][f]
        clean = c[(f, 'r', 'clean')] * c[(f, 'i')] * c[(f, 'c')] + c[(f, 'u', 'clean')] * c[(f, 'phi')]
        if mode == 'naive':
            dmg = c[(f, 'r', 'noisy')] * c[(f, 'i')] * c[(f, 'c')] + c[(f, 'u', 'noisy')] * c[(f, 'phi')]
        elif mode == 'resolver':
            dmg = k['r'] * c[(f, 'i')] * c[(f, 'c')] + k['u'] * k['phi']
        else:                            # all factors; fall back to the resolver-only value where the sample has no case
            qf = k[f, 'q'] if not np.isnan(k[f, 'q']) else c[(f, 'i')]
            cf = k[f, 'c'] if not np.isnan(k[f, 'c']) else c[(f, 'c')]
            dmg = k['r'] * qf * cf + k['u'] * k['phi']
        tot += 0.25 * ((1 - w) * clean + w * dmg)
    return tot

if __name__ == '__main__':
    F = json.load(open(f'{O2}/paper_facts.json'))
    dev = pd.read_pickle(f'{OUT}/dev.pkl'); e9 = pd.read_pickle(f'{OUT}/e9.pkl'); v3 = pd.read_pickle(f'{OUT}/v3chk.pkl')
    def obs_of(d, col): return d.groupby(['plant', 'seed', col, 'system']).complete.mean().reset_index().rename(columns={col: 'x'})
    CASES = {'real|CAR': (obs_of(e9[e9.exp == 'e9:real'], 'real'), e9[e9.exp == 'e9cal'], 'CAR', 'CAR', 'realq'),
             'real|CAR-v3': (obs_of(e9[e9.exp == 'e9:real'], 'real'), e9[e9.exp == 'e9cal'], 'CAR-v3', 'CAR', 'realq'),
             'real|Hybrid-R': (obs_of(e9[e9.exp == 'e9:real'], 'real'), e9[e9.exp == 'e9cal'], 'Hybrid-R', 'Hybrid-R', 'realq'),
             'ocr|CAR-v3': (obs_of(v3[v3.exp == 'v3:ocr'], 'ocr'), v3[v3.exp == 'v3ocrcal'], 'CAR-v3', 'CAR', 'noisy')}
    out, pts = {}, []
    for name, (obs, cal, s, ds, dmg) in CASES.items():
        dc = {pl: dev_components(dev[(dev.plant == pl) & (dev.system == ds)]) for pl in 'AB'}
        pool = {pl: cal[(cal.system == s) & (cal.plant == pl)].reset_index(drop=True) for pl in 'AB'}
        d = {'rates': {pl: {k: float(v) for k, v in sample_rates(pool[pl], dmg).items() if k in ('r', 'u')} for pl in 'AB'}}
        for pl in 'AB':
            o = obs[(obs.system == s) & (obs.plant == pl)]; full = sample_rates(pool[pl], dmg)
            d[f'naive|{pl}'] = float(np.abs(o.complete.values - np.array([predict(dc[pl], full, x, 'naive') for x in o.x])).mean())
            for mode in ('resolver', 'all'):
                for n in (25, 50, 100):
                    m = []
                    for k in range(300):
                        kk = sample_rates(pool[pl].iloc[rng.choice(len(pool[pl]), n, replace=False)], dmg)
                        pr = np.array([predict(dc[pl], kk, x, mode) for x in o.x]); m.append(float(np.abs(o.complete.values - pr).mean()))
                        if k == 0 and n == 50: pts.append(o.assign(pred=pr, case=name, mode=mode))
                    d[f'{mode}|{pl}|n{n}'] = [float(np.median(m)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
        out[name] = d
    F['calib_rev2'] = out
    json.dump(F, open(f'{O2}/paper_facts.json', 'w'), indent=1, default=float)
    pd.concat(pts).to_csv(f'{O2}/calib_points_rev2.csv', index=False)
    for k, v in out.items():
        print(k, {pl: {a: round(b, 3) for a, b in r.items()} for pl, r in v['rates'].items()})
        print('   ', {kk: ([round(x, 3) for x in vv] if isinstance(vv, list) else round(vv, 3)) for kk, vv in v.items() if 'n50' in kk or 'naive' in kk})
