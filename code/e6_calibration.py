"""E6: predict end-to-end reliability on a new noise source from a 50-question calibration sample.

The OCR noise family (E5) was never seen during design or development. We label 50 OCR-noisy questions from
Plant A only, measure each system's resolver on them, keep every other component rate from the dev split,
and predict the complete-evidence rate for all E5 test configurations on both plants. A naive prediction that
reuses the dev rates for designed noise is the comparison.
"""
import json, pickle
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import experiments as E

ANS = ['direct', 'entity', 'relationship', 'multihop']
OUT = 'out'

def flags(z):
    z = z.copy()
    z['R'] = (z.status == 'answered') & (z.entity == 1) & (z.res_status == 'resolved')
    z['U'] = z.res_status == 'unresolved'
    z['I'] = z.intent == z.family
    return z

def dev_components(d):
    z = flags(d); c = {}
    for f in ANS:
        q = z[z.family == f]
        for tag, sub in [('clean', q[~q.noisy]), ('noisy', q[q.noisy])]:
            c[(f, 'r', tag)] = sub.R.mean(); c[(f, 'u', tag)] = sub.U.mean()
        c[(f, 'phi')] = q[q.U].complete.mean() if q.U.any() else 0.0
        rr = q[q.R]; ri = rr[rr.I]
        c[(f, 'i')] = rr[~rr.para].I.mean()
        c[(f, 'c')] = ri[ri.edge_ok == 1].complete.mean()
    return {k: (0.0 if pd.isna(v) else float(v)) for k, v in c.items()}

def calib_components(d):
    z = flags(d); n = z[z.noisy]
    return dict(r=float(n.R.mean()), u=float(n.U.mean()), phi=float(n[n.U].complete.mean()) if n.U.any() else 0.0,
                eta={f: float(z[z.family == f].noisy.mean()) for f in ANS}, n=int(len(z)))

def predict(c, cal, x, naive=False):
    tot = 0.0
    for f in ANS:
        pn = x * cal['eta'][f]
        rn = c[(f, 'r', 'noisy')] if naive else cal['r']
        un = c[(f, 'u', 'noisy')] if naive else cal['u']
        phn = c[(f, 'phi')] if naive else cal['phi']
        r = (1 - pn) * c[(f, 'r', 'clean')] + pn * rn
        u = (1 - pn) * c[(f, 'u', 'clean')] + pn * un
        ph = (1 - pn) * c[(f, 'phi')] + pn * phn
        tot += 0.25 * (r * c[(f, 'i')] * c[(f, 'c')] + u * ph)
    return tot

if __name__ == '__main__':
    intent = pickle.load(open(f'{OUT}/intent.pkl', 'rb')); E.init(intent)
    params = json.load(open(f'{OUT}/params.json'))['params']
    cal_rows = pd.DataFrame(E.run_config(('A', 5000, dict(E.BASE, ocr=1.0), 50, params, 'e6cal')))
    dev = pd.read_pickle(f'{OUT}/dev.pkl'); e5 = pd.read_pickle(f'{OUT}/e5.pkl')
    obs = e5.groupby(['plant', 'seed', 'ocr', 'system']).complete.mean().reset_index()
    out, pts = {}, []
    for s in ['Hybrid-R', 'CAR']:
        cal = calib_components(cal_rows[cal_rows.system == s])
        res = {}
        for pl in 'AB':
            c = dev_components(dev[(dev.plant == pl) & (dev.system == s)])
            o = obs[(obs.system == s) & (obs.plant == pl)].copy()
            o['pred'] = [predict(c, cal, x) for x in o.ocr]; o['naive'] = [predict(c, cal, x, naive=True) for x in o.ocr]
            o['plant_'] = pl; o['system_'] = s; pts.append(o)
            res[pl] = dict(mae=round(float((o.complete - o.pred).abs().mean()), 4), naive_mae=round(float((o.complete - o.naive).abs().mean()), 4),
                           max_err=round(float((o.complete - o.pred).abs().max()), 4))
        out[s] = dict(calibration=dict(r=round(cal['r'], 3), u=round(cal['u'], 3), n=cal['n']), **res)
    P = pd.concat(pts); P.to_csv(f'{OUT}/e6_points.csv', index=False)
    allm = dict(mae=round(float((P.complete - P.pred).abs().mean()), 4), naive_mae=round(float((P.complete - P.naive).abs().mean()), 4), n=len(P))
    out['all'] = allm
    json.dump(out, open(f'{OUT}/e6.json', 'w'), indent=1); print(json.dumps(out, indent=1))
