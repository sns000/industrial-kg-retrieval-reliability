"""Shared model code: Eq. (1) fit/predict (from analysis.py) and calibration helpers (from e6_calibration.py)."""
import numpy as np, pandas as pd
ANS = ['direct', 'entity', 'relationship', 'multihop']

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
                eta={f: float(z[z.family == f].noisy.mean()) if (z.family == f).any() else float(z.noisy.mean()) for f in ANS}, n=int(len(z)))

def predict_cal(c, cal, x, naive=False):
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

