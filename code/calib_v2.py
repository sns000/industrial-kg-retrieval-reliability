"""Calibration study, split by calibration plant and target plant, repeated sampling for intervals."""
import json, numpy as np, pandas as pd
from analysis_core import dev_components, calib_components, predict_cal
OUT, O2 = 'out', 'out2'; rng = np.random.default_rng(2024)
F = json.load(open(f'{O2}/paper_facts.json'))
dev = pd.read_pickle(f'{OUT}/dev.pkl'); e5 = pd.read_pickle(f'{OUT}/e5.pkl'); e8 = pd.read_pickle(f'{OUT}/e8.pkl'); v2 = pd.read_pickle(f'{OUT}/e8v2.pkl')

def obs_of(df, xcol): return df.groupby(['plant', 'seed', xcol, 'system']).complete.mean().reset_index().rename(columns={xcol: 'x'})
CASES = {  # name: (test observations, calibration rows, system in test/cal, system whose dev rates are used)
 'ocr|Hybrid-R': (obs_of(e5, 'ocr'), e8[e8.exp == 'e6cal'], 'Hybrid-R', 'Hybrid-R'),
 'ocr|CAR': (obs_of(e5, 'ocr'), e8[e8.exp == 'e6cal'], 'CAR', 'CAR'),
 'typo|Hybrid-R': (obs_of(e8[e8.exp == 'e8:typo'], 'typo'), e8[e8.exp == 'e8cal'], 'Hybrid-R', 'Hybrid-R'),
 'typo|CAR': (obs_of(e8[e8.exp == 'e8:typo'], 'typo'), e8[e8.exp == 'e8cal'], 'CAR', 'CAR'),
 'typo|CAR-v2': (obs_of(v2[v2.exp == 'e8v2:typo'], 'typo'), v2[v2.exp == 'e8v2cal'], 'CAR-v2', 'CAR'),
}
out, pts = {}, []
for name, (obs, cal, s, ds) in CASES.items():
    dc = {pl: dev_components(dev[(dev.plant == pl) & (dev.system == ds)]) for pl in 'AB'}
    pool = {pl: cal[(cal.system == s) & (cal.plant == pl)].reset_index(drop=True) for pl in 'AB'}
    d = {'rates': {pl: dict(r=round(calib_components(pool[pl])['r'], 6), u=round(calib_components(pool[pl])['u'], 6),
                            wrong=round(1 - calib_components(pool[pl])['r'] - calib_components(pool[pl])['u'], 6)) for pl in 'AB'}}
    for tgt in 'AB':
        o = obs[(obs.system == s) & (obs.plant == tgt)]
        full = calib_components(pool[tgt])
        d[f'naive|{tgt}'] = round(float(np.abs(o.complete.values - [predict_cal(dc[tgt], full, x, naive=True) for x in o.x]).mean()), 6)
        for cal_pl in 'AB':
            for n in (25, 50, 100):
                m = []
                for k in range(300):
                    c = calib_components(pool[cal_pl].iloc[rng.choice(len(pool[cal_pl]), n, replace=False)])
                    pr = np.array([predict_cal(dc[tgt], c, x) for x in o.x]); m.append(float(np.abs(o.complete.values - pr).mean()))
                    if k == 0 and n == 50 and cal_pl == tgt: pts.append(o.assign(pred=pr, case=name))
                m = np.array(m)
                d[f'cal{cal_pl}>{tgt}|n{n}'] = [round(float(np.median(m)), 6), round(float(np.percentile(m, 2.5)), 6), round(float(np.percentile(m, 97.5)), 6)]
    out[name] = d
F['calib'] = out
json.dump(F, open(f'{O2}/paper_facts.json', 'w'), indent=1, default=str)
pd.concat(pts).to_csv(f'{O2}/calib_points_own.csv', index=False)
for k, v in out.items():
    print(k, v['rates'], {kk: vv for kk, vv in v.items() if 'n50' in kk or 'naive' in kk})
