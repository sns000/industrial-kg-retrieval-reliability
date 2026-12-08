import os as _os; _CODE = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # the code/ folder
import sys; sys.path.insert(0, _CODE)
import pandas as pd, numpy as np
from analysis_core import dev_components, calib_components, predict_cal
def naive_points():
    R = _os.path.join(_CODE, 'out'); dev = pd.read_pickle(f'{R}/dev.pkl'); v2 = pd.read_pickle(f'{R}/e8v2.pkl')
    o = v2[(v2.exp == 'e8v2:typo') & (v2.system == 'CAR-v2')].groupby(['plant', 'seed', 'typo']).complete.mean().reset_index()
    cal = v2[(v2.exp == 'e8v2cal') & (v2.system == 'CAR-v2')]; rows = []
    for pl in 'AB':
        c = dev_components(dev[(dev.plant == pl) & (dev.system == 'CAR')]); k = calib_components(cal[cal.plant == pl])
        z = o[o.plant == pl].copy(); z['naive'] = [predict_cal(c, k, x, naive=True) for x in z.typo]; rows.append(z)
    return pd.concat(rows)
