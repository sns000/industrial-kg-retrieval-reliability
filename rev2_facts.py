"""Summaries for the second review round (E9 real text, E10 CAR-v3, E11 coverage) merged into out2/paper_facts.json."""
import json, pandas as pd
O2 = 'out2'; F = json.load(open(f'{O2}/paper_facts.json')); COV = json.load(open(f'{O2}/coverage.json'))
e9 = pd.read_pickle('out/e9.pkl'); v3 = pd.read_pickle('out/v3chk.pkl'); rc = pd.read_pickle('out/rc.pkl')
t9 = e9[e9.exp == 'e9:real'].groupby(['real', 'system'])[['complete', 'wrong_asset']].mean()
F['e9'] = {f'{s}|{lv}': dict(complete=float(t9.loc[(lv, s), 'complete']), wrong_asset=float(t9.loc[(lv, s), 'wrong_asset'])) for lv, s in t9.index}
F['e9_changed'] = float(e9[(e9.exp == 'e9:real') & (e9.real == 1) & (e9.system == 'CAR')].realq.mean())
tv = v3[v3.exp.isin(['v3:ocr', 'v3:typo'])].assign(lv=lambda d: d.ocr + d.typo).groupby(['exp', 'lv', 'system'])[['complete', 'wrong_asset']].mean()
F['e10'] = {f'{e[3:]}|{s}|{lv}': dict(complete=float(tv.loc[(e, lv, s), 'complete']), wrong_asset=float(tv.loc[(e, lv, s), 'wrong_asset'])) for e, lv, s in tv.index}
F['e10_designed'] = v3[v3.exp.str.startswith('v3e3')].groupby('system')[['complete', 'wrong_asset']].mean().to_dict('index')
F['coverage'] = COV
F['counts_rev2'] = dict(e9=int(e9[e9.exp == 'e9:real'].groupby(['plant', 'seed', 'real']).ngroups),
                        e10=int(v3[~v3.exp.str.startswith('v3ocrcal')].groupby(['exp', 'plant', 'seed', 'ocr', 'typo', 'pi', 'nu', 'alpha', 'sigma', 'delta']).ngroups),
                        e11=int(rc.groupby(['exp', 'plant', 'seed']).ngroups))
json.dump(F, open(f'{O2}/paper_facts.json', 'w'), indent=1, default=float)
print(F['counts_rev2'], round(F['e9_changed'], 3))
