"""Reviewer 2, comment 7: separate answering correctly from declining correctly.

For answerable questions: coverage = share answered; selective accuracy = complete evidence among answered;
selective wrong-asset risk = wrong asset among answered. For unanswerable questions (ambiguous or absent tags):
correct-abstention rate. Risk-coverage curves: BM25-T by sweeping its score threshold over stored top scores (E3
configurations); CAR-v3 by sweeping the fuzzy cutoff on held-out noise. Writes out2/coverage.json and CSVs.
"""
import json, numpy as np, pandas as pd
OUT, O2 = 'out', 'out2'
UN = ['ambiguous', 'absent']

def split(d):
    a = d[~d.family.isin(UN)]; u = d[d.family.isin(UN)]; ans = a[a.status == 'answered']
    return dict(coverage=float((a.status == 'answered').mean()) if len(a) else np.nan,
                sel_accuracy=float(ans.complete.mean()) if len(ans) else np.nan,
                sel_wrong=float(ans.wrong_asset.mean()) if len(ans) else np.nan,
                answerable_complete=float(a.complete.mean()) if len(a) else np.nan,
                correct_abstention=float((u.status == 'abstained').mean()) if len(u) else np.nan,
                n_answerable=int(len(a)), n_unanswerable=int(len(u)))

res = {}
e3 = pd.read_pickle(f'{OUT}/e3.pkl')
res['E3'] = {s: split(g) for s, g in e3.groupby('system')}
e5 = pd.read_pickle(f'{OUT}/e5.pkl'); e8 = pd.read_pickle(f'{OUT}/e8.pkl'); v2 = pd.read_pickle(f'{OUT}/e8v2.pkl')
e9 = pd.read_pickle(f'{OUT}/e9.pkl'); v3 = pd.read_pickle(f'{OUT}/v3chk.pkl')
res['E3_v3'] = {s: split(g) for s, g in v3[v3.exp.str.startswith('v3e3')].groupby('system')}
res['E5_ocr1'] = {s: split(g) for s, g in e5[e5.ocr == 1].groupby('system')}
t8 = pd.concat([e8[e8.exp == 'e8:typo'], v2[(v2.exp == 'e8v2:typo') & (v2.system == 'CAR-v2')]])
res['E8_typo1'] = {s: split(g) for s, g in t8[t8.typo == 1].groupby('system')}
res['E9_real1'] = {s: split(g) for s, g in e9[(e9.exp == 'e9:real') & (e9.real == 1)].groupby('system')}
res['V3_ocr1'] = {s: split(g) for s, g in v3[(v3.exp == 'v3:ocr') & (v3.ocr == 1)].groupby('system')}
# curves over noise rate (coverage and risk per level)
curves = []
for name, d, col in [('ocr', e5, 'ocr'), ('typo', t8, 'typo'), ('real', e9[e9.exp == 'e9:real'], 'real')]:
    for (lv, s), g in d.groupby([col, 'system']):
        curves.append(dict(family=name, level=lv, system=s, **split(g)))
pd.DataFrame(curves).to_csv(f'{O2}/coverage_by_level.csv', index=False)

# risk-coverage: BM25-T threshold sweep on E3 configurations (stored top scores)
rc = pd.read_pickle(f'{OUT}/rc.pkl')
b = rc[rc.exp.str.startswith('rc:e3') & (rc.system == 'BM25-T')].copy()
a = b[~b.family.isin(UN)]
pts = []
for t in np.unique(np.quantile(a.top_score.dropna(), np.linspace(0, .98, 50))):
    ansd = a[a.top_score >= t]
    pts.append(dict(system='BM25-T', threshold=float(t), coverage=len(ansd) / len(a), sel_accuracy=float(ansd.complete_ans.mean()) if 'complete_ans' in ansd else np.nan))
# complete evidence if answered: BM25 retrieval is the same whether or not it abstains; recompute from the tau=0 run
# (tau=0 answers everything, so 'complete' and 'wrong_asset' there are the answered outcomes)
pts = []
qs = np.unique(np.quantile(a.top_score, np.linspace(0, .99, 60)))
for t in qs:
    ansd = a[a.top_score >= t]
    if len(ansd) == 0: continue
    pts.append(dict(system='BM25-T', knob=float(t), coverage=len(ansd) / len(a), sel_accuracy=float(ansd.complete.mean()), sel_wrong=float(ansd.wrong_asset.mean())))
cut = rc[rc.exp.str.startswith('rc:cut')].copy(); cut['cutoff'] = cut.exp.str.split(':').str[2].astype(int); cut['fam'] = cut.exp.str.split(':').str[3]
for (c, f), g in cut.groupby(['cutoff', 'fam']):
    sp = split(g); pts.append(dict(system=f'CAR-v3 ({f}, rate 0.5)', knob=int(c), coverage=sp['coverage'], sel_accuracy=sp['sel_accuracy'], sel_wrong=sp['sel_wrong']))
for (c), g in cut.groupby('cutoff'):
    sp = split(g); pts.append(dict(system='CAR-v3 (three families pooled)', knob=int(c), coverage=sp['coverage'], sel_accuracy=sp['sel_accuracy'], sel_wrong=sp['sel_wrong']))
RC = pd.DataFrame(pts); RC.to_csv(f'{O2}/risk_coverage.csv', index=False)
res['risk_coverage_car_pooled'] = RC[RC.system == 'CAR-v3 (three families pooled)'].set_index('knob')[['coverage', 'sel_accuracy', 'sel_wrong']].round(6).to_dict('index')
bb = RC[RC.system == 'BM25-T']
res['bm25t_at'] = {str(c): bb.iloc[(bb.coverage - c).abs().argmin()][['coverage', 'sel_accuracy', 'sel_wrong']].to_dict() for c in (1.0, .9, .75, .5, .25)}
json.dump(res, open(f'{O2}/coverage.json', 'w'), indent=1, default=float)
def show(k, systems):
    print(k); print(pd.DataFrame({s: res[k][s] for s in systems if s in res[k]}).T[['coverage', 'sel_accuracy', 'sel_wrong', 'correct_abstention', 'answerable_complete']].round(3).to_string())
show('E3', ['BM25', 'CharTF', 'Dense+BM25', 'BM25-T', 'Hybrid-R', 'CAR', 'CAR-noAbstain'])
for k in ['E5_ocr1', 'E8_typo1', 'E9_real1', 'V3_ocr1']: show(k, ['BM25', 'Dense+BM25', 'BM25-T', 'Hybrid-R', 'CAR', 'CAR-v2', 'CAR-v3'])
print(res['risk_coverage_car_pooled']); print(res['bm25t_at'])
