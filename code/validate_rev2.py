"""Independent checks for the second review round (E9 real text, E10 CAR-v3, E11 coverage and risk-coverage, calibration).
Appends to out2/validation_checks.csv (replacing earlier rows from this script)."""
import json, hashlib, numpy as np, pandas as pd
F = json.load(open('out2/paper_facts.json')); rows = []
def chk(name, paper, rec, tol=0.0006, note=''):
    ok = abs(float(paper) - float(rec)) <= tol
    rows.append(dict(check=name, paper_value=paper, recomputed=round(float(rec), 6), tolerance=tol, ok=bool(ok), note=note or 'round 2'))
e9 = pd.read_pickle('out/e9.pkl'); v3 = pd.read_pickle('out/v3chk.pkl'); rc = pd.read_pickle('out/rc.pkl')
e3 = pd.read_pickle('out/e3.pkl'); e8 = pd.read_pickle('out/e8.pkl')
# frozen code: the systems and generators that produced E9 are the ones hashed before E9 was run
h = {l.split()[1]: l.split()[0] for l in open('out/frozen_rev2.md5')}
for f in ('systems.py', 'plantgen.py', 'realnoise/variants.json'):
    chk(f'Code unchanged since freeze before E9: {f}', 1, int(hashlib.md5(open(f, 'rb').read()).hexdigest() == h[f]), 0)
chk('E9 test runs', 100, e9[e9.exp == 'e9:real'].groupby(['plant', 'seed', 'real']).ngroups, 0)
chk('E9 seeds are fresh', 0, len(set(e9.seed) & set(e3.seed) | (set(e9.seed) & set(e8.seed))), 0)
t = e9[(e9.exp == 'e9:real') & (e9.real == 1)]
for s, m, v in [('CAR', 'complete', F['e9']['CAR|1.0']['complete']), ('CAR', 'wrong_asset', 0.0), ('CAR-v3', 'complete', F['e9']['CAR-v3|1.0']['complete']),
                ('Hybrid-R', 'complete', F['e9']['Hybrid-R|1.0']['complete']), ('Hybrid-R', 'wrong_asset', F['e9']['Hybrid-R|1.0']['wrong_asset']),
                ('BM25', 'complete', F['e9']['BM25|1.0']['complete']), ('CharTF', 'complete', F['e9']['CharTF|1.0']['complete']),
                ('Dense+BM25', 'wrong_asset', F['e9']['Dense+BM25|1.0']['wrong_asset'])]:
    chk(f'E9 {s} {m} at rate 1', v, t[t.system == s][m].mean())
chk('E9 CAR wrong asset, max over rates', 0.0, e9[(e9.exp == 'e9:real') & (e9.system == 'CAR')].groupby('real').wrong_asset.mean().max(), 0)
car9 = t[t.system == 'CAR']; chk('E9 CAR losses are multi-hop (share of failures)', 1, int((car9[car9.complete == 0].family.isin(['multihop', 'entity'])).mean() > .9), 0)
# corpus statistics quoted in the paper
V = json.load(open('realnoise/variants.json'))
chk('MaintNorm training texts', 9600, V['texts'], 0); chk('Corpus upper-case share', .31, V['styles']['upper'], .005); chk('Corpus lower-case share', .20, V['styles']['lower'], .005)
for w, v in [('temperature', 'temp'), ('bearing', 'brg'), ('and', '&')]:
    chk(f'Corpus variant {w} -> {v} is the most frequent', 1, int(list(V['words'][w]['variants'])[0] == v), 0)
# E10
o = v3[(v3.exp == 'v3:ocr') & (v3.ocr == 1)].groupby('system')[['complete', 'wrong_asset']].mean()
chk('E10 CAR-v3 complete at OCR 1.0', F['e10']['ocr|CAR-v3|1.0']['complete'], o.loc['CAR-v3', 'complete']); chk('E10 CAR complete at OCR 1.0', F['e10']['ocr|CAR|1.0']['complete'], o.loc['CAR', 'complete'])
chk('E10 CAR-v3 wrong asset over OCR rates (max)', 0.0, v3[(v3.exp == 'v3:ocr') & (v3.system == 'CAR-v3')].groupby('ocr').wrong_asset.mean().max(), 0)
d = v3[v3.exp.str.startswith('v3e3')].groupby('system')[['complete', 'wrong_asset']].mean()
chk('E10 CAR-v3 designed dials complete', 1.0, d.loc['CAR-v3', 'complete'], 0); chk('E10 CAR-v3 designed dials wrong', 0.0, d.loc['CAR-v3', 'wrong_asset'], 0)
chk('E10 seeds fresh (OCR, typo)', 0, len(set(v3[v3.exp.isin(['v3:ocr', 'v3:typo'])].seed) & set(pd.read_pickle('out/e5.pkl').seed)), 0)
# E11 coverage (fresh code)
UN = ['ambiguous', 'absent']
def split(g):
    a = g[~g.family.isin(UN)]; u = g[g.family.isin(UN)]; an = a[a.status == 'answered']
    return (a.status == 'answered').mean(), an.complete.mean(), an.wrong_asset.mean(), (u.status == 'abstained').mean() if len(u) else np.nan
for s in ['BM25', 'Dense+BM25', 'BM25-T', 'Hybrid-R', 'CAR']:
    c, a_, w, ab = split(e3[e3.system == s]); P = F['coverage']['E3'][s]
    chk(f'E11 {s} coverage (E3)', P['coverage'], c); chk(f'E11 {s} selective accuracy (E3)', P['sel_accuracy'], a_); chk(f'E11 {s} selective wrong (E3)', P['sel_wrong'], w); chk(f'E11 {s} correct abstention (E3)', P['correct_abstention'], ab)
t8 = e8[(e8.exp == 'e8:typo') & (e8.typo == 1) & (e8.system == 'CAR')]
c, a_, w, _ = split(t8); chk('E11 CAR coverage at typo 1.0', .15, c, .005); chk('E11 CAR selective wrong at typo 1.0', .55, w, .006)
b = rc[rc.exp.str.startswith('rc:e3') & (rc.system == 'BM25-T') & ~rc.family.isin(UN)]
chk('BM25-T risk at full coverage', .23, b.wrong_asset.mean(), .005)
th = b.top_score.quantile(.5); chk('BM25-T risk at half coverage (median threshold)', .10, b[b.top_score >= th].wrong_asset.mean(), .01)
cut = rc[rc.exp.str.startswith('rc:cut')].copy(); cut['c'] = cut.exp.str.split(':').str[2].astype(int)
for cc, cv, rk in [(70, .96, .053), (90, .88, .017), (100, .83, .014)]:
    g = cut[cut.c == cc]; c, a_, w, _ = split(g); chk(f'CAR-v3 cutoff {cc} coverage', cv, c, .005); chk(f'CAR-v3 cutoff {cc} risk', rk, w, .0006)
# calibration headline values: reproduce medians with fresh draws (Monte Carlo tolerance)
import sys; sys.path.insert(0, '.')
from calib_v3 import sample_rates, predict, dev_components   # noqa: same functions, data reloaded below
dev = pd.read_pickle('out/dev.pkl'); rng = np.random.default_rng(4242)
for case, s, ds, mode in [('real|CAR', 'CAR', 'CAR', 'all'), ('real|Hybrid-R', 'Hybrid-R', 'Hybrid-R', 'all'), ('real|CAR', 'CAR', 'CAR', 'resolver')]:
    o9 = e9[e9.exp == 'e9:real'].groupby(['plant', 'seed', 'real', 'system']).complete.mean().reset_index()
    for pl in 'AB':
        pool = e9[(e9.exp == 'e9cal') & (e9.system == s) & (e9.plant == pl)].reset_index(drop=True); ot = o9[(o9.system == s) & (o9.plant == pl)]
        c = dev_components(dev[(dev.plant == pl) & (dev.system == ds)]); m = []
        for _ in range(300):
            k = sample_rates(pool.iloc[rng.choice(len(pool), 50, replace=False)], 'realq'); m.append(np.abs(ot.complete.values - np.array([predict(c, k, x, mode) for x in ot.real])).mean())
        chk(f'{case} {mode} median MAE, Plant {pl} (new draws)', F['calib_rev2'][case][f'{mode}|{pl}|n50'][0], np.median(m), 0.003, 'round 2; Monte Carlo tolerance 0.003')
V0 = pd.read_csv('out2/validation_checks.csv'); V0 = V0[~V0.note.fillna('').str.startswith('round 2')]
V0 = pd.concat([V0, pd.DataFrame(rows)]); V0.to_csv('out2/validation_checks.csv', index=False)
R = pd.DataFrame(rows); print(R.ok.sum(), 'of', len(R), 'round-2 checks passed;', V0.ok.sum(), 'of', len(V0), 'in total'); print(R[~R.ok].to_string())
