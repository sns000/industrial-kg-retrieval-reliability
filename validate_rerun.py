"""Rerun one stored run from each experiment and compare per-question outcomes with the stored results."""
import json, pickle, pandas as pd, experiments as E
E.init(pickle.load(open('out/intent.pkl', 'rb'))); params = json.load(open('out/params.json'))['params']
B = E.BASE
CASES = [('e1.pkl', ('B', 3007, dict(B, nu=.75), 200, params, 'e1:nu')),
         ('e3.pkl', ('A', 4012, None, 200, params, 'e3:12')),
         ('e5.pkl', ('A', 3004, dict(B, ocr=.5), 200, params, 'e5:ocr')),
         ('e7.pkl', ('B', 6003, None, 200, dict(params, only=['Hybrid-R', 'CAR', 'BM25', 'Dense+BM25']), 'e7:1')),
         ('e8.pkl', ('B', 3009, dict(B, typo=.75), 200, dict(params, only=['Hybrid-R', 'CAR', 'BM25', 'Dense+BM25']), 'e8:typo')),
         ('e8v2.pkl', ('A', 8005, dict(B, typo=1.0), 200, dict(params, only=['CAR', 'CAR-v2']), 'e8v2:typo')),
         ('e9.pkl', ('B', 9004, dict(B, real=.75), 200, dict(params, only=['BM25', 'Hybrid-R', 'CAR', 'CAR-v3']), 'e9:real')),
         ('v3chk.pkl', ('A', 9203, dict(B, ocr=1.0), 200, dict(params, only=['CAR', 'CAR-v3']), 'v3:ocr'))]
rows = []
for f, (pl, seed, dials, n, P, tag) in CASES:
    st = pd.read_pickle('out/' + f); st = st[(st.exp == tag) & (st.plant == pl) & (st.seed == seed)]
    if dials is None:
        d0 = st.iloc[0]; dials = {k: (int(d0[k]) if k == 'delta' else float(d0.get(k, 0))) for k in B}
    elif tag.split(':')[0] in ('e1', 'e5', 'e8', 'e8v2', 'e9', 'v3'):
        ks = [k for k in dials if k in st.columns]; st = st[(st[ks] == pd.Series({k: dials[k] for k in ks})).all(axis=1)]
    new = pd.DataFrame(E.run_config((pl, seed, dials, n, P, tag)))
    m = st.merge(new, on=['qid', 'system'], suffixes=('_s', '_n'))
    diff = int(((m.complete_s != m.complete_n) | (m.wrong_asset_s != m.wrong_asset_n)).sum())
    rows.append(dict(check=f'Rerun {tag} plant {pl} seed {seed}', paper_value=0, recomputed=diff, tolerance=0, ok=(diff == 0 and len(m) == min(len(st), len(new))),
                     note=f'{len(m)} stored question-system pairs compared (systems present in both)'))
    print(rows[-1])
V = pd.read_csv('out2/validation_checks.csv'); V = pd.concat([V[~V.check.str.startswith('Rerun')], pd.DataFrame(rows)]); V.to_csv('out2/validation_checks.csv', index=False)
print(V.ok.sum(), 'of', len(V))
