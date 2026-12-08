"""Extra checks: classifier percentages, plant facts and tuned thresholds quoted in the paper."""
import pandas as pd, plantgen, json
e1 = pd.read_pickle('out/e1.pkl'); z = e1[(e1.system == 'CAR') & (e1.para) & (e1.family == 'relationship')].copy(); z['ok'] = z.intent == z.family
m = e1[(e1.system == 'CAR') & (e1.para) & (e1.family == 'multihop')]
h = e1[(e1.system == 'Hybrid-R') & (e1.para) & e1.family.isin(['relationship', 'multihop'])]
rows = [dict(check='Learned intent on paraphrased relationship questions, Plant A', paper_value=0.83, recomputed=round(z[z.plant == 'A'].ok.mean(), 5), tolerance=0.005),
        dict(check='Learned intent on paraphrased relationship questions, Plant B', paper_value=0.84, recomputed=round(z[z.plant == 'B'].ok.mean(), 5), tolerance=0.005),
        dict(check='Learned intent on paraphrased multi-hop questions', paper_value=1.0, recomputed=round((m.intent == m.family).mean(), 5), tolerance=0),
        dict(check='Rule intent (Hybrid-R) on paraphrased questions', paper_value=0.0, recomputed=float((h.intent == h.family).mean()), tolerance=0)]
for n, a, r in [('A', 40, 700), ('B', 80, 1400)]:
    p = plantgen.build_plant(n, 3000, delta=2)
    rows += [dict(check=f'Plant {n} assets', paper_value=a, recomputed=len(p.equipment), tolerance=0), dict(check=f'Plant {n} corpus records', paper_value=r, recomputed=len(p.chunks), tolerance=0)]
P = json.load(open('out/params.json'))['params']
rows += [dict(check='Tuned theta', paper_value=0.9, recomputed=P['theta'], tolerance=0), dict(check='Tuned BM25-T threshold', paper_value=8, recomputed=P['tau'], tolerance=0)]
for r in rows: r['ok'] = abs(r['paper_value'] - r['recomputed']) <= r['tolerance']; r['note'] = 'extra'
V = pd.read_csv('out2/validation_checks.csv'); V = V[V.note.fillna('') != 'extra']; V = pd.concat([V, pd.DataFrame(rows)]); V.to_csv('out2/validation_checks.csv', index=False)
print(sum(r['ok'] for r in rows), 'of', len(rows), 'extra checks passed')
