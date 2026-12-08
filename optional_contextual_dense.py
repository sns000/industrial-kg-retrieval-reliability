"""Contextual dense baselines (sentence-transformers), for a machine that can download model weights.

The paper's experiments ran offline, so its dense baselines use WordLlama, a static pretrained embedding. This script
adds a contextual encoder and its BM25 fusion on the same benchmark, with the same seeds:

    pip install numpy pandas scikit-learn rank_bm25 rapidfuzz scipy sentence-transformers
    python optional_contextual_dense.py                       # default model: sentence-transformers/all-MiniLM-L6-v2
    python optional_contextual_dense.py intfloat/e5-small-v2  # optional: any sentence-transformers model name

Runs (about 30 to 60 minutes on a laptop CPU):
  E1: paraphrase, tag-noise and staleness sweeps, 2 plants x 5 levels x 3 seeds   (90 runs)
  E3: the 60 random multi-dial configurations                                   (60 runs)
  E5: held-out OCR noise, 2 plants x 5 rates x 3 seeds                          (30 runs)
Output: out/contextual_dense_<model>.csv (one row per question and system) and a printed summary.
Send the CSV back; it is about 2 MB.
"""
import os, sys, time, json, pickle, re
import numpy as np, pandas as pd
import systems, experiments as E

MODEL = sys.argv[1] if len(sys.argv) > 1 else 'sentence-transformers/all-MiniLM-L6-v2'
E5_STYLE = 'e5' in MODEL.lower()             # E5 models expect "query: " and "passage: " prefixes
_M = None
def model():
    global _M
    if _M is None:
        from sentence_transformers import SentenceTransformer
        _M = SentenceTransformer(MODEL, device='cpu')
    return _M

def st_sims(ix, q):
    if getattr(ix, 'Est', None) is None:
        docs = [('passage: ' if E5_STYLE else '') + c['text'] for c in ix.chunks]
        ix.Est = model().encode(docs, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    return ix.Est @ model().encode([('query: ' if E5_STYLE else '') + q], normalize_embeddings=True, show_progress_bar=False)[0]

def sys_st(ix, q, **_):
    ids, t, _s = ix.top(st_sims(ix, q)); return systems.answer(t, ids)

def sys_st_hybrid(ix, q, k_rrf=60, **_):
    sc = np.zeros(len(ix.ids))
    for sims in (ix.bm25(q), st_sims(ix, q)):
        r = np.empty(len(sims)); r[np.argsort(-sims, kind='stable')] = np.arange(len(sims)); sc += 1.0 / (k_rrf + r + 1)
    ids, t, _s = ix.top(sc); return systems.answer(t, ids)

if __name__ == '__main__':
    orig = E.systems
    E.systems = lambda params: {**orig(params), 'Dense-ST': (sys_st, {}), 'Dense-ST+BM25': (sys_st_hybrid, {})}
    E.init(pickle.load(open('out/intent.pkl', 'rb')))
    params = dict(json.load(open('out/params.json'))['params'], only=['Dense-ST', 'Dense-ST+BM25', 'BM25', 'Hybrid-R'])
    B = E.BASE
    jobs = [(pl, 3000 + s, dict(B, **{d: lv}), 200, params, f'e1:{d}') for pl in 'AB' for d in ('pi', 'nu', 'sigma')
            for lv in E.LEVELS[d] for s in range(3)]
    rng = np.random.default_rng(42)
    for pl in 'AB':
        for i in range(30):
            d = dict(B, pi=float(rng.uniform(0, 1)), nu=float(rng.uniform(0, 1)), alpha=float(rng.uniform(0, .4)),
                     sigma=float(rng.uniform(0, .6)), delta=int(rng.choice([0, 1, 2, 4, 8])))
            jobs.append((pl, 4000 + i, d, 200, params, f'e3:{i}'))
    jobs += [(pl, 3000 + s, dict(B, ocr=lv), 200, params, 'e5:ocr') for pl in 'AB' for lv in [0, .25, .5, .75, 1] for s in range(3)]
    rows, t0 = [], time.time()
    for k, j in enumerate(jobs):
        rows += E.run_config(j)
        if k % 10 == 0: print(f'{k + 1}/{len(jobs)} runs, {time.time() - t0:.0f} s', flush=True)
    df = pd.DataFrame(rows); os.makedirs('out', exist_ok=True)
    name = re.sub(r'[^A-Za-z0-9]+', '_', MODEL)
    df.to_csv(f'out/contextual_dense_{name}.csv', index=False)
    df['part'] = df.exp.str.split(':').str[0]
    print(df.groupby(['part', 'system'])[['complete', 'wrong_asset']].mean().round(3).to_string())
    print('wrote', f'out/contextual_dense_{name}.csv')
