"""Run E1 (single-dial sweeps), E3 (random configurations) and collect component outcomes for E2.

Seeds: 1000 train (intent classifier, Plant A only); 2000-2001 dev (thresholds on Plant A; component rates for the
reliability model on each plant); 3000+ test. Nothing tuned on test seeds.
"""
import json, os, pickle, sys, time, itertools
from multiprocessing import Pool
import numpy as np, pandas as pd
from plantgen import build_plant, build_graph, make_questions
from systems import (Index, FuzzyResolver, IntentModel, sys_bm25, sys_tfidf, sys_char, sys_bm25_t, sys_ef, sys_dense, sys_dense_hybrid,
                     sys_hybrid_rule, sys_car)

OUT = 'out'; os.makedirs(OUT, exist_ok=True)
BASE = dict(pi=0.0, nu=0.0, alpha=0.0, sigma=0.0, delta=2, ocr=0.0, typo=0.0, rho=0.0, real=0.0)
LEVELS = dict(pi=[0, .25, .5, .75, 1], nu=[0, .25, .5, .75, 1], alpha=[0, .1, .2, .3, .4], sigma=[0, .15, .3, .45, .6], delta=[0, 1, 2, 4, 8])

# ---------------------------------------------------------------- training (Plant A only)
def train_intent():
    p = build_plant('A', 1000)
    return IntentModel(make_questions(p, 1600, dict(alpha=0), 1000, split='train'))

def systems(params):
    th, tau = params['theta'], params['tau']
    return {
        'BM25': (sys_bm25, {}), 'TF-IDF': (sys_tfidf, {}), 'CharTF': (sys_char, {}), 'BM25-T': (sys_bm25_t, dict(tau=tau)),
        'TF-IDF+EF': (sys_ef, {}), 'Hybrid-R': (sys_hybrid_rule, {}),
        'Dense': (sys_dense, {}), 'Dense+BM25': (sys_dense_hybrid, {}),
        'CAR': (sys_car, dict(theta=th)),
        'CAR-v2': (sys_car, dict(theta=th, res_key='res2')),
        'CAR-v3': (sys_car, dict(theta=th, res_key='res3')),
        'CAR-noFuzzy': (sys_car, dict(theta=th, fuzzy=False)), 'CAR-noLearned': (sys_car, dict(theta=th, learned=False)),
        'CAR-noAbstain': (sys_car, dict(theta=th, abstain=False)), 'CAR-noRepair': (sys_car, dict(theta=th, repair=False)),
    }

def score(q, r):
    gold = set(q['gold'])
    out = dict(status=r['status'], res_status=r.get('res_status', ''), intent=r.get('intent', ''), lookups=r.get('lookups', 0),
               resolved_tag=r['tag'] or '')
    if q['gold_tag'] == 'ABSTAIN':
        ok = r['status'] == 'abstained'
        out.update(complete=int(ok), score=2 * ok, recall=np.nan, wrong_asset=int(not ok), entity=int(ok))
        return out
    if r['status'] == 'abstained':
        out.update(complete=0, score=0, recall=0.0, wrong_asset=0, entity=0); return out
    hit = len(gold & set(r['ids'])); rec = hit / len(gold); ent = int(r['tag'] == q['gold_tag'])
    out.update(entity=ent, recall=rec, complete=int(ent and rec == 1.0), wrong_asset=int(not ent),
               score=2 if ent and rec == 1.0 else (1 if ent and rec >= .5 else 0))
    return out

def run_config(args):
    plant_name, seed, dials, n, params, tag = args
    p = build_plant(plant_name, seed, delta=int(dials['delta']))
    ix = Index(p); g = build_graph(p, dials['sigma'], seed, rho=dials.get('rho', 0)); res = FuzzyResolver(ix, cutoff=params.get('cutoff', 90))
    res2 = FuzzyResolver(ix, cutoff=params.get('cutoff', 90), v2=True)
    res3 = FuzzyResolver(ix, cutoff=params.get('cutoff', 90), v3=True)
    qs = make_questions(p, n, dials, seed + 17, split='test')
    rows = []
    for q in qs:
        # component ground truth for the reliability model
        edge_ok = 1
        if q['family'] == 'relationship': edge_ok = int(q['gold_tag'] in g.feeds)
        if q['family'] == 'multihop': edge_ok = int(('F-' + q['gold'][2].split('-')[1]) in g.wo_of_failure)
        for name, (fn, kw) in systems(params).items():
            if 'only' in params and name not in params['only']: continue
            t0 = time.perf_counter()
            kw2 = dict(kw); rk = kw2.pop('res_key', 'res')
            r = fn(ix, q['text'], g=g, res={'res': res, 'res2': res2, 'res3': res3}[rk], intent_model=INTENT, **kw2)
            ms = (time.perf_counter() - t0) * 1e3
            rows.append(dict(exp=tag, plant=plant_name, seed=seed, **{k: dials.get(k, 0) for k in BASE}, qid=q['qid'], family=q['family'],
                             noisy=q['noisy'], para=q['para'], realq=q.get('real', False), edge_ok=edge_ok, system=name, ms=ms, top_score=r.get('top_score', np.nan), **score(q, r)))
    return rows

INTENT = None
NSEED = 10                     # test seeds per E1 and E5 configuration (three in the first version)
def init(intent):
    global INTENT; INTENT = intent

def pool_run(jobs, intent):
    with Pool(2, initializer=init, initargs=(intent,)) as pl:
        out = []
        for i, rows in enumerate(pl.imap_unordered(run_config, jobs, chunksize=1)):
            out.extend(rows)
            if i % 20 == 0: print(f'  {i+1}/{len(jobs)}', flush=True)
    return pd.DataFrame(out)

DEV_GRID = [dict(BASE, pi=a, nu=b, alpha=.2, sigma=c) for a in (0, .5, 1) for b in (0, .5, 1) for c in (0, .3)]

def tune(intent):
    """Pick theta and BM25-T tau on Plant A dev seeds only."""
    best = None
    grid = [dict(theta=t, tau=u) for t in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9) for u in (0, 4, 6, 8, 10, 12)]
    jobs = [('A', 2000 + s, d, 120, dict(theta=.6, tau=0), 'dev') for s in range(2) for d in DEV_GRID]
    # theta and tau act on separate systems, so tune each from one pass per value
    res = {}
    for th in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        df = pool_run([(a, b, c, d, dict(theta=th, tau=0, only=['CAR']), e) for a, b, c, d, _, e in jobs], intent)
        res[('theta', th)] = df[df.system == 'CAR'].score.mean()
    for u in (0, 4, 6, 8, 10, 12):
        df = pool_run([(a, b, c, d, dict(theta=.6, tau=u, only=['BM25-T']), e) for a, b, c, d, _, e in jobs], intent)
        res[('tau', u)] = df[df.system == 'BM25-T'].score.mean()
    theta = max((v, k[1]) for k, v in res.items() if k[0] == 'theta')[1]
    tau = max((v, k[1]) for k, v in res.items() if k[0] == 'tau')[1]
    return dict(theta=theta, tau=tau), {f'{k[0]}={k[1]}': round(v, 4) for k, v in res.items()}

if __name__ == '__main__':
    stage = sys.argv[1]
    if stage == 'train':
        intent = train_intent(); pickle.dump(intent, open(f'{OUT}/intent.pkl', 'wb')); print('intent classes', intent.classes)
    intent = pickle.load(open(f'{OUT}/intent.pkl', 'rb'))
    if stage == 'tune':
        params, table = tune(intent); json.dump(dict(params=params, table=table), open(f'{OUT}/params.json', 'w'), indent=1); print(params, table)
    params = json.load(open(f'{OUT}/params.json'))['params'] if os.path.exists(f'{OUT}/params.json') else dict(theta=.6, tau=0)
    if stage == 'dev':      # component rates for the reliability model, both plants
        jobs = [(pl, 2000 + s, d, 120, params, 'dev') for pl in 'AB' for s in range(2) for d in DEV_GRID]
        pool_run(jobs, intent).to_pickle(f'{OUT}/dev.pkl')
    if stage == 'e1':
        jobs = []
        for pl in 'AB':
            for dial, levels in LEVELS.items():
                for lv in levels:
                    for s in range(NSEED):
                        jobs.append((pl, 3000 + s, dict(BASE, **{dial: lv}), 200, params, f'e1:{dial}'))
        pool_run(jobs, intent).to_pickle(f'{OUT}/e1.pkl')
    if stage == 'e5':       # held-out noise family, systems frozen
        jobs = [(pl, 3000 + s, dict(BASE, ocr=lv), 200, params, 'e5:ocr') for pl in 'AB' for lv in [0, .25, .5, .75, 1] for s in range(NSEED)]
        pool_run(jobs, intent).to_pickle(f'{OUT}/e5.pkl')
    if stage == 'e3':
        rng = np.random.default_rng(42); jobs = []
        for pl in 'AB':
            for i in range(30):
                d = dict(pi=float(rng.uniform(0, 1)), nu=float(rng.uniform(0, 1)), alpha=float(rng.uniform(0, .4)),
                         sigma=float(rng.uniform(0, .6)), delta=int(rng.choice([0, 1, 2, 4, 8])), ocr=0.0)
                jobs.append((pl, 4000 + i, d, 200, params, f'e3:{i}'))
        pool_run(jobs, intent).to_pickle(f'{OUT}/e3.pkl')

    if stage == 'cutoff':   # sensitivity of the fuzzy cutoff, dev seeds only (both plants)
        out = []
        for c in (80, 85, 90, 95, 100):
            P = dict(params, cutoff=c, only=['CAR'])
            jobs = [(pl, 2000 + s, d, 120, P, f'cut:{c}') for pl in 'AB' for s in range(2) for d in DEV_GRID]
            df = pool_run(jobs, intent); df['cutoff'] = c; out.append(df)
        pd.concat(out).to_pickle(f'{OUT}/cutoff.pkl')
    if stage == 'e7':       # coupled failures: noise, paraphrase and staleness land on the same assets
        rng = np.random.default_rng(77); jobs = []
        P = dict(params, only=['Hybrid-R', 'CAR', 'BM25', 'Dense+BM25'])
        for pl in 'AB':
            for rho in (0, .25, .5, .75, 1):
                for i in range(10):
                    d = dict(BASE, pi=float(rng.uniform(.2, .8)), nu=float(rng.uniform(.2, .8)), sigma=float(rng.uniform(.1, .5)),
                             alpha=0.1, rho=rho)
                    jobs.append((pl, 6000 + i, d, 200, P, f'e7:{rho}'))
                    jobs.append((pl, 6500 + i, d, 50, P, f'e7cal:{rho}'))     # a separate 50-question sample per config
        pool_run(jobs, intent).to_pickle(f'{OUT}/e7.pkl')
    if stage == 'e8':       # partial degradation: keyboard typos, a second held-out family (systems frozen)
        P = dict(params, only=['Hybrid-R', 'CAR', 'BM25', 'Dense+BM25'])
        jobs = [(pl, 3000 + s, dict(BASE, typo=lv), 200, P, 'e8:typo') for pl in 'AB' for lv in [0, .25, .5, .75, 1] for s in range(NSEED)]
        jobs += [(pl, 7000 + k, dict(BASE, typo=1.0), 100, P, 'e8cal') for pl in 'AB' for k in range(20)]
        jobs += [(pl, 7500 + k, dict(BASE, ocr=1.0), 100, P, 'e6cal') for pl in 'AB' for k in range(20)]
        pool_run(jobs, intent).to_pickle(f'{OUT}/e8.pkl')

    if stage == 'e8v2':     # corrected span rule, fresh seeds: typo sweep, calibration pools, designed-dial check
        P = dict(params, only=['CAR', 'CAR-v2'])
        jobs = [(pl, 8000 + s, dict(BASE, typo=lv), 200, P, 'e8v2:typo') for pl in 'AB' for lv in [0, .25, .5, .75, 1] for s in range(NSEED)]
        jobs += [(pl, 8500 + k, dict(BASE, typo=1.0), 100, P, 'e8v2cal') for pl in 'AB' for k in range(20)]
        rng = np.random.default_rng(42)
        for pl in 'AB':
            for i in range(30):
                d = dict(BASE, pi=float(rng.uniform(0, 1)), nu=float(rng.uniform(0, 1)), alpha=float(rng.uniform(0, .4)),
                         sigma=float(rng.uniform(0, .6)), delta=int(rng.choice([0, 1, 2, 4, 8])))
                jobs.append((pl, 4000 + i, d, 200, P, f'e3v2:{i}'))
        jobs += [(pl, 3000 + s, dict(BASE, ocr=lv), 200, P, 'e5v2:ocr') for pl in 'AB' for lv in [0, .5, 1] for s in range(NSEED)]
        pool_run(jobs, intent).to_pickle(f'{OUT}/e8v2.pkl')

    if stage == 'e9':       # held-out real maintenance-text noise (MaintNorm), all systems frozen, fresh seeds
        S = ['BM25', 'CharTF', 'Dense+BM25', 'BM25-T', 'Hybrid-R', 'CAR', 'CAR-v2', 'CAR-v3']
        P = dict(params, only=S)
        jobs = [(pl, 9000 + s, dict(BASE, real=lv), 200, P, 'e9:real') for pl in 'AB' for lv in [0, .25, .5, .75, 1] for s in range(NSEED)]
        jobs += [(pl, 9500 + k, dict(BASE, real=1.0), 100, P, 'e9cal') for pl in 'AB' for k in range(20)]
        pool_run(jobs, intent).to_pickle(f'{OUT}/e9.pkl')
    if stage == 'v3chk':    # CAR-v3 (OCR normalization) on fresh OCR and typo seeds, the designed-dial configurations, and an OCR pool
        P = dict(params, only=['CAR', 'CAR-v2', 'CAR-v3'])
        jobs = [(pl, 9200 + s, dict(BASE, ocr=lv), 200, P, 'v3:ocr') for pl in 'AB' for lv in [0, .25, .5, .75, 1] for s in range(NSEED)]
        jobs += [(pl, 9300 + s, dict(BASE, typo=lv), 200, P, 'v3:typo') for pl in 'AB' for lv in [0, .5, 1] for s in range(5)]
        jobs += [(pl, 9700 + k, dict(BASE, ocr=1.0), 100, P, 'v3ocrcal') for pl in 'AB' for k in range(20)]
        rng = np.random.default_rng(42)
        for pl in 'AB':
            for i in range(30):
                d = dict(BASE, pi=float(rng.uniform(0, 1)), nu=float(rng.uniform(0, 1)), alpha=float(rng.uniform(0, .4)),
                         sigma=float(rng.uniform(0, .6)), delta=int(rng.choice([0, 1, 2, 4, 8])))
                jobs.append((pl, 4000 + i, d, 200, P, f'v3e3:{i}'))
        pool_run(jobs, intent).to_pickle(f'{OUT}/v3chk.pkl')
    if stage == 'rc':       # risk-coverage: BM25-T scores on the E3 configurations; CAR-v3 fuzzy cutoffs on held-out noise
        rng = np.random.default_rng(42); jobs = []
        for pl in 'AB':
            for i in range(30):
                d = dict(BASE, pi=float(rng.uniform(0, 1)), nu=float(rng.uniform(0, 1)), alpha=float(rng.uniform(0, .4)),
                         sigma=float(rng.uniform(0, .6)), delta=int(rng.choice([0, 1, 2, 4, 8])))
                jobs.append((pl, 4000 + i, d, 200, dict(params, only=['BM25-T'], tau=0), f'rc:e3:{i}'))
        for c in (70, 80, 85, 90, 95, 100):
            for pl in 'AB':
                for s in range(3):
                    for fam, d in [('ocr', dict(BASE, ocr=.5)), ('typo', dict(BASE, typo=.5)), ('real', dict(BASE, real=.5))]:
                        jobs.append((pl, 9800 + s, d, 200, dict(params, cutoff=c, only=['CAR-v3']), f'rc:cut:{c}:{fam}'))
        pool_run(jobs, intent).to_pickle(f'{OUT}/rc.pkl')
