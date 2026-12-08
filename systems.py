"""Retrieval systems: lexical baselines, the first study's rule hybrid, and the confidence-aware router (CAR)."""
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from sklearn.pipeline import make_pipeline, make_union
from sklearn.linear_model import LogisticRegression
from rank_bm25 import BM25Okapi
from rapidfuzz import process, fuzz
from plantgen import MODES, CLASS_WORD

K = 5
INTENTS = ['direct', 'entity', 'relationship', 'multihop']
FID = re.compile(r'\bF-\d{3}\b')


_DENSE = None
def dense_model():
    """WordLlama l2_supercat (256-d), a pretrained general-purpose text embedding; loaded once per process, offline."""
    global _DENSE
    if _DENSE is None:
        from wordllama import WordLlama
        _DENSE = WordLlama.load(disable_download=True)
    return _DENSE


class Index:
    """Per-plant corpus indexes shared by all systems."""
    def __init__(self, plant):
        self.p = plant
        self.chunks = plant.chunks
        self.ids = [c['eid'] for c in self.chunks]
        self.tag_of = np.array([c['tag'] for c in self.chunks])
        texts = [c['text'] for c in self.chunks]
        self.tf = TfidfVectorizer(ngram_range=(1, 2), stop_words='english'); self.X = self.tf.fit_transform(texts)
        self.ch = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5)); self.Xc = self.ch.fit_transform(texts)
        self.uni = TfidfVectorizer(stop_words='english').build_analyzer()
        self.bm = BM25Okapi([self.uni(t) for t in texts])
        self.eq = {e['tag']: e for e in plant.equipment}
        self.by_tag = {}
        for i, c in enumerate(self.chunks): self.by_tag.setdefault(c['tag'], []).append(i)
        self.fail_by_id = {f['fid']: f for f in plant.failures}
        self.corr_wo_of = {w['fid']: w['eid'] for w in plant.work_orders if w['kind'] == 'Corrective'}  # CMMS source table
        self.E = None                                   # dense chunk embeddings, built on first use

    def dense(self, q):
        if self.E is None:
            self.E = dense_model().embed([c['text'] for c in self.chunks], norm=True)
        v = dense_model().embed([q], norm=True)[0]
        return self.E @ v

    def tfidf(self, q): return linear_kernel(self.tf.transform([q]), self.X).ravel()
    def char(self, q): return linear_kernel(self.ch.transform([q]), self.Xc).ravel()
    def bm25(self, q): return np.asarray(self.bm.get_scores(self.uni(q)))

    def top(self, sims, k=K, restrict=None):
        s = sims.copy()
        if restrict is not None:
            s[self.tag_of != restrict] = -1e9
        o = np.argsort(-s, kind='stable')[:k]
        return [self.ids[i] for i in o if s[i] > -1e9], (self.chunks[o[0]]['tag'] if len(o) else None), float(s[o[0]]) if len(o) else 0.0


def answer(tag, ids, status='answered', **kw):
    d = dict(tag=tag, ids=ids, status=status); d.update(kw); return d


# ---------------------------------------------------------------- lexical baselines
def sys_tfidf(ix, q, **_):
    ids, t, _s = ix.top(ix.tfidf(q)); return answer(t, ids)
def sys_bm25(ix, q, **_):
    ids, t, _s = ix.top(ix.bm25(q)); return answer(t, ids)
def sys_char(ix, q, **_):
    ids, t, _s = ix.top(ix.char(q)); return answer(t, ids)
def sys_dense(ix, q, **_):
    ids, t, _s = ix.top(ix.dense(q)); return answer(t, ids)
def sys_dense_hybrid(ix, q, k_rrf=60, **_):
    """BM25 and dense rankings fused by reciprocal rank fusion, the usual 'hybrid search' in production RAG."""
    sc = np.zeros(len(ix.ids))
    for sims in (ix.bm25(q), ix.dense(q)):
        r = np.empty(len(sims)); r[np.argsort(-sims, kind='stable')] = np.arange(len(sims))
        sc += 1.0 / (k_rrf + r + 1)
    ids, t, _s = ix.top(sc); return answer(t, ids)
def sys_bm25_t(ix, q, tau=0.0, **_):
    ids, t, s = ix.top(ix.bm25(q))
    return answer(None, [], 'abstained', top_score=s) if s < tau else answer(t, ids, top_score=s)


# ---------------------------------------------------------------- rule resolver and rule intent (first study)
def _tok(t, ql): return re.search(r'(?<![a-z0-9])' + re.escape(t.lower()) + r'(?![a-z0-9])', ql) is not None

def rule_resolve(ix, q):
    ql = q.lower(); scored = []
    for e in ix.p.equipment:
        base = [e['tag'][:-1]] if e['suffix'] else []
        toks = [e['tag']] + e['aliases'] + base
        if not any(_tok(t, ql) for t in toks): continue
        sc = 4 * _tok(e['tag'], ql) + 2 * (e['system'].lower() in ql) + 2 * _tok(e['role'], ql) + sum(_tok(a, ql) for a in e['aliases'])
        scored.append((sc, e['tag']))
    if not scored: return None, 'unresolved', []
    scored.sort(key=lambda x: (-x[0], x[1]))
    st = 'ambiguous' if len(scored) > 1 and scored[0][0] == scored[1][0] else 'resolved'
    return scored[0][1], st, [t for s, t in scored if s == scored[0][0]]

def rule_intent(q):
    ql = q.lower()
    if 'exceed' in ql and 'limit' in ql: return 'multihop', 1.0
    if 'fed by' in ql or 'feeds' in ql: return 'relationship', 1.0
    if FID.search(q): return 'direct', 1.0
    return 'entity', 1.0


# ---------------------------------------------------------------- typed paths over the graph store
def typed_path(ix, g, q, tag, intent, repair=False):
    """Return (evidence ids, source lookups used, path_complete flag)."""
    ql, ids, lookups = q.lower(), [], 0
    if intent == 'direct':
        m = FID.search(q); f = ix.fail_by_id.get(m.group(0)) if m else None
        if f and f['tag'] == tag: ids = [f['eid']]
    elif intent == 'entity':
        ids = [f'ASSET-{tag}']
    elif intent == 'relationship':
        ids = [f'ASSET-{tag}']
        if tag in g.feeds: ids.append(f'ASSET-{g.feeds[tag]}')
        elif repair:
            lookups += 1; ids.append(f'ASSET-{ix.p.feeds[tag]}')        # authoritative asset register lookup
    else:
        ss = g.sensors_of.get(tag, [])
        s = next((x for x in ss if x['kind'].lower() in ql), ss[0] if ss else None)
        if s: ids += [f'SENSOR-{s["sid"]}', ix.p.peaks[s['sid']]['eid']]
        mode = next((m for m in MODES if m.lower() in ql), None)
        f = next((x for x in g.failures_of.get(tag, []) if x['mode'] == mode), None)
        if f:
            ids.append(f['eid'])
            if f['fid'] in g.wo_of_failure: ids.append(g.wo_of_failure[f['fid']])
            elif repair:
                lookups += 1; ids.append(ix.corr_wo_of[f['fid']])        # authoritative CMMS lookup by notification
    return ids, lookups

def fill(ix, q, tag, ids, how='order'):
    if len(ids) >= K: return ids[:K]
    if how == 'bm25':
        extra, _, _ = ix.top(ix.bm25(q), k=K + len(ids), restrict=tag)
    else:
        extra = [ix.ids[i] for i in ix.by_tag.get(tag, [])]
    for e in extra:
        if len(ids) >= K: break
        if e not in ids: ids.append(e)
    return ids


def sys_ef(ix, q, **_):
    tag, st, _c = rule_resolve(ix, q)
    if tag is None: return sys_tfidf(ix, q)
    ids, _, _ = ix.top(ix.tfidf(q), restrict=tag); return answer(tag, ids)

def sys_hybrid_rule(ix, q, g=None, **_):
    tag, st, _c = rule_resolve(ix, q)
    if st == 'ambiguous': return answer(None, [], 'abstained', res_status=st)
    if tag is None:
        r = sys_tfidf(ix, q); r.update(res_status='unresolved', fallback=True); return r
    it, _p = rule_intent(q)
    ids, lk = typed_path(ix, g, q, tag, it)
    return answer(tag, fill(ix, q, tag, ids), res_status=st, intent=it, lookups=lk)


# ---------------------------------------------------------------- CAR: fuzzy resolver
SEP = r'(?:\s*[-_.]\s*|\s)'
CLASS_NAMES = {'pump', 'heatexchanger', 'vessel', 'controlvalve'}
TOKEN = re.compile(r'[A-Za-z0-9]+')

def norm(s): return re.sub(r'[^A-Za-z0-9]', '', s).upper()

OCR_MAP = {'O': '0', 'o': '0', 'Q': '0', 'D': '0', 'l': '1', 'I': '1', 'i': '1', '|': '1', 'S': '5', 's': '5', 'Z': '2', 'z': '2', 'B': '8', 'G': '6', 'g': '9'}
DIGITISH = re.compile(r'[A-Za-z0-9|]+')

def ocr_normalize(q):
    """CAR-v3 (added after the OCR results, before any real-noise data was seen): inside a token that already holds a
    digit, read characters that OCR confuses with digits as those digits. A final A or B that follows a run of three or
    more digits is a duty/standby suffix and is kept."""
    def fix(m):
        t = m.group(0)
        if not any(c.isdigit() for c in t): return t
        if len(t) >= 4 and t[-1] in 'ABab':
            head = ''.join(OCR_MAP.get(c, c) for c in t[:-1])
            run = len(head) - len(head.rstrip('0123456789'))
            if run >= 3: return head + t[-1]
        return ''.join(OCR_MAP.get(c, c) for c in t)
    return DIGITISH.sub(fix, q)


class FuzzyResolver:
    def __init__(self, ix, cutoff=90, v2=False, v3=False):
        self.ix, self.cutoff, self.v2, self.v3 = ix, cutoff, v2 or v3, v3
        self.keys = {}
        def add(k, tag, kind):
            self.keys.setdefault(norm(k), {}).setdefault(tag, kind)
        for e in ix.p.equipment:
            add(e['tag'], e['tag'], 'full')
            for a in e['aliases']: add(a, e['tag'], 'alias')
            add(e['local'], e['tag'], 'alias')
            if e['suffix']:
                add(e['tag'][:-1], e['tag'], 'base'); add(e['local'][:-1], e['tag'], 'base')
            parts = e['tag'].split('-')
            short = (parts[:-2] + [parts[-1]]) if len(parts) == 3 else [parts[-1]]
            add('-'.join(short), e['tag'], 'short')
        # a short form is only a key if it names one asset (mirrors how people drop prefixes)
        for k in [k for k, v in self.keys.items() if all(kind == 'short' for kind in v.values()) and len(v) > 1]:
            del self.keys[k]
        self.key_list = list(self.keys)

    def spans(self, q):
        toks = [(m.group(0), m.start(), m.end()) for m in TOKEN.finditer(q)]
        out, i = [], 0
        while i < len(toks):
            if not any(ch.isdigit() for ch in toks[i][0]) and not (len(toks[i][0]) <= 2 and i + 1 < len(toks) and any(c.isdigit() for c in toks[i + 1][0])):
                i += 1; continue
            j = i
            while j + 1 < len(toks) and re.fullmatch(SEP + r'?', q[toks[j][2]:toks[j + 1][1]]) is not None and \
                    (any(c.isdigit() for c in toks[j + 1][0]) or len(toks[j + 1][0]) <= 2):
                j += 1
            a = i
            if a > 0 and toks[a - 1][0].lower() in CLASS_NAMES and q[toks[a - 1][2]:toks[a][1]] == ' ':
                a -= 1                                    # class-word aliases such as "HeatExchanger 203"
            out.append(toks[a:j + 1]); i = j + 1
        return out

    def candidates(self, q):
        cands = {}
        for span in self.spans(q):
            best = None
            for a in range(len(span)):
                for b in range(len(span), a, -1):
                    sub = span[a:b]; key = norm(''.join(t[0] for t in sub))
                    rest = span[:a] + span[b:]
                    if any(any(c.isdigit() for c in t[0]) for t in rest): continue   # leftover identifier parts
                    if key in self.keys and (best is None or len(key) > len(best[0])):
                        best = (key, self.keys[key])
            if best is None:
                # v1 compared the whole span; a short word swept into the span ("by", "in") then sank the score.
                # v2 (added after the typo test, evaluated on fresh seeds) also tries the span with leading and
                # trailing digit-free tokens removed, and keeps the best match.
                trials = [span]
                if self.v2:
                    a, b = 0, len(span)
                    while a < b and not any(c.isdigit() for c in span[a][0]): a += 1
                    while b > a and not any(c.isdigit() for c in span[b - 1][0]): b -= 1
                    for a2 in range(0, a + 1):
                        trials.append(span[a2:b])
                m = None
                for sp in trials:
                    whole = norm(''.join(t[0] for t in sp))
                    if len(whole) >= 4:
                        mm = process.extractOne(whole, self.key_list, scorer=fuzz.ratio, score_cutoff=self.cutoff)
                        if mm and (m is None or mm[1] > m[1]): m = mm
                if m: best = (m[0], self.keys[m[0]])
            if best:
                for tag, kind in best[1].items(): cands[tag] = kind
        return cands

    def resolve(self, q):
        if self.v3: q = ocr_normalize(q)
        cands = self.candidates(q)
        if not cands: return None, 'unresolved', []
        ql = q.lower(); scored = []
        for tag, kind in cands.items():
            e = self.ix.eq[tag]
            sc = {'full': 4, 'alias': 1, 'base': 0, 'short': 3}[kind]
            sc += 2 * (e['system'].lower() in ql) + 2 * _tok(e['role'], ql) + 2 * (e['unit_name'].lower() in ql) + (CLASS_WORD[e['cls']] in ql)
            scored.append((sc, tag))
        scored.sort(key=lambda x: (-x[0], x[1]))
        if len(scored) > 1 and scored[0][0] == scored[1][0]:
            return scored[0][1], 'ambiguous', [t for s, t in scored if s == scored[0][0]]
        return scored[0][1], 'resolved', [scored[0][1]]


# ---------------------------------------------------------------- CAR: learned intent classifier
def mask(q): return FID.sub(' FID ', re.sub(r'\b(?=\S*\d)\S+', ' NUM ', q))

class IntentModel:
    def __init__(self, questions):
        X = [mask(q['text']) for q in questions]; y = [q['family'] for q in questions]
        self.m = make_pipeline(make_union(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                                          TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), sublinear_tf=True)),
                               LogisticRegression(C=10, max_iter=3000))
        self.m.fit(X, y); self.classes = list(self.m.classes_)
    def predict(self, q):
        if FID.search(q): return 'direct', 1.0, None
        p = self.m.predict_proba([mask(q)])[0]; o = np.argsort(-p)
        return self.classes[o[0]], float(p[o[0]]), self.classes[o[1]]


def sys_car(ix, q, g=None, res=None, intent_model=None, theta=0.6, fuzzy=True, learned=True, abstain=True, repair=True, **_):
    tag, st, cands = (res.resolve(q) if fuzzy else rule_resolve(ix, q))
    if st == 'ambiguous' and abstain: return answer(None, [], 'abstained', res_status=st, candidates=cands)
    if tag is None:
        if abstain: return answer(None, [], 'abstained', res_status='unresolved')
        r = sys_bm25(ix, q); r.update(res_status='unresolved', fallback=True); return r
    it, p, second = intent_model.predict(q) if learned else (*rule_intent(q), None)
    ids, lk = typed_path(ix, g, q, tag, it, repair=repair)
    if learned and p < theta and second is not None:
        ids2, lk2 = typed_path(ix, g, q, tag, second, repair=repair); lk += lk2
        ids += [i for i in ids2 if i not in ids]
    return answer(tag, fill(ix, q, tag, ids, how='bm25'), res_status=st, intent=it, intent_p=p, lookups=lk)
