"""Synthetic plants and question sets with difficulty dials.

Plant A: one crude unit, dash tags (P-101A).
Plant B: crude unit 100 and hydrotreater unit 200, ISA-style tags (100-P-101A). Local tags repeat across units.

Dials (all in [0, 1] except delta):
  pi    paraphrase rate for relationship and multi-hop questions (held-out templates)
  nu    tag-noise rate for asset mentions
  alpha share of questions that are ambiguous or name a nonexistent asset (gold: abstain)
  sigma share of feeds and hasWorkOrder edges missing from the graph store
  delta preventive work orders per failure that reuse the corrective wording
"""
from dataclasses import dataclass, field
import re
import numpy as np

CLASSES = [('Pump', 'P', 10), ('HeatExchanger', 'E', 10), ('Vessel', 'V', 8), ('ControlValve', 'CV', 12)]
CLASS_WORD = {'Pump': 'pump', 'HeatExchanger': 'exchanger', 'Vessel': 'vessel', 'ControlValve': 'valve'}
UNITS = {
    'A': [('100', 'Crude Distillation', ['Crude Feed', 'Preheat Train', 'Desalter', 'Furnace', 'Atmospheric Distillation'])],
    'B': [('100', 'Crude Distillation', ['Crude Feed', 'Preheat Train', 'Desalter', 'Furnace', 'Atmospheric Distillation']),
          ('200', 'Hydrotreater', ['Feed Surge', 'Reactor Charge', 'Reactor Loop', 'High-Pressure Separator', 'Product Stripper'])],
}
POOLS = {
    'Pump': ['Bearing degradation', 'Mechanical seal leakage', 'High vibration', 'Overheating'],
    'HeatExchanger': ['Fouling', 'Tube leakage', 'High outlet temperature'],
    'Vessel': ['Internal corrosion', 'Nozzle plugging', 'External leakage'],
    'ControlValve': ['Valve stiction', 'Seat leakage', 'Actuator failure']}
ACTION = {'Bearing degradation': 'Replace bearing', 'Mechanical seal leakage': 'Replace mechanical seal',
          'High vibration': 'Check alignment and balance', 'Overheating': 'Inspect lubrication',
          'Fouling': 'Clean tube bundle', 'Tube leakage': 'Plug leaking tubes', 'High outlet temperature': 'Check cooling-water flow',
          'Internal corrosion': 'Inspect and repair lining', 'Nozzle plugging': 'Clear instrument nozzle',
          'External leakage': 'Repair flange leak', 'Valve stiction': 'Repack and stroke-test valve',
          'Seat leakage': 'Lap valve seat', 'Actuator failure': 'Replace actuator diaphragm'}
MODES = list(ACTION)

# ---------------------------------------------------------------- templates
# Canonical forms are known to every system designer. Paraphrase pools are split: TRAIN pools may be
# used to train a classifier; TEST pools are only ever used to generate test questions.
CANON = {
    'direct': 'What failure mode was recorded for {tag} in event {fid}?',
    'entity_role': 'In {system}, which {role} {cw} is meant by {mention}?',
    'entity_alias': 'Which asset is referred to by {mention} in {system}?',
    'relationship': 'Which equipment is directly fed by {tag}?',
    'multihop': 'Did {st} on {tag} exceed its limit, and what maintenance evidence is linked to its {mode}?',
}
TRAIN_PARA = {
    'direct': ['Which failure mode does event {fid} on {tag} record?', 'For {tag}, what was logged in failure event {fid}?'],
    'entity': ['{mention} in {system}: which asset is it?', 'Resolve {mention} within {system}.'],
    'relationship': ['What is downstream of {tag}?', 'Which asset receives flow from {tag}?', 'Where does the outlet of {tag} go?',
                     'Name the equipment that {tag} feeds into.', '{tag} sends product to which asset?'],
    'multihop': ['Was {st} on {tag} above its high limit, and which work order addressed the {mode}?',
                 'Check whether {tag} breached its {st} limit and find the repair for its {mode}.',
                 'For the {mode} on {tag}, show the {st} peak and the corrective order.',
                 'Did {tag} go over its {st} limit, and what job fixed the {mode}?'],
}
TEST_PARA = {
    'relationship': ['What sits immediately downstream of {tag}?', 'Where does {tag} send its flow?',
                     'Name the asset that receives product from {tag}.', 'Which unit is next in line after {tag}?',
                     'What does {tag} discharge into?', "Identify the equipment that takes {tag}'s output."],
    'multihop': ['Was {tag} running beyond its {st} alarm threshold, and which repair addressed its {mode}?',
                 'Show the sensor reading, failure record, and repair order behind the {mode} on {tag}.',
                 'Trace the {mode} on {tag} from {st} data to the corrective job.',
                 'Link the {st} peak on {tag} to its {mode} and the order that fixed it.',
                 'What evidence connects the {st} excursion on {tag} with the work done for its {mode}?'],
}
AMBIG_T = ['What maintenance history exists for {m}?', 'Summarize recent failures on {m}.',
           'What failure was most recently recorded on {m}?', 'Which work orders were raised for {m}?']


@dataclass
class Plant:
    name: str
    equipment: list
    sensors: list
    peaks: dict
    failures: list
    work_orders: list
    documents: list
    feeds: dict
    chunks: list = field(default_factory=list)


def tag_parts(e):
    return ([e['unit']] if e['plant'] == 'B' else []) + [e['prefix'], f"{e['num']}{e['suffix']}"]


def full_tag(e):
    return '-'.join(tag_parts(e))


def build_plant(name, seed, delta=2):
    rng = np.random.default_rng(seed)
    eq = []
    for unit, uname, systems in UNITS[name]:
        n = 0
        for typ, pfx, cnt in CLASSES:
            for i in range(cnt):
                num = 100 + i // 2 + 1 if typ == 'Pump' else 200 + i + 1
                suf = ('A' if i % 2 == 0 else 'B') if typ == 'Pump' else ''
                system = systems[(i // 2) % 5] if typ == 'Pump' else systems[n % 5]
                role = 'duty' if suf == 'A' else ('standby' if suf == 'B' else 'service')
                e = dict(plant=name, unit=unit, unit_name=uname, prefix=pfx, num=num, suffix=suf, cls=typ,
                         system=system, role=role)
                e['tag'] = full_tag(e)
                local = f'{pfx}-{num}{suf}'
                al = [e['tag'].replace('-', ''), f'{typ} {"-".join([unit] if name == "B" else [])}{"-" if name == "B" else ""}{num}{suf}'.replace(' -', ' '),
                      e['tag'].replace('-', ' ')]
                if name == 'B':
                    al.append(local)              # local tag: ambiguous across units without context
                e['aliases'] = list(dict.fromkeys(al))
                e['local'] = local
                eq.append(e); n += 1
    tags = [e['tag'] for e in eq]
    feeds = {}
    for unit, _, _ in UNITS[name]:
        u = [e for e in eq if e['unit'] == unit]
        for i, e in enumerate(u):
            feeds[e['tag']] = u[(i + 1) % len(u)]['tag']

    sensors = []
    for e in eq:
        kinds = ['Vibration', 'Temperature'] if e['cls'] == 'Pump' else ['Temperature']
        for k in kinds:
            lim = 7.1 if k == 'Vibration' else (180.0 if e['cls'] == 'HeatExchanger' else 120.0)
            sensors.append(dict(sid=f'S-{len(sensors)+1:03d}', tag=e['tag'], kind=k, unit='mm/s' if k == 'Vibration' else 'C', limit=lim))
    peaks = {}
    for s in sensors:
        if s['kind'] == 'Vibration':
            v = max(0.5, rng.normal(4.5, 1.1, 200).max()); v = max(v, rng.uniform(7.5, 11.0)) if rng.random() < .5 else v
        else:
            base = 150 if s['limit'] > 150 else 88
            v = rng.normal(base, 12, 200).max()
        peaks[s['sid']] = dict(eid=f'HIST-{s["sid"][2:]}', value=round(float(v), 2), time=f'2026-{rng.integers(1, 13):02d}-{rng.integers(1, 28):02d}T{rng.integers(0, 24):02d}:00')

    failures, wos, docs = [], [], []
    for j, e in enumerate(eq):
        pool = POOLS[e['cls']]
        for k in range(3):
            mode = pool[(j + k) % len(pool)]
            fid = f'F-{len(failures)+1:03d}'
            day = int(rng.integers(5, 300))
            failures.append(dict(fid=fid, eid=f'REL-{fid[2:]}', tag=e['tag'], mode=mode, day=day))
            wos.append(dict(wid=f'WO-{len(wos)+1:04d}', tag=e['tag'], mode=mode, kind='Corrective', fid=fid, day=day + int(rng.integers(1, 5))))
            for _ in range(delta):
                wos.append(dict(wid=f'WO-{len(wos)+1:04d}', tag=e['tag'], mode=mode, kind='Preventive', fid='', day=int(rng.integers(1, 360))))
        for dt in ['Datasheet', 'Maintenance procedure']:
            docs.append(dict(did=f'DOC-{len(docs)+1:03d}', tag=e['tag'], dtype=dt))
    for w in wos:
        w['eid'] = f'CMMS-{w["wid"][3:]}'
    p = Plant(name, eq, sensors, peaks, failures, wos, docs, feeds)
    p.chunks = make_chunks(p)
    return p


def make_chunks(p):
    ch = []
    for e in p.equipment:
        unit_txt = f' (unit {e["unit"]}, {e["unit_name"]})' if p.name == 'B' else ''
        ch.append(dict(eid=f'ASSET-{e["tag"]}', tag=e['tag'], src='EAM',
                       text=f'{e["cls"]} {e["tag"]} is {e["role"]} equipment in {e["system"]}{unit_txt}. Aliases are {", ".join(e["aliases"])}. It feeds {p.feeds[e["tag"]]}.'))
    for s in p.sensors:
        ch.append(dict(eid=f'SENSOR-{s["sid"]}', tag=s['tag'], src='HIST', text=f'{s["kind"]} sensor {s["sid"]} monitors {s["tag"]}; high operating limit is {s["limit"]} {s["unit"]}.'))
        pk = p.peaks[s['sid']]
        ch.append(dict(eid=pk['eid'], tag=s['tag'], src='HIST', text=f'Peak {s["kind"].lower()} reading for {s["tag"]} from {s["sid"]}: {pk["value"]} {s["unit"]} at {pk["time"]}.'))
    for f in p.failures:
        ch.append(dict(eid=f['eid'], tag=f['tag'], src='REL', text=f'Failure event {f["fid"]}: {f["tag"]} experienced {f["mode"]} on day {f["day"]}.'))
    for w in p.work_orders:
        ref = f', raised for failure event {w["fid"]}' if w['fid'] else ''
        ch.append(dict(eid=w['eid'], tag=w['tag'], src='CMMS', text=f'{w["kind"]} work order {w["wid"]} for {w["tag"]}: {ACTION[w["mode"]]} ({w["mode"]}){ref}.'))
    for d in p.documents:
        ch.append(dict(eid=d['did'], tag=d['tag'], src='EDMS', text=f'{d["dtype"]} for {d["tag"]}.'))
    return ch


@dataclass
class Graph:
    feeds: dict
    wo_of_failure: dict
    sensors_of: dict
    failures_of: dict


def asset_latent(p, seed):
    """Per-asset 'neglect' score used only when failures are coupled (rho > 0)."""
    rng = np.random.default_rng(seed + 31337)
    return {e['tag']: float(rng.random()) for e in p.equipment}


def build_graph(p, sigma, seed, rho=0.0):
    """Graph store with a share sigma of feeds and hasWorkOrder edges missing (source records unchanged).
    With rho > 0, each edge's draw is replaced, with probability rho, by its asset's latent score, so missing
    edges concentrate on the same assets whose questions also carry noisy tags and paraphrase."""
    rng = np.random.default_rng(seed + 7919)
    lat, rng2 = (asset_latent(p, seed), np.random.default_rng(seed + 4241)) if rho else (None, None)
    def draw(tag):
        x = rng.random()
        return lat[tag] if rho and rng2.random() < rho else x
    feeds = {a: b for a, b in p.feeds.items() if draw(a) >= sigma}
    corr = {w['fid']: w['eid'] for w in p.work_orders if w['kind'] == 'Corrective'}
    tag_of_f = {f['fid']: f['tag'] for f in p.failures}
    wo = {f: w for f, w in corr.items() if draw(tag_of_f[f]) >= sigma}
    so, fo = {}, {}
    for s in p.sensors: so.setdefault(s['tag'], []).append(s)
    for f in p.failures: fo.setdefault(f['tag'], []).append(f)
    return Graph(feeds, wo, so, fo)


# ---------------------------------------------------------------- mentions and noise
def noisy_mention(e, p, rng):
    parts = tag_parts(e)
    # drop the class prefix only when the shortened form still names exactly one asset
    if rng.random() < 0.25:
        short = parts[:-2] + [parts[-1]] if len(parts) == 3 else [parts[-1]]
        key = ''.join(short).upper()
        if sum(''.join((tag_parts(x)[:-2] + [tag_parts(x)[-1]]) if len(tag_parts(x)) == 3 else [tag_parts(x)[-1]]).upper() == key for x in p.equipment) == 1:
            parts = short
    seps = ['', ' ', '_', '.', '-', ' - ']
    out = parts[0]
    for part in parts[1:]:
        out += seps[int(rng.integers(0, len(seps)))] + part
    if rng.random() < 0.5:
        out = out.lower()
    if out.replace('-', '') == full_tag(e).replace('-', '') and '-' in out and out.upper() == full_tag(e):
        out = out.replace('-', '_', 1)  # guarantee the mention differs from the clean tag
    return out


OCR = {'0': 'O', '1': 'l', '5': 'S', '8': 'B', '2': 'Z'}

def ocr_mention(tag, rng):
    """Held-out noise family (not used when designing any resolver): character confusions from scanned records."""
    chars = list(tag); idx = [i for i, c in enumerate(chars) if c in OCR]
    pick = [i for i in idx if rng.random() < .5] or [idx[int(rng.integers(0, len(idx)))]]
    for i in pick: chars[i] = OCR[chars[i]]
    return ''.join(chars)


_REAL = None
def real_variants():
    global _REAL
    if _REAL is None:
        import json, os
        _REAL = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'realnoise', 'variants.json')))
    return _REAL

WORD = re.compile(r"[A-Za-z]+")

def real_noise(text, tag, rng):
    """Third held-out family (E9), learned from real maintenance short texts (MaintNorm training split, MIT licence):
    each word is replaced by one of its observed raw spellings with the corpus rate for that word (e.g. temperature ->
    temp, bearing -> brg, and -> &), the asset tag is written in the corpus identifier style (no separators), and the
    whole text takes one of the corpus casing styles (upper, lower, mixed) in proportion."""
    V = real_variants(); W = V['words']
    st = rng.random(); style = 'upper' if st < V['styles']['upper'] else ('lower' if st < V['styles']['upper'] + V['styles']['lower'] else 'mixed')
    def sub_words(s):
        def f(m):
            w = m.group(0); k = w.lower()
            if k in W and rng.random() < W[k]['p_variant']:
                vs = list(W[k]['variants']); ps = np.array([W[k]['variants'][v] for v in vs]); ps = ps / ps.sum()
                return vs[int(rng.choice(len(vs), p=ps))]
            return w
        return WORD.sub(f, s)
    sep_free = re.sub(r'[-_. ]', '', tag) if rng.random() >= V['id_style']['has_sep'] else tag
    if rng.random() < V['id_style']['lower']: sep_free = sep_free.lower()
    parts = text.split(tag) if tag and tag in text else [text]
    out = sep_free.join(sub_words(x) for x in parts) if len(parts) > 1 else sub_words(text)
    if style == 'upper': out = out.upper()
    elif style == 'lower': out = out.lower()
    return out


KEY_NEIGHBOR = {'0': '9', '1': '2', '2': '3', '3': '2', '4': '5', '5': '4', '6': '5', '7': '8', '8': '7', '9': '8'}

def typo_mention(tag, rng):
    """Second held-out noise family (added after review, resolver frozen): one keyboard transcription error.
    Kinds: delete a character, double a character, swap two adjacent characters, or hit a neighbouring digit."""
    chars = list(tag)
    alnum = [i for i, c in enumerate(chars) if c.isalnum()]
    digits = [i for i, c in enumerate(chars) if c.isdigit()]
    kind = ['delete', 'double', 'swap', 'neighbor'][int(rng.integers(0, 4))]
    for _ in range(20):
        if kind == 'delete':
            i = alnum[int(rng.integers(0, len(alnum)))]; out = chars[:i] + chars[i + 1:]
        elif kind == 'double':
            i = alnum[int(rng.integers(0, len(alnum)))]; out = chars[:i + 1] + chars[i:]
        elif kind == 'swap':
            pairs = [i for i in alnum if i + 1 < len(chars) and chars[i + 1].isalnum() and chars[i] != chars[i + 1]]
            i = pairs[int(rng.integers(0, len(pairs)))]; out = chars[:]; out[i], out[i + 1] = out[i + 1], out[i]
        else:
            i = digits[int(rng.integers(0, len(digits)))]; out = chars[:]; out[i] = KEY_NEIGHBOR[out[i]]
        if ''.join(out) != tag: return ''.join(out)
    return ''.join(out)


def ambiguous_mention(p, rng):
    """Underspecified tag: pump base tag (Plant A) or a local tag without its unit (Plant B)."""
    if p.name == 'A':
        e = [x for x in p.equipment if x['cls'] == 'Pump'][int(rng.integers(0, 10))]
        return f'{e["prefix"]}-{e["num"]}'
    e = p.equipment[int(rng.integers(0, 40))]
    return e['local']


def absent_mention(p, rng):
    if p.name == 'A':
        return [f'P-{rng.integers(106, 120)}{"AB"[rng.integers(0, 2)]}', f'E-{rng.integers(220, 260)}', f'CV-{rng.integers(220, 260)}', f'V-{rng.integers(220, 260)}'][int(rng.integers(0, 4))]
    return [f'300-P-{rng.integers(101, 106)}A', f'100-E-{rng.integers(220, 260)}', f'200-CV-{rng.integers(220, 260)}', f'400-V-{rng.integers(201, 209)}'][int(rng.integers(0, 4))]


# ---------------------------------------------------------------- question sets
def make_questions(p, n, dials, seed, split='test'):
    """split='test' draws paraphrases from TEST_PARA; split='train' uses canonical + TRAIN_PARA only."""
    rng = np.random.default_rng(seed)
    pi, nu, alpha = dials.get('pi', 0), dials.get('nu', 0), dials.get('alpha', 0)
    sensors_of = {}
    for s in p.sensors: sensors_of.setdefault(s['tag'], []).append(s)
    corr = {w['fid']: w['eid'] for w in p.work_orders if w['kind'] == 'Corrective'}
    qs = []
    n_amb = int(round(alpha * n))
    fams = ['direct', 'entity', 'relationship', 'multihop']
    rho = dials.get('rho', 0)
    rng2r = np.random.default_rng(seed + 7331)          # separate stream: other dials draw exactly as before
    lat, rng2 = (asset_latent(p, seed - 17), np.random.default_rng(seed + 5011)) if rho else (None, None)
    def draw(e):
        x = rng.random()
        return lat[e['tag']] if rho and rng2.random() < rho else x
    for qi in range(n - n_amb):
        fam = fams[qi % 4]
        e = p.equipment[int(rng.integers(0, len(p.equipment)))]
        noisy = draw(e) < nu
        tag = noisy_mention(e, p, rng) if noisy else e['tag']
        if dials.get('ocr', 0) and rng.random() < dials['ocr']:
            tag = ocr_mention(tag, rng); noisy = True
        if dials.get('typo', 0) and rng.random() < dials['typo']:
            tag = typo_mention(tag, rng); noisy = True
        para = False
        if fam == 'direct':
            f = [x for x in p.failures if x['tag'] == e['tag']][int(rng.integers(0, 3))]
            tpl = CANON['direct'] if split == 'test' or rng.random() < .5 else TRAIN_PARA['direct'][int(rng.integers(0, 2))]
            text, gold = tpl.format(tag=tag, fid=f['fid']), [f['eid']]
        elif fam == 'entity':
            if e['role'] in ('duty', 'standby') and rng.random() < 0.4:
                mention = f'{e["prefix"]}-{e["num"]}' if p.name == 'A' else e['local'][:-1]
                tpl = CANON['entity_role']; noisy = False
            else:
                mention = e['aliases'][int(rng.integers(0, len(e['aliases'])))] if not noisy else tag
                tpl = CANON['entity_alias']
            if split == 'train' and rng.random() < .4:
                tpl = TRAIN_PARA['entity'][int(rng.integers(0, 2))]
            system = e['system'] + (f' of the {e["unit_name"]} unit' if p.name == 'B' else '')
            text, gold = tpl.format(mention=mention, system=system, role=e['role'], cw=CLASS_WORD[e['cls']]), [f'ASSET-{e["tag"]}']
        elif fam == 'relationship':
            para = draw(e) < pi
            pool = TEST_PARA if split == 'test' else TRAIN_PARA
            if split == 'train':
                para = rng.random() < .5
            tpl = pool['relationship'][int(rng.integers(0, len(pool['relationship'])))] if para else CANON['relationship']
            text, gold = tpl.format(tag=tag), [f'ASSET-{e["tag"]}', f'ASSET-{p.feeds[e["tag"]]}']
        else:
            s = sensors_of[e['tag']][0]
            f = [x for x in p.failures if x['tag'] == e['tag']][int(rng.integers(0, 3))]
            para = draw(e) < pi
            pool = TEST_PARA if split == 'test' else TRAIN_PARA
            if split == 'train':
                para = rng.random() < .5
            tpl = pool['multihop'][int(rng.integers(0, len(pool['multihop'])))] if para else CANON['multihop']
            text = tpl.format(tag=tag, st=s['kind'].lower(), mode=f['mode'])
            gold = [f'SENSOR-{s["sid"]}', p.peaks[s['sid']]['eid'], f['eid'], corr[f['fid']]]
        real = False
        if dials.get('real', 0) and rng2r.random() < dials['real']:
            text = real_noise(text, tag if fam != 'entity' else mention, rng2r); real = True
        qs.append(dict(qid=f'{p.name}{seed}-{qi:03d}', family=fam, text=text, gold_tag=e['tag'], gold=gold,
                       noisy=bool(noisy), para=bool(para), real=real))
    for k in range(n_amb):
        m = ambiguous_mention(p, rng) if k % 2 == 0 else absent_mention(p, rng)
        qs.append(dict(qid=f'{p.name}{seed}-X{k:03d}', family='ambiguous' if k % 2 == 0 else 'absent',
                       text=AMBIG_T[int(rng.integers(0, len(AMBIG_T)))].format(m=m), gold_tag='ABSTAIN', gold=[],
                       noisy=False, para=False))
    return qs
