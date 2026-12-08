"""Learn real maintenance-text noise from MaintNorm (Bikaun et al., WNUT 2024; MIT licence): raw token -> normalised token
pairs written by technicians at three Australian mining companies. Output: for each normalised word, the observed raw
spellings and their frequencies; text-level casing styles; identifier styles. Only the training split is used."""
import json, re, collections, glob
pairs, texts = [], []
cur = []
import sys
if len(sys.argv) < 2: sys.exit('usage: python3 realnoise/build_variants.py <path to MaintNorm data/combined/train.norm>')
for f in [sys.argv[1]]:
    for line in open(f, encoding='utf8'):
        line = line.rstrip('\n')
        if not line.strip():
            if cur: texts.append(cur); cur = []
            continue
        raw, norm = line.split('\t')[:2]; cur.append((raw, norm))
if cur: texts.append(cur)
var = collections.defaultdict(collections.Counter)
for t in texts:
    for raw, norm in t:
        if norm.startswith('<') or ' ' in norm.strip() and False: pass
        if norm.startswith('<'): continue
        var[norm.lower()][raw] += 1
def style(t):
    w = [r for r, n in t if r.isalpha() and len(r) > 1]
    if not w: return 'mixed'
    if all(x.isupper() for x in w): return 'upper'
    if all(x.islower() for x in w): return 'lower'
    return 'mixed'
styles = collections.Counter(style(t) for t in texts)
ids = [r for t in texts for r, n in t if n == '<id>']
idstyle = dict(n=len(ids), has_sep=sum(bool(re.search(r'[-_./ ]', x)) for x in ids) / len(ids), lower=sum(x.islower() for x in ids) / len(ids))
# a word's variants: raw spellings that differ from the normalised word once case is ignored (abbreviations, misspellings)
out = {}
for w, c in var.items():
    tot = sum(c.values()); alt = {r: n for r, n in c.items() if r.lower() != w}
    if tot >= 3 and alt:
        out[w] = dict(total=tot, p_variant=sum(alt.values()) / tot, variants={r.lower(): round(n / sum(alt.values()), 4) for r, n in collections.Counter({r.lower(): 0 for r in alt}).items()} )
        # merge case-insensitively with counts
        cc = collections.Counter()
        for r, n in alt.items(): cc[r.lower()] += n
        out[w]['variants'] = {r: n / sum(cc.values()) for r, n in cc.most_common()}
json.dump(dict(texts=len(texts), styles={k: v / len(texts) for k, v in styles.items()}, id_style=idstyle, words=out),
          open('realnoise/variants.json', 'w'), indent=1)
print('texts', len(texts), 'styles', {k: round(v / len(texts), 3) for k, v in styles.items()}, 'ids', idstyle, 'words with variants', len(out))
for w in ['replace', 'pump', 'hydraulic', 'leak', 'seal', 'bearing', 'vibration', 'temperature', 'exchanger', 'heat', 'valve', 'vessel', 'failure',
          'maintenance', 'work', 'order', 'corrective', 'limit', 'exceed', 'linked', 'which', 'equipment', 'fed', 'feeds', 'directly', 'event', 'recorded',
          'mode', 'asset', 'control', 'pressure', 'flow', 'evidence', 'what', 'did', 'and', 'the', 'is', 'to', 'by', 'its', 'for', 'in', 'of', 'on', 'with', 'from']:
    if w in out: print(f'{w:12s} p={out[w]["p_variant"]:.2f}', list(out[w]['variants'].items())[:5])
    else: print(f'{w:12s} -', var[w].most_common(3) if w in var else 'absent')
