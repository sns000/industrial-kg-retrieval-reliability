import sys
"""Every decimal number in the paper text must equal a verified value (from paper_facts.json at 2 or 3 decimals) or a design constant."""
import json, re, pandas as pd
F = json.load(open('out2/paper_facts.json'))
vals = set()
def walk(x):
    if isinstance(x, dict): [walk(v) for v in x.values()]
    elif isinstance(x, list): [walk(v) for v in x]
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        if x != x: return
        for d in (2, 3): vals.add(f'{x:.{d}f}')
        vals.add(f'{round(100 * x)}'); vals.add(f'{100 * x:.1f}')
walk(F)
CONST = {'0.9', '0.4', '0.6', '0.5', '0.2', '0.8', '0.1', '1.0', '0.25', '0.75', '0', '1', '0.0'}   # dial ranges, levels, theta
if len(sys.argv) < 2: sys.exit('usage: python3 validate_text.py <paper as plain text>')
text = open(sys.argv[1], encoding='utf8').read()
body = text[:text.find('REFERENCES')]
nums = re.findall(r'(?<![\w.-])(\d+\.\d+)(?![\w.])', body)
bad = sorted({n for n in nums if n not in vals and n not in CONST})
print(len(nums), 'decimal numbers in body;', 'not matched:', bad)
pcts = re.findall(r'(\d+(?:\.\d)?)%', body)
badp = sorted({p for p in pcts if p not in vals and p not in {'95', '60'}})
print(len(pcts), 'percentages; not matched:', badp)
