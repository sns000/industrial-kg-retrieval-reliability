"""Restore the shipped results so the analyses and validation can run without re-running the experiments.

Reads ../results/per_question/*.csv.gz into out/<name>.pkl and copies ../results/summary/* into out2/.
The per-question CSVs omit only the per-question timing column (ms), which is machine-specific; it is
restored as missing. Usage (from the code/ folder): python3 restore_results.py
"""
import glob, os, shutil
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
OUT, O2 = os.path.join(HERE, 'out'), os.path.join(HERE, 'out2')
os.makedirs(OUT, exist_ok=True); os.makedirs(O2, exist_ok=True)

for f in sorted(glob.glob(os.path.join(RES, 'per_question', '*.csv.gz'))):
    name = os.path.basename(f)[:-len('.csv.gz')]
    df = pd.read_csv(f)
    for c in df.select_dtypes(exclude=['number', 'bool']).columns:
        df[c] = df[c].fillna('')          # empty strings are written as blanks in CSV
    if 'ms' not in df.columns:
        pos = list(df.columns).index('top_score') if 'top_score' in df.columns else len(df.columns)
        df.insert(pos, 'ms', np.nan)
    df.to_pickle(os.path.join(OUT, name + '.pkl'))
    print(f'out/{name}.pkl  {len(df):,} rows')

for f in sorted(glob.glob(os.path.join(RES, 'summary', '*'))):
    shutil.copy(f, O2)
print('copied', len(glob.glob(os.path.join(RES, 'summary', '*'))), 'summary files to out2/')
