#!/usr/bin/env bash
# Run every validation layer in order (273 checks in total). Run from the code/ folder after the
# experiments have been run, or after restore_results.py has restored the shipped results.
# Optional: pass the paper as a plain-text file to also check every number in its text,
#   bash run_validation.sh paper.txt
set -e
mkdir -p logs
python3 validate_rev1.py > logs/validate_rev1.txt; head -1 logs/validate_rev1.txt
python3 validate_rerun.py | tail -1
python3 validate_extra.py
python3 validate_rev2.py > logs/validate_rev2.txt; head -1 logs/validate_rev2.txt
if [ -n "$1" ]; then python3 validate_text.py "$1"; fi
python3 -c "import pandas as pd; v = pd.read_csv('out2/validation_checks.csv'); print(f'{int(v.ok.sum())} of {len(v)} checks passed')"
