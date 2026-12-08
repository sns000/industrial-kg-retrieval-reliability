set -e
for st in v3chk e9 rc; do echo "=== $st $(date +%T)"; python3 experiments.py $st > log_$st.txt 2>&1; echo "done $st $(date +%T)"; done
echo ALLDONE
