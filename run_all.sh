set -e
for st in e1 e3 e5 cutoff e7 e8; do
  echo "=== $st $(date +%T)"; python3 experiments.py $st > log_$st.txt 2>&1; echo "done $st $(date +%T)"
done
echo ALLDONE
