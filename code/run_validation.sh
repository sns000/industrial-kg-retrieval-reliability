set -e
python3 validate_rev1.py > /tmp/v1.txt; head -1 /tmp/v1.txt
python3 validate_rerun.py | tail -1
python3 validate_extra.py
python3 validate_rev2.py > /tmp/v2.txt; head -1 /tmp/v2.txt
python3 validate_text.py
