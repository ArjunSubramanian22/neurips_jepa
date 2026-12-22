#!/bin/bash
set -euo pipefail
f="${1:?family required}"
case "$f" in medium_scale|persistent_scale) ;; *) exit 2 ;; esac
d=reports/icml27/env_transfer_20261222
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3.13 -m unittest icml27.test_match_audit
for ((i=0;i<240;i++)); do
  if grep -q "^COMPLETE $f " "$d/match_$f.log"; then break; fi
  if grep -q 'FAILED' "$d/match_$f.log"; then echo 'upstream failed'; exit 1; fi
  sleep 30
done
grep -q "^COMPLETE $f " "$d/match_$f.log"
files=("$d/match_$f/"*.csv)
[[ ${#files[@]} -eq 20 && -f ${files[0]} ]] || { echo 'incomplete match grid'; exit 1; }
python3.13 -m icml27.match_audit "${files[@]}" --output "$d/audit_$f.csv"
echo "COMPLETE audit $f $(date -u)"
