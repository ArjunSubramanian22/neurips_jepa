#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
base=reports/icml27/parallel_pairs_20261221
log="$base/match_logs/contact_reversal.log"
for ((i=0; i<240; i++)); do
    if grep -q '^COMPLETE contact_reversal' "$log"; then break; fi
    if grep -q '^FAILED ' "$log"; then echo "Upstream failed"; exit 1; fi
    sleep 30
done
grep -q '^COMPLETE contact_reversal' "$log" || { echo "Timed out waiting for match"; exit 1; }
python3.13 icml27/verify_match_means.py "$base/audit_contact_reversal.csv"
echo "COMPLETE point-estimate verification $(date -u)"
