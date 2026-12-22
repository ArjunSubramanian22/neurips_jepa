#!/usr/bin/env bash
set -euo pipefail
family=${1:?family required}
case "$family" in time_medium|time_persistent) ;; *) echo "invalid family" >&2; exit 2;; esac
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
base=reports/icml27/parallel_pairs_20261221
python3.13 -m unittest icml27.test_temporal_force_baseline
for i in $(seq 1 180); do
    grep -q "^COMPLETE $family " "$base/match_logs/$family.log" && break
    sleep 10
done
grep -q "^COMPLETE $family " "$base/match_logs/$family.log"
for spec in 20261222:60 20261224:120; do
    seed=${spec%:*}; n=${spec#*:}
    cache="$base/$family/cache_${seed}_n${n}.npz"
    files=("$base/match_$family/${seed}_"*.csv)
    [[ -f "$cache" && ${#files[@]} -eq 10 ]]
    python3.13 -m icml27.temporal_force_baseline --cache "$cache" --matches "${files[@]}" --output "$base/timeweighted_${family}_${seed}_n${n}.csv"
done
echo "COMPLETE $family $(date -u)"
