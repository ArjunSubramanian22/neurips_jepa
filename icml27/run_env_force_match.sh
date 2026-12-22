#!/bin/bash
set -euo pipefail
family="${1:?family}"
case "$family" in medium_scale|persistent_scale) ;; *) exit 2 ;; esac
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
base=reports/icml27/env_transfer_20261222
dir="$base/match_$family"
stage=preflight
trap 'code=$?; echo "FAILED $stage $code at $(date -u)"; exit "$code"' ERR
mkdir "$dir"
python3.13 -m unittest icml27.test_force_match
specs=(20261222:60 20261224:120)
if [ "$family" = reversal ]; then specs=(20261222:60); fi
for spec in "${specs[@]}"; do
    seed="${spec%:*}"; n="${spec#*:}"
    if [ "$family" = reversal ]; then
        cache="reports/icml27/common_start/seed${seed}_n${n}.npz"
    else
        cache="$base/$family/cache_${seed}_n${n}.npz"
        stage="waiting $family $seed"
        for ((i=0; i<1440; i++)); do
            if grep -q "DONE summarize $family $seed" "$base/$family.log"; then break; fi
            if grep -q '^FAILED' "$base/$family.log"; then echo "upstream failed"; exit 1; fi
            sleep 30
        done
        grep -q "DONE summarize $family $seed" "$base/$family.log"
    fi
    for m in jepa_s42 jepa_s43 jepa_s44 jepa_s45 jepa_s46 mse_s42 mse_s43 mse_s44 mse_s45 mse_s46; do
        if [ "$family" = reversal ]; then raw="reports/icml27/common_start/${m}_n60.csv"; else raw="$base/$family/${seed}_${m}.csv"; fi
        stage="match $family $seed $m"
        out="$dir/${seed}_${m}.csv"
        python3.13 -m icml27.force_match "$cache" "$raw" "$out"
        python3.13 -c 'import pandas as p,sys; d=p.read_csv(sys.argv[1]); e=d.groupby(["kind","episode"])[["match_credit","match_regret"]].mean(); print(e.groupby("kind").mean().to_string())' "$out"
    done
done
echo "COMPLETE $family $(date -u)"
