#!/bin/bash
set -euo pipefail
family="${1:?family required}"
case "$family" in time_medium|time_persistent) ;; *) echo "invalid family" >&2; exit 2 ;; esac
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
base="reports/icml27/parallel_pairs_20261221"
dir="$base/$family"
stage=preflight
trap 'code=$?; echo "FAILED stage=$stage code=$code at $(date -u)"; exit "$code"' ERR
mkdir -p "$base"
mkdir "$dir"
python3.13 -m py_compile "icml27/common_start_${family}.py"
python3.13 -m unittest icml27.test_goal_choice icml27.test_summarize_goal_choice icml27.test_goal_uncertainty
for m in jepa_s42 jepa_s43 jepa_s44 jepa_s45 jepa_s46 mse_s42 mse_s43 mse_s44 mse_s45 mse_s46; do test -f "outputs/mpm_high_runs/$m/last.pt"; done
stage=pilot
python3.13 -m "icml27.common_start_${family}" "$dir/pilot_seed20261225_n2.npz" --seed 20261225 --n 2
python3.13 -m icml27.verify_time_cache "$dir/pilot_seed20261225_n2.npz"
for spec in 20261222:60 20261224:120; do
    seed="${spec%:*}"; n="${spec#*:}"
    cache="$dir/cache_${seed}_n${n}.npz"
    stage="generate $family $seed"
    echo "START $stage $(date -u)"
    python3.13 -m "icml27.common_start_${family}" "$cache" --seed "$seed" --n "$n"
  python3.13 -m icml27.verify_time_cache "$cache"
    files=()
    for m in jepa_s42 jepa_s43 jepa_s44 jepa_s45 jepa_s46 mse_s42 mse_s43 mse_s44 mse_s45 mse_s46; do
        stage="score $family $seed $m"
        echo "START $stage $(date -u)"
        out="$dir/${seed}_${m}.csv"
        python3.13 -m icml27.goal_choice "$cache" "outputs/mpm_high_runs/$m/last.pt" "$out" --draws 8
        files+=("$out")
    done
    stage="summarize $family $seed"
    python3.13 -m icml27.summarize_goal_choice "${files[@]}" --output "$dir/${seed}_summary.csv" --draws 8
    python3.13 -m icml27.goal_uncertainty "${files[@]}" --output "$dir/${seed}_intervals.csv" --draws 8
    echo "DONE $stage $(date -u)"
done
echo "COMPLETE $family $(date -u)"
