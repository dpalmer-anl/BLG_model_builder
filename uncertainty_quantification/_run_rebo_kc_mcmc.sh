#!/usr/bin/env bash
# REBO+Kolmogorov_Crespi MCMC over mcmc_uq temperature grid (2000 steps, <=4 procs).
set -euo pipefail
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate blg_uq

MODEL='REBO+Kolmogorov_Crespi'
# Final T_weight_array assignment in submit_uq.py ``if mcmc_uq:`` block
TEMPS=(0.01 0.05 0.1 0.25 0.5 0.75 1.0 1.25 1.5 2.0 3.0 4.0 5.0)
NPROC=4
NSTEPS=2000
pids=()

mkdir -p "ensembles/${MODEL}"

run_one() {
  local tw="$1"
  local out="ensembles/${MODEL}/${MODEL}_ensemble_T_${tw}.pkl"
  if [[ -f "$out" ]]; then
    echo "[skip] $out exists"
    return 0
  fi
  echo "[start] T=$tw"
  python run_MCMC.py -m "$MODEL" -B "$tw" --n-steps "$NSTEPS"
  echo "[done] T=$tw"
}

for tw in "${TEMPS[@]}"; do
  while (( ${#pids[@]} >= NPROC )); do
    new=()
    for pid in "${pids[@]}"; do
      if kill -0 "$pid" 2>/dev/null; then
        new+=("$pid")
      else
        wait "$pid" || true
      fi
    done
    pids=("${new[@]}")
    if (( ${#pids[@]} >= NPROC )); then
      sleep 5
    fi
  done
  run_one "$tw" &
  pids+=($!)
done

ec=0
for pid in "${pids[@]}"; do
  wait "$pid" || ec=1
done
echo "All REBO+KC MCMC jobs finished (exit aggregate=$ec)."
exit "$ec"
