#!/usr/bin/env bash
# LETB MCMC for additional temperatures (2000 steps).
set -euo pipefail
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate blg_uq

TEMPS=(3 4 5 7 10 15)
NPROC=3
pids=()

run_one() {
  local tw="$1"
  local out="ensembles/LETB/LETB_ensemble_T_${tw}.pkl"
  # Also match float-tagged names like T_3.0.pkl
  if [[ -f "$out" ]] || [[ -f "ensembles/LETB/LETB_ensemble_T_${tw}.0.pkl" ]]; then
    echo "[skip] existing ensemble for T=$tw"
    return 0
  fi
  echo "[start] T=$tw"
  python run_MCMC.py -m LETB -B "$tw" --n-steps 2000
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

for pid in "${pids[@]}"; do
  wait "$pid"
done
echo "All requested LETB MCMC jobs finished."
