#!/usr/bin/env bash
# Sequential MCMC for ACSF_hoppings_sk_M_9_W_6 split-seed miscalibration study.
set -euo pipefail
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate blg_uq

MODEL_DIR="ensembles/ACSF_hoppings_sk_M_9_W_6"
SEEDS=(42 1 2 3 4)
TEMPS=(0.05 0.1 0.25 0.5 0.75)
LOG="miscal_split_seed_study_mcmc.log"

export PYTHONUNBUFFERED=1

echo "=== split-seed MCMC study start $(date -Is) ===" | tee -a "$LOG"

for seed in "${SEEDS[@]}"; do
  for T in "${TEMPS[@]}"; do
    if [[ "$seed" -eq 42 ]]; then
      out="${MODEL_DIR}/ACSF_hoppings_sk_M_9_W_6_ensemble_T_${T}.pkl"
    else
      out="${MODEL_DIR}/split_seed_${seed}/ACSF_hoppings_sk_M_9_W_6_ensemble_T_${T}.pkl"
    fi
    if [[ -f "$out" ]]; then
      # Skip only if pickle has test predictions (complete run).
      if python - "$out" <<'PY'
import pickle, sys
p = sys.argv[1]
with open(p, "rb") as f:
    d = pickle.load(f)
yp = d.get("ypred_samples_test")
ok = yp is not None and "hopping" in yp
ens = d.get("ensemble")
n = 0
if isinstance(ens, dict) and "hopping" in ens:
    n = len(ens["hopping"])
elif ens is not None:
    try:
        n = len(ens)
    except Exception:
        n = 0
# Default chain keeps ~10000 samples; reject short smoke tests.
sys.exit(0 if ok and n >= 9000 else 1)
PY
      then
        echo "SKIP complete $out" | tee -a "$LOG"
        continue
      else
        echo "REPLACE incomplete $out" | tee -a "$LOG"
        rm -f "$out"
      fi
    fi
    echo "RUN seed=$seed T=$T $(date -Is)" | tee -a "$LOG"
    python run_MCMC.py -m ACSF_hoppings_sk -M 9 -W 6 -B "$T" --data-split-seed "$seed" \
      2>&1 | tee -a "$LOG"
    echo "DONE seed=$seed T=$T $(date -Is)" | tee -a "$LOG"
  done
done

echo "=== MCMC jobs finished $(date -Is); scoring + plot ===" | tee -a "$LOG"
python run_miscal_split_seed_study.py --plot-only 2>&1 | tee -a "$LOG"
echo "=== study complete $(date -Is) ===" | tee -a "$LOG"
