#!/usr/bin/env bash
set -euo pipefail
source /home/dpalmer/miniconda3/etc/profile.d/conda.sh
conda activate blg_uq
cd /mnt/c/Users/Daniel/Documents/research/BLG_model_builder/uncertainty_quantification
export ACSF_SK_MCMC_N_JOBS="${ACSF_SK_MCMC_N_JOBS:-4}"
export PYTHONUNBUFFERED=1

# Let the canceled runner's in-flight MCMC finish before restarting.
inflight="$(pgrep -f 'run_MCMC.py -m ACSF_hoppings_sk' || true)"
if [[ -n "${inflight}" ]]; then
  echo "=== waiting for in-flight MCMC pid(s): ${inflight}  $(date) ==="
  while pgrep -f 'run_MCMC.py -m ACSF_hoppings_sk' >/dev/null; do
    sleep 20
  done
  echo "=== in-flight MCMC finished $(date) ==="
fi

# Stop the old single-job parent if it is still around.
pkill -f '_run_acsf_sk_mcmc_local.py' || true
sleep 2

echo "=== ACSF SK MCMC fill starting $(date)  n_jobs=${ACSF_SK_MCMC_N_JOBS} ==="
python -u _run_acsf_sk_mcmc_local.py
echo "=== calculate metrics $(date) ==="
python -u visualizations/plot_bayes_factor.py \
  --calculate --auto-discover --technique mcmc \
  --models 'ACSF_hoppings_sk_M_*_W_*'
echo "=== replot RMSE + likelihood $(date) ==="
python -u visualizations/plot_bayes_factor.py \
  --plot-rmse-hyperparams --plot-likelihood-hyperparams \
  --compare --auto-discover --technique mcmc
echo "=== done $(date) ==="
