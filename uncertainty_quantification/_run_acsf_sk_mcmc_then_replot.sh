#!/usr/bin/env bash
set -euo pipefail
source /home/dpalmer/miniconda3/etc/profile.d/conda.sh
conda activate blg_uq
cd /mnt/c/Users/Daniel/Documents/research/BLG_model_builder/uncertainty_quantification
export ACSF_SK_MCMC_N_JOBS="${ACSF_SK_MCMC_N_JOBS:-4}"
export PYTHONUNBUFFERED=1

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
