#!/usr/bin/env bash
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate blg_uq
cd /mnt/c/Users/Daniel/Documents/research/BLG_model_builder/uncertainty_quantification

POD=POD_energy_POD_index_62_2364379d3dc3a254
TB=ACSF_hoppings_sk_M_8_W_6
THETA=2.88
NS=100

echo "=== 1) Relaxation: $POD @ θ=${THETA}°, n=${NS} ==="
python run_uq_propagation_relaxation.py \
  --models "$POD" \
  --twist-angle "$THETA" \
  --n-samples "$NS" \
  2>&1 | tee /tmp/minbic_relax.log

echo "=== 2) Bands: POD traj + TB=$TB @ θ=${THETA}°, max-samples=${NS} ==="
python run_uq_propagation_bands.py \
  --models "$POD" \
  --tb-model "$TB" \
  --twist-angle "$THETA" \
  --max-samples "$NS" \
  2>&1 | tee /tmp/minbic_bands.log

# Discover T labels used
TRAJ_TDIR=$(ls -d trajectories/relaxation/${POD}/T*/theta${THETA}deg 2>/dev/null | head -1 || true)
echo "Traj dir: ${TRAJ_TDIR:-none}"

echo "=== 3) Cross-section plots ==="
python visualizations/plot_tblg_cross_section_ensemble.py \
  --trajectories-dir "trajectories/relaxation/${POD}" \
  2>&1 | tee /tmp/minbic_xsec.log

echo "=== 4) Band plots ==="
# Prefer specific bands subtree for this POD+TB combo if present
BANDS_ROOT="bands/propagation/${POD}"
python visualizations/plot_tblg_bands.py \
  --bands-dir "$BANDS_ROOT" \
  2>&1 | tee /tmp/minbic_bandplots.log

echo DONE
