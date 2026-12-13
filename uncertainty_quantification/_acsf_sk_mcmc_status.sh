#!/usr/bin/env bash
# Read-only progress for the ACSF_hoppings_sk MCMC fill + replot.
# Safe to run while jobs are writing pickles.
#
#   bash _acsf_sk_mcmc_status.sh
#   watch -n 30 bash _acsf_sk_mcmc_status.sh
set -u
cd "$(dirname "$0")"

W_GRID=(0 1 2 3 4 5 6)
N_T=13
N_W=7
N_M=10
TOTAL=$((N_M * N_W * N_T))

mapfile -t complete_pkls < <(
  find ensembles -maxdepth 2 -type f -name 'ACSF_hoppings_sk_M_*_ensemble_T_*.pkl' -size +80M 2>/dev/null | sort
)
complete=${#complete_pkls[@]}
missing=$((TOTAL - complete))

m13_done=0
declare -A m13w
for W in "${W_GRID[@]}"; do m13w[$W]=0; done
for p in "${complete_pkls[@]}"; do
  base=$(basename "$p")
  if [[ "$base" =~ ACSF_hoppings_sk_M_13_W_([0-9]+)_ ]]; then
    W="${BASH_REMATCH[1]}"
    m13w[$W]=$(( ${m13w[$W]:-0} + 1 ))
    m13_done=$((m13_done + 1))
  fi
done
m13_tot=$((N_W * N_T))

ps_out=$(ps -eo pid,etime,pcpu,cmd 2>/dev/null | grep -E 'run_MCMC.py -m ACSF_hoppings_sk|_run_acsf_sk_mcmc_local.py|_resume_acsf_sk_mcmc.sh|plot_bayes_factor.py' | grep -v grep || true)

stage="not running"
if echo "$ps_out" | grep -q 'plot_bayes_factor.py --calculate'; then
  stage="calculating calibration metrics"
elif echo "$ps_out" | grep -q 'plot-rmse-hyperparams\|plot-likelihood-hyperparams'; then
  stage="replotting RMSE / likelihood"
elif echo "$ps_out" | grep -q 'run_MCMC.py'; then
  stage="MCMC fill (workers running)"
elif echo "$ps_out" | grep -q '_run_acsf_sk_mcmc_local.py\|_resume_acsf_sk_mcmc.sh'; then
  stage="pipeline alive (between jobs or waiting)"
elif grep -q '=== done ' _run_acsf_sk_mcmc_nohup.out 2>/dev/null; then
  stage="finished"
fi

echo "stage: $stage"
echo "ensembles: ${complete}/${TOTAL} complete  (${missing} missing)"
echo "M=13: ${m13_done}/${m13_tot} complete"
printf "M=13 by W:"
for W in "${W_GRID[@]}"; do
  printf " W%s=%s/%s" "$W" "${m13w[$W]:-0}" "$N_T"
done
echo

echo -n "running now:"
if echo "$ps_out" | grep -q 'run_MCMC.py'; then
  echo
  echo "$ps_out" | grep 'run_MCMC.py' | sed -E 's/.*-M ([0-9]+) -W ([0-9]+) -B ([0-9.]+).*/  M=\1 W=\2 T=\3/'
else
  echo " none"
fi

ok=$(grep -cE '\] ok ' _run_acsf_sk_mcmc_local.log 2>/dev/null || true)
fail=$(grep -cE '\] FAIL rc=' _run_acsf_sk_mcmc_local.log 2>/dev/null || true)
echo "logged this session: ${ok:-0} ok, ${fail:-0} failed"
echo
echo "recent nohup:"
tail -n 10 _run_acsf_sk_mcmc_nohup.out 2>/dev/null | sed 's/^/  /'
