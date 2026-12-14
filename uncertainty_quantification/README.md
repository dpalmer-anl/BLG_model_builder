# uncertainty_quantification

Command-line scripts for the fit -> sample -> analyse workflow.  They are thin
wrappers: the logic lives in the `blg_model_builder` library (`src/`).  Every script
has `--help` and can be run from any directory.  Relative output paths
(`best_fit_params/`, `ensembles/`, `calibration_metrics/`, `trajectories/`, `bands/`,
`figures/`) are created under `$BLG_RESULTS_DIR` (default `<repo>/results`).

Model names are the ensemble folder names: `POD_energy_POD_index_<i>_<hash>`
(row *i* of `data/pod_hyperparam_search/pod_hyperparam_search.csv`) and
`ACSF_hoppings_sk_M_<M>_W_<W>`.  Arguments that take models (`--models`) accept glob patterns.

### Tight-binding hopping models

Four tight-binding families fit the DFT hoppings in `data/hoppings/` and work in every step
(fit, MCMC, subsampling, `run_cv.py --family tb`, calibration, model selection, bands):

| Model (ensemble name) | Parameters | Hoppings fitted | Notes |
|-----------------------|-----------:|-----------------|-------|
| `ACSF_hoppings_sk_M_<M>_W_<W>` | `2 M (W+1)` | all | linear in the Slater-Koster ACSF features |
| `MK` | 3 | all (intra- + interlayer) | Moon-Koshino `t = V_pi (1-n^2) + V_sigma n^2`, `n = z/r` |
| `LETB_interlayer` | 10 | interlayer | local-environment TB (Fang & Kaxiras); descriptors `[d, theta_12, theta_21]` |
| `LETB_intralayer_NN_val_<n>` | 2 (n=1), 4 (n=2), 4 (n=3) | intralayer, shell `n` | `LETB_intralayer --nn-val <n>` is the same model |
| `LETB` | 20 | all | `t01 (2) + t02 (4) + t03 (4) + interlayer (10)` |

The legacy spellings `interlayer_LETB`, `intralayer_LETB[_NN_val_<n>]` and `LETB_hoppings` are
accepted and mapped to these names.  Shipped starting values and prior bounds are in
`data/initial_params/<name>_best_fit_params_estimate.npz`; the fit starts there (bounded
L-BFGS-B on the squared hopping error) and caches the result in `best_fit_params/`.
These models are fitted per structure (one block per `data/hoppings` file), so the train / test
split, the CV folds and the subsample refits all hold out whole structures.

```bash
python fit/fit_model.py --models MK LETB_interlayer LETB_intralayer_NN_val_1 LETB
python sample/run_mcmc.py -m LETB_intralayer --nn-val 2 -B 0.1      # or -m LETB_intralayer_NN_val_2
python sample/run_subsample.py -m MK --p-values 0.3 0.6
python sample/run_cv.py --family tb --tb-models MK LETB_interlayer
python analysis/model_assessment/plot_calibration_metrics.py --calculate --auto-discover --models MK 'LETB*'
python analysis/model_assessment/plot_model_selection_criteria.py --family tb --models MK LETB
python analysis/propagation/run_uq_propagation_bands.py --models 'POD_energy_POD_index_15*' --tb-model LETB --twist-angle 9.43
```

Relaxation and elasticity propagation use energy models only (POD / classical potentials); the
hopping models enter the analysis through calibration, model selection and the band
structures of the relaxed cells (`--tb-model`).  `LETB` MCMC is slower (about 8 ms per walker
evaluation); use `--parallel`.

### Classical LAMMPS potentials

`Tersoff`, `Kolmogorov_Crespi` (`KC`), `DRIP`, `Tersoff+Kolmogorov_Crespi`, `Tersoff+DRIP`,
`REBO+Kolmogorov_Crespi` and `REBO+DRIP` (names are case-insensitive, `-` for `_`) work in
every step: `fit/fit_model.py`, `sample/run_mcmc.py`, `sample/run_subsample.py`,
`sample/run_cv.py --family classical`, calibration, model selection, parity and all
propagation scripts.  The parameters are the flat vector `[blocks..., E0]`:

| Model | Blocks (fitted) | Data / default supercell |
|-------|-----------------|--------------------------|
| `Tersoff` | Tersoff (14) | strained monolayer rVV10 (intralayer), 1 |
| `Kolmogorov_Crespi` | KC (8) | interlayer, 1 |
| `DRIP` | DRIP (8) | interlayer, 1 |
| `Tersoff+Kolmogorov_Crespi` | KC (8), Tersoff (14) | interlayer, 2 |
| `Tersoff+DRIP` | DRIP (8), Tersoff (14) | interlayer, 2 |
| `REBO+Kolmogorov_Crespi` | KC (8), REBO C-C scalars (7) | interlayer, 1 |
| `REBO+DRIP` | DRIP (8), REBO C-C scalars (7) | interlayer, 1 |

`E0` is a per-atom energy offset (`E0 * n_atoms`), initialised analytically and then fitted.
Fits use L-BFGS-B (`--fit-maxiter`, default 100) and are cached in `best_fit_params/`;
`--refit` ignores the cache, `--continue-fit` restarts from it.  Initial parameters come from
`data/initial_params/`, and a fitted `REBO+Kolmogorov_Crespi` seed ships in
`data/best_fit_params/`.  Default interlayer cutoffs: 10 A for REBO+KC, 14 A otherwise.
DRIP-based fits are slow (minutes per energy evaluation of the full training set on one core);
run them on a cluster.

**`+LJ_continuum`** (e.g. `POD+LJ_continuum`, `REBO+DRIP+LJ_continuum`) does not define a new
fit or ensemble: it reuses the ensemble of its base model (`POD_energy_POD_index_<i>_<hash>`
for POD) and adds a fixed 9-3 LJ hBN substrate (`fix addforce`) at `z = 0` when relaxing /
evaluating elastic constants.  Substrate parameters can be overridden with `--set lj_eps=... lj_sigma=... lj_density=... lj_substrate_z=...`.

```bash
python fit/fit_model.py --models REBO+DRIP
python sample/run_mcmc.py -m REBO+DRIP -B 1.0 --parallel
python sample/run_subsample.py -m REBO+DRIP -p 0.5 -n 30
python sample/run_cv.py --family classical --classical-models REBO+DRIP Tersoff
python analysis/propagation/run_uq_propagation_relaxation.py --models REBO+DRIP+LJ_continuum --twist-angle 9.43
```
## `fit/` -- model fitting

| Script | Purpose |
|--------|---------|
| `fit_model.py` | Fit one or more models and cache the best-fit parameters |
| `pod_hyperparameter_search.py` | Grid search over POD descriptor hyperparameters, relaxing TBLG to test each fit |
| `reevaluate_csv_criteria.py` | Re-apply the TBLG acceptance criteria to an existing search CSV without refitting |

## `sample/` -- model sampling

| Script | Purpose |
|--------|---------|
| `run_mcmc.py` | emcee MCMC ensemble at temperature weight `-B` (serial, `--parallel` or `--mpi`) |
| `run_subsample.py` | Subsampling ensemble: refit on random fractions `p` of the training set |
| `run_cv.py` | Grouped k-fold cross-validation over model sizes (`--family acsf` / `pod` / `tb`) |

## `analysis/` -- analysis

`model_assessment/` -- how good and how well calibrated is each ensemble:

| Script | Purpose |
|--------|---------|
| `plot_calibration_metrics.py` | CRPS, NLL, likelihood and miscalibration area vs temperature (MCMC) or subsample fraction; PIT diagnostics; MCMC vs subsampling |
| `plot_model_selection_criteria.py` | BIC, AIC, RMSE vs number of parameters at the best-calibrated temperature (`--family pod/acsf/classical/tb`) |
| `plot_cv_rmse_hyperparams.py` | Cross-validation RMSE vs model complexity |
| `plot_parity.py` | Predicted vs DFT energies on the train / test split |
| `plot_environment_uncertainty.py`, `plot_d_optimality.py`, `plot_descriptors_pca.py` | Where the TBLG environments lie relative to the training data |

`propagation/` -- push an ensemble through a physical calculation (run in this order for bands):

| Script | Purpose |
|--------|---------|
| `run_uq_propagation_relaxation.py` | Relax TBLG with every POD ensemble member |
| `run_uq_propagation_bands.py` | Band structures of those relaxed cells with an ACSF, MK or LETB hopping ensemble (`--tb-model`) |
| `run_uq_propagation_elasticity.py` | Elastic constants of AB / AA bilayer graphene |

`figures/` -- publication figures built from the outputs above (ARPES comparison, TBLG
structure and strain fields, elastic moduli, GSFE, ...).  Scripts that need a trained ensemble
take `--model <ensemble name>`; see each script's docstring.

## `hpc/` -- cluster helpers

| Script | Purpose |
|--------|---------|
| `submit_uq.py` | Write and submit a SLURM / PBS job for one command or a task list |
| `run_mcmc_task_runner.py` | Inside a job, run every *n*-th command of a task list on each rank |

Example task list (`tasks.txt`, one command per line) run on 8 ranks:

```
python sample/run_mcmc.py -m POD_energy --POD-index 15 -B 0.01
python sample/run_mcmc.py -m POD_energy --POD-index 15 -B 0.1
python sample/run_mcmc.py -m POD_energy --POD-index 15 -B 1.0
```

```bash
python hpc/submit_uq.py --site delta --ntasks 8 --walltime 12:00:00 --account X --tasks-file tasks.txt
```
