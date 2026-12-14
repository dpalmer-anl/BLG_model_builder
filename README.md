# BLG_model_builder

Data-driven models of bilayer graphene (BLG) and twisted bilayer graphene
(TBLG) with Bayesian uncertainty quantification (UQ).  Machine-learned model families are
fitted to DFT/QMC data (plus the classical LAMMPS baselines below):

| Model | Predicts | Implementation |
|-------|----------|----------------|
| `POD_energy` | interlayer energy / forces (proper-orthogonal-decomposition potential) | LAMMPS `ML-POD` through the LAMMPS Python module (`PODLammpsCalculator`) |
| `ACSF_hoppings_sk` | tight-binding hoppings (atom-centred symmetry functions with Slater-Koster angular dependence) | pure NumPy (`ACSFHoppingSKModel`) |
| `MK` | tight-binding hoppings, Moon-Koshino two-centre model (3 parameters; bond-vector descriptors) | pure NumPy (`MKHoppingModel`) |
| `LETB`, `LETB_interlayer`, `LETB_intralayer_NN_val_<1\|2\|3>` | tight-binding hoppings, local-environment TB of Fang & Kaxiras: combined (20 parameters), interlayer only (10) and the 1st / 2nd / 3rd-neighbour intralayer shells (2 / 4 / 4) | pure NumPy (`LETBHoppingModel`, `LETBInterlayerModel`, `LETBIntralayerModel`) |
| `Tersoff`, `Kolmogorov_Crespi`, `DRIP`, `Tersoff+Kolmogorov_Crespi`, `Tersoff+DRIP`, `REBO+Kolmogorov_Crespi`, `REBO+DRIP` | classical intra-/interlayer potentials with refitted parameters | LAMMPS pair styles `tersoff`, `kolmogorov/crespi/full`, `drip`, `rebo` (`src/models/lammps_calculators.py`) |
| any of the above `+LJ_continuum` (`POD+LJ_continuum`, `REBO+Kolmogorov_Crespi+LJ_continuum`, `REBO+DRIP+LJ_continuum`, ...) | same ensemble, evaluated on a fixed continuum 9-3 Lennard-Jones hBN substrate (relaxation / elasticity propagation) | `src/models/lj_continuum.py` |

Parameter uncertainty is sampled by **MCMC** (emcee), **subsampling** (refits
on random subsets of the training data) or assessed by grouped
**cross-validation**, then propagated to relaxed TBLG structures, band
structures and elastic constants.

## Installation

```bash
conda env create -f environment.yml      # creates the `blg_uq` env and installs this package
conda activate blg_uq
pytest                                   # fast tests, no LAMMPS needed
```

or `pip install -e .` into an existing environment (`pip install -e ".[mpi]"`
adds `mpi4py` / `schwimmbad` for `--mpi` sampling).

### LAMMPS (required for `POD_energy` and the classical potentials)

Build LAMMPS with the Python module and the packages `ML-POD`, `MOLECULE`, `MANYBODY`,
`INTERLAYER` (KC, DRIP) and `EXTRA-PAIR` (CMake: `-DPKG_ML-POD=yes -DPKG_MOLECULE=yes -DPKG_MANYBODY=yes
-DPKG_INTERLAYER=yes -DPKG_EXTRA-PAIR=yes -DBUILD_SHARED_LIBS=yes`, then
`make install-python`).  The fit step also calls the LAMMPS executable; point
to it with `export LAMMPS_EXEC=/path/to/lmp` (default: `lmp` on `PATH`) and
make sure `liblammps.so` is on `LD_LIBRARY_PATH`.  Check with
`pytest -m slow`.

## Repository layout

| Path | Contents |
|------|----------|
| `src/` | Installable library `blg_model_builder` (see below) |
| `uncertainty_quantification/` | Command-line scripts, thin wrappers around the library -- see [its README](uncertainty_quantification/README.md) |
| `data/` | DFT / QMC training data, hopping HDF5 files, experimental data, and the shipped POD hyperparameter-search results |
| `tests/` | pytest suite |
| `docs/add_blg_model.md` | How to add a model |
| `results/` | Created on first use (git-ignored): all generated output, see `BLG_RESULTS_DIR` below |

Library subpackages:

| Subpackage | Role |
|------------|------|
| `models` | LAMMPS calculators, ACSF / MK / LETB descriptors and hopping models, model registry |
| `data` | Training-data loading, train/test split, strained-bilayer data, geometry builders |
| `fitting` | Best-fit parameters (`get_model_inputs`), POD hyperparameter search |
| `sampling` | MCMC, subsampling, cross-validation |
| `analysis` | Calibration metrics, model selection, ensemble I/O, propagation of ensembles to relaxation / bands / elasticity |
| `cli` | Shared command-line helpers (generic hyperparameter flags, model names) |

## Workflow

Scripts are run from any directory; all output (`best_fit_params/`,
`ensembles/`, `calibration_metrics/`, `trajectories/`, `bands/`, `figures/`)
is written to `$BLG_RESULTS_DIR` (default `<repo>/results`).

```bash
cd uncertainty_quantification

# 1. Fit: best-fit parameters, cached for the later steps
python fit/fit_model.py --models ACSF_hoppings_sk -M 10 -W 6
python fit/fit_model.py --models POD_energy --POD-index 15
python fit/fit_model.py --models MK LETB_interlayer LETB_intralayer_NN_val_2 LETB   # Moon-Koshino / LETB hoppings

# 2. Sample: MCMC, subsampling or cross-validation ensembles
python sample/run_mcmc.py -m ACSF_hoppings_sk -M 10 -W 6 -B 0.1 --parallel
python sample/run_subsample.py -m ACSF_hoppings_sk -M 10 -W 6 --p-values 0.2 0.5 0.8
python sample/run_cv.py --family acsf
python sample/run_mcmc.py -m LETB_intralayer --nn-val 2 -B 0.1    # MK, LETB, LETB_interlayer, ...
python sample/run_cv.py --family tb

# 3. Analyse: calibration, model selection, propagation, figures
python analysis/model_assessment/plot_calibration_metrics.py --calculate --auto-discover \
    --models 'ACSF_hoppings_sk_M_10_W_6'
python analysis/model_assessment/plot_model_selection_criteria.py
python analysis/propagation/run_uq_propagation_relaxation.py --models 'POD_energy_POD_index_15*' --twist-angle 9.43
python analysis/propagation/run_uq_propagation_bands.py --models 'POD_energy_POD_index_15*' --twist-angle 9.43
python analysis/propagation/run_uq_propagation_bands.py --models 'POD_energy_POD_index_15*' --tb-model LETB --twist-angle 9.43
```

`--POD-index N` selects row *N* of the shipped
`data/pod_hyperparam_search/pod_hyperparam_search.csv` (regenerate it with
`fit/pod_hyperparameter_search.py`).  Every script also accepts generic model
hyperparameters, e.g. `--two_body_radial 2` or `--acsf_r_cut 7.0`
(`--set KEY=VALUE` and `--hyperparams KEY=VALUE ...` work too).

MCMC temperature is `T = B * T0` with `T0 = C0 / n_params` (`C0` is the cost of
the best fit), so `-B 1` is the Bayesian-posterior reference temperature.

### Running on a cluster

`hpc/submit_uq.py` writes and submits a SLURM/PBS job for any command or a list
of commands (one per line, executed round-robin by `hpc/run_mcmc_task_runner.py`):

```bash
python hpc/submit_uq.py --site delta --job-name mcmc --ntasks 16 --walltime 12:00:00 \
    --account X -- python sample/run_mcmc.py -m POD_energy --POD-index 15 --parallel
```

## Testing

```bash
pytest              # data loading, fit, MCMC, subsampling, CV groups, calibration, BIC/AIC
pytest -m slow      # also the LAMMPS-backed POD fit / evaluation
```

## Citation

See [`CITATION.cff`](CITATION.cff).  Released under the [MIT license](LICENSE).
