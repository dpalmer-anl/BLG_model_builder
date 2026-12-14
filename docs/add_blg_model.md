# Adding a model

The workflow scripts (`fit`, `sample`, `analysis`) are model-agnostic: they call
`get_model_inputs(model_name, **hyperparameters)` and work with the dictionaries
it returns.  A new model therefore needs four pieces.

## 1. Model implementation (`src/models/`)

*Tight-binding hopping model* -- subclass `TBModelBase` in
[`tb_models.py`](../src/models/tb_models.py):

- `evaluate(descriptors, params)` -- the physics; `descriptors(atoms)` delegates to
  [`tb_descriptors.py`](../src/models/tb_descriptors.py);
- register a `ModelSpec` in `_register_tb_models()` (name matching, hyperparameter
  schema, best-fit cache name, data-set name).

The `MK` / `LETB*` models (`MKHoppingModel`, `LETBHoppingModel`, `LETBInterlayerModel`,
`LETBIntralayerModel`) are examples of non-linear hopping models: they use `fit_kind = "generic"`,
so `get_model_inputs` fits them with `fit_hopping_model` starting from
`data/initial_params/<name>_best_fit_params_estimate.npz` (starting values and prior bounds),
and `hopping_pairs(atoms, params)` gives the hoppings and bond vectors used for band structures.
Register such a model with `_simple(...)` in `_register_tb_models()` and add its data loader to
`_load_tb_hopping_data()` in `src/data/loader.py`.

*Energy / force model evaluated by LAMMPS* -- subclass `LammpsCalculatorBase` in
[`lammps_calculators.py`](../src/models/lammps_calculators.py) and implement
`_write_potential_files`, `_pair_style_commands`, `set_parameters` and
`get_parameters`.

## 2. Data (`src/data/loader.py`)

Add a branch to `load_data_for_model()` returning
`xdata_train, xdata_test, xdata, ydata_train, ydata_test, ydata`, each a dict keyed by
`"hopping"` or `"energy"` (energy data may also hold `"forces"`).

## 3. Fitting (`src/fitting/`)

Add a fit function to [`model_fit.py`](../src/fitting/model_fit.py) and a branch to
`get_model_inputs()` in [`model_inputs.py`](../src/fitting/model_inputs.py).  It returns

```
calc, xdata_train, xdata_test, xdata, ydata_train, ydata_test, ydata, ypred_bestfit, params, bounds
```

where `calc[key](x, params)` evaluates the model on one data entry, `params[key]` are
the best-fit parameters and `bounds[key]` is an `(n_params, 2)` array of uniform prior
bounds.  The MCMC, subsampling and calibration code only relies on this interface.

## 4. Sampling and propagation

- MCMC works for any `get_model_inputs` model without further changes.
- Subsampling needs a refit branch in `get_subsamp_ensemble()` (`tb_hoppings` for generic hopping models)
  ([`sampling/subsample.py`](../src/sampling/subsample.py)).
- Cross-validation needs a group labelling of the configurations
  ([`sampling/cross_validation.py`](../src/sampling/cross_validation.py)).
- Propagation to structures / bands needs the model in
  [`analysis/model_runtime.py`](../src/analysis/model_runtime.py) (how an ensemble member
  is applied to a calculator).

Finish with a test in `tests/` and a line in the model table of the main README.

## Generic hyperparameter flags

Every command-line script accepts model hyperparameters without a dedicated argparse flag
([`cli/hyperparams.py`](../src/cli/hyperparams.py)):

```bash
python fit/fit_model.py --models POD_energy --two_body_radial 2 --three_body_angular 4   # --KEY VALUE
python sample/run_mcmc.py -m POD_energy -B 0.1 --set regularization=1e-10                 # --set KEY=VALUE
python sample/run_subsample.py -m ACSF_hoppings_sk --hyperparams acsf_r_cut=7.0 use_envelope=false
```

Values are coerced to `int` / `float` / `bool` / `None` / JSON / `str` and forwarded as
keyword arguments to `get_model_inputs` and `load_data_for_model`.  To make a new
model tunable this way, read each hyperparameter from that keyword dictionary
(`data_kw.get("my_key", default)`) instead of using a constant or a new argparse flag.

| Model | Keys |
|-------|------|
| `ACSF_hoppings_sk` | `M`, `W` (also in the name, `..._M_10_W_6`), `acsf_r_cut`, `use_envelope` |
| `MK`, `LETB*` | `nn_val` (shell of a bare `LETB_intralayer`, also in the name `..._NN_val_2`), `r_cut` (combined `LETB` only) |
| `Tersoff*`, `Kolmogorov_Crespi`, `DRIP`, `REBO+*` | `fit_maxiter`, `refit`, `continue_fit`, `supercells`, `lj_eps`, `lj_sigma`, `lj_density`, `lj_substrate_z` (LJ keys only for `+LJ_continuum`) |
| `POD_energy` | `two_body_radial`, `three_body_radial`, `three_body_angular`, `four_body_*`, `five_body_*`, `six_body_*`, `seven_body_*`, `regularization`, `weight_energy`, `weight_force`, `pod_cutoff` |

The generic flags change the values used for fitting but not the cache / ensemble folder name;
folder tags come from `-M`, `-W` and `--POD-index`.
