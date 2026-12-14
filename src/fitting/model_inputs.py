"""Assemble data, best-fit parameters and calculators for fitting and MCMC.

:func:`get_model_inputs` is the single entry point used by the fitting, MCMC and
subsampling workflows. Supported model names:

* ``ACSF_hoppings_sk[_M_<M>_W_<W>]`` -- linear Slater-Koster ACSF hopping model
  (prediction = descriptors @ params).
* ``MK``, ``LETB``, ``LETB_interlayer``, ``LETB_intralayer_NN_val_<1|2|3>`` -- the
  Moon-Koshino and LETB tight-binding hopping models
  (:mod:`blg_model_builder.models.tb_models`); non-linear, fitted by bounded
  least squares from the shipped initial parameters in ``data/initial_params/``.
* ``POD_energy[...]`` -- linear POD interlayer energy model evaluated through LAMMPS.
* Classical LAMMPS potentials (:mod:`blg_model_builder.models.baseline_models`):
  ``Tersoff``, ``Kolmogorov_Crespi``, ``DRIP``, ``Tersoff+Kolmogorov_Crespi``,
  ``Tersoff+DRIP``, ``REBO+Kolmogorov_Crespi`` and ``REBO+DRIP``.  The ``+LJ_continuum``
  variants (``POD+LJ_continuum``, ``REBO+Kolmogorov_Crespi+LJ_continuum``,
  ``REBO+DRIP+LJ_continuum``) share the fit and ensemble of their base model; the
  fixed substrate only enters the analysis calculators.

Best-fit parameters are fitted once and cached under ``best_fit_params/``
(relative to the current working directory); later calls reuse the cache.
"""
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from blg_model_builder.data.loader import DEFAULT_DATA_SPLIT_SEED, load_data_for_model
from blg_model_builder.models.baseline_models import (
    build_calculator,
    default_supercells,
    has_per_atom_shift,
    is_classical_model,
    n_physical_params,
    param_layout,
    parse_baseline_name,
)
from blg_model_builder.models.lammps_calculators import PODLammpsCalculator
from blg_model_builder.fitting.model_fit import (
    fit_acsf_linear_hopping,
    fit_hopping_model,
    fit_lammps_potential,
    fit_pod,
    get_prediction,
    init_energy_shift,
)
from blg_model_builder.paths import DATA_DIR
from blg_model_builder.models.potentials import ncoeff_from_params, pod_hyperparams_to_str
from blg_model_builder.models.registry import canonical_name, is_hopping_model
from blg_model_builder.models.tb_models import create_tb_model, get_acsf_hoppings_sk

_BEST_FIT_PARAMS_SUBDIR = "best_fit_params"

# Uniform prior half-width for every linear coefficient (ACSF and POD).
_PARAM_BOUND = 1e4

# Default POD radial basis settings used when no ``pod_hyperparams`` dict is given.
POD_DEFAULT_BESSEL_POLYNOMIAL_DEGREE = 4
POD_DEFAULT_INVERSE_POLYNOMIAL_DEGREE = 8

_MW_IN_NAME_RE = re.compile(r"[_\-]M[_\-](\d+)[_\-]W[_\-](\d+)", re.IGNORECASE)

# Calculator built by the latest :func:`get_model_inputs` call (UQ propagation scripts).
_UQ_LAMMPS_RUNTIME: Dict[str, Any] = {}


def _register_uq_lammps_runtime(calc_obj: Any) -> None:
    _UQ_LAMMPS_RUNTIME.clear()
    _UQ_LAMMPS_RUNTIME["calc_obj"] = calc_obj


def get_uq_lammps_runtime() -> Dict[str, Any]:
    """Return ``{"calc_obj": <LAMMPS calculator>}`` from the latest :func:`get_model_inputs` call.

    Empty if the latest call did not build a LAMMPS calculator (hopping models).
    """
    return dict(_UQ_LAMMPS_RUNTIME)


def _uniform_bounds(n_params: int) -> np.ndarray:
    """``(n_params, 2)`` array of ``[-_PARAM_BOUND, _PARAM_BOUND]`` rows."""
    return np.array([[-_PARAM_BOUND, _PARAM_BOUND]] * int(n_params), dtype=float)


# ── ACSF_hoppings_sk ─────────────────────────────────────────────────────────

def _hopping_observation_count(y) -> int:
    """Total hopping targets in a list-of-blocks or ndarray observation."""
    if isinstance(y, list):
        return int(sum(np.asarray(block, dtype=float).size for block in y))
    y_arr = np.asarray(y)
    if y_arr.dtype == object:
        return int(sum(np.asarray(block, dtype=float).size for block in y_arr.ravel()))
    return int(y_arr.size)


def _normalize_hopping_ypred_blocks(yp) -> list:
    """Return a list of 1-D prediction arrays (one per structure)."""
    if isinstance(yp, list):
        return [np.asarray(b, dtype=float).ravel() for b in yp]
    yp_arr = np.asarray(yp)
    if yp_arr.dtype == object and yp_arr.size > 0:
        return [np.asarray(b, dtype=float).ravel() for b in yp_arr.ravel()]
    return [np.asarray(yp_arr, dtype=float).ravel()]


def _acsf_sk_predict(x_blocks, params) -> list:
    """Hopping predictions for each descriptor block."""
    return [
        np.asarray(get_acsf_hoppings_sk(np.asarray(blk, dtype=float), params), dtype=float)
        for blk in x_blocks
    ]


def _inputs_acsf_sk(data_kw, xdata_train, ydata_train, xdata):
    """Best-fit parameters and calculator for ``ACSF_hoppings_sk``.

    The linear model is fitted by ridge least squares on the training split
    and cached as ``ACSF_hoppings_sk_M_<M>_W_<W>[_splitseed_<seed>]_best_fit_params.npz``
    (the split-seed tag is omitted for the default seed).
    """
    M = int(data_kw.get("acsf_M", data_kw.get("M", 10)))
    W = int(data_kw.get("acsf_W", data_kw.get("W", 3)))
    split_seed = int(data_kw.get("data_split_seed", DEFAULT_DATA_SPLIT_SEED))
    split_tag = "" if split_seed == DEFAULT_DATA_SPLIT_SEED else f"_splitseed_{split_seed}"
    cache_path = (
        f"{_BEST_FIT_PARAMS_SUBDIR}/ACSF_hoppings_sk_M_{M}_W_{W}{split_tag}_best_fit_params.npz"
    )
    x_train = xdata_train["hopping"]
    y_train = ydata_train["hopping"]

    if os.path.exists(cache_path):
        data = np.load(cache_path, allow_pickle=True)
        params = np.asarray(data["params"], dtype=float)
        if "bounds" in data.files:
            bounds = np.asarray(data["bounds"], dtype=float)
        else:
            bounds = _uniform_bounds(params.shape[0])
        cached_ypred = data["ypred_bestfit"] if "ypred_bestfit" in data.files else None
        if cached_ypred is not None and (
            _hopping_observation_count(cached_ypred) == _hopping_observation_count(y_train)
        ):
            ypred = _normalize_hopping_ypred_blocks(cached_ypred)
        else:
            if cached_ypred is not None:
                print(
                    "  ACSF_hoppings_sk: cached ypred_bestfit length does not match "
                    "train split; recomputing from params.",
                    flush=True,
                )
            ypred = _acsf_sk_predict(x_train, params)
    else:
        params, ypred = fit_acsf_linear_hopping(x_train, y_train)
        bounds = _uniform_bounds(np.asarray(params).shape[0])
        np.savez(
            cache_path,
            params=params,
            bounds=bounds,
            ypred_bestfit=np.array(ypred, dtype=object),
            acsf_M=np.int32(M),
            acsf_W=np.int32(W),
        )

    calc = {"hopping": get_acsf_hoppings_sk}
    return calc, {"hopping": ypred}, {"hopping": params}, {"hopping": bounds}


# ── MK / LETB hopping models ─────────────────────────────────────────────────

def _inputs_tb_generic(model_name, data_kw, xdata_train, ydata_train, xdata):
    """Best-fit parameters and calculator for ``MK`` / ``LETB*`` (canonical *model_name*).

    The parameters are loaded from ``best_fit_params/<model>_best_fit_params.npz``
    if present.  Otherwise the bounded least-squares fit of
    :func:`~blg_model_builder.fitting.model_fit.fit_hopping_model` is run from the
    shipped initial parameters ``data/initial_params/<model>_best_fit_params_estimate.npz``
    (which also provide the prior bounds) and cached.  Non-default data split seeds
    add a ``_splitseed_<seed>`` tag to the cache name.
    """
    model = create_tb_model(model_name)
    stem = model.cache_basename()[: -len("_best_fit_params")]
    split_seed = int(data_kw.get("data_split_seed", DEFAULT_DATA_SPLIT_SEED))
    split_tag = "" if split_seed == DEFAULT_DATA_SPLIT_SEED else f"_splitseed_{split_seed}"
    cache_path = f"{_BEST_FIT_PARAMS_SUBDIR}/{stem}{split_tag}_best_fit_params.npz"
    x_train, y_train = xdata_train["hopping"], ydata_train["hopping"]

    if os.path.exists(cache_path):
        data = np.load(cache_path, allow_pickle=True)
        params = np.asarray(data["params"], dtype=float).ravel()
        bounds = np.asarray(data["bounds"], dtype=float)
        cached_ypred = data["ypred_bestfit"] if "ypred_bestfit" in data.files else None
        if cached_ypred is not None and (
            _hopping_observation_count(cached_ypred) == _hopping_observation_count(y_train)
        ):
            ypred = _normalize_hopping_ypred_blocks(cached_ypred)
        else:
            ypred = _normalize_hopping_ypred_blocks(get_prediction(model, x_train, params))
    else:
        initial = DATA_DIR / "initial_params" / f"{stem}_best_fit_params_estimate.npz"
        seed = np.load(initial, allow_pickle=True)
        p0 = np.asarray(seed["params"], dtype=float).ravel()
        bounds = np.asarray(seed["bounds"], dtype=float)
        params, ypred = fit_hopping_model(model, x_train, y_train, p0, bounds, label=model_name)
        np.savez(
            cache_path, params=params, bounds=bounds, ypred_bestfit=np.array(ypred, dtype=object),
        )
    return {"hopping": model}, {"hopping": ypred}, {"hopping": params}, {"hopping": bounds}


# ── POD_energy ───────────────────────────────────────────────────────────────

def _indices_in_full_batch(x_subset, x_full) -> list:
    """Row indices of ``x_subset`` structures inside ``x_full`` (same ``Atoms`` objects)."""
    idx = {id(a): i for i, a in enumerate(x_full)}
    return [idx[id(a)] for a in x_subset]


def _make_pod_descriptor_evaluator(calc_obj, xdata_atoms):
    """Return an MCMC energy evaluator ``evaluator(atoms, params)`` backed by POD descriptors.

    Descriptors for every structure in ``xdata_atoms`` are extracted once via
    :meth:`PODLammpsCalculator.compute_pod_descriptors` (one LAMMPS pass per
    descriptor). Each parameter proposal then evaluates ``E = params · D`` in
    NumPy, for all structures at once, with no further LAMMPS calls. ``atoms``
    must be one of the objects in ``xdata_atoms`` (looked up by identity).

    Returns the energy only (POD forces are not used in the MCMC likelihood);
    for a non-finite energy an ``(energy, NaN forces)`` tuple is returned.
    """
    descriptors = calc_obj.compute_pod_descriptors(xdata_atoms)
    idx = {id(a): i for i, a in enumerate(xdata_atoms)}
    state = {"params": None, "energies": None}

    def evaluator(atoms, params):
        params_arr = np.asarray(params, dtype=np.float64)
        if state["params"] is None or not np.array_equal(params_arr, state["params"]):
            state["energies"] = calc_obj.energy_from_descriptors(params_arr, descriptors)
            state["params"] = params_arr.copy()
        e = float(state["energies"][idx[id(atoms)]])
        if not np.isfinite(e):
            return e, np.full((len(atoms), 3), np.nan)
        return e

    return evaluator


def _resolve_pod_descriptor_hyperparams(data_kw: Dict[str, Any]) -> Tuple[Dict[str, Any], float]:
    """POD descriptor hyperparameter dict and cutoff radius from *data_kw*.

    A full ``pod_hyperparams`` dict (e.g. a row of the hyperparameter-search
    CSV) takes priority. Otherwise the dict is built from per-body keys
    (``two_body_radial``, ``three_body_angular``, ...), with ``M`` / ``W`` as
    shorthand defaults for the 2-4-body radial counts / angular degrees.
    The cutoff is ``pod_cutoff`` (or ``rcut``), default 6.0 Å.
    """
    rcut = float(data_kw.get("pod_cutoff", data_kw.get("rcut", 6.0)))
    pod_hp_override = data_kw.get("pod_hyperparams")
    if isinstance(pod_hp_override, dict) and pod_hp_override:
        hyperparams = dict(pod_hp_override)
        hyperparams.setdefault("species", ["C"])
        return hyperparams, rcut
    M = int(data_kw.get("M", 10))
    W = int(data_kw.get("W", 4))
    hyperparams = {
        "species": ["C"],
        "bessel_polynomial_degree": POD_DEFAULT_BESSEL_POLYNOMIAL_DEGREE,
        "inverse_polynomial_degree": POD_DEFAULT_INVERSE_POLYNOMIAL_DEGREE,
        "twobody_number_radial_basis_functions": int(data_kw.get("two_body_radial", M)),
        "threebody_number_radial_basis_functions": int(data_kw.get("three_body_radial", M)),
        "threebody_angular_degree": int(data_kw.get("three_body_angular", W)),
        "fourbody_number_radial_basis_functions": int(data_kw.get("four_body_radial", M)),
        "fourbody_angular_degree": int(data_kw.get("four_body_angular", W)),
        # Set the 5-7 body radial counts to 0 to drop those terms.
        "fivebody_number_radial_basis_functions": int(data_kw.get("five_body_radial", 4)),
        "fivebody_angular_degree": int(data_kw.get("five_body_angular", 3)),
        "sixbody_number_radial_basis_functions": int(data_kw.get("six_body_radial", 3)),
        "sixbody_angular_degree": int(data_kw.get("six_body_angular", 2)),
        "sevenbody_number_radial_basis_functions": int(data_kw.get("seven_body_radial", 2)),
        "sevenbody_angular_degree": int(data_kw.get("seven_body_angular", 2)),
    }
    return hyperparams, rcut


def _pod_cache_path(hyperparams: Dict[str, Any], data_kw: Dict[str, Any]) -> str:
    """Best-fit cache path; encodes coefficient count, regularization and search hash."""
    regularization = float(data_kw.get("regularization", 1e-12))
    intra_tag = "_intra" if bool(data_kw.get("include_intralayer", False)) else ""
    pod_hash = str(data_kw.get("pod_hash", "")).strip()
    hash_tag = f"_{pod_hash}" if pod_hash else ""
    return (
        f"{_BEST_FIT_PARAMS_SUBDIR}/POD_energy_{ncoeff_from_params(hyperparams)}"
        f"_reg{regularization:.0e}{intra_tag}{hash_tag}_best_fit_params.npz"
    )


def _cached_pod_coefficients(cache_path: str, pod_hash: str) -> Optional[np.ndarray]:
    """POD coefficients from the best-fit cache, else from the hyperparameter-search cache.

    Returns ``None`` if neither exists.
    """
    if os.path.exists(cache_path):
        return np.asarray(np.load(cache_path)["params"], dtype=float).ravel()
    from blg_model_builder.fitting.pod_selection import load_pod_hyperparam_search_fit

    search_params = load_pod_hyperparam_search_fit(pod_hash)
    if search_params is None:
        return None
    print(
        f"[POD_energy] loaded coefficients from hyperparam search cache ({pod_hash})",
        flush=True,
    )
    return np.asarray(search_params, dtype=float).ravel()


def _inputs_pod(data_kw, xdata_train, ydata_train, xdata):
    """Best-fit parameters and calculator for ``POD_energy``.

    Coefficients come from the best-fit cache, else from the hyperparameter
    search cache for ``pod_hash``, else from a LAMMPS ``fitpod`` fit on the
    training split. ``calc["energy"]`` is a descriptor-based evaluator; the
    underlying :class:`PODLammpsCalculator` is registered for
    :func:`get_uq_lammps_runtime`.
    """
    hyperparams, rcut = _resolve_pod_descriptor_hyperparams(data_kw)
    pod_hash = str(data_kw.get("pod_hash", "")).strip()
    cache_path = _pod_cache_path(hyperparams, data_kw)
    had_cache = os.path.exists(cache_path)

    params = _cached_pod_coefficients(cache_path, pod_hash)
    if params is None:
        if pod_hash:
            raise FileNotFoundError(
                "POD_energy was selected from pod_hyperparam_search.csv, but its "
                f"associated fit cache is missing for hash {pod_hash!r}."
            )
        params = fit_pod(
            pod_hyperparams_to_str(hyperparams, rcut, ["C"]),
            xdata_train["energy"],
            regularization=float(data_kw.get("regularization", 1e-12)),
            weight_energy=float(data_kw.get("weight_energy", 1000.0)),
            weight_force=float(data_kw.get("weight_force", 1.0)),
        )
    params = np.asarray(params, dtype=float).ravel()
    bounds = _uniform_bounds(params.size)

    calc_obj = PODLammpsCalculator(hyperparams, params, elements=["C"], cutoff=rcut)
    _register_uq_lammps_runtime(calc_obj)
    # Prepares the LAMMPS batch on the full data set and precomputes its descriptors.
    calc = {"energy": _make_pod_descriptor_evaluator(calc_obj, xdata["energy"])}

    train_idx = _indices_in_full_batch(xdata_train["energy"], xdata["energy"])
    ypred = {
        "energy": calc_obj.energy_from_descriptors(params, calc_obj._batch_descriptors[train_idx]),
    }
    calc_obj.set_parameters(params.tolist())
    _, forces_full = calc_obj.evaluate_batch()
    ypred["forces"] = [forces_full[i] for i in train_idx]

    if not had_cache:
        np.savez(
            cache_path,
            params=params,
            bounds=bounds,
            ypred_bestfit=ypred["energy"],
            **{k: v for k, v in hyperparams.items() if k != "species"},
        )
    return calc, ypred, {"energy": params}, {"energy": bounds}


def build_and_register_uq_runtime_calculator(
    model_name: str,
    data_kw: Optional[Dict[str, Any]] = None,
) -> None:
    """Build and register a LAMMPS calculator without loading training data.

    Used by :func:`get_model_inputs` when ``calculator_only=True`` (UQ
    propagation / relaxation); retrieve it with :func:`get_uq_lammps_runtime`.
    Classical and ``+LJ_continuum`` models are handled by
    :func:`build_classical_runtime_calculator`.  For ``POD_energy``,
    coefficients come from the best-fit or hyperparameter-search cache (zeros
    if neither exists); ensemble draws overwrite them afterwards.
    """
    data_kw = dict(data_kw or {})
    if parse_baseline_name(model_name) is not None:
        build_classical_runtime_calculator(model_name, data_kw)
        return
    if not model_name.startswith("POD_energy"):
        raise ValueError(
            f"calculator_only=True is only supported for POD_energy and classical "
            f"models, got {model_name!r}."
        )
    hyperparams, rcut = _resolve_pod_descriptor_hyperparams(data_kw)
    coeffs = _cached_pod_coefficients(
        _pod_cache_path(hyperparams, data_kw), str(data_kw.get("pod_hash", "")).strip(),
    )
    if coeffs is None:
        coeffs = np.zeros(ncoeff_from_params(hyperparams), dtype=np.float64)
    _register_uq_lammps_runtime(
        PODLammpsCalculator(hyperparams, coeffs, elements=["C"], cutoff=rcut)
    )


# ── Classical LAMMPS potentials (Tersoff, KC, DRIP, REBO and hybrids) ─────────

# Shipped best-fit parameter sets / initial guesses (data/).
_SEED_DIR = DATA_DIR / "best_fit_params"
_INITIAL_DIR = DATA_DIR / "initial_params"
_INITIAL_FILES = {
    "tersoff": "Tersoff", "kc": "Kolmogorov_Crespi", "drip": "DRIP", "rebo": "REBO",
}


def make_batch_evaluator(calc_obj, xdata_atoms):
    """Return ``evaluator(atoms, params) -> (energy, forces)`` backed by batch LAMMPS runs.

    ``prepare_batch`` is called once on *xdata_atoms*; every new parameter vector
    triggers a single ``evaluate_batch`` over all structures, and later calls with
    the same vector are served from that result.  ``atoms`` must be one of the
    objects in *xdata_atoms* (looked up by identity).
    """
    calc_obj.prepare_batch(xdata_atoms)
    index = {id(a): i for i, a in enumerate(xdata_atoms)}
    state: Dict[str, Any] = {"params": None, "energies": None, "forces": None}

    def evaluator(atoms, params):
        params_arr = np.asarray(params, dtype=np.float64)
        if state["params"] is None or not np.array_equal(params_arr, state["params"]):
            calc_obj.set_parameters(params_arr)
            state["energies"], state["forces"] = calc_obj.evaluate_batch()
            state["params"] = params_arr.copy()
        i = index[id(atoms)]
        f = state["forces"][i]
        if f is None:  # LAMMPS failed for this structure
            f = np.full((len(atoms), 3), np.nan)
        return float(state["energies"][i]), np.asarray(f, dtype=float)

    return evaluator


def _initial_classical_params(base: str) -> Tuple[np.ndarray, np.ndarray]:
    """Initial flat parameters (shift 0) and bounds of a classical base model."""
    blocks, bnds = [], []
    for block, n in param_layout(base):
        path = _INITIAL_DIR / f"{_INITIAL_FILES[block]}_best_fit_params_estimate.npz"
        data = np.load(path, allow_pickle=True)
        blocks.append(np.asarray(data["params"], dtype=float)[:n])
        bnds.append(np.asarray(data["bounds"], dtype=float)[:n])
    params = np.concatenate(blocks + [[0.0]])
    bounds = np.vstack(bnds + [[[-1e3, 1e3]]])
    return params, bounds


def _classical_cache_name(base: str, data_kw: Dict[str, Any]) -> str:
    """Cache file name; tags only appear for non-default data settings."""
    tags = ""
    lot = str(data_kw.get("level_of_theory", "rVV10"))
    if lot != "rVV10":
        tags += f"_{lot}"
    if int(data_kw.get("supercells", default_supercells(base))) != default_supercells(base):
        tags += f"_sc{int(data_kw['supercells'])}"
    split_seed = int(data_kw.get("data_split_seed", DEFAULT_DATA_SPLIT_SEED))
    if split_seed != DEFAULT_DATA_SPLIT_SEED:
        tags += f"_splitseed_{split_seed}"
    return f"{base}{tags}_best_fit_params.npz"


def _load_classical_cache(base: str, cache_name: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """``(params, bounds)`` from ``best_fit_params/`` or the shipped seed set, else ``None``.

    Parameter vectors without the trailing shift (legacy caches) are returned with
    ``shift = nan`` so the caller can initialise it.
    """
    for directory in (Path(_BEST_FIT_PARAMS_SUBDIR), _SEED_DIR):
        path = directory / cache_name
        if not path.is_file():
            continue
        data = np.load(path, allow_pickle=True)
        params = np.asarray(data["params"], dtype=float).ravel()
        n = n_physical_params(base)
        if base == "DRIP" and params.size in (10, 11):  # legacy [8 params, B, eta (, shift)]
            params = params[:8] if params.size == 10 else np.append(params[:8], params[-1])
        if params.size == n:
            params = np.append(params, np.nan)
        if params.size != n + 1:
            raise ValueError(f"{path}: expected {n} or {n + 1} parameters, got {params.size}")
        if "bounds" in data.files and np.asarray(data["bounds"]).shape[0] >= n:
            bounds = np.asarray(data["bounds"], dtype=float)[: n + 1]
            if bounds.shape[0] == n:
                bounds = np.vstack([bounds, [[-1e3, 1e3]]])
        else:
            bounds = _initial_classical_params(base)[1]
        if directory == _SEED_DIR:
            print(f"[{base}] using the shipped best-fit parameters ({path.name})", flush=True)
        return params, bounds
    return None


def _inputs_classical(base: str, data_kw, xdata_train, ydata_train, xdata):
    """Best-fit parameters and calculator for a classical base model.

    Order of preference: the ``best_fit_params/`` cache, the shipped seed set in
    ``data/best_fit_params/``, else an L-BFGS-B fit from ``data/initial_params/``.
    ``refit=True`` ignores both caches; ``continue_fit=True`` restarts the fit from the
    cached (or checkpointed) parameters.  ``fit_maxiter`` (default 100) bounds the
    number of L-BFGS-B iterations.
    """
    per_atom = has_per_atom_shift(base)
    cache_name = _classical_cache_name(base, data_kw)
    cache_path = os.path.join(_BEST_FIT_PARAMS_SUBDIR, cache_name)
    ckpt_path = cache_path[: -len(".npz")] + "_checkpoint.npz"
    refit = bool(data_kw.get("refit", False))
    continue_fit = bool(data_kw.get("continue_fit", False))

    cached = None if refit else _load_classical_cache(base, cache_name)
    if continue_fit and os.path.exists(ckpt_path):
        ck = np.load(ckpt_path, allow_pickle=True)
        cached = (np.asarray(ck["params"], dtype=float), np.asarray(ck["bounds"], dtype=float))
        print(f"[{base}] continuing from checkpoint {ckpt_path}", flush=True)
    if cached is None:
        p0, bounds = _initial_classical_params(base)
        do_fit = True
    else:
        p0, bounds = cached
        do_fit = continue_fit
    p_build = np.where(np.isfinite(p0), p0, 0.0)

    calc_obj = build_calculator(base, p_build)
    _register_uq_lammps_runtime(calc_obj)
    evaluator = make_batch_evaluator(calc_obj, xdata["energy"])
    atoms_train, y_train = xdata_train["energy"], ydata_train["energy"]

    if do_fit:
        def checkpoint(p_now, it):
            np.savez(ckpt_path, params=p_now, bounds=bounds, iteration=it)

        # Fit on a calculator that only holds the training structures (the full-batch
        # evaluator also covers the test split and is only needed afterwards).
        fit_calc = build_calculator(base, p_build)
        try:
            params, bounds, _, _ = fit_lammps_potential(
                make_batch_evaluator(fit_calc, atoms_train), atoms_train, y_train, p_build,
                bounds, per_atom_shift=per_atom, maxiter=int(data_kw.get("fit_maxiter", 100)),
                checkpoint=checkpoint, label=base,
            )
        finally:
            fit_calc.close()
        ypred_e, ypred_f = get_prediction(evaluator, atoms_train, params)
        ypred_e = np.asarray(ypred_e, dtype=float)
    else:
        if not np.isfinite(p0[-1]):
            p0, bounds = init_energy_shift(
                evaluator, atoms_train, y_train, p_build, bounds,
                per_atom_shift=per_atom, label=base,
            )
        params = p0
        ypred_e, ypred_f = get_prediction(evaluator, atoms_train, params)
        ypred_e = np.asarray(ypred_e, dtype=float)

    if do_fit or not os.path.exists(cache_path):
        np.savez(
            cache_path,
            params=params,
            bounds=bounds,
            ypred_bestfit=ypred_e,
            shift_per_atom=per_atom,
            param_layout=np.array([f"{b}({n})" for b, n in param_layout(base)] + ["shift"], dtype=object),
        )
        if os.path.exists(ckpt_path):
            os.remove(ckpt_path)

    calc = {"energy": evaluator}
    ypred = {"energy": np.asarray(ypred_e, dtype=float), "forces": list(ypred_f)}
    return calc, ypred, {"energy": params}, {"energy": bounds}


def build_classical_runtime_calculator(model_name: str, data_kw: Dict[str, Any]) -> None:
    """Register the calculator of a classical / ``+LJ_continuum`` model (no data loaded).

    Parameters come from the best-fit cache or the shipped seed set (else the
    initial guess); ensemble draws overwrite them afterwards.
    """
    spec = parse_baseline_name(model_name)
    if spec is None:
        raise ValueError(f"Not a classical / LJ-continuum model: {model_name!r}")
    if spec.kind == "pod":
        hyperparams, rcut = _resolve_pod_descriptor_hyperparams(data_kw)
        coeffs = _cached_pod_coefficients(
            _pod_cache_path(hyperparams, data_kw), str(data_kw.get("pod_hash", "")).strip(),
        )
        if coeffs is None:
            coeffs = np.zeros(ncoeff_from_params(hyperparams), dtype=np.float64)
        _register_uq_lammps_runtime(
            PODLammpsCalculator(
                hyperparams, coeffs, elements=["C"], cutoff=rcut,
                lj_continuum={k: data_kw[f"lj_{k}"] for k in ("eps", "sigma", "density", "substrate_z")
                              if data_kw.get(f"lj_{k}") is not None} or True,
            )
        )
        return
    base = spec.ensemble_name
    cached = _load_classical_cache(base, _classical_cache_name(base, data_kw))
    params = _initial_classical_params(base)[0] if cached is None else cached[0]
    calc_obj = build_calculator(base, np.where(np.isfinite(params), params, 0.0))
    if spec.lj_continuum:
        calc_obj.enable_lj_continuum(**{
            k: data_kw[f"lj_{k}"] for k in ("eps", "sigma", "density", "substrate_z")
            if data_kw.get(f"lj_{k}") is not None
        })
    _register_uq_lammps_runtime(calc_obj)


# ── Entry point ──────────────────────────────────────────────────────────────
def get_model_inputs(model_name, supercells=None,
                    hyperparameters: Optional[Dict[str, Any]] = None,
                    M: Optional[int] = None,
                    W: Optional[int] = None,
                    **kwargs):
    """Load data, best-fit parameters and calculators for fitting / MCMC.

    Parameters
    ----------
    model_name : str
        ``ACSF_hoppings_sk[_M_<M>_W_<W>]``, ``MK``, ``LETB``, ``LETB_interlayer``,
        ``LETB_intralayer_NN_val_<1|2|3>`` (or ``LETB_intralayer`` with ``nn_val``),
        ``POD_energy[...]`` or a classical potential (``Tersoff``, ``Kolmogorov_Crespi``, ``DRIP``,
        ``Tersoff+Kolmogorov_Crespi``, ``Tersoff+DRIP``, ``REBO+Kolmogorov_Crespi``,
        ``REBO+DRIP``; ``+LJ_continuum`` names resolve to the base model, see
        :mod:`blg_model_builder.models.baseline_models`). For the
        hopping model, ``M`` / ``W`` encoded in the name override any ``M`` /
        ``W`` keyword so that descriptors and cache names always match the name.
    supercells : int or tuple, optional
        Supercell repeat factors for the energy data set (default: 1, or 2 for
        ``Tersoff+Kolmogorov_Crespi`` / ``Tersoff+DRIP``).
    hyperparameters : dict, optional
        Model keywords; merged first, then ``kwargs``, then ``M`` / ``W``.
    M, W : int, optional
        Basis-size shorthands: ACSF radial / angular sizes for the hopping
        model (``acsf_M`` / ``acsf_W`` take priority), or default 2-4-body
        radial counts / angular degrees for POD.
    **kwargs
        Forwarded to :func:`DataLoader.load_data_for_model` (e.g. ``r_cut``,
        ``level_of_theory``, ``data_split_seed``) and used for the fit:

        * POD descriptors: ``pod_hyperparams`` (full dict) and ``pod_cutoff``,
          or the per-body keys of :func:`_resolve_pod_descriptor_hyperparams`.
        * POD fit: ``regularization`` (1e-12), ``weight_energy`` (1000),
          ``weight_force`` (1).
        * ``pod_hash``: hash of the hyperparameter-search CSV row the model was
          selected from; its search-cache coefficients are used when no
          best-fit cache exists.
        * ``include_intralayer``: only adds an ``_intra`` tag to the POD cache name.
        * classical potentials: ``refit`` (ignore cached / shipped parameters),
          ``continue_fit`` (restart the fit from the cache / checkpoint) and
          ``fit_maxiter`` (L-BFGS-B iterations, default 100); ``lj_eps``,
          ``lj_sigma``, ``lj_density``, ``lj_substrate_z`` override the substrate
          (``calculator_only`` runtime of ``+LJ_continuum`` models).
        * ``calculator_only=True``: only build and register the POD calculator
          (see :func:`build_and_register_uq_runtime_calculator`); all returned
          dicts are empty.

        Unrecognised keys are ignored.

    Returns
    -------
    calc, xdata_train, xdata_test, xdata, ydata_train, ydata_test, ydata, ypred_bestfit, params, bounds
        Dicts keyed by ``"hopping"`` (ACSF) or ``"energy"`` (POD; ``ydata*``
        and ``ypred_bestfit`` also contain ``"forces"``). ``calc[key](x, params)``
        evaluates the model on one data entry, ``ypred_bestfit`` holds the
        best-fit predictions on the training split, and ``bounds[key]`` is an
        ``(n_params, 2)`` array of uniform prior bounds.

    Notes
    -----
    Best-fit caches (``best_fit_params/`` under the working directory):

    * ``ACSF_hoppings_sk_M_<M>_W_<W>[_splitseed_<seed>]_best_fit_params.npz``
    * ``MK[_splitseed_<seed>]_best_fit_params.npz`` (likewise ``LETB``, ``LETB_interlayer``
      and ``LETB_intralayer_NN_val_<n>``)
    * ``POD_energy_<ncoeff>_reg<reg>[_intra][_<pod_hash>]_best_fit_params.npz``
    * ``<model>_best_fit_params.npz`` for the classical potentials (flat parameters
      ``[blocks..., shift]``, see :mod:`blg_model_builder.models.baseline_models`)
    """
    _UQ_LAMMPS_RUNTIME.clear()
    data_kw: Dict[str, Any] = {**(hyperparameters or {}), **kwargs}
    if M is not None:
        data_kw["M"] = M
    if W is not None:
        data_kw["W"] = W

    spec = parse_baseline_name(model_name)
    if data_kw.pop("calculator_only", False):
        build_and_register_uq_runtime_calculator(model_name, data_kw)
        return tuple({} for _ in range(10))

    if spec is not None:
        if spec.lj_continuum:
            print(
                f"[{spec.name}] the continuum LJ substrate has no fitted parameters: "
                f"fitting the base model {spec.ensemble_name!r}.", flush=True,
            )
        model_name = spec.ensemble_name  # POD+LJ_continuum -> POD_energy[...]

    if is_classical_model(model_name):
        base_model = model_name
        if supercells is None:
            supercells = default_supercells(base_model)
        data_kw["supercells"] = supercells
        build_inputs = lambda kw, xt, yt, x: _inputs_classical(base_model, kw, xt, yt, x)  # noqa: E731
    elif model_name.startswith("ACSF_hoppings_sk"):
        mw = _MW_IN_NAME_RE.search(model_name)
        if mw:
            data_kw["M"] = int(mw.group(1))
            data_kw["W"] = int(mw.group(2))
        build_inputs = _inputs_acsf_sk
    elif model_name.startswith("POD_energy"):
        build_inputs = _inputs_pod
    elif is_hopping_model(model_name):  # MK / LETB variants (ACSF handled above)
        model_name = canonical_name(model_name, {"nn_val": data_kw.get("nn_val")})
        build_inputs = lambda kw, xt, yt, x, _n=model_name: _inputs_tb_generic(_n, kw, xt, yt, x)  # noqa: E731
    else:
        raise ValueError(
            f"Unknown model_name {model_name!r}; expected ACSF_hoppings_sk*, MK, LETB*, "
            "POD_energy* or a classical potential (see blg_model_builder.models.baseline_models)."
        )
    if supercells is None:
        supercells = 1

    xdata_train, xdata_test, xdata, ydata_train, ydata_test, ydata = load_data_for_model(
        model_name, supercells, **{k: v for k, v in data_kw.items() if k != "supercells"}
    )
    os.makedirs(_BEST_FIT_PARAMS_SUBDIR, exist_ok=True)
    calc, ypred_bestfit, params, bounds = build_inputs(data_kw, xdata_train, ydata_train, xdata)
    return calc, xdata_train, xdata_test, xdata, ydata_train, ydata_test, ydata, ypred_bestfit, params, bounds
