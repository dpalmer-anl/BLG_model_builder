"""
Calculators for propagating energy-model MCMC ensembles to derived properties.

Supported models: ``POD_energy*`` and the classical LAMMPS potentials
(``Tersoff``, ``Kolmogorov_Crespi``, ``DRIP``, ``Tersoff+Kolmogorov_Crespi``,
``Tersoff+DRIP``, ``REBO+Kolmogorov_Crespi``, ``REBO+DRIP``), each optionally with the
fixed continuum LJ hBN substrate (``POD+LJ_continuum``,
``REBO+Kolmogorov_Crespi+LJ_continuum``, ``REBO+DRIP+LJ_continuum``; see
:mod:`blg_model_builder.models.baseline_models`).  A ``+LJ_continuum`` model reuses the
ensemble of its base model.

POD energy ensembles live in ``ensembles/<name>/`` where ``<name>`` is usually
``POD_energy_POD_index_<i>_<hash>``: row ``i`` of the POD hyperparameter-search
CSV, identified by the ``hash`` of its hyperparameters (see
:mod:`blg_model_builder.fitting.pod_selection`).  :func:`build_uq_calculator`
turns such a name into a :class:`~blg_model_builder.models.lammps_calculators.PODLammpsCalculator`
without loading any training data; :func:`apply_uq_parameters` then loads one
ensemble draw into it.

Example::

    import numpy as np
    from blg_model_builder.analysis.ensemble_io import load_ensemble_pickle, resolve_ensemble_pickle
    from blg_model_builder.analysis.model_runtime import (
        apply_uq_parameters, build_uq_calculator, shuffle_ensemble,
    )

    name = "POD_energy_POD_index_15_8bb97b2162397248"
    pkl, _ = resolve_ensemble_pickle(name, "ensembles", temperature=0.1)
    ensemble = shuffle_ensemble(load_ensemble_pickle(pkl)["ensemble"]["energy"], seed=0)
    calc, set_params_fn, _ = build_uq_calculator(name)
    calc.prepare_batch(atoms_list)
    for theta in ensemble[:100]:
        apply_uq_parameters(calc, theta, set_params_fn)
        energies, forces = calc.evaluate_batch()
"""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from blg_model_builder.models.baseline_models import (
    ensemble_model_name,
    is_lj_continuum_model,
    parse_baseline_name,
)

# Seed shared by the relaxation, elasticity and band-structure propagation so
# that sample ``i`` of every workflow uses the same ensemble draw.
DEFAULT_ENSEMBLE_SHUFFLE_SEED = 0

_RE_POD_INDEX = re.compile(r"^POD_energy_POD_index_(\d+)_([0-9a-f]+)$", re.I)


def is_uq_energy_model(model_name: str) -> bool:
    """True if ``model_name`` names an energy model supported for propagation."""
    name = str(model_name)
    return name.startswith("POD_energy") or parse_baseline_name(name) is not None


def shuffle_ensemble(ensemble: np.ndarray, seed: int) -> np.ndarray:
    """Return a copy of the ``(n_samples, n_params)`` ensemble in random order."""
    ensemble = np.asarray(ensemble, dtype=float)
    if ensemble.ndim != 2:
        raise ValueError(f"Expected 2-D ensemble array, got shape {ensemble.shape}")
    order = np.random.default_rng(seed).permutation(ensemble.shape[0])
    return ensemble[order]


def _pod_hyperparams_from_csv_identity(pod_index: int, pod_hash: str) -> Dict[str, Any]:
    """Resolve ``POD_index`` + hash against the hyperparameter-search CSV.

    The hash embedded in the ensemble folder name is authoritative: if row
    ``pod_index`` of the CSV now carries a different hash (the search was
    re-run), the row with the matching hash is used instead.  The search fit
    cache for that hash must exist.
    """
    from blg_model_builder.fitting.pod_selection import (
        load_pod_search_results,
        pod_hyperparam_search_cache_paths,
        pod_hyperparams_for_index,
        pod_hyperparams_from_row,
    )

    want = str(pod_hash).strip().lower()
    try:
        pod_hp, pod_cutoff, h = pod_hyperparams_for_index(int(pod_index), require_fit_cache=True)
        if str(h).lower() == want:
            return {"pod_hyperparams": pod_hp, "pod_cutoff": pod_cutoff, "pod_hash": h}
    except FileNotFoundError:
        pass

    df = load_pod_search_results()
    hashes = df["hash"].astype(str).str.strip().str.lower()
    matches = [int(i) for i in df.index[hashes == want].tolist()]
    if not matches:
        raise ValueError(
            f"Ensemble folder identifies POD_index={int(pod_index)} hash={pod_hash}, "
            "but no row of the hyperparameter-search CSV has that hash."
        )
    row_i = int(pod_index) if int(pod_index) in matches else matches[0]
    pod_hp, pod_cutoff, h = pod_hyperparams_from_row(df.iloc[row_i])
    cache_paths = pod_hyperparam_search_cache_paths(h)
    if not any(path.is_file() for path in cache_paths):
        tried = ", ".join(str(p) for p in cache_paths)
        raise FileNotFoundError(
            f"No POD fit cache associated with POD_index={int(pod_index)} "
            f"hash={h}; tried: {tried}"
        )
    return {"pod_hyperparams": pod_hp, "pod_cutoff": pod_cutoff, "pod_hash": h}


def mcmc_kw_for_model(model_name: str) -> Dict[str, Any]:
    """Keyword arguments for :func:`~blg_model_builder.fitting.model_inputs.get_model_inputs`
    derived from an ensemble folder name.

    ``POD_energy_POD_index_<i>_<hash>`` yields ``pod_hyperparams``,
    ``pod_cutoff`` and ``pod_hash`` of the matching hyperparameter-search CSV
    row; any other name yields ``{}`` (default POD hyperparameters).  ``+LJ_continuum``
    names are resolved through their base ensemble (``POD+LJ_continuum_POD_index_<i>_<hash>``).
    """
    m = _RE_POD_INDEX.match(ensemble_model_name(model_name))
    if m:
        return _pod_hyperparams_from_csv_identity(int(m.group(1)), m.group(2))
    return {}


def apply_uq_parameters(
    calc_obj: Any,
    theta: np.ndarray,
    set_params_fn: Optional[Callable[[np.ndarray], None]] = None,
) -> None:
    """Load one ensemble draw ``theta`` into ``calc_obj`` (or call ``set_params_fn``)."""
    p = np.asarray(theta, dtype=float).ravel()
    if set_params_fn is not None:
        set_params_fn(p)
    else:
        calc_obj.set_parameters(p.tolist())


def build_uq_calculator(
    model_name: str,
    extra_kw: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, Optional[Callable[[np.ndarray], None]], str]:
    """Build the LAMMPS calculator for an energy model / ensemble folder name.

    Returns ``(calc_obj, set_params_fn, load_name)``.  ``set_params_fn`` is always
    ``None`` (parameters are set with ``calc_obj.set_parameters``; classical models take
    the flat vector ``[blocks..., E0]`` of their ensemble).  ``load_name`` is
    ``"POD_energy"`` for POD ensembles and the canonical model name otherwise.
    ``+LJ_continuum`` models get the fixed substrate enabled (CLI keys ``lj_eps``,
    ``lj_sigma``, ``lj_density``, ``lj_substrate_z`` override it).

    Only the calculator is built; no training data or descriptors are loaded.
    ``extra_kw`` (e.g. CLI hyperparameters) overrides the keyword arguments
    derived from the folder name by :func:`mcmc_kw_for_model`.
    """
    if not is_uq_energy_model(model_name):
        raise ValueError(
            f"Unsupported model for UQ propagation: {model_name!r} (expected a "
            "POD_energy* ensemble name or a classical model such as REBO+DRIP)."
        )
    from blg_model_builder.fitting.model_inputs import (
        build_and_register_uq_runtime_calculator,
        get_uq_lammps_runtime,
    )

    spec = parse_baseline_name(model_name)
    load_name = spec.name if spec is not None else "POD_energy"
    data_kw = {**mcmc_kw_for_model(model_name), **(extra_kw or {})}
    build_and_register_uq_runtime_calculator(load_name, data_kw)
    return get_uq_lammps_runtime()["calc_obj"], None, load_name


def prepare_structure_for_model(model_name: str, atoms, calc_obj=None):
    """Place *atoms* above the continuum substrate for ``+LJ_continuum`` models.

    The bottom layer is moved to ``substrate_z + z_eq``; other models return *atoms*
    unchanged.  Modifies and returns the same object.
    """
    if not is_lj_continuum_model(model_name):
        return atoms
    from blg_model_builder.models.lj_continuum import (  # noqa: PLC0415
        LJ_SUBSTRATE_SH,
        LJ_SUBSTRATE_Z_EQ,
        place_atoms_on_lj_substrate,
    )

    lj = getattr(calc_obj, "_lj", None) or {}
    return place_atoms_on_lj_substrate(
        atoms, z_eq=LJ_SUBSTRATE_Z_EQ, substrate_z=lj.get("substrate_z", LJ_SUBSTRATE_SH),
    )
