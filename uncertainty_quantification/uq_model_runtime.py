"""
Shared model resolution for UQ propagation scripts.

Supports ensembles for:

* LAMMPS-backed: ``POD_energy``, ``PODD3_energy``, ``TETB_POD``, ``Tersoff+DRIP``,
  ``Tersoff+Kolmogorov_Crespi``, ``POD+extep+ILP``, ``POD+LJ_continuum``
* Python-backed: ``Allegro_energy`` (NequIP/Allegro checkpoint)
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

_RE_POD_INDEX = re.compile(r"^POD(?:D3)?_energy_POD_index_(\d+)_([0-9a-f]+)$", re.I)
_RE_TETB_POD_INDEX = re.compile(
    r"^TETB_POD_(?P<tag>tb_M_\d+_W_\d+_pod_M_\d+_W_\d+)_POD_index_(\d+)_([0-9a-f]+)$",
    re.I,
)
_RE_TETB_TAG = re.compile(r"^TETB_POD_(tb_M_\d+_W_\d+_pod_M_\d+_W_\d+)$", re.I)
_RE_TB_POD_MW = re.compile(
    r"tb_M_(\d+)_W_(\d+)_pod_M_(\d+)_W_(\d+)", re.I,
)
_RE_ALLEGRO_CKPT = re.compile(r"^Allegro_energy_ckpt_([0-9a-f]+)$", re.I)

UQ_LAMMPS_MODELS = frozenset(
    {
        "POD_energy",
        "PODD3_energy",
        "TETB_POD",
        "Tersoff+DRIP",
        "Tersoff+Kolmogorov_Crespi",
        "REBO+Kolmogorov_Crespi",
        "POD+extep+ILP",
        "POD+LJ_continuum",
    }
)

UQ_PYTHON_MODELS = frozenset({"Allegro_energy"})


def is_uq_lammps_model(model_name: str) -> bool:
    """True if ``model_name`` is a LAMMPS-backed UQ propagation model."""
    if model_name in UQ_LAMMPS_MODELS:
        return True
    if model_name.startswith("POD_energy") or model_name.startswith("PODD3_energy"):
        return True
    if model_name.startswith("TETB_POD"):
        return True
    if model_name.startswith("POD+extep+ILP"):
        return True
    if model_name.startswith("POD+LJ_continuum"):
        return True
    return False


def is_uq_python_model(model_name: str) -> bool:
    """True if ``model_name`` is a Python-backed UQ propagation model."""
    return model_name.startswith("Allegro_energy")


def is_uq_energy_model(model_name: str) -> bool:
    """True if ``model_name`` is supported for relaxation / elasticity UQ."""
    return is_uq_lammps_model(model_name) or is_uq_python_model(model_name)


def resolve_load_name(model_name: str) -> str:
    """``model_name`` passed to :func:`get_MCMC_inputs` for data / calculator setup."""
    if model_name.startswith("Allegro_energy"):
        return "Allegro_energy"
    if model_name.startswith("PODD3_energy"):
        return model_name if model_name == "PODD3_energy" else "PODD3_energy"
    if model_name.startswith("POD+extep+ILP"):
        return "POD+extep+ILP"
    if model_name.startswith("POD+LJ_continuum"):
        return "POD+LJ_continuum"
    if model_name.startswith("POD_energy"):
        return model_name if model_name == "POD_energy" else "POD_energy"
    if model_name.startswith("TETB_POD"):
        return "TETB_POD"
    if model_name in UQ_LAMMPS_MODELS:
        return model_name
    raise ValueError(
        f"Unsupported model for UQ propagation: {model_name!r}. "
        f"Expected LAMMPS model, Allegro_energy*, or POD/TETB/PODD3 folder name."
    )


def pod_ensemble_name_for_extep_ilp(model_name: str) -> str:
    """Map ``POD+extep+ILP`` names onto the underlying POD_energy ensemble folder."""
    default = "POD_energy_POD_index_15_8bb97b2162397248"
    if model_name == "POD+extep+ILP":
        return default
    m = re.match(
        r"^POD\+extep\+ILP_POD_index_(\d+)_([0-9a-f]+)$",
        model_name,
        flags=re.I,
    )
    if m:
        return f"POD_energy_POD_index_{int(m.group(1))}_{m.group(2)}"
    return default


def pod_ensemble_name_for_lj_continuum(model_name: str) -> str:
    """Map ``POD+LJ_continuum`` names onto the underlying POD_energy ensemble folder."""
    default = "POD_energy_POD_index_15_8bb97b2162397248"
    if model_name == "POD+LJ_continuum":
        return default
    m = re.match(
        r"^POD\+LJ_continuum_POD_index_(\d+)_([0-9a-f]+)$",
        model_name,
        flags=re.I,
    )
    if m:
        return f"POD_energy_POD_index_{int(m.group(1))}_{m.group(2)}"
    return default


def _tetb_mw_from_tag(tag: str) -> Dict[str, int]:
    m = _RE_TB_POD_MW.search(tag)
    if not m:
        return {}
    return {
        "tb_M": int(m.group(1)),
        "tb_W": int(m.group(2)),
        "pod_M": int(m.group(3)),
        "pod_W": int(m.group(4)),
    }


def _pod_hyperparams_from_csv_identity(
    pod_index: int,
    pod_hash: str,
) -> Dict[str, Any]:
    """
    Resolve ``POD_index`` + hash against the search CSV/cache.

    Prefer the hash embedded in the ensemble folder name.  The live
    ``pod_hyperparam_search.csv`` row for the same index may have been
    regenerated (different hash); in that case look up the historical hash in
    the default CSV and ``hyperparam_results/pod_hyperparam_search.csv``.
    """
    from blg_model_builder.pod_model_selection import (
        _pod_dir,
        load_pod_search_results,
        pod_hyperparam_search_cache_paths,
        pod_hyperparams_for_index,
        pod_hyperparams_from_row,
    )

    want = str(pod_hash).strip().lower()

    # Fast path: live CSV row matches the ensemble folder hash and has a cache.
    try:
        pod_hp, pod_cutoff, h = pod_hyperparams_for_index(
            int(pod_index),
            require_fit_cache=True,
        )
        if str(h).lower() == want:
            return {"pod_hyperparams": pod_hp, "pod_cutoff": pod_cutoff, "pod_hash": h}
    except FileNotFoundError:
        pass

    csv_candidates = [
        None,  # default pod_hyperparam_search.csv
        _pod_dir() / "hyperparam_results" / "pod_hyperparam_search.csv",
    ]
    for csv_path in csv_candidates:
        try:
            df = load_pod_search_results(csv_path)
        except FileNotFoundError:
            continue
        hashes = df["hash"].astype(str).str.strip().str.lower()
        matches = [int(i) for i in df.index[hashes == want].tolist()]
        if not matches:
            continue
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

    raise ValueError(
        f"Ensemble folder identifies POD_index={int(pod_index)} hash={pod_hash}, "
        "but no matching CSV row was found (live CSV may list a regenerated hash "
        "for that index)."
    )


def mcmc_kw_for_model(model_name: str) -> Dict[str, Any]:
    """
    Keyword arguments for :func:`get_MCMC_inputs` from an ensemble folder name.

    For ``POD_energy_POD_index_<i>_<hash>`` folders, hyperparameters are taken
    from the CSV row matching that hash (preferring row ``i`` when it still
    matches).  A search fit cache for the hash must exist under
    ``pod_hyperparam_search_cache/``.

    For ``Allegro_energy_ckpt_<tag>`` folders, the checkpoint path is resolved
    by scanning the repository for a ``.ckpt`` file with matching tag.
    """
    m = _RE_ALLEGRO_CKPT.match(model_name)
    if m:
        from blg_model_builder.allegro_interface import resolve_allegro_checkpoint_by_tag

        tag = m.group(1)
        ckpt = resolve_allegro_checkpoint_by_tag(tag)
        return {"allegro_checkpoint": str(ckpt), "allegro_ckpt_tag": tag.lower()}

    if model_name.startswith("POD+extep+ILP"):
        pod_name = pod_ensemble_name_for_extep_ilp(model_name)
        m_pod = _RE_POD_INDEX.match(pod_name)
        if m_pod:
            return _pod_hyperparams_from_csv_identity(int(m_pod.group(1)), m_pod.group(2))
        return {}

    if model_name.startswith("POD+LJ_continuum"):
        pod_name = pod_ensemble_name_for_lj_continuum(model_name)
        m_pod = _RE_POD_INDEX.match(pod_name)
        if m_pod:
            return _pod_hyperparams_from_csv_identity(int(m_pod.group(1)), m_pod.group(2))
        return {}

    m = _RE_POD_INDEX.match(model_name)
    if m:
        pod_index = int(m.group(1))
        folder_hash = m.group(2)
        return _pod_hyperparams_from_csv_identity(pod_index, folder_hash)

    m = _RE_TETB_POD_INDEX.match(model_name)
    if m:
        kw = dict(_tetb_mw_from_tag(m.group("tag")))
        pod_index = int(m.group(2))
        folder_hash = m.group(3)
        kw.update(_pod_hyperparams_from_csv_identity(pod_index, folder_hash))
        return kw

    m = _RE_TETB_TAG.match(model_name)
    if m:
        return _tetb_mw_from_tag(m.group(1))

    return {}


def apply_uq_parameters(
    calc_obj: Any,
    theta: np.ndarray,
    set_params_fn: Optional[Callable[[np.ndarray], None]] = None,
) -> None:
    """Set calculator parameters from one MCMC ensemble draw."""
    p = np.asarray(theta, dtype=float).ravel()
    if set_params_fn is not None:
        set_params_fn(p)
    else:
        calc_obj.set_parameters(p.tolist())


def build_uq_lammps_calculator(
    model_name: str,
    extra_kw: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, Optional[Callable[[np.ndarray], None]], str]:
    """
    Build a LAMMPS calculator for elasticity / relaxation UQ.

    Returns ``(calc_obj, set_params_fn, load_name)``. ``set_params_fn`` is non-``None``
    for hybrid models (Tersoff+KC, Tersoff+DRIP, TETB_POD).

    Uses ``calculator_only=True`` so training data are not loaded and POD
    descriptors / batch evaluators are not computed — only the calculator is
    needed for ensemble parameter propagation.

    ``extra_kw`` (e.g. CLI hyperparameters) overrides the keyword arguments
    derived from the ensemble folder name before they are forwarded to
    :func:`get_MCMC_inputs`.
    """
    if not is_uq_lammps_model(model_name):
        raise ValueError(f"Not a UQ LAMMPS model: {model_name!r}")

    from blg_model_builder.get_MCMC_inputs import get_MCMC_inputs, get_uq_lammps_runtime

    load_name = resolve_load_name(model_name)
    data_kw = {
        **mcmc_kw_for_model(model_name),
        "skip_diagnostics": True,
    }
    if extra_kw:
        data_kw.update(extra_kw)
    data_kw["calculator_only"] = True
    get_MCMC_inputs(load_name, supercells=1, **data_kw)
    meta = get_uq_lammps_runtime()
    calc_obj = meta.get("calc_obj")
    if calc_obj is None:
        raise RuntimeError(
            f"get_MCMC_inputs({load_name!r}) did not register a LAMMPS calculator "
            f"for UQ (folder {model_name!r})."
        )
    return calc_obj, meta.get("set_params_fn"), load_name


def build_uq_python_calculator(
    model_name: str,
    extra_kw: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, Optional[Callable[[np.ndarray], None]], str]:
    """Build a Python-backed calculator (Allegro) for UQ propagation.

    Same ``calculator_only`` fast path as :func:`build_uq_lammps_calculator`.

    ``extra_kw`` (e.g. CLI hyperparameters) overrides the derived keyword
    arguments before they are forwarded to :func:`get_MCMC_inputs`.
    """
    if not is_uq_python_model(model_name):
        raise ValueError(f"Not a UQ Python model: {model_name!r}")

    from blg_model_builder.get_MCMC_inputs import get_MCMC_inputs, get_uq_lammps_runtime

    load_name = resolve_load_name(model_name)
    data_kw = {
        **mcmc_kw_for_model(model_name),
        "skip_diagnostics": True,
    }
    if extra_kw:
        data_kw.update(extra_kw)
    data_kw["calculator_only"] = True
    get_MCMC_inputs(load_name, supercells=1, **data_kw)
    meta = get_uq_lammps_runtime()
    calc_obj = meta.get("calc_obj")
    if calc_obj is None:
        raise RuntimeError(
            f"get_MCMC_inputs({load_name!r}) did not register a calculator "
            f"for UQ (folder {model_name!r})."
        )
    return calc_obj, meta.get("set_params_fn"), load_name


def build_uq_calculator(
    model_name: str,
    extra_kw: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, Optional[Callable[[np.ndarray], None]], str]:
    """Dispatch to LAMMPS or Python calculator builder."""
    if is_uq_python_model(model_name):
        return build_uq_python_calculator(model_name, extra_kw)
    return build_uq_lammps_calculator(model_name, extra_kw)
