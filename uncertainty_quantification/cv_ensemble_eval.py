"""Shared within-SE POD CV ensemble loading and energy evaluation."""
from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent

DEFAULT_CV_DIR = HERE / "ensembles" / "cv"
DEFAULT_CV_SUMMARY = DEFAULT_CV_DIR / "POD_energy_cv_summary.csv"
DEFAULT_CV_MODEL_NAME = "POD_energy_CV_within_SE"
DEFAULT_LAMMPS_EXEC = Path(
    "/mnt/c/Users/Daniel/Documents/research/lammps/build/lmp"
)
CV_COLOR = "red"
POD_COLOR = "tab:blue"


def ensure_lammps_lib(lammps_exec: Path | str) -> None:
    build = Path(lammps_exec).expanduser()
    if not build.exists():
        return
    build_dir = str(build.resolve().parent)
    cur = os.environ.get("LD_LIBRARY_PATH", "")
    parts = [p for p in cur.split(":") if p]
    if build_dir not in parts:
        os.environ["LD_LIBRARY_PATH"] = (
            ":".join([build_dir, *parts]) if parts else build_dir
        )


def load_within_se_cv_entries(
    *,
    cv_dir: Path = DEFAULT_CV_DIR,
    cv_summary: Path = DEFAULT_CV_SUMMARY,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], float, List[Dict[str, Any]]]:
    """Return ``(best, selected, threshold, fold_entries)`` for within-SE CV."""
    from run_cv_uq_propagation_relaxation import (
        load_cv_fold_entries,
        select_cv_models_within_se,
    )

    best, selected, thr = select_cv_models_within_se(Path(cv_summary))
    entries = load_cv_fold_entries(selected, Path(cv_dir))
    return best, selected, thr, entries


def evaluate_cv_ensemble_total_energies(
    atoms_list: Sequence,
    *,
    cv_dir: Path = DEFAULT_CV_DIR,
    cv_summary: Path = DEFAULT_CV_SUMMARY,
    lammps_exec: Path | str = DEFAULT_LAMMPS_EXEC,
    entries: Optional[Sequence[Dict[str, Any]]] = None,
    verbose: bool = True,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Evaluate total energies for every within-SE CV fold vector.

    Returns
    -------
    energy_ensemble :
        Shape ``(n_atoms, n_success)`` total energies (eV), matching the
        convention used by the MCMC plot scripts.
    entries_used :
        Fold entries corresponding to successful columns (same order).
    """
    from run_cv_uq_propagation_relaxation import build_pod_calculator
    from uq_model_runtime import apply_uq_parameters

    ensure_lammps_lib(lammps_exec)
    os.chdir(HERE)

    if entries is None:
        best, selected, thr, entries = load_within_se_cv_entries(
            cv_dir=cv_dir, cv_summary=cv_summary,
        )
        if verbose:
            print(
                f"POD CV ensemble: best={best['model_name']}  "
                f"threshold≤{thr:.6g}  n_vectors={len(entries)}",
                flush=True,
            )
    else:
        entries = list(entries)

    atoms = list(atoms_list)
    n_frames = len(atoms)
    if n_frames == 0:
        raise RuntimeError("No atoms provided for CV ensemble evaluation")

    by_model: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for e in entries:
        by_model[e["model_name"]].append(e)

    # Collect successful columns as (sample_index, energies)
    col_by_index: Dict[int, np.ndarray] = {}

    for model_name, model_entries in by_model.items():
        if verbose:
            print(
                f"  POD model {model_name}: "
                f"{len(model_entries)} folds, prepare_batch({n_frames}) …",
                flush=True,
            )
        calc_obj, set_params_fn, _load_name = build_pod_calculator(
            model_entries[0]["hyperparams"],
            model_entries[0]["rcut"],
        )
        try:
            if hasattr(calc_obj, "prepare_batch"):
                calc_obj.prepare_batch(list(atoms))
            for e in model_entries:
                try:
                    apply_uq_parameters(calc_obj, e["coeffs"], set_params_fn)
                    if hasattr(calc_obj, "evaluate_batch"):
                        energies, _ = calc_obj.evaluate_batch()
                        energies = np.asarray(energies, dtype=float).ravel()
                    else:
                        energies = np.asarray(
                            [float(calc_obj.get_potential_energy(a)) for a in atoms],
                            dtype=float,
                        )
                    if energies.size != n_frames or not np.all(np.isfinite(energies)):
                        if verbose:
                            print(
                                f"    skip fold {e['fold']}: bad energies",
                                flush=True,
                            )
                        continue
                    col_by_index[int(e["sample_index"])] = energies
                    if verbose:
                        print(
                            f"    fold {e['fold']}: sample {e['sample_index']} ok",
                            flush=True,
                        )
                except Exception as exc:
                    if verbose:
                        print(
                            f"    skip fold {e['fold']}: {exc}",
                            flush=True,
                        )
                    continue
        finally:
            close = getattr(calc_obj, "close", None)
            if callable(close):
                close()

    if not col_by_index:
        raise RuntimeError("No successful CV ensemble members")

    # Preserve entry order for successful samples.
    used: List[Dict[str, Any]] = []
    cols: List[np.ndarray] = []
    for e in entries:
        idx = int(e["sample_index"])
        if idx in col_by_index:
            used.append(e)
            cols.append(col_by_index[idx])

    energy_ensemble = np.column_stack(cols)
    if verbose:
        print(
            f"  CV ensemble energies: {energy_ensemble.shape[1]} members × "
            f"{n_frames} structures",
            flush=True,
        )
    return energy_ensemble, used


def ensemble_plot_color(use_cv: bool) -> str:
    return CV_COLOR if use_cv else POD_COLOR
