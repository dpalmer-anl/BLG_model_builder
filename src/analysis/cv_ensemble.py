"""Within-one-standard-error POD cross-validation (CV) ensembles.

:mod:`blg_model_builder.sampling.cross_validation` writes one pickle per POD
architecture, ``ensembles/cv/<POD model>_cv.pkl`` (hyperparameters, cutoff and
one coefficient vector per CV fold), plus the summary table
``ensembles/cv/POD_energy_cv_summary.csv`` (``rmse_mean``, ``rmse_se``,
``n_params``, ``n_splits`` per architecture).

The CV ensemble used by the figure scripts takes the architecture with the
lowest mean CV RMSE and every other architecture whose mean lies within one
standard error of it (``rmse_mean <= best.rmse_mean + best.rmse_se``).  Each
selected architecture contributes one member per CV fold.

Paths are relative to the working directory (normally the results root, see
:func:`blg_model_builder.paths.enter_results_dir`).

Example
-------
::

    from blg_model_builder.analysis.cv_ensemble import (
        evaluate_cv_ensemble_total_energies,
    )

    energies, members = evaluate_cv_ensemble_total_energies(atoms_list)
    # energies.shape == (len(atoms_list), len(members)), total energies in eV
"""
from __future__ import annotations

import csv
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from blg_model_builder.models.lammps_calculators import PODLammpsCalculator
from blg_model_builder.models.potentials import ncoeff_from_params

CV_ENSEMBLE_NAME = "POD_energy_CV_within_SE"
DEFAULT_CV_DIR = Path("ensembles") / "cv"
DEFAULT_CV_SUMMARY = DEFAULT_CV_DIR / "POD_energy_cv_summary.csv"

# Plot colours shared by the figure scripts: CV ensemble vs MCMC ensemble.
CV_COLOR = "red"
POD_COLOR = "tab:blue"


def select_cv_models_within_se(
    summary_csv: Path,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], float]:
    """Return ``(best_row, selected_rows, threshold)`` from the POD CV summary."""
    rows: List[Dict[str, Any]] = []
    with open(summary_csv, newline="") as fh:
        for raw in csv.DictReader(fh):
            try:
                mean = float(raw["rmse_mean"])
                se = float(raw["rmse_se"])
            except (KeyError, TypeError, ValueError):
                continue
            if not (np.isfinite(mean) and np.isfinite(se)):
                continue
            rows.append(
                {
                    **raw,
                    "rmse_mean": mean,
                    "rmse_se": se,
                    "n_params": int(float(raw["n_params"])),
                    "n_splits": int(float(raw["n_splits"])),
                }
            )
    if not rows:
        raise RuntimeError(f"No finite POD CV rows in {summary_csv}")
    rows.sort(key=lambda r: r["rmse_mean"])
    best = rows[0]
    thr = float(best["rmse_mean"] + best["rmse_se"])
    selected = [r for r in rows if r["rmse_mean"] <= thr]
    return best, selected, thr


def load_cv_fold_entries(
    selected: Sequence[Dict[str, Any]],
    cv_dir: Path,
) -> List[Dict[str, Any]]:
    """Flatten the selected architectures into one entry per fold coefficient vector.

    Each entry has ``sample_index`` (position in the ensemble), ``model_name``,
    ``fold``, ``hyperparams``, ``rcut`` and ``coeffs``.
    """
    entries: List[Dict[str, Any]] = []
    for row in selected:
        path = Path(cv_dir) / f'{row["model_name"]}_cv.pkl'
        with open(path, "rb") as fh:
            data = pickle.load(fh)
        if data.get("fit_failed"):
            print(f"  skip failed CV pickle {path.name}", flush=True)
            continue
        hyperparams = dict(data["hyperparams"])
        hyperparams.setdefault("species", ["C"])
        for fold_i, coeffs in enumerate(data["fold_params"]):
            entries.append(
                {
                    "sample_index": len(entries),
                    "model_name": row["model_name"],
                    "fold": int(fold_i),
                    "rcut": float(data["rcut"]),
                    "hyperparams": hyperparams,
                    "coeffs": np.asarray(coeffs, dtype=float).ravel(),
                }
            )
    return entries


def load_within_se_cv_entries(
    *,
    cv_dir: Path = DEFAULT_CV_DIR,
    cv_summary: Path = DEFAULT_CV_SUMMARY,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], float, List[Dict[str, Any]]]:
    """Return ``(best, selected, threshold, fold_entries)`` for the within-SE ensemble."""
    best, selected, thr = select_cv_models_within_se(Path(cv_summary))
    entries = load_cv_fold_entries(selected, Path(cv_dir))
    return best, selected, thr, entries


def build_pod_calculator(hyperparams: Dict[str, Any], rcut: float) -> PODLammpsCalculator:
    """LAMMPS POD calculator for one CV architecture (coefficients set per fold)."""
    return PODLammpsCalculator(
        hyperparams,
        np.zeros(ncoeff_from_params(hyperparams), dtype=float),
        elements=["C"],
        cutoff=float(rcut),
    )


def evaluate_cv_ensemble_total_energies(
    atoms_list: Sequence,
    *,
    cv_dir: Path = DEFAULT_CV_DIR,
    cv_summary: Path = DEFAULT_CV_SUMMARY,
    entries: Optional[Sequence[Dict[str, Any]]] = None,
    verbose: bool = True,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Evaluate total energies of every within-SE CV member on ``atoms_list``.

    Returns
    -------
    energy_ensemble :
        Shape ``(n_structures, n_successful_members)`` total energies (eV),
        the same layout as the MCMC ensemble energies in the plot scripts.
    entries_used :
        Fold entries of the successful columns (same order).
    """
    if entries is None:
        best, _selected, thr, entries = load_within_se_cv_entries(
            cv_dir=cv_dir, cv_summary=cv_summary,
        )
        if verbose:
            print(
                f"POD CV ensemble: best={best['model_name']}  "
                f"threshold<={thr:.6g}  n_members={len(entries)}",
                flush=True,
            )
    entries = list(entries)

    atoms = list(atoms_list)
    n_frames = len(atoms)
    if n_frames == 0:
        raise RuntimeError("No atoms provided for CV ensemble evaluation")

    by_model: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for e in entries:
        by_model[e["model_name"]].append(e)

    col_by_index: Dict[int, np.ndarray] = {}
    for model_name, model_entries in by_model.items():
        if verbose:
            print(
                f"  POD model {model_name}: {len(model_entries)} folds, "
                f"{n_frames} structures",
                flush=True,
            )
        calc = build_pod_calculator(model_entries[0]["hyperparams"], model_entries[0]["rcut"])
        try:
            calc.prepare_batch(atoms)
            for e in model_entries:
                try:
                    calc.set_parameters(e["coeffs"].tolist())
                    energies, _ = calc.evaluate_batch()
                    energies = np.asarray(energies, dtype=float).ravel()
                except Exception as exc:
                    if verbose:
                        print(f"    skip fold {e['fold']}: {exc}", flush=True)
                    continue
                if energies.size != n_frames or not np.all(np.isfinite(energies)):
                    if verbose:
                        print(f"    skip fold {e['fold']}: bad energies", flush=True)
                    continue
                col_by_index[int(e["sample_index"])] = energies
        finally:
            calc.close()

    if not col_by_index:
        raise RuntimeError("No successful CV ensemble members")

    used = [e for e in entries if int(e["sample_index"]) in col_by_index]
    energy_ensemble = np.column_stack([col_by_index[int(e["sample_index"])] for e in used])
    if verbose:
        print(
            f"  CV ensemble energies: {energy_ensemble.shape[1]} members x "
            f"{n_frames} structures",
            flush=True,
        )
    return energy_ensemble, used
