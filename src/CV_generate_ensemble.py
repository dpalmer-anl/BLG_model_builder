#!/usr/bin/env python3
"""Grouped k-fold cross-validation for ACSF_hoppings_sk and POD_energy models.

Only the training split from :func:`blg_model_builder.DataLoader.train_test_split`
is used (the same seed as MCMC).

**ACSF_hoppings_sk** (hopping hdf5 set: strained + randomly displaced cells)
uses GroupKFold over **configurations** (every fold keeps all neighbor
shells).  Seven balanced groups:

* ``strain_{AA,AB,SP}_{alo,ahi}`` — flat cells by stacking and whether
  ``|ε|`` is below/above ``0.0038``, with
  ``ε = ½(a/a₀ + b/a₀) − 1`` and ``a₀ = 2.46`` Å;
* ``disorder`` — randomly displaced cells (all stackings pooled).

**POD_energy** uses stacking / disorder / twist cell-size groups:

* ``strain_AA``, ``strain_AB``, or ``strain_SP`` — flat bilayer cells;
* ``disordered`` — any non-twisted bilayer whose layers vary in *z* by more
  than 0.01 Å;
* ``twist_28``, ``twist_52``, or ``twist_76`` — every 28-, 52-, and 76-atom
  cell, one group per cell size.

POD models default to the valid configurations of ``GRID`` in
``pod_hyperparameter_search.py``. Pass ``--pod-csv`` to use every row of a
POD hyperparameter-search results CSV instead (``POD_index`` = row number).

Each model is refit with :func:`blg_model_builder.model_fit.fit_acsf_linear_hopping`
or :func:`blg_model_builder.model_fit.fit_pod`. Held-out RMSE is averaged
across folds and the standard error of that mean is reported. Parameters and
per-fold scores are saved under ``ensembles/cv/``.

Run from ``uncertainty_quantification/`` so the ``../data`` paths in
:mod:`blg_model_builder.DataLoader` resolve::

    python ../src/CV_generate_ensemble.py
    python ../src/CV_generate_ensemble.py --family acsf --n-splits 7
    python ../src/CV_generate_ensemble.py --family pod
"""
from __future__ import annotations

import argparse
import csv
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import GroupKFold

from blg_model_builder.DataLoader import (
    DEFAULT_DATA_SPLIT_SEED,
    _ydata_hopping_aligned_to_acsf_order,
    load_energy_data,
    load_hopping_data,
    train_test_split,
)
from blg_model_builder.model_fit import fit_acsf_linear_hopping, fit_pod
from blg_model_builder.potentials import ncoeff_from_params, pod_hyperparams_to_str
from blg_model_builder.strain_data import identify_stacking, layers_have_uniform_z
from blg_model_builder.tb_descriptors import get_acsf_sk_hopping_descriptors

# Coarse M/W steps up to n_params ≈ n_train hopping pairs (~5762).
# Loop skips (M,W) with 2*M*(W+1) > n_pairs.
ACSF_M_GRID = [
    1, 10, 20, 40, 60, 100, 150, 200, 260, 300, 400, 480, 600, 1000, 1500, 2000, 2880,
]
ACSF_W_GRID = [0, 5, 10, 20, 40]
DEFAULT_N_SPLITS = 5
ACSF_N_SPLITS = 7
DEFAULT_RIDGE = 0.1
DEFAULT_LAMMPS = "/mnt/c/Users/Daniel/Documents/research/lammps/build/lmp"
_DISORDER_Z_ANG = 0.01  # POD: layer z span above this is a disordered bilayer
_TWIST_NATOMS = (28, 52, 76)
_ACSF_A0_ANG = 2.46
_ACSF_ABS_STRAIN_EDGE = 0.0038  # |ε| split ≈ training-set median
_ACSF_GROUPING_NAME = "config_stacking_abs_strain_v1"


def _training_indices(n: int, seed: int) -> np.ndarray:
    """Indices kept by :func:`train_test_split` (sorted, matching setdiff1d)."""
    dummy = list(range(n))
    x_train, _, _, _ = train_test_split({"k": dummy}, {"k": dummy}, seed=seed)
    return np.asarray(x_train["k"], dtype=int)


def _layer_z_span(atoms) -> float:
    """Largest within-layer *z* range, in Å.

    Layers are the atoms below and above the median *z*.
    """
    z = np.asarray(atoms.positions, dtype=float)[:, 2]
    if z.size < 2:
        return 0.0
    med = float(np.median(z))
    spans = []
    for layer in (z[z < med], z[z >= med]):
        if layer.size:
            spans.append(float(np.ptp(layer)))
    if not spans:
        return float(np.ptp(z))
    return float(max(spans))


def configuration_group_labels(atoms_list: Sequence[Any]) -> np.ndarray:
    """POD/energy group label for each configuration.

    Twisted cells (28, 52, or 76 atoms) are one group per cell size.
    Any other bilayer whose layers vary in *z* by more than 0.01 Å is
    ``disordered``. Remaining cells are ``strain_AA``, ``strain_AB``, or
    ``strain_SP``, so different strains of one stacking share a group.
    """
    labels: List[str] = []
    for atoms in atoms_list:
        n = int(len(atoms))
        if n in _TWIST_NATOMS:
            labels.append(f"twist_{n}")
            continue
        if _layer_z_span(atoms) > _DISORDER_Z_ANG:
            labels.append("disordered")
            continue
        labels.append(f"strain_{identify_stacking(atoms)}")
    return np.asarray(labels, dtype=object)


def _isotropic_inplane_strain(atoms: Any, a0: float = _ACSF_A0_ANG) -> float:
    """Mean isotropic strain ``ε = ½(a/a₀ + b/a₀) − 1`` from the cell vectors."""
    cell = np.asarray(atoms.cell, dtype=float)
    a = float(np.linalg.norm(cell[0]))
    b = float(np.linalg.norm(cell[1]))
    if a0 <= 0.0 or not np.isfinite(a0):
        raise ValueError(f"a0 must be positive, got {a0}")
    return 0.5 * ((a / a0) + (b / a0)) - 1.0


def hopping_group_labels(atoms_list: Sequence[Any]) -> np.ndarray:
    """Per-configuration ACSF groups: stacking × |ε| bin, plus disorder.

    Held-out folds are whole cells, so every fold retains 1st/2nd/3rd-neighbor
    and longer-range hoppings.  Flat cells use ``alo`` / ``ahi`` for
    ``|ε| ≤ / >`` :data:`_ACSF_ABS_STRAIN_EDGE`.
    """
    labels: List[str] = []
    for atoms in atoms_list:
        if not layers_have_uniform_z(atoms):
            labels.append("disorder")
            continue
        stack = str(identify_stacking(atoms))
        ae = abs(_isotropic_inplane_strain(atoms))
        sb = "alo" if ae <= float(_ACSF_ABS_STRAIN_EDGE) else "ahi"
        labels.append(f"strain_{stack}_{sb}")
    return np.asarray(labels, dtype=object)


def _summarize_groups(labels: np.ndarray, title: str) -> None:
    uniq, counts = np.unique(labels, return_counts=True)
    order = np.argsort(-counts)
    print(f"{title}: {len(labels)} samples, {uniq.size} groups", flush=True)
    for i in order[:12]:
        print(f"  {uniq[i]}: {int(counts[i])}", flush=True)
    if uniq.size > 12:
        print(f"  ... {uniq.size - 12} more groups", flush=True)


def _mean_se(values: Sequence[float]) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    mean = float(np.mean(arr))
    if arr.size < 2:
        return mean, float("nan")
    se = float(np.std(arr, ddof=1) / np.sqrt(arr.size))
    return mean, se


def _n_splits_for(groups: np.ndarray, requested: int) -> int:
    n_groups = int(np.unique(groups).size)
    n_splits = int(min(requested, n_groups))
    if n_splits < 2:
        raise RuntimeError(
            f"Need at least 2 groups for GroupKFold, found {n_groups}."
        )
    if n_splits < requested:
        print(
            f"  requested {requested} folds but only {n_groups} groups; "
            f"using {n_splits}",
            flush=True,
        )
    return n_splits


def _hopping_rmse(y_true: Sequence[np.ndarray], y_pred: Sequence[np.ndarray]) -> float:
    yt = np.concatenate([np.asarray(y, dtype=float).ravel() for y in y_true])
    yp = np.concatenate([np.asarray(y, dtype=float).ravel() for y in y_pred])
    mask = np.isfinite(yt) & np.isfinite(yp)
    if not np.any(mask):
        return float("nan")
    err = yt[mask] - yp[mask]
    return float(np.sqrt(np.mean(err ** 2)))


def _energy_rmse_per_atom(y_true: np.ndarray, y_pred: np.ndarray, n_atoms: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    n = np.asarray(n_atoms, dtype=float).ravel()
    mask = np.isfinite(yt) & np.isfinite(yp) & (n > 0)
    if not np.any(mask):
        return float("nan")
    err = (yt[mask] - yp[mask]) / n[mask]
    return float(np.sqrt(np.mean(err ** 2)))


def _save_result(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(payload, fh)
    os.replace(tmp, path)
    print(f"  saved {path}", flush=True)


def _result_complete(path: Path, n_splits: int) -> bool:
    if not path.is_file():
        return False
    try:
        with open(path, "rb") as fh:
            data = pickle.load(fh)
        if data.get("fit_failed"):
            return True
        scores = data.get("fold_rmse")
        return isinstance(scores, list) and len(scores) == int(n_splits)
    except Exception:
        return False


def load_acsf_training(
    *,
    M: int,
    W: int,
    r_cut: float,
    seed: int,
) -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray]:
    """Training ACSF design matrices, hoppings, and per-config group labels."""
    hopping = load_hopping_data(hopping_type="all")
    atoms = hopping["atoms"]
    groups_all = hopping_group_labels(atoms)
    x_all: List[np.ndarray] = []
    y_all: List[np.ndarray] = []
    keep: List[int] = []
    for k, at in enumerate(atoms):
        dsc, (pair_i, pair_j, pair_v) = get_acsf_sk_hopping_descriptors(
            at, M=int(M), W=int(W), r_cut=float(r_cut), use_envelope=True,
        )
        y_row, mask = _ydata_hopping_aligned_to_acsf_order(
            at,
            pair_i,
            pair_j,
            pair_v,
            hopping["i"][k],
            hopping["j"][k],
            hopping["di"][k],
            hopping["dj"][k],
            hopping["hopping"][k],
        )
        if int(np.sum(mask)) == 0:
            continue
        x_all.append(np.asarray(dsc[mask], dtype=np.float64))
        y_all.append(np.asarray(y_row[mask], dtype=np.float64))
        keep.append(k)
    keep_arr = np.asarray(keep, dtype=int)
    train_idx = _training_indices(len(atoms), seed)
    train_mask = np.isin(keep_arr, train_idx)
    x_train = [x_all[i] for i in np.flatnonzero(train_mask)]
    y_train = [y_all[i] for i in np.flatnonzero(train_mask)]
    groups = groups_all[keep_arr[train_mask]]
    return x_train, y_train, groups


def cv_acsf_model(
    *,
    M: int,
    W: int,
    r_cut: float,
    n_splits: int,
    ridge: float,
    seed: int,
    out_dir: Path,
    skip_existing: bool,
) -> Dict[str, Any]:
    name = f"ACSF_hoppings_sk_M_{int(M)}_W_{int(W)}"
    out_path = out_dir / f"{name}_cv.pkl"
    x_train, y_train, groups = load_acsf_training(M=M, W=W, r_cut=r_cut, seed=seed)
    n_fold = _n_splits_for(groups, n_splits)
    if skip_existing and _result_complete(out_path, n_fold):
        print(f"{name}: existing CV result, skipping", flush=True)
        with open(out_path, "rb") as fh:
            return pickle.load(fh)

    print(
        f"{name}: {len(x_train)} training configs, "
        f"{np.unique(groups).size} groups, {n_fold}-fold",
        flush=True,
    )
    splitter = GroupKFold(n_splits=n_fold)
    dummy = np.zeros(len(x_train))
    fold_params: List[np.ndarray] = []
    fold_rmse: List[float] = []
    fold_n_test: List[int] = []
    fold_test_groups: List[List[str]] = []
    for fold, (tr, te) in enumerate(splitter.split(dummy, groups=groups)):
        x_tr = [x_train[i] for i in tr]
        y_tr = [y_train[i] for i in tr]
        x_te = [x_train[i] for i in te]
        y_te = [y_train[i] for i in te]
        weights, _ = fit_acsf_linear_hopping(x_tr, y_tr, ridge=float(ridge))
        preds = [np.asarray(X, dtype=float) @ weights for X in x_te]
        rmse = _hopping_rmse(y_te, preds)
        fold_params.append(np.asarray(weights, dtype=np.float64))
        fold_rmse.append(rmse)
        fold_n_test.append(int(len(te)))
        fold_test_groups.append(sorted(set(str(g) for g in groups[te])))
        print(
            f"  fold {fold + 1}/{n_fold}  RMSE={rmse:.6g}  "
            f"n_test={len(te)}  held_out={fold_test_groups[-1]}",
            flush=True,
        )

    mean, se = _mean_se(fold_rmse)
    n_params = int(fold_params[0].size) if fold_params else 0
    payload = {
        "model_name": name,
        "family": "ACSF_hoppings_sk",
        "M": int(M),
        "W": int(W),
        "r_cut": float(r_cut),
        "ridge": float(ridge),
        "n_params": n_params,
        "n_splits": n_fold,
        "n_train": int(len(x_train)),
        "grouping": _ACSF_GROUPING_NAME,
        "groups": [str(g) for g in groups],
        "fold_params": fold_params,
        "fold_rmse": fold_rmse,
        "fold_n_test": fold_n_test,
        "fold_test_groups": fold_test_groups,
        "rmse_mean": mean,
        "rmse_se": se,
        "rmse_units": "hopping",
    }
    print(f"  CV RMSE = {mean:.6g} ± {se:.6g} (SE)  n_params={n_params}", flush=True)
    _save_result(out_path, payload)
    return payload


def load_pod_training(seed: int) -> Tuple[List[Any], np.ndarray, np.ndarray]:
    atoms, energies, _forces = load_energy_data("interlayer", supercells=1, level_of_theory="rVV10")
    atoms = list(atoms)
    energies = np.asarray(energies, dtype=float)
    groups = configuration_group_labels(atoms)
    train_idx = _training_indices(len(atoms), seed)
    return (
        [atoms[i] for i in train_idx],
        energies[train_idx],
        groups[train_idx],
    )


class _quiet_subprocess:
    """Hide LAMMPS banners written straight to file descriptors 1 and 2."""

    def __enter__(self):
        self._devnull = os.open(os.devnull, os.O_WRONLY)
        self._out = os.dup(1)
        self._err = os.dup(2)
        os.dup2(self._devnull, 1)
        os.dup2(self._devnull, 2)
        return self

    def __exit__(self, exc_type, exc, tb):
        os.dup2(self._out, 1)
        os.dup2(self._err, 2)
        os.close(self._out)
        os.close(self._err)
        os.close(self._devnull)
        return False


def _ensure_lammps_lib(lammps_exec: str) -> None:
    """Put the LAMMPS build directory on ``LD_LIBRARY_PATH`` before liblammps loads."""
    build = str(Path(lammps_exec).resolve().parent)
    cur = os.environ.get("LD_LIBRARY_PATH", "")
    parts = [p for p in cur.split(":") if p]
    if build not in parts:
        os.environ["LD_LIBRARY_PATH"] = ":".join([build, *parts]) if parts else build


def _pod_search_module():
    """The hyperparameter-search script, used only for its ``GRID``."""
    import importlib.util

    path = (
        Path(__file__).resolve().parent.parent
        / "uncertainty_quantification"
        / "pod_hyperparam_search"
        / "pod_hyperparameter_search.py"
    )
    spec = importlib.util.spec_from_file_location("pod_hyperparameter_search_grid", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load POD grid from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_POD_WORKER: Dict[str, Any] = {}


def _init_pod_worker(seed, n_splits, lammps_exec, out_dir, skip_existing) -> None:
    atoms_train, energies_train, groups = load_pod_training(int(seed))
    _POD_WORKER.clear()
    _POD_WORKER.update({
        "atoms_train": atoms_train,
        "energies_train": energies_train,
        "groups": groups,
        "n_splits": int(n_splits),
        "lammps_exec": str(lammps_exec),
        "out_dir": Path(out_dir),
        "skip_existing": bool(skip_existing),
    })


def _run_pod_worker(task):
    cfg, hyperparams = task
    state = _POD_WORKER
    return cv_pod_model(
        cfg=cfg,
        hyperparams=hyperparams,
        atoms_train=state["atoms_train"],
        energies_train=state["energies_train"],
        groups=state["groups"],
        n_splits=state["n_splits"],
        lammps_exec=state["lammps_exec"],
        out_dir=state["out_dir"],
        skip_existing=state["skip_existing"],
    )


def _pod_model_name(cfg: Dict[str, Any]) -> str:
    name = (
        "POD_energy"
        f"_r2{int(cfg['two_body_radial'])}"
        f"_r3{int(cfg['three_body_radial'])}_a3{int(cfg['three_body_angular'])}"
        f"_r4{int(cfg['four_body_radial'])}_a4{int(cfg['four_body_angular'])}"
        f"_r5{int(cfg['five_body_radial'])}_a5{int(cfg['five_body_angular'])}"
    )
    # Distinguish CSV rows that share body orders but differ in cutoff / hash.
    rcut = cfg.get("rcut")
    if rcut is not None:
        rcut_tag = f"{float(rcut):g}".replace(".", "p")
        name = f"{name}_rcut{rcut_tag}"
    pod_hash = str(cfg.get("hash", "")).strip()
    if pod_hash:
        name = f"{name}_{pod_hash[:8]}"
    return name


def _pod_tasks_from_csv(csv_path: Path) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Build ``(cfg, hyperparams)`` tasks from a POD search-results CSV."""
    from blg_model_builder.pod_model_selection import (
        load_pod_search_results,
        pod_hyperparams_from_row,
    )

    df = load_pod_search_results(Path(csv_path))
    tasks: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for pod_index, row in df.iterrows():
        hyperparams, rcut, pod_hash = pod_hyperparams_from_row(row)
        cfg: Dict[str, Any] = {
            "rcut": float(rcut),
            "two_body_radial": int(row["two_body_radial"]),
            "three_body_radial": int(row["three_body_radial"]),
            "three_body_angular": int(row["three_body_angular"]),
            "four_body_radial": int(row["four_body_radial"]),
            "four_body_angular": int(row["four_body_angular"]),
            "five_body_radial": int(row["five_body_radial"]),
            "five_body_angular": int(row["five_body_angular"]),
            "six_body_radial": int(row.get("six_body_radial", 0)),
            "six_body_angular": int(row.get("six_body_angular", 0)),
            "seven_body_radial": int(row.get("seven_body_radial", 0)),
            "seven_body_angular": int(row.get("seven_body_angular", 0)),
            "regularization": float(row["regularization"]),
            "weight_energy": float(row["weight_energy"]),
            "weight_force": float(row["weight_force"]),
            "bessel_polynomial_degree": int(row["bessel_polynomial_degree"]),
            "inverse_polynomial_degree": int(row["inverse_polynomial_degree"]),
            "hash": str(pod_hash),
            "pod_index": int(pod_index),
        }
        tasks.append((cfg, hyperparams))
    return tasks


def cv_pod_model(
    *,
    cfg: Dict[str, Any],
    hyperparams: Dict[str, Any],
    atoms_train: Sequence[Any],
    energies_train: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
    lammps_exec: str,
    out_dir: Path,
    skip_existing: bool,
) -> Dict[str, Any]:
    _ensure_lammps_lib(lammps_exec)
    from blg_model_builder.lammps_interface import PODLammpsCalculator

    name = _pod_model_name(cfg)
    rcut = float(cfg["rcut"])
    out_path = out_dir / f"{name}_cv.pkl"
    n_fold = _n_splits_for(groups, n_splits)
    if skip_existing and _result_complete(out_path, n_fold):
        print(f"{name}: existing CV result, skipping", flush=True)
        with open(out_path, "rb") as fh:
            return pickle.load(fh)

    n_params = int(ncoeff_from_params(hyperparams))
    reg = float(cfg["regularization"])
    w_e = float(cfg["weight_energy"])
    w_f = float(cfg["weight_force"])
    hyper_str = pod_hyperparams_to_str(hyperparams, float(rcut), ["C"])
    print(
        f"{name}: {len(atoms_train)} training configs, "
        f"{np.unique(groups).size} groups, {n_fold}-fold, n_params={n_params}",
        flush=True,
    )
    splitter = GroupKFold(n_splits=n_fold)
    dummy = np.zeros(len(atoms_train))
    fold_params: List[np.ndarray] = []
    fold_rmse: List[float] = []
    fold_n_test: List[int] = []
    fold_test_groups: List[List[str]] = []
    for fold, (tr, te) in enumerate(splitter.split(dummy, groups=groups)):
        atoms_tr = [atoms_train[i] for i in tr]
        atoms_te = [atoms_train[i] for i in te]
        e_te = energies_train[te]
        try:
            with _quiet_subprocess():
                coeffs = np.asarray(
                    fit_pod(
                        hyper_str,
                        atoms_tr,
                        lammps_exec=lammps_exec,
                        regularization=reg,
                        weight_energy=w_e,
                        weight_force=w_f,
                    ),
                    dtype=np.float64,
                ).ravel()
                calc = PODLammpsCalculator(
                    hyperparams, coeffs, elements=["C"], cutoff=float(rcut),
                )
                try:
                    e_pred, _forces = calc.evaluate_batch(atoms_te, params=coeffs)
                finally:
                    close = getattr(calc, "close", None)
                    if callable(close):
                        close()
                    del calc
        except FileNotFoundError as exc:
            print(f"  fit failed on fold {fold + 1}: {exc}", flush=True)
            payload = {
                "model_name": name,
                "family": "POD_energy",
                "config": {k: (float(v) if isinstance(v, float) else int(v) if isinstance(v, (int, np.integer)) else v) for k, v in cfg.items()},
                "rcut": float(rcut),
                "hyperparams": {k: v for k, v in hyperparams.items() if k != "species"},
                "n_params": n_params,
                "n_splits": n_fold,
                "n_train": int(len(atoms_train)),
                "groups": [str(g) for g in groups],
                "fold_params": fold_params,
                "fold_rmse": fold_rmse,
                "fold_n_test": fold_n_test,
                "fold_test_groups": fold_test_groups,
                "rmse_mean": float("nan"),
                "rmse_se": float("nan"),
                "rmse_units": "eV/atom",
                "fit_failed": True,
                "error": str(exc),
            }
            _save_result(out_path, payload)
            return payload
        n_atoms = np.asarray([len(a) for a in atoms_te], dtype=float)
        rmse = _energy_rmse_per_atom(e_te, e_pred, n_atoms)
        fold_params.append(coeffs)
        fold_rmse.append(rmse)
        fold_n_test.append(int(len(te)))
        fold_test_groups.append(sorted(set(str(g) for g in groups[te])))
        print(f"  fold {fold + 1}/{n_fold}  RMSE/atom={rmse:.6g}  n_test={len(te)}", flush=True)

    mean, se = _mean_se(fold_rmse)
    payload = {
        "model_name": name,
        "family": "POD_energy",
        "config": {k: (float(v) if isinstance(v, float) else int(v) if isinstance(v, (int, np.integer)) else v) for k, v in cfg.items()},
        "rcut": float(rcut),
        "hyperparams": {k: v for k, v in hyperparams.items() if k != "species"},
        "n_params": n_params,
        "n_splits": n_fold,
        "n_train": int(len(atoms_train)),
        "groups": [str(g) for g in groups],
        "fold_params": fold_params,
        "fold_rmse": fold_rmse,
        "fold_n_test": fold_n_test,
        "fold_test_groups": fold_test_groups,
        "rmse_mean": mean,
        "rmse_se": se,
        "rmse_units": "eV/atom",
    }
    print(f"  CV RMSE/atom = {mean:.6g} ± {se:.6g} (SE)  n_params={n_params}", flush=True)
    _save_result(out_path, payload)
    return payload


def _load_saved(out_dir: Path, family: str) -> List[Dict[str, Any]]:
    records = []
    for path in sorted(out_dir.glob("*_cv.pkl")):
        try:
            with open(path, "rb") as fh:
                data = pickle.load(fh)
        except Exception as exc:
            print(f"  skip {path.name}: {exc}", file=sys.stderr)
            continue
        if data.get("family") == family and np.isfinite(data.get("rmse_mean", np.nan)):
            records.append(data)
    return records


def plot_rmse_vs_complexity(
    records: Sequence[Dict[str, Any]],
    out_path: Path,
    *,
    ylabel: str,
    title: str,
) -> None:
    if not records:
        print(f"No records to plot for {out_path.name}", flush=True)
        return
    k = np.asarray([float(r["n_params"]) for r in records], dtype=float)
    mu = np.asarray([float(r["rmse_mean"]) for r in records], dtype=float)
    se = np.asarray([
        float(r["rmse_se"]) if np.isfinite(r.get("rmse_se", np.nan)) else 0.0
        for r in records
    ], dtype=float)
    imin = int(np.argmin(mu))
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    ax.errorbar(
        k, mu, yerr=se, fmt="o", color="steelblue", ecolor="steelblue",
        elinewidth=1.0, capsize=2, markersize=5, label="CV mean ± SE",
    )
    ax.scatter(
        [k[imin]], [mu[imin]], s=90, facecolors="none", edgecolors="red",
        linewidths=1.8, zorder=3,
        label=f"minimum ({records[imin]['model_name']})",
    )
    ax.set_xlabel("number of parameters")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Wrote {out_path}", flush=True)
    print(
        f"  minimum CV RMSE {mu[imin]:.6g} at {records[imin]['model_name']} "
        f"(n_params={int(k[imin])})",
        flush=True,
    )


def write_summary_csv(records: Sequence[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "family", "model_name", "n_params", "n_splits", "n_train",
        "rmse_mean", "rmse_se", "rmse_units",
    ]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for rec in records:
            writer.writerow({key: rec.get(key, "") for key in fields})
    print(f"Wrote {path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Grouped k-fold CV for ACSF_hoppings_sk and POD_energy.",
    )
    parser.add_argument(
        "--family",
        choices=("acsf", "pod", "both"),
        default="both",
        help="Which model family to run (default: both).",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=None,
        help=(
            "Number of GroupKFold splits. Defaults to "
            f"{ACSF_N_SPLITS} for ACSF (stacking×|ε| config groups) and "
            f"{DEFAULT_N_SPLITS} for POD."
        ),
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="POD models to fit at once. Each worker is one model.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_DATA_SPLIT_SEED)
    parser.add_argument("--ridge-acsf", type=float, default=DEFAULT_RIDGE)
    parser.add_argument("--r-cut", type=float, default=6.0)
    parser.add_argument("--lammps-exec", type=str, default=DEFAULT_LAMMPS)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("ensembles") / "cv",
        help="Directory for per-model pickles, the summary CSV, and the plots.",
    )
    parser.add_argument(
        "--no-skip-existing",
        action="store_true",
        help="Refit models that already have a complete CV pickle.",
    )
    parser.add_argument(
        "--summarize-groups",
        action="store_true",
        help="Print training-set group counts and exit.",
    )
    parser.add_argument(
        "--pod-csv",
        type=Path,
        default=None,
        help=(
            "If set, run POD CV on every row of this hyperparameter-search "
            "CSV instead of the GRID in pod_hyperparameter_search.py."
        ),
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")

    acsf_n_splits = int(args.n_splits) if args.n_splits is not None else ACSF_N_SPLITS
    pod_n_splits = int(args.n_splits) if args.n_splits is not None else DEFAULT_N_SPLITS
    if acsf_n_splits < 2 or pod_n_splits < 2:
        parser.error("--n-splits must be at least 2")

    out_dir = Path(args.out_dir)
    skip_existing = not args.no_skip_existing
    records: List[Dict[str, Any]] = []

    if args.family in ("acsf", "both") or args.summarize_groups:
        hopping = load_hopping_data(hopping_type="all")
        hop_groups = hopping_group_labels(hopping["atoms"])
        train_idx = _training_indices(len(hopping["atoms"]), args.seed)
        _summarize_groups(
            hop_groups[train_idx],
            "ACSF/hopping training config groups (stacking×|ε|)",
        )

    if args.family in ("pod", "both") or args.summarize_groups:
        atoms, energies, forces = load_energy_data("interlayer", 1, "rVV10")
        del energies, forces
        e_groups = configuration_group_labels(list(atoms))
        train_idx = _training_indices(len(atoms), args.seed)
        _summarize_groups(e_groups[train_idx], "POD/energy training groups")

    if args.summarize_groups:
        return

    if args.family in ("acsf", "both"):
        x0, y0, _ = load_acsf_training(
            M=1,
            W=0,
            r_cut=float(args.r_cut),
            seed=int(args.seed),
        )
        n_pairs = int(sum(len(y) for y in y0))
        print(
            f"ACSF train hopping pairs n_pairs={n_pairs}; "
            f"skip (M,W) with n_params=2*M*(W+1) > n_pairs",
            flush=True,
        )
        for M in ACSF_M_GRID:
            for W in ACSF_W_GRID:
                n_par = 2 * int(M) * (int(W) + 1)
                if n_par > n_pairs:
                    print(
                        f"ACSF_hoppings_sk_M_{M}_W_{W}: skip "
                        f"n_params={n_par} > n_pairs={n_pairs}",
                        flush=True,
                    )
                    continue
                records.append(cv_acsf_model(
                    M=M,
                    W=W,
                    r_cut=float(args.r_cut),
                    n_splits=acsf_n_splits,
                    ridge=float(args.ridge_acsf),
                    seed=int(args.seed),
                    out_dir=out_dir,
                    skip_existing=skip_existing,
                ))
        acsf_records = _load_saved(out_dir, "ACSF_hoppings_sk")
        plot_rmse_vs_complexity(
            acsf_records,
            out_dir / "ACSF_hoppings_sk_cv_rmse_vs_complexity.png",
            ylabel=r"CV hopping RMSE",
            title="ACSF_hoppings_sk grouped CV",
        )
        write_summary_csv(acsf_records, out_dir / "ACSF_hoppings_sk_cv_summary.csv")

    if args.family in ("pod", "both"):
        atoms_train, energies_train, groups = load_pod_training(int(args.seed))
        if args.pod_csv is not None:
            csv_path = Path(args.pod_csv)
            if not csv_path.is_file():
                parser.error(f"--pod-csv not found: {csv_path}")
            tasks = _pod_tasks_from_csv(csv_path)
            print(
                f"POD CSV: {csv_path}  ({len(tasks)} models)",
                flush=True,
            )
        else:
            search = _pod_search_module()
            configs = search._iter_valid_configs()
            print(f"POD grid: {len(configs)} valid configurations", flush=True)
            tasks = [(cfg, search._build_hyperparams(cfg)) for cfg in configs]
        n_jobs = min(int(args.jobs), len(tasks))
        if n_jobs == 1:
            pod_records_run = [
                cv_pod_model(
                    cfg=cfg,
                    hyperparams=hyperparams,
                    atoms_train=atoms_train,
                    energies_train=energies_train,
                    groups=groups,
                    n_splits=pod_n_splits,
                    lammps_exec=str(args.lammps_exec),
                    out_dir=out_dir,
                    skip_existing=skip_existing,
                )
                for cfg, hyperparams in tasks
            ]
        else:
            print(f"POD CV using {n_jobs} processes", flush=True)
            with ProcessPoolExecutor(
                max_workers=n_jobs,
                initializer=_init_pod_worker,
                initargs=(
                    int(args.seed),
                    pod_n_splits,
                    str(args.lammps_exec),
                    str(out_dir),
                    skip_existing,
                ),
            ) as pool:
                pod_records_run = list(pool.map(_run_pod_worker, tasks))
        # When using a CSV, only summarize the models from this run so old
        # GRID pickles do not mix into the complexity plot.
        if args.pod_csv is not None:
            pod_records = [
                r for r in pod_records_run
                if np.isfinite(r.get("rmse_mean", np.nan))
            ]
        else:
            pod_records = _load_saved(out_dir, "POD_energy")
        plot_rmse_vs_complexity(
            pod_records,
            out_dir / "POD_energy_cv_rmse_vs_complexity.png",
            ylabel=r"CV energy RMSE (eV/atom)",
            title="POD_energy grouped CV",
        )
        write_summary_csv(pod_records, out_dir / "POD_energy_cv_summary.csv")
        records.extend(pod_records_run)

    print(f"Finished {len(records)} model(s).", flush=True)


if __name__ == "__main__":
    main()
