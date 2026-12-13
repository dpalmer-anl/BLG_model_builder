#!/usr/bin/env python3
"""Relax TBLG with a CV-selected POD parameter ensemble.

Builds an ensemble from ``ensembles/cv/POD_energy_*_cv.pkl`` by taking the
model with the lowest mean CV RMSE and every other model whose mean CV RMSE
lies within one standard error of that best mean (``rmse_se`` in the CV
summary).  Each selected model contributes one parameter vector per CV fold,
so the ensemble size is ``n_models × n_folds``.

Relaxations reuse :func:`run_uq_propagation_relaxation.relax_tblg_sample` and
write trajectories under a single virtual ensemble folder so
``plot_tblg_cross_section_ensemble.py`` can treat them as one ensemble.

Example
-------
::

    python run_cv_uq_propagation_relaxation.py --twist-angle 5.08
    python visualizations/plot_tblg_cross_section_ensemble.py \\
        --trajectories-dir trajectories/relaxation/POD_energy_CV_within_SE/Tcv/theta5.08deg
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from run_uq_propagation_relaxation import (  # noqa: E402
    DEFAULT_INITIAL_SEP,
    DEFAULT_LAT_CON,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_RELAX_BACKEND,
    DEFAULT_RELAX_ETOL,
    DEFAULT_RELAX_FTOL,
    DEFAULT_RELAX_MAXEVAL,
    DEFAULT_RELAX_MAXITER,
    DEFAULT_RELAX_MIN_STYLE,
    _assert_list_partition_covers,
    _max_force,
    _mpi_state,
    _partition_index_list,
    _trajectory_path,
    build_tblg_atoms,
    layer_separation_metrics,
    relax_tblg_sample,
    relaxation_output_dir,
    trajectory_meets_relax_ftol,
)

from uq_model_runtime import build_uq_calculator  # noqa: E402

DEFAULT_CV_DIR = Path("ensembles") / "cv"
DEFAULT_CV_SUMMARY = DEFAULT_CV_DIR / "POD_energy_cv_summary.csv"
DEFAULT_ENSEMBLE_NAME = "POD_energy_CV_within_SE"
DEFAULT_TEMPERATURE_LABEL = "cv"
DEFAULT_TWIST_ANGLE = 5.08
DEFAULT_LAMMPS_EXEC = "/mnt/c/Users/Daniel/Documents/research/lammps/build/lmp"


def _ensure_lammps_lib(lammps_exec: str) -> None:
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
    """Flatten selected models into one entry per fold parameter vector."""
    entries: List[Dict[str, Any]] = []
    for row in selected:
        path = cv_dir / f'{row["model_name"]}_cv.pkl'
        with open(path, "rb") as fh:
            data = pickle.load(fh)
        if data.get("fit_failed"):
            print(f"  skip failed CV pickle {path.name}", flush=True)
            continue
        hyperparams = dict(data["hyperparams"])
        hyperparams.setdefault("species", ["C"])
        rcut = float(data["rcut"])
        fold_params = data["fold_params"]
        fold_rmse = data.get("fold_rmse", [float("nan")] * len(fold_params))
        for fold_i, coeffs in enumerate(fold_params):
            entries.append(
                {
                    "sample_index": len(entries),
                    "model_name": row["model_name"],
                    "rmse_mean": float(row["rmse_mean"]),
                    "rmse_se": float(row["rmse_se"]),
                    "fold": int(fold_i),
                    "fold_rmse": float(fold_rmse[fold_i]) if fold_i < len(fold_rmse) else float("nan"),
                    "n_params": int(row["n_params"]),
                    "rcut": rcut,
                    "hyperparams": hyperparams,
                    "coeffs": np.asarray(coeffs, dtype=float).ravel(),
                }
            )
    return entries


def build_pod_calculator(hyperparams: Dict[str, Any], rcut: float):
    """POD LAMMPS calculator for one CV architecture."""
    return build_uq_calculator(
        "POD_energy",
        extra_kw={
            "pod_hyperparams": hyperparams,
            "pod_cutoff": float(rcut),
        },
    )


def main() -> None:
    p = argparse.ArgumentParser(
        description="TBLG relaxation UQ from within-SE POD CV fold ensembles.",
    )
    p.add_argument("--cv-dir", type=Path, default=DEFAULT_CV_DIR)
    p.add_argument("--cv-summary", type=Path, default=DEFAULT_CV_SUMMARY)
    p.add_argument("--ensemble-name", default=DEFAULT_ENSEMBLE_NAME)
    p.add_argument("--temperature-label", default=DEFAULT_TEMPERATURE_LABEL)
    p.add_argument("--twist-angle", type=float, default=DEFAULT_TWIST_ANGLE)
    p.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--lat-con", type=float, default=DEFAULT_LAT_CON)
    p.add_argument("--initial-sep", type=float, default=DEFAULT_INITIAL_SEP)
    p.add_argument("--lammps-exec", default=DEFAULT_LAMMPS_EXEC)
    p.add_argument("--relax-backend", choices=("lammps", "ase"), default=DEFAULT_RELAX_BACKEND)
    p.add_argument("--relax-min-style", choices=("cg", "fire"), default=DEFAULT_RELAX_MIN_STYLE)
    p.add_argument("--relax-etol", type=float, default=DEFAULT_RELAX_ETOL)
    p.add_argument("--relax-ftol", type=float, default=DEFAULT_RELAX_FTOL)
    p.add_argument("--relax-maxiter", type=int, default=DEFAULT_RELAX_MAXITER)
    p.add_argument("--relax-maxeval", type=int, default=DEFAULT_RELAX_MAXEVAL)
    p.add_argument(
        "--skip-existing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip samples whose trajectory already meets --relax-ftol.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print ensemble selection and exit without relaxing.",
    )
    args = p.parse_args()

    os.chdir(HERE)
    _ensure_lammps_lib(str(args.lammps_exec))
    _comm, rank, size = _mpi_state()
    is_root = rank == 0

    best, selected, thr = select_cv_models_within_se(Path(args.cv_summary))
    entries = load_cv_fold_entries(selected, Path(args.cv_dir))
    n_models = len({e["model_name"] for e in entries})
    n_folds = int(np.mean([r["n_splits"] for r in selected])) if selected else 0
    n_params_ensemble = len(entries)

    if is_root:
        print("CV ensemble selection", flush=True)
        print(
            f"  best model: {best['model_name']}\n"
            f"  best mean RMSE: {best['rmse_mean']:.6g} ± {best['rmse_se']:.6g} (SE)\n"
            f"  inclusion threshold: mean ≤ {thr:.6g}",
            flush=True,
        )
        print(f"  selected models ({n_models}):", flush=True)
        for row in selected:
            print(
                f"    {row['model_name']}: mean={row['rmse_mean']:.6g} "
                f"se={row['rmse_se']:.6g} n_params={row['n_params']} "
                f"folds={row['n_splits']}",
                flush=True,
            )
        print(
            f"  ensemble size: {n_models} models × {n_folds} folds "
            f"= {n_params_ensemble} parameter vectors",
            flush=True,
        )
        if size > 1:
            print(
                f"  sample-parallel: {size} tasks "
                f"(mpi4py or SLURM_PROCID round-robin)",
                flush=True,
            )

    out_dir = relaxation_output_dir(
        args.output_dir,
        args.ensemble_name,
        args.temperature_label,
        float(args.twist_angle),
    )
    if is_root:
        os.makedirs(out_dir, exist_ok=True)
        manifest = {
            "ensemble_name": args.ensemble_name,
            "temperature_label": args.temperature_label,
            "twist_angle": float(args.twist_angle),
            "best_model": best["model_name"],
            "best_rmse_mean": float(best["rmse_mean"]),
            "best_rmse_se": float(best["rmse_se"]),
            "threshold": thr,
            "n_models": n_models,
            "n_folds": n_folds,
            "n_parameter_vectors": n_params_ensemble,
            "selection_rule": "rmse_mean <= best_rmse_mean + best_rmse_se",
            "entries": [
                {
                    "sample_index": e["sample_index"],
                    "model_name": e["model_name"],
                    "fold": e["fold"],
                    "fold_rmse": e["fold_rmse"],
                    "rmse_mean": e["rmse_mean"],
                    "n_params": e["n_params"],
                }
                for e in entries
            ],
        }
        manifest_path = Path(out_dir) / "cv_ensemble_manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)
        print(f"  wrote {manifest_path}", flush=True)

    if args.dry_run:
        return

    if is_root:
        print(
            f"\nBuilding TBLG at θ={args.twist_angle:g}° "
            f"(lat_con={args.lat_con:g} Å, sep={args.initial_sep:g} Å) …",
            flush=True,
        )
    tblg_template = build_tblg_atoms(
        float(args.twist_angle),
        lat_con=float(args.lat_con),
        sep=float(args.initial_sep),
    )
    if is_root:
        print(f"  n_atoms={len(tblg_template)}", flush=True)
        os.makedirs(out_dir, exist_ok=True)
    else:
        os.makedirs(out_dir, exist_ok=True)

    # Pending sample indices (missing / unconverged), then round-robin by rank.
    pending_indices: List[int] = []
    for e in entries:
        sample_index = int(e["sample_index"])
        traj_path = _trajectory_path(
            out_dir,
            args.ensemble_name,
            args.temperature_label,
            float(args.twist_angle),
            sample_index,
            failed=False,
        )
        if args.skip_existing and os.path.isfile(traj_path):
            if trajectory_meets_relax_ftol(traj_path, ftol=float(args.relax_ftol)):
                continue
        pending_indices.append(sample_index)

    _assert_list_partition_covers(pending_indices, size)
    my_indices = set(_partition_index_list(pending_indices, rank, size))
    if is_root:
        print(
            f"  pending {len(pending_indices)}/{n_params_ensemble} samples; "
            f"this submission uses {size} task(s)",
            flush=True,
        )
    print(
        f"[rank {rank}/{size}] assigned {len(my_indices)} pending sample(s)",
        flush=True,
    )

    current_model = None
    calc_obj = None
    set_params_fn = None
    n_ok = n_fail = n_skip = 0
    try:
        for e in entries:
            sample_index = int(e["sample_index"])
            if sample_index not in my_indices:
                continue
            model_name = e["model_name"]
            traj_path = _trajectory_path(
                out_dir,
                args.ensemble_name,
                args.temperature_label,
                float(args.twist_angle),
                sample_index,
                failed=False,
            )
            fail_traj_path = _trajectory_path(
                out_dir,
                args.ensemble_name,
                args.temperature_label,
                float(args.twist_angle),
                sample_index,
                failed=True,
            )

            if args.skip_existing and os.path.isfile(traj_path):
                if trajectory_meets_relax_ftol(traj_path, ftol=float(args.relax_ftol)):
                    n_skip += 1
                    print(
                        f"[rank {rank}] sample {sample_index + 1}/{n_params_ensemble}: "
                        f"skip converged {os.path.basename(traj_path)} "
                        f"[{model_name} fold {e['fold']}]",
                        flush=True,
                    )
                    continue

            if model_name != current_model:
                if calc_obj is not None:
                    close = getattr(calc_obj, "close", None)
                    if callable(close):
                        close()
                print(
                    f"\n[rank {rank}] --- Calculator for {model_name} ---",
                    flush=True,
                )
                calc_obj, set_params_fn, load_name = build_pod_calculator(
                    e["hyperparams"], e["rcut"],
                )
                print(
                    f"[rank {rank}] load_name={load_name}  n_params={e['n_params']}",
                    flush=True,
                )
                calc_obj.prepare_batch([tblg_template])
                current_model = model_name

            print(
                f"[rank {rank}] sample {sample_index + 1}/{n_params_ensemble}: "
                f"{model_name} fold {e['fold']} …",
                flush=True,
            )
            try:
                relaxed = relax_tblg_sample(
                    tblg_template,
                    calc_obj,
                    e["coeffs"],
                    traj_path,
                    relax_backend=str(args.relax_backend),
                    etol=float(args.relax_etol),
                    ftol=float(args.relax_ftol),
                    maxiter=int(args.relax_maxiter),
                    maxeval=int(args.relax_maxeval),
                    set_params_fn=set_params_fn,
                    fail_traj_path=fail_traj_path,
                    min_style=str(args.relax_min_style),
                )
            except Exception as exc:
                n_fail += 1
                print(
                    f"[rank {rank}] FAIL ({type(exc).__name__}: {exc})",
                    file=sys.stderr,
                    flush=True,
                )
                continue

            n_ok += 1
            max_sep, min_sep = layer_separation_metrics(relaxed)
            fmax = _max_force(relaxed)
            print(
                f"[rank {rank}] saved {traj_path}\n"
                f"    max_sep={max_sep:.6f} Å  min_sep={min_sep:.6f} Å  "
                f"fmax={fmax:.3e} eV/Å",
                flush=True,
            )
    finally:
        if calc_obj is not None:
            close = getattr(calc_obj, "close", None)
            if callable(close):
                close()

    print(
        f"[rank {rank}] Done: ok={n_ok} fail={n_fail} skipped={n_skip} "
        f"assigned={len(my_indices)} total={n_params_ensemble}",
        flush=True,
    )
    if is_root:
        print(f"Trajectories: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
