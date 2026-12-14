#!/usr/bin/env python3
"""
Total energy vs in-plane lattice constant for bilayer graphene.

DFT reference: single-point energies in ``data/blg_lat_con_structures.xyz``.
Model ensemble: total energies on the same structures for each MCMC draw (or
each within-SE POD cross-validation fold with ``--cv-ensemble``; see
:mod:`blg_model_builder.analysis.cv_ensemble`).  Plots show ensemble mean ± std
with DFT overlay, one figure per stacking.

Energies are shifted by the AB DFT equilibrium ``E_ab(a0)`` (quadratic fit to
the three lowest-energy AB DFT points) and divided by atom count, so the
y-axis is ``E − E_ab(a0)`` in eV/atom.

At the end, prints the equilibrium lattice constant from a quadratic ``E(a)``
fit for DFT and ensemble (mean ± std) on the raw total energies.

Outputs (``figures/`` under the results directory):
  ``<model>_<stacking>_energy_vs_lat_con.png``
  ``CV_POD_<i>_<stacking>_energy_vs_lat_con.png`` (``--compare-cv-mcmc`` overlay)

Examples
--------
::

    python plot_blg_lat_con.py --models POD_energy_POD_index_19_<hash>
    python plot_blg_lat_con.py --models 'POD_energy_POD_index*' --n-samples 50 --temperature 0.5
    python plot_blg_lat_con.py --cv-ensemble
    python plot_blg_lat_con.py --compare-cv-mcmc --models POD_energy_POD_index_19_<hash>

With no ``--models`` (and no ``--cv-ensemble``), uses the passing POD ensemble
with the lowest calibration NLL.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import ase.io
import matplotlib.pyplot as plt
import numpy as np
from ase import Atoms

from blg_model_builder.analysis.cv_ensemble import (
    CV_COLOR,
    CV_ENSEMBLE_NAME,
    DEFAULT_CV_DIR,
    DEFAULT_CV_SUMMARY,
    POD_COLOR,
    evaluate_cv_ensemble_total_energies,
)
from blg_model_builder.analysis.ensemble_io import (
    DEFAULT_CALIBRATION_METRICS_DIR,
    expand_model_patterns,
    load_ensemble_pickle,
    resolve_ensemble_pickle,
)
from blg_model_builder.analysis.model_runtime import (
    DEFAULT_ENSEMBLE_SHUFFLE_SEED,
    apply_uq_parameters,
    build_uq_calculator,
    shuffle_ensemble,
)
from blg_model_builder.analysis.relaxation import select_pod_model_lowest_nll
from blg_model_builder.cli.hyperparams import add_hyperparam_args
from blg_model_builder.cli.model_names import add_energy_models_arg, collect_workflow_hyperparams
from blg_model_builder.data.strain_data import identify_stacking, layers_have_uniform_z
from blg_model_builder.paths import DATA_DIR, enter_results_dir

CSFONT = {"fontname": "sans-serif", "size": 20}
plt.rcParams.update(
    {
        "font.family": CSFONT["fontname"],
        "font.size": CSFONT["size"],
        "axes.labelsize": CSFONT["size"],
        "axes.titlesize": CSFONT["size"],
        "legend.fontsize": 15,
        "xtick.labelsize": CSFONT["size"],
        "ytick.labelsize": CSFONT["size"],
    }
)

DEFAULT_FIGURES_DIR = Path("figures")
DEFAULT_DFT_XYZ = DATA_DIR / "blg_lat_con_structures.xyz"
DEFAULT_ENSEMBLE_DIR = "ensembles"
STACKINGS = ("AB", "AA")

DEFAULT_N_SAMPLES = 500

# Per-stacking ensemble curve: ``(lat_cons, mean_energy, std_energy, energy_ensemble)``.
Curve = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


@dataclass(frozen=True)
class LatConFrame:
    atoms: Atoms
    stacking: str
    lat_con: float
    dft_energy: float


@dataclass(frozen=True)
class LatConPoint:
    lat_con: float
    energy: float


def lattice_constant(atoms: Atoms) -> float:
    """In-plane lattice constant *a* (Å) from the first Bravais vector."""
    return float(np.linalg.norm(np.asarray(atoms.get_cell()[0], dtype=float)))


def load_lat_con_frames(xyz_path: Path) -> List[LatConFrame]:
    """Load DFT single-point lattice-constant scan structures from extxyz."""
    if not xyz_path.is_file():
        raise FileNotFoundError(f"DFT reference not found: {xyz_path}")

    frames: List[LatConFrame] = []
    n_skip_z = 0
    for atoms in ase.io.read(str(xyz_path), index=":"):
        if not layers_have_uniform_z(atoms):
            n_skip_z += 1
            continue
        stack = identify_stacking(atoms)
        if stack not in STACKINGS:
            continue
        frames.append(
            LatConFrame(
                atoms=atoms,
                stacking=stack,
                lat_con=lattice_constant(atoms),
                dft_energy=float(atoms.get_potential_energy()),
            )
        )

    if n_skip_z:
        print(f"  skipped {n_skip_z} frame(s) with non-uniform layer z", flush=True)
    return frames


def _sorted_indices_for_stacking(
    frames: Sequence[LatConFrame],
    stacking: str,
) -> Tuple[np.ndarray, List[int]]:
    """Return sorted lattice constants and frame indices for one stacking."""
    sub = [(i, f) for i, f in enumerate(frames) if f.stacking == stacking]
    if not sub:
        return np.array([], dtype=float), []
    order = np.argsort([f.lat_con for _, f in sub])
    indices = [sub[j][0] for j in order]
    lat_cons = np.array([frames[i].lat_con for i in indices], dtype=float)
    return lat_cons, indices


def dft_energy_curve(
    frames: Sequence[LatConFrame],
    stacking: str,
) -> Tuple[np.ndarray, np.ndarray, List[LatConPoint]]:
    """Return ``(lat_cons, energies, points)`` for DFT data."""
    lat_cons, indices = _sorted_indices_for_stacking(frames, stacking)
    if not indices:
        return lat_cons, np.array([], dtype=float), []
    energies = np.array([frames[i].dft_energy for i in indices], dtype=float)
    points = [LatConPoint(lat_con=float(a), energy=float(e)) for a, e in zip(lat_cons, energies)]
    return lat_cons, energies, points


def evaluate_ensemble_vs_lat_con(
    calc_obj,
    ensemble_shuffled: np.ndarray,
    n_samples: int,
    stacking: str,
    frames: Sequence[LatConFrame],
    *,
    set_params_fn=None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Evaluate total energies on all lattice-constant structures for ensemble draws.

    Returns ``(lat_cons, mean_energy, std_energy, energy_ensemble, n_success)``
    where ``energy_ensemble`` has shape ``(n_configs, n_success)``.
    """
    lat_cons, indices = _sorted_indices_for_stacking(frames, stacking)
    n_configs = len(indices)
    if n_configs == 0:
        return lat_cons, np.array([]), np.array([]), np.zeros((0, 0)), 0

    atoms_list = [frames[i].atoms for i in indices]
    energy_ensemble = np.full((n_configs, n_samples), np.nan, dtype=float)
    n_success = 0

    calc_obj.prepare_batch(atoms_list)

    for theta in ensemble_shuffled:
        if n_success >= n_samples:
            break
        try:
            apply_uq_parameters(calc_obj, theta, set_params_fn)
            energies, _ = calc_obj.evaluate_batch()
            energies = np.asarray(energies, dtype=float).ravel()
            if energies.size != n_configs or not np.all(np.isfinite(energies)):
                continue
            energy_ensemble[:, n_success] = energies
            n_success += 1
        except Exception as exc:
            print(f"    skip ensemble member: {exc}", file=sys.stderr)
            continue

    if n_success:
        mean_energy = np.nanmean(energy_ensemble[:, :n_success], axis=1)
        std_energy = np.nanstd(energy_ensemble[:, :n_success], axis=1)
        ens_out = energy_ensemble[:, :n_success].copy()
    else:
        mean_energy = np.full(n_configs, np.nan)
        std_energy = np.full(n_configs, np.nan)
        ens_out = np.zeros((n_configs, 0), dtype=float)
    return lat_cons, mean_energy, std_energy, ens_out, n_success


def evaluate_mcmc_curves(
    model_name: str,
    frames: Sequence[LatConFrame],
    *,
    ensemble_dir: str,
    calibration_metrics_dir: str,
    temperature: Optional[float],
    n_samples: int,
    seed: int,
    cli_hyperparams: Optional[dict],
) -> Dict[str, Curve]:
    """Per-stacking MCMC ensemble energy curves for one model."""
    pkl_path, t_used = resolve_ensemble_pickle(
        model_name,
        ensemble_dir,
        temperature,
        calibration_metrics_dir=calibration_metrics_dir,
        calibration_target="energy",
    )
    print(f"  Ensemble pickle: {pkl_path}  (T={t_used:g})", flush=True)
    ensemble = np.asarray(load_ensemble_pickle(pkl_path)["ensemble"]["energy"], dtype=float)
    ensemble_shuffled = shuffle_ensemble(ensemble, seed)
    print(
        f"  Shuffled ensemble (seed={seed}): {ensemble.shape[0]} members; "
        f"target {n_samples} successful per stacking",
        flush=True,
    )
    calc_obj, set_params_fn, _load_name = build_uq_calculator(model_name, extra_kw=cli_hyperparams)

    curves: Dict[str, Curve] = {}
    try:
        for stacking in STACKINGS:
            if not any(f.stacking == stacking for f in frames):
                continue
            print(f"  Stacking {stacking} …", flush=True)
            lat_cons, mean_e, std_e, ens, n_ok = evaluate_ensemble_vs_lat_con(
                calc_obj, ensemble_shuffled, n_samples, stacking, frames,
                set_params_fn=set_params_fn,
            )
            if n_ok == 0:
                print(f"    no successful ensemble members for {stacking}", file=sys.stderr)
                continue
            curves[stacking] = (lat_cons, mean_e, std_e, ens)
    finally:
        calc_obj.close()
    return curves


def evaluate_cv_curves(
    frames: Sequence[LatConFrame],
    *,
    cv_dir: Path,
    cv_summary: Path,
) -> Dict[str, Curve]:
    """Per-stacking CV-ensemble energy curves (all frames evaluated in one batch)."""
    all_atoms: List[Atoms] = []
    slices: Dict[str, Tuple[np.ndarray, slice]] = {}
    for stacking in STACKINGS:
        lat_cons, indices = _sorted_indices_for_stacking(frames, stacking)
        if not indices:
            continue
        start = len(all_atoms)
        all_atoms.extend(frames[i].atoms for i in indices)
        slices[stacking] = (lat_cons, slice(start, len(all_atoms)))

    energy, _used = evaluate_cv_ensemble_total_energies(
        all_atoms, cv_dir=cv_dir, cv_summary=cv_summary,
    )
    curves: Dict[str, Curve] = {}
    for stacking, (lat_cons, sl) in slices.items():
        ens = energy[sl, :]
        curves[stacking] = (lat_cons, np.nanmean(ens, axis=1), np.nanstd(ens, axis=1), ens)
    return curves


def ab_dft_quadratic_energy_zero(
    frames: Sequence[LatConFrame],
) -> Tuple[float, float, int]:
    """
    AB DFT energy zero from a quadratic fit to the three lowest-energy points.

    Returns ``(a0, E_ab(a0), n_atoms)`` where ``E_ab(a0)`` is the parabolic
    minimum (total energy, eV) used to shift all plotted curves.
    """
    lat_cons, energies, _ = dft_energy_curve(frames, "AB")
    if lat_cons.size == 0:
        raise ValueError("No AB DFT lattice-constant points available for energy zero.")

    n_atoms = int(len(next(f.atoms for f in frames if f.stacking == "AB")))
    order = np.argsort(energies)
    take = order[: min(3, order.size)]
    _coeffs, a0, e0 = fit_quadratic_energy_vs_lat_con(lat_cons[take], energies[take])
    if not np.isfinite(e0):
        raise ValueError("AB DFT quadratic energy zero is non-finite.")
    return float(a0), float(e0), n_atoms


def shift_energies_per_atom(
    energies: np.ndarray,
    e_ab_a0: float,
    n_atoms: int,
) -> np.ndarray:
    """Return ``(E − E_ab(a0)) / n_atoms`` (eV/atom)."""
    if n_atoms <= 0:
        raise ValueError(f"n_atoms must be positive, got {n_atoms}")
    return (np.asarray(energies, dtype=float) - float(e_ab_a0)) / float(n_atoms)


def plot_energy_vs_lat_con(
    lat_cons: np.ndarray,
    mean_energy: np.ndarray,
    std_energy: np.ndarray,
    dft_points: Sequence[LatConPoint],
    out_path: Path,
    *,
    e_ab_a0: float,
    n_atoms: int,
    dpi: int = 150,
    color: str = POD_COLOR,
    mean_label: str = "ensemble mean",
    std_label: str = "ensemble std",
) -> None:
    """Save ``E − E_ab(a0)`` (eV/atom) vs lattice constant with DFT overlay."""
    plot_energy_vs_lat_con_compare(
        [
            (mean_label, lat_cons, mean_energy, std_energy, color),
        ],
        dft_points,
        out_path,
        e_ab_a0=e_ab_a0,
        n_atoms=n_atoms,
        dpi=dpi,
        std_label_suffix=std_label.replace("ensemble ", ""),
    )


def plot_energy_vs_lat_con_compare(
    ensembles: Sequence[Tuple[str, np.ndarray, np.ndarray, np.ndarray, str]],
    dft_points: Sequence[LatConPoint],
    out_path: Path,
    *,
    e_ab_a0: float,
    n_atoms: int,
    dpi: int = 150,
    std_label_suffix: str = "std",
) -> None:
    """Overlay one or more ensemble mean±std curves vs DFT on *a*."""
    fig, ax = plt.subplots(figsize=(7.0, 4.5))

    for label, lat_cons, mean_energy, std_energy, color in ensembles:
        mean_plot = shift_energies_per_atom(mean_energy, e_ab_a0, n_atoms)
        std_plot = np.asarray(std_energy, dtype=float) / float(n_atoms)
        ax.plot(lat_cons, mean_plot, label=label, color=color, zorder=2)
        ax.fill_between(
            lat_cons,
            mean_plot - std_plot,
            mean_plot + std_plot,
            alpha=0.3,
            color=color,
            label=f"{label} {std_label_suffix}",
            zorder=1,
        )

    if dft_points:
        dft_x = np.asarray([p.lat_con for p in dft_points], dtype=float)
        dft_y = shift_energies_per_atom(
            np.asarray([p.energy for p in dft_points], dtype=float),
            e_ab_a0,
            n_atoms,
        )
        ax.plot(
            dft_x,
            dft_y,
            "o-",
            color="C2",
            label="DFT",
            zorder=3,
            markersize=6,
        )

    ax.set_xlabel(r"lattice constant $a$ (Å)", fontdict=CSFONT)
    ax.set_ylabel(r"$E-E_{\mathrm{ab}}(a_{0})$ (eV/atom)", fontdict=CSFONT)
    ax.legend(prop={"family": CSFONT["fontname"], "size": 15})
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def print_equilibrium_lat_con_summary(
    dft_a_eq: Dict[str, float],
    model_a_eq: Dict[str, Dict[str, Tuple[float, float]]],
) -> None:
    """Print equilibrium *a* from quadratic ``E(a)`` fits."""
    print(
        "\n=== Equilibrium lattice constant (quadratic E(a) minimum) ===",
        flush=True,
    )
    for stacking in STACKINGS:
        a_eq = float(dft_a_eq.get(stacking, float("nan")))
        if np.isfinite(a_eq):
            print(f"  DFT {stacking}:  a = {a_eq:.4f} Å", flush=True)
        else:
            print(f"  DFT {stacking}:  a = nan", flush=True)

    for model_name in sorted(model_a_eq):
        print(f"  {model_name}:", flush=True)
        for stacking in STACKINGS:
            mu, sig = model_a_eq[model_name].get(stacking, (float("nan"), float("nan")))
            if np.isfinite(mu) and np.isfinite(sig):
                print(f"    {stacking}:  a = {mu:.4f} ± {sig:.4f} Å", flush=True)
            elif np.isfinite(mu):
                print(f"    {stacking}:  a = {mu:.4f} Å", flush=True)
            else:
                print(f"    {stacking}:  a = nan", flush=True)


def fit_quadratic_energy_vs_lat_con(
    lat_cons: np.ndarray,
    energies: np.ndarray,
) -> Tuple[np.ndarray, float, float]:
    """
    Quadratic least-squares fit ``E(a)``; return ``(coeffs, a_eq, e_eq)``.

    ``a_eq`` is the parabolic minimum; falls back to the lowest-energy grid
    point if the fit is ill-conditioned or non-convex.
    """
    lat_cons = np.asarray(lat_cons, dtype=float).ravel()
    energies = np.asarray(energies, dtype=float).ravel()
    m = np.isfinite(lat_cons) & np.isfinite(energies)
    lat_cons, energies = lat_cons[m], energies[m]
    if lat_cons.size == 0:
        return np.array([np.nan, np.nan, np.nan]), float("nan"), float("nan")
    if lat_cons.size < 3:
        j = int(np.argmin(energies))
        return np.array([0.0, 0.0, float(energies[j])]), float(lat_cons[j]), float(energies[j])

    order = np.argsort(lat_cons)
    xs, ys = lat_cons[order], energies[order]

    try:
        coeffs = np.polyfit(xs, ys, 2)
    except np.linalg.LinAlgError:
        j = int(np.argmin(ys))
        return np.array([0.0, 0.0, float(ys[j])]), float(xs[j]), float(ys[j])

    a2, a1 = float(coeffs[0]), float(coeffs[1])
    if abs(a2) < 1e-18 or a2 <= 0.0:
        j = int(np.argmin(ys))
        a_eq = float(xs[j])
    else:
        a_eq = float(-0.5 * a1 / a2)
        if a_eq < xs.min() or a_eq > xs.max():
            j = int(np.argmin(ys))
            a_eq = float(xs[j])

    e_eq = float(np.polyval(coeffs, a_eq))
    return coeffs, a_eq, e_eq


def equilibrium_lat_con(
    lat_cons: np.ndarray,
    energies: np.ndarray,
) -> float:
    """Equilibrium lattice constant from a quadratic ``E(a)`` fit."""
    _coeffs, a_eq, _e_eq = fit_quadratic_energy_vs_lat_con(lat_cons, energies)
    return a_eq


def equilibrium_lat_con_ensemble_stats(
    lat_cons: np.ndarray,
    energy_ensemble: np.ndarray,
) -> Tuple[float, float]:
    """Mean and std of equilibrium *a* from quadratic fits over ensemble members."""
    energy_ensemble = np.asarray(energy_ensemble, dtype=float)
    if energy_ensemble.ndim != 2 or energy_ensemble.shape[1] == 0:
        return float("nan"), float("nan")
    a_samples = np.array(
        [
            equilibrium_lat_con(lat_cons, energy_ensemble[:, j])
            for j in range(energy_ensemble.shape[1])
        ],
        dtype=float,
    )
    ok = np.isfinite(a_samples)
    if not np.any(ok):
        return float("nan"), float("nan")
    return float(np.mean(a_samples[ok])), float(np.std(a_samples[ok]))


def main() -> None:
    p = argparse.ArgumentParser(
        description="Plot bilayer graphene total energy vs lattice constant with ensemble UQ.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    add_energy_models_arg(p, required=False)
    p.add_argument(
        "--cv-ensemble",
        action="store_true",
        help=f"Use the within-SE POD CV fold ensemble ({CV_ENSEMBLE_NAME}); plotted in red.",
    )
    p.add_argument(
        "--compare-cv-mcmc",
        action="store_true",
        help=(
            "Evaluate the CV ensemble and the first --models MCMC ensemble, write "
            "separate figures for each, and overlay-comparison figures."
        ),
    )
    p.add_argument("--cv-dir", type=Path, default=DEFAULT_CV_DIR)
    p.add_argument("--cv-summary", type=Path, default=DEFAULT_CV_SUMMARY)
    p.add_argument("--ensemble-dir", default=DEFAULT_ENSEMBLE_DIR)
    p.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="MCMC temperature T of the ensemble pickle (default: minimum miscalibration).",
    )
    p.add_argument(
        "--calibration-metrics-dir",
        default=DEFAULT_CALIBRATION_METRICS_DIR,
        help="Calibration metrics from plot_calibration_metrics.py --calculate.",
    )
    p.add_argument(
        "--n-samples",
        type=int,
        default=DEFAULT_N_SAMPLES,
        help="Target number of successful ensemble evaluations per stacking.",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_ENSEMBLE_SHUFFLE_SEED,
        help="RNG seed for ensemble shuffle.",
    )
    p.add_argument(
        "--figures-dir",
        type=Path,
        default=DEFAULT_FIGURES_DIR,
        help="Output directory for PNG figures, relative to the results directory.",
    )
    p.add_argument(
        "--dft-xyz",
        type=Path,
        default=DEFAULT_DFT_XYZ,
        help="DFT single-point lattice-constant scan structures.",
    )
    p.add_argument("--dpi", type=int, default=150)
    add_hyperparam_args(p)
    args, unknown = p.parse_known_args()
    cli_hyperparams = collect_workflow_hyperparams(args, unknown) or None
    if args.compare_cv_mcmc and not args.models:
        p.error("--compare-cv-mcmc requires --models (the MCMC ensemble to compare).")

    dft_xyz = args.dft_xyz.resolve()
    enter_results_dir()
    figures_dir = Path(args.figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading DFT structures from {dft_xyz}", flush=True)
    lat_con_frames = load_lat_con_frames(dft_xyz)
    if not lat_con_frames:
        p.error(f"No AB/AA lattice-constant frames found in {dft_xyz}")

    dft_by_stack: Dict[str, List[LatConPoint]] = {}
    dft_a_eq: Dict[str, float] = {}
    for stacking in STACKINGS:
        lat_cons, dft_energies, points = dft_energy_curve(lat_con_frames, stacking)
        dft_by_stack[stacking] = points
        dft_a_eq[stacking] = equilibrium_lat_con(lat_cons, dft_energies)
        if points:
            a_vals = ", ".join(f"{p.lat_con:.3f}" for p in points)
            print(f"  DFT {stacking}: {len(points)} point(s)  a (Å) = {a_vals}", flush=True)

    a0_ab, e_ab_a0, n_atoms = ab_dft_quadratic_energy_zero(lat_con_frames)
    print(
        f"  Energy zero: AB DFT quadratic on 3 lowest points → "
        f"a0={a0_ab:.6f} Å, E_ab(a0)={e_ab_a0:.6f} eV, "
        f"n_atoms={n_atoms}  (plot: (E−E_ab(a0))/n_atoms)",
        flush=True,
    )

    if args.models:
        models = expand_model_patterns(args.models, args.ensemble_dir)
        if not models:
            p.error("No models matched --models patterns.")
        if args.compare_cv_mcmc:
            models = models[:1]
    elif args.cv_ensemble:
        models = []
    else:
        try:
            models = [select_pod_model_lowest_nll(args.ensemble_dir, args.calibration_metrics_dir)]
        except ValueError as exc:
            p.error(str(exc))

    def save_curve(model_name: str, stacking: str, curve: Curve, **plot_kw) -> None:
        lat_cons, mean_e, std_e, ens = curve
        out_path = figures_dir / f"{model_name}_{stacking}_energy_vs_lat_con.png"
        plot_energy_vs_lat_con(
            lat_cons, mean_e, std_e, dft_by_stack.get(stacking, []), out_path,
            e_ab_a0=e_ab_a0, n_atoms=n_atoms, dpi=args.dpi, **plot_kw,
        )
        print(f"    Wrote {out_path}  (n={ens.shape[1]})", flush=True)

    model_a_eq: Dict[str, Dict[str, Tuple[float, float]]] = {}
    cv_labels = dict(mean_label="CV", std_label="CV std") if args.compare_cv_mcmc else {}
    mcmc_labels = dict(mean_label="MCMC", std_label="MCMC std") if args.compare_cv_mcmc else {}

    cv_curves: Dict[str, Curve] = {}
    if args.cv_ensemble or args.compare_cv_mcmc:
        print(f"\n--- Model: {CV_ENSEMBLE_NAME} (CV within-SE) ---", flush=True)
        cv_curves = evaluate_cv_curves(
            lat_con_frames, cv_dir=args.cv_dir, cv_summary=args.cv_summary,
        )
        model_a_eq[CV_ENSEMBLE_NAME] = {}
        for stacking, curve in cv_curves.items():
            model_a_eq[CV_ENSEMBLE_NAME][stacking] = equilibrium_lat_con_ensemble_stats(
                curve[0], curve[3],
            )
            save_curve(CV_ENSEMBLE_NAME, stacking, curve, color=CV_COLOR, **cv_labels)

    print(f"Models: {models}", flush=True)
    for model_name in models:
        print(f"\n--- Model: {model_name} ---", flush=True)
        curves = evaluate_mcmc_curves(
            model_name,
            lat_con_frames,
            ensemble_dir=args.ensemble_dir,
            calibration_metrics_dir=args.calibration_metrics_dir,
            temperature=args.temperature,
            n_samples=args.n_samples,
            seed=args.seed,
            cli_hyperparams=cli_hyperparams,
        )
        model_a_eq[model_name] = {}
        for stacking, curve in curves.items():
            model_a_eq[model_name][stacking] = equilibrium_lat_con_ensemble_stats(
                curve[0], curve[3],
            )
            save_curve(model_name, stacking, curve, color=POD_COLOR, **mcmc_labels)

            if args.compare_cv_mcmc and stacking in cv_curves:
                pod_index = re.search(r"POD_index_(\d+)", model_name)
                stem = f"CV_POD_{pod_index.group(1)}" if pod_index else f"CV_{model_name}"
                compare_out = figures_dir / f"{stem}_{stacking}_energy_vs_lat_con.png"
                cv_curve = cv_curves[stacking]
                plot_energy_vs_lat_con_compare(
                    [
                        ("CV", cv_curve[0], cv_curve[1], cv_curve[2], CV_COLOR),
                        ("MCMC", curve[0], curve[1], curve[2], POD_COLOR),
                    ],
                    dft_by_stack.get(stacking, []),
                    compare_out,
                    e_ab_a0=e_ab_a0,
                    n_atoms=n_atoms,
                    dpi=args.dpi,
                )
                print(f"    Wrote {compare_out}", flush=True)

    print_equilibrium_lat_con_summary(dft_a_eq, model_a_eq)
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
