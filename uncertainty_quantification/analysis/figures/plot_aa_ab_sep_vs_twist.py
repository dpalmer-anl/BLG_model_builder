#!/usr/bin/env python3
"""
plot_aa_ab_sep_vs_twist.py
==========================
AA and AB interlayer separation of relaxed twisted bilayer graphene (TBLG) vs
twist angle for the **best-fit** parameters of one ``POD_energy`` model.

For every twist angle the script builds the commensurate TBLG cell, relaxes it
with the best-fit POD coefficients (the hyperparameter-search fit cache of the
hash embedded in ``--model``) using
:func:`blg_model_builder.analysis.relaxation.relax_tblg_sample`, and takes the
AA / AB separations of the relaxed frame from
:func:`plot_tblg_structure_v_twist_angle.relaxed_layer_metrics` (largest /
smallest top-layer ``2*(z - <z>)``).  A trajectory that already exists and
meets ``--relax-ftol`` is loaded instead of being relaxed again.

Outputs (relative to the results directory)
-------------------------------------------
* ``trajectories/relaxation_best_fit/<model>/theta<θ>deg_bestfit.traj`` —
  initial and relaxed frames.  With ``--save-history`` the full minimization
  history is kept as well (``..._bestfit.dump`` for LAMMPS), which is the input
  of ``plot_bestfit_relax_cross_section_gif.py``.
* ``figures/<model>_aa_ab_layer_sep_vs_twist_angle.png``

Examples
--------
::

    python plot_aa_ab_sep_vs_twist.py \\
        --model POD_energy_POD_index_15_8bb97b2162397248 --twist-angles 0.99 1.2

    # Keep the minimization history for the cross-section GIF
    python plot_aa_ab_sep_vs_twist.py \\
        --model POD_energy_POD_index_15_8bb97b2162397248 \\
        --twist-angles 1.08 1.12 --save-history
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from ase.io import read

from blg_model_builder.analysis.model_runtime import (
    build_uq_calculator,
    mcmc_kw_for_model,
)
from blg_model_builder.analysis.relaxation import (
    DEFAULT_RELAX_BACKEND,
    DEFAULT_RELAX_ETOL,
    DEFAULT_RELAX_FTOL,
    DEFAULT_RELAX_MAXEVAL,
    DEFAULT_RELAX_MAXITER,
    DEFAULT_RELAX_MIN_STYLE,
    build_tblg_atoms,
    relax_tblg_sample,
    trajectory_meets_relax_ftol,
)
from blg_model_builder.fitting.pod_selection import load_pod_hyperparam_search_fit
from blg_model_builder.paths import enter_results_dir
from plot_tblg_structure_v_twist_angle import relaxed_layer_metrics

CSFONT = {"fontname": "sans-serif", "size": 20}
LEGEND_FONTSIZE = 12
plt.rcParams.update(
    {
        "font.family": CSFONT["fontname"],
        "font.size": CSFONT["size"],
        "axes.labelsize": CSFONT["size"],
        "axes.titlesize": CSFONT["size"],
        "legend.fontsize": LEGEND_FONTSIZE,
        "xtick.labelsize": CSFONT["size"],
        "ytick.labelsize": CSFONT["size"],
    }
)

DEFAULT_TWIST_ANGLES = (1.2, 0.99)
BEST_FIT_TRAJ_DIR = Path("trajectories") / "relaxation_best_fit"
FIGURES_DIR = Path("figures")


def best_fit_coefficients(model: str) -> np.ndarray:
    """POD coefficients of the hyperparameter-search fit for ensemble name *model*."""
    pod_hash = mcmc_kw_for_model(model).get("pod_hash")
    if not pod_hash:
        raise SystemExit(
            f"--model {model!r} must be a POD_energy_POD_index_<i>_<hash> ensemble name."
        )
    params = load_pod_hyperparam_search_fit(pod_hash)
    if params is None:
        raise SystemExit(f"No hyperparameter-search fit cache found for hash {pod_hash}.")
    return params


def relaxed_frame(
    atoms,
    calc,
    params: np.ndarray,
    traj_path: Path,
    args: argparse.Namespace,
):
    """Relaxed frame for *atoms*: load ``traj_path`` if converged, else relax and save it."""
    # ``relax_tblg_sample`` stores the endpoints elsewhere when the LAMMPS history is kept.
    final_path = traj_path
    if args.save_history and args.relax_backend == "lammps":
        final_path = traj_path.with_name(f"{traj_path.stem}_endpoints.traj")

    if final_path.is_file() and trajectory_meets_relax_ftol(str(final_path), args.relax_ftol):
        print(f"  loaded converged trajectory {final_path.name}", flush=True)
        return read(str(final_path), index=-1)

    calc.prepare_batch([atoms])
    relaxed = relax_tblg_sample(
        atoms,
        calc,
        params,
        str(traj_path),
        relax_backend=args.relax_backend,
        etol=args.relax_etol,
        ftol=args.relax_ftol,
        maxiter=args.relax_maxiter,
        maxeval=args.relax_maxeval,
        full_trajectory=args.save_history,
        dump_every=args.dump_every,
        min_style=args.relax_min_style,
    )
    return relaxed


def plot_aa_ab(
    thetas: np.ndarray,
    aa: np.ndarray,
    ab: np.ndarray,
    out_path: Path,
    *,
    dpi: int = 150,
) -> None:
    """Plot AA and AB separation (Å) against initial twist angle."""
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    order = np.argsort(thetas)
    ax.plot(thetas[order], aa[order], "o-", color="C0", label="AA")
    ax.plot(thetas[order], ab[order], "s-", color="C1", label="AB")
    ax.set_xlabel(r"Initial twist angle $\theta$ (°)", fontdict=CSFONT)
    ax.set_ylabel("layer separation (Å)", fontdict=CSFONT)
    ax.legend(
        loc="best",
        prop={"family": CSFONT["fontname"], "size": LEGEND_FONTSIZE},
    )
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}", flush=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--model",
        required=True,
        help="POD_energy ensemble name, e.g. POD_energy_POD_index_15_8bb97b2162397248.",
    )
    p.add_argument(
        "--twist-angles",
        type=float,
        nargs="+",
        default=list(DEFAULT_TWIST_ANGLES),
        metavar="DEG",
        help=f"Twist angles in degrees (default: {' '.join(map(str, DEFAULT_TWIST_ANGLES))}).",
    )
    p.add_argument(
        "--save-history",
        action="store_true",
        help="Keep the full minimization history (LAMMPS dump / ASE trajectory).",
    )
    p.add_argument(
        "--relax-backend",
        choices=("lammps", "ase"),
        default=DEFAULT_RELAX_BACKEND,
        help=f"Relaxation backend (default: {DEFAULT_RELAX_BACKEND}).",
    )
    p.add_argument(
        "--relax-min-style",
        choices=("cg", "fire"),
        default=DEFAULT_RELAX_MIN_STYLE,
        help=f"LAMMPS min_style (default: {DEFAULT_RELAX_MIN_STYLE}).",
    )
    p.add_argument("--relax-etol", type=float, default=DEFAULT_RELAX_ETOL)
    p.add_argument(
        "--relax-ftol",
        type=float,
        default=DEFAULT_RELAX_FTOL,
        help=f"Max per-atom force (eV/Å) for convergence (default: {DEFAULT_RELAX_FTOL:g}).",
    )
    p.add_argument("--relax-maxiter", type=int, default=DEFAULT_RELAX_MAXITER)
    p.add_argument("--relax-maxeval", type=int, default=DEFAULT_RELAX_MAXEVAL)
    p.add_argument(
        "--dump-every",
        type=int,
        default=100,
        help="LAMMPS dump interval in force evaluations with --save-history (default: 100).",
    )
    p.add_argument("--dpi", type=int, default=150)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    enter_results_dir()

    params = best_fit_coefficients(args.model)
    calc, _set_params_fn, _ = build_uq_calculator(args.model)

    traj_dir = BEST_FIT_TRAJ_DIR / args.model
    traj_dir.mkdir(parents=True, exist_ok=True)

    separations: Dict[float, Tuple[float, float]] = {}
    for theta in sorted(args.twist_angles, reverse=True):
        print(f"\n=== θ={theta:g}° ===", flush=True)
        atoms = build_tblg_atoms(theta)
        print(f"  n_atoms={len(atoms)}", flush=True)
        traj_path = traj_dir / f"theta{theta:g}deg_bestfit.traj"
        relaxed = relaxed_frame(atoms, calc, params, traj_path, args)
        metrics = relaxed_layer_metrics(relaxed)
        separations[theta] = (metrics["aa_sep"], metrics["ab_sep"])
        print(
            f"  AA={metrics['aa_sep']:.4f} Å  AB={metrics['ab_sep']:.4f} Å",
            flush=True,
        )
    calc.close()

    thetas = np.array(sorted(separations), dtype=float)
    aa = np.array([separations[t][0] for t in thetas], dtype=float)
    ab = np.array([separations[t][1] for t in thetas], dtype=float)
    plot_aa_ab(
        thetas,
        aa,
        ab,
        FIGURES_DIR / f"{args.model}_aa_ab_layer_sep_vs_twist_angle.png",
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()
