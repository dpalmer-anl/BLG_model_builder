#!/usr/bin/env python3
"""
Compare POD ensemble mean TBLG structure metrics at one twist to a single
REBO + Kolmogorov–Crespi (full) relaxation.

Classical potential files match
``twisted-graphene-geometry-optimization/models/full_kc_scripts``
(``CH.rebo`` + ``CH_taper.txt``), relaxed with LAMMPS ``min_style cg``,
``etol = 0``, ``ftol = 1e-4`` (``min_modify norm max`` ⇒ max |F| ≤ 1e-4 eV/Å).

POD metrics come from ``plot_tblg_cross_section_ensemble.build_group_plot_data``.
Classical metrics use the same plots with a tiny artificial uncertainty band
so fill_between / scatter APIs stay unchanged.

Examples
--------
::

    python visualizations/plot_tblg_cross_section_pod_vs_tersoff.py \\
        --twist-angle 1.05 --pod-model POD_energy_POD_index_15_8bb97b2162397248 \\
        --temperature 0.1
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
UQ_DIR = HERE.parent
REPO = UQ_DIR.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(UQ_DIR))

from plot_tblg_cross_section_ensemble import (  # noqa: E402
    CROSS_SECTION_DISP_YLIM,
    CROSS_SECTION_SEP_YLIM,
    CSFONT,
    DEFAULT_FMAX_MAX,
    DEFAULT_NPOINTS,
    EnsembleGroup,
    GroupPlotData,
    _set_moire_stacking_xticks,
    build_group_plot_data,
    discover_ensemble_groups,
)

FAKE_STD = 1e-4  # placeholder so classical fills render like POD
CLASSICAL_MODEL_LABEL = "REBO+Kolmogorov_Crespi"


def ensure_rebo_kc_ready() -> None:
    """Smoke-test literature REBO+KC (CH.rebo + CH_taper.txt) via LAMMPS CG."""
    from rebo_kc_relax import smoke_test_rebo_kc

    e = smoke_test_rebo_kc()
    print(f"  classical smoke OK: {CLASSICAL_MODEL_LABEL}  E={e:.6f} eV", flush=True)


def _pod_group(
    traj_root: Path,
    *,
    pod_model: str,
    temperature: float,
    twist: float,
) -> EnsembleGroup:
    t_label = f"{temperature:g}"
    theta_dir = traj_root / pod_model / f"T{t_label}" / f"theta{twist:g}deg"
    if not theta_dir.is_dir():
        # tolerate T0.1 vs T0.10
        parent = traj_root / pod_model
        matches = list(parent.glob(f"T*/theta{twist:g}deg"))
        if not matches:
            raise FileNotFoundError(theta_dir)
        theta_dir = matches[0]
    groups = discover_ensemble_groups(theta_dir)
    if not groups:
        raise FileNotFoundError(f"no sample trajs under {theta_dir}")
    return groups[0]


def _apply_fake_std(data: GroupPlotData, fake_std: float) -> GroupPlotData:
    data.z_rel_std = np.full_like(data.z_rel_mean, fake_std)
    data.z_abs_std = np.full_like(data.z_abs_mean, fake_std)
    data.disp_std = np.full_like(data.disp_mean, fake_std)
    data.unc = np.full_like(data.unc, fake_std)
    data.e_loc_std = np.full_like(data.e_loc_mean, fake_std)
    return data


def relax_classical(
    *,
    atoms_template,
    traj_path: Path,
    ftol: float = 1e-4,
    maxiter: int = 20_000,
    log_path: Optional[Path] = None,
):
    """LAMMPS CG REBO+KC relax (etol=0, ftol = max |F|)."""
    from rebo_kc_relax import relax_rebo_kc

    traj_path.parent.mkdir(parents=True, exist_ok=True)
    if traj_path.is_file():
        print(f"  using existing classical traj: {traj_path}", flush=True)
        return traj_path
    print(f"  relaxing {CLASSICAL_MODEL_LABEL} (LAMMPS CG) → {traj_path}", flush=True)
    log = Path(log_path) if log_path is not None else traj_path.with_suffix(".log")
    relax_rebo_kc(
        atoms_template,
        traj_path=traj_path,
        etol=0.0,
        ftol=float(ftol),
        maxiter=int(maxiter),
        maxeval=int(maxiter),
        log_path=log,
    )
    return traj_path


def _overlay_path(
    pod: GroupPlotData,
    classical: GroupPlotData,
    *,
    pod_y: np.ndarray,
    pod_std: np.ndarray,
    cl_y: np.ndarray,
    cl_std: np.ndarray,
    ylabel: str,
    out_path: Path,
    ylim: Optional[Tuple[float, float]] = None,
    dpi: int = 150,
    fake_std: float = FAKE_STD,
) -> Path:
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    path = pod.path
    # rescale classical path to POD path length if cells differ slightly
    cl_path = classical.path
    if abs(float(cl_path[-1]) - float(path[-1])) > 1e-6:
        cl_x = cl_path * (float(path[-1]) / float(cl_path[-1]))
    else:
        cl_x = cl_path
    ax.plot(path, pod_y, color="C0", lw=1.8, label="POD ensemble mean")
    ax.fill_between(
        path, pod_y - pod_std, pod_y + pod_std,
        color="C0", alpha=0.28, label="POD ± std",
    )
    ax.plot(cl_x, cl_y, color="C3", lw=1.8, label=classical.group.model_name)
    ax.fill_between(
        cl_x, cl_y - cl_std, cl_y + cl_std,
        color="C3", alpha=0.20,
        label=rf"{classical.group.model_name} (±{fake_std:g})",
    )
    _set_moire_stacking_xticks(ax, float(path[-1]))
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel, fontdict=CSFONT)
    ax.set_title(rf"$\theta = {pod.group.twist_angle:g}^\circ$", fontdict=CSFONT)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _side_by_side_xy(
    pod: GroupPlotData,
    classical: GroupPlotData,
    *,
    pod_vals: np.ndarray,
    cl_vals: np.ndarray,
    cbar_label: str,
    out_path: Path,
    dpi: int = 150,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2), constrained_layout=True)
    finite = np.concatenate([
        pod_vals[np.isfinite(pod_vals)],
        cl_vals[np.isfinite(cl_vals)],
    ])
    vmin = float(np.min(finite)) if finite.size else None
    vmax = float(np.max(finite)) if finite.size else None
    for ax, xy, vals, title in (
        (axes[0], pod.xy, pod_vals, "POD mean"),
        (axes[1], classical.xy, cl_vals, classical.group.model_name),
    ):
        sc = ax.scatter(
            xy[:, 0], xy[:, 1], c=vals, s=12, cmap="viridis",
            vmin=vmin, vmax=vmax, linewidths=0.0,
        )
        ax.set_title(title, fontdict={**CSFONT, "size": 14})
        ax.set_xlabel("x (Å)", fontdict={**CSFONT, "size": 14})
        ax.set_ylabel("y (Å)", fontdict={**CSFONT, "size": 14})
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.25)
    fig.colorbar(sc, ax=axes.ravel().tolist(), label=cbar_label, shrink=0.85)
    fig.suptitle(rf"$\theta = {pod.group.twist_angle:g}^\circ$", fontsize=16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def write_comparison_plots(
    pod: GroupPlotData,
    classical: GroupPlotData,
    out_dir: Path,
    *,
    dpi: int = 150,
    fake_std: float = FAKE_STD,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"twist_angle_{pod.group.twist_angle:g}_POD_vs_{classical.group.model_name}"
    written: list[Path] = []

    written.append(_overlay_path(
        pod, classical,
        pod_y=2.0 * pod.z_rel_mean, pod_std=2.0 * pod.z_rel_std,
        cl_y=2.0 * classical.z_rel_mean, cl_std=2.0 * classical.z_rel_std,
        ylabel="interlayer separation (Å)",
        out_path=out_dir / f"{tag}_cross_section.png",
        ylim=CROSS_SECTION_SEP_YLIM,
        dpi=dpi,
        fake_std=fake_std,
    ))
    written.append(_overlay_path(
        pod, classical,
        pod_y=pod.z_abs_mean, pod_std=pod.z_abs_std,
        cl_y=classical.z_abs_mean, cl_std=classical.z_abs_std,
        ylabel="top-layer z (Å)",
        out_path=out_dir / f"{tag}_toplayer_z_cross_section.png",
        dpi=dpi,
        fake_std=fake_std,
    ))
    written.append(_overlay_path(
        pod, classical,
        pod_y=pod.disp_mean, pod_std=pod.disp_std,
        cl_y=classical.disp_mean, cl_std=classical.disp_std,
        ylabel="intralayer disp. mag. (Å)",
        out_path=out_dir / f"{tag}_intralayer_displacement_cross_section.png",
        ylim=CROSS_SECTION_DISP_YLIM,
        dpi=dpi,
        fake_std=fake_std,
    ))

    xy_specs = [
        (pod.sep_mean, classical.sep_mean, r"$2\,(z_i-\langle z\rangle)$ (Å)",
         "toplayer_mean_interlayer_separation"),
        (pod.disp_xy_mean, classical.disp_xy_mean, "intralayer disp. mag. (Å)",
         "toplayer_mean_intralayer_displacement"),
        (pod.mag, classical.mag, "displacement mag. (Å)",
         "toplayer_displacement_magnitude"),
        (pod.unc, classical.unc, "position uncertainty (Å)",
         "toplayer_position_uncertainty"),
        (pod.e_loc_mean, classical.e_loc_mean, "mean local energy (eV)",
         "toplayer_local_energy"),
        (pod.e_loc_std, classical.e_loc_std, "local energy std (eV)",
         "toplayer_local_energy_uncertainty"),
    ]
    for pv, cv, label, suffix in xy_specs:
        written.append(_side_by_side_xy(
            pod, classical,
            pod_vals=pv, cl_vals=cv,
            cbar_label=label,
            out_path=out_dir / f"{tag}_{suffix}.png",
            dpi=dpi,
        ))

    # unc vs disp (POD scatter + classical points)
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    ax.scatter(pod.mag, pod.unc, s=8, c="C0", alpha=0.35, label="POD")
    ax.scatter(
        classical.mag, classical.unc, s=10, c="C3", alpha=0.6,
        label=classical.group.model_name,
    )
    ax.set_xlabel("displacement mag. (Å)", fontdict=CSFONT)
    ax.set_ylabel("position uncertainty (Å)", fontdict=CSFONT)
    ax.set_title(rf"$\theta = {pod.group.twist_angle:g}^\circ$", fontdict=CSFONT)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    p = out_dir / f"{tag}_unc_vs_disp.png"
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    written.append(p)
    return written


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--twist-angle", type=float, default=1.05)
    p.add_argument(
        "--pod-model",
        default="POD_energy_POD_index_15_8bb97b2162397248",
    )
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument(
        "--trajectories-dir",
        type=Path,
        default=UQ_DIR / "trajectories" / "relaxation",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Default: <pod theta dir>/pod_vs_classical/",
    )
    p.add_argument("--fmax-max", type=float, default=DEFAULT_FMAX_MAX)
    p.add_argument("--npoints", type=int, default=DEFAULT_NPOINTS)
    p.add_argument("--fake-std", type=float, default=FAKE_STD)
    p.add_argument(
        "--relax-ftol",
        type=float,
        default=1e-4,
        help="LAMMPS CG ftol with min_modify norm max (max |F| in eV/Å).",
    )
    p.add_argument("--relax-maxiter", type=int, default=20_000)
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument(
        "--skip-relax",
        action="store_true",
        help="Only plot if classical traj already exists.",
    )
    p.add_argument(
        "--force-relax",
        action="store_true",
        help="Delete existing classical traj and re-relax with REBO+KC.",
    )
    args = p.parse_args(argv)

    os.chdir(UQ_DIR)

    pod_group = _pod_group(
        Path(args.trajectories_dir),
        pod_model=args.pod_model,
        temperature=args.temperature,
        twist=args.twist_angle,
    )
    print(
        f"POD group: {pod_group.model_name} T={pod_group.temperature_label} "
        f"θ={pod_group.twist_angle:g}°  n_traj={len(pod_group.trajectory_paths)}",
        flush=True,
    )

    print("Building POD ensemble plot data …", flush=True)
    pod_data = build_group_plot_data(
        pod_group, npoints=args.npoints, fmax_max=args.fmax_max,
    )
    if pod_data is None:
        print("POD ensemble produced no usable samples.", file=sys.stderr)
        return 1
    print(f"  POD kept {len(pod_data.traj_paths)} samples", flush=True)

    model_label = CLASSICAL_MODEL_LABEL
    print(f"Building classical potential ({model_label}) …", flush=True)
    ensure_rebo_kc_ready()

    classical_dir = (
        Path(args.trajectories_dir)
        / model_label
        / "Tbestfit"
        / f"theta{args.twist_angle:g}deg"
    )
    classical_traj = classical_dir / (
        f"{model_label}_Tbestfit_theta{args.twist_angle:g}deg_sample0000.traj"
    )
    if args.force_relax and classical_traj.is_file():
        classical_traj.unlink()
        log = classical_traj.with_suffix(".log")
        if log.is_file():
            log.unlink()

    if not classical_traj.is_file():
        if args.skip_relax:
            print(f"missing classical traj {classical_traj}", file=sys.stderr)
            return 1
        from run_uq_propagation_relaxation import (
            _ensure_mol_id_from_z,
            build_tblg_atoms,
        )

        template = build_tblg_atoms(float(args.twist_angle))
        _ensure_mol_id_from_z(template)
        print(
            f"  classical template build_tblg_atoms(θ={args.twist_angle:g}°): "
            f"N={len(template)}  (LAMMPS CG, etol=0, ftol={args.relax_ftol:g})",
            flush=True,
        )
        relax_classical(
            atoms_template=template,
            traj_path=classical_traj,
            ftol=args.relax_ftol,
            maxiter=args.relax_maxiter,
        )

    def _traj_sane(path: Path) -> bool:
        if not path.is_file():
            return False
        import ase.io
        atoms = ase.io.read(str(path), index=-1)
        try:
            forces = atoms.get_forces()
            fmax = float(np.max(np.linalg.norm(np.asarray(forces), axis=1)))
        except Exception:
            return False
        e = atoms.info.get("energy", atoms.info.get("total_energy"))
        if e is None or not np.isfinite(float(e)):
            return False
        e_per = float(e) / max(len(atoms), 1)
        # REBO carbon ~ −7.4 eV/atom
        if e_per < -12.0 or e_per > -1.0:
            print(f"  sanity: E/atom={e_per:.3f} out of range", flush=True)
            return False
        z = np.asarray(atoms.get_positions())[:, 2]
        mid = float(np.median(z))
        sep = float(z[z >= mid].mean() - z[z < mid].mean())
        if not (2.8 <= sep <= 4.0):
            print(f"  sanity: layer sep={sep:.3f} Å out of range", flush=True)
            return False
        print(
            f"  classical sanity OK: E/atom={e_per:.4f} sep={sep:.4f} "
            f"fmax={fmax:.3e}",
            flush=True,
        )
        return True

    if not _traj_sane(classical_traj):
        print(
            f"Classical traj still unphysical or missing: {classical_traj}",
            file=sys.stderr,
        )
        return 1

    classical_group = EnsembleGroup(
        model_name=model_label,
        temperature_label="bestfit",
        twist_angle=float(args.twist_angle),
        directory=classical_dir,
        trajectory_paths=(classical_traj,),
    )
    print("Building classical plot data …", flush=True)
    classical_data = build_group_plot_data(
        classical_group,
        npoints=args.npoints,
        # Classical single-point relax may not hit 1e-4; keep if still sane.
        fmax_max=max(float(args.fmax_max), 1e-2),
    )
    if classical_data is None:
        print("Classical traj failed fmax gate / load.", file=sys.stderr)
        return 1
    classical_data = _apply_fake_std(classical_data, float(args.fake_std))

    out_dir = args.output_dir
    if out_dir is None:
        out_dir = pod_group.directory / "pod_vs_classical"
    written = write_comparison_plots(
        pod_data, classical_data, Path(out_dir), dpi=args.dpi,
        fake_std=float(args.fake_std),
    )
    print(f"\nWrote {len(written)} figure(s) under {out_dir}", flush=True)
    for w in written:
        print(f"  {w}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
