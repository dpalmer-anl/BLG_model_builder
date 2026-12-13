#!/usr/bin/env python3
"""
Relax TBLG with fitted REBO+KC and plot in-plane elastic Fourier modes vs twist.

Uses ``best_fit_params/REBO_best_fit_params_estimate.npz`` for the REBO C–C
scalars and ``Kolmogorov_Crespi_best_fit_params_estimate.npz`` for KC, then
relaxes flat TBLG cells at each twist in::

    [0.6616, 0.7351, 0.83, 0.88, 0.93, 0.99, 1.05, 1.08, 1.12, 1.16, 1.2, 1.47]

In-plane Fourier coefficients ``A₁…A₆`` are plotted vs initial twist angle
in the same style as ``plot_tblg_structure_v_twist_angle.py``, with TEM
diffraction PLD overlaid on ``A₁``.

Run from ``uncertainty_quantification``::

    conda run -n blg_uq python visualizations/plot_rebo_kc_inplane_fourier_vs_twist.py
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import numpy as np
from ase.io import read

HERE = Path(__file__).resolve().parent
UQ_DIR = HERE.parent
REPO_ROOT = UQ_DIR.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(UQ_DIR))

from elastic_plate_basis import top_layer_elastic_coeffs  # noqa: E402
from plot_tblg_structure_v_twist_angle import (  # noqa: E402
    DEFAULT_TEM_PLD_XLSX,
    AngleStats,
    _plot_elastic_group_vs_twist,
    load_tem_pld_A1_data,
)
from rebo_kc_relax import relax_rebo_kc  # noqa: E402
from run_uq_propagation_relaxation import build_tblg_atoms  # noqa: E402

DEFAULT_TWISTS = np.array(
    [0.6616, 0.7351, 0.83, 0.88, 0.93, 0.99, 1.05, 1.08, 1.12, 1.16, 1.2, 1.47]
)
MODEL_TAG = "REBO+Kolmogorov_Crespi_estimate"
REBO_EST = UQ_DIR / "best_fit_params" / "REBO_best_fit_params_estimate.npz"
KC_EST = UQ_DIR / "best_fit_params" / "Kolmogorov_Crespi_best_fit_params_estimate.npz"
DEFAULT_OUT_ROOT = UQ_DIR / "trajectories" / "relaxation" / MODEL_TAG / "Tbest"
DEFAULT_POT_DIR = DEFAULT_OUT_ROOT / "potentials"
REBO_TEMPLATE = UQ_DIR / "potentials" / "rebo_kc" / "CH.rebo"
REBO_FIT_KEYS = (
    "Q_CC",
    "alpha_CC",
    "A_CC",
    "BIJc_CC1",
    "BIJc_CC2",
    "Beta_CC1",
    "Beta_CC2",
)
N_ELASTIC = 12
INPLANE_GROUP_SPECS = (
    ("elastic_basis_A123_vs_twist_angle", (1, 2, 3), r"$A_{1,2,3}$ (Å)"),
    ("elastic_basis_A456_vs_twist_angle", (4, 5, 6), r"$A_{4,5,6}$ (Å)"),
)


def _write_rebo_file_local(path: Path, params, template_path: Path) -> None:
    """Write CH.rebo with updated C–C fit scalars (no lammps_interface import)."""
    p = list(np.asarray(params, dtype=float).ravel()[:7])
    if len(p) != 7:
        raise ValueError(f"Expected 7 REBO params, got {len(p)}")
    lines = Path(template_path).read_text(encoding="utf-8", errors="replace").splitlines(True)
    indices = {}
    for i, line in enumerate(lines):
        for key in REBO_FIT_KEYS:
            if key in indices:
                continue
            if key in line:
                indices[key] = i
                break
        if len(indices) == len(REBO_FIT_KEYS):
            break
    missing = [k for k in REBO_FIT_KEYS if k not in indices]
    if missing:
        raise ValueError(f"REBO template missing keys: {missing}")
    for key, val in zip(REBO_FIT_KEYS, p):
        lines[indices[key]] = f"{float(val):.15g}".ljust(28) + key + "\n"
    Path(path).write_text("".join(lines), encoding="utf-8")


def _write_kc_file_local(path: Path, params, *, cutoff: float = 10.0) -> None:
    """Write a KC Full one-line potential file."""
    p = list(np.asarray(params, dtype=float).ravel()[:8])
    if len(p) != 8:
        raise ValueError(f"Expected 8 KC params, got {len(p)}")
    p.append(1.0)  # taper scale S
    vals = " ".join(f"{v:.15g}" for v in p + [float(cutoff)])
    Path(path).write_text(
        "# KC Full potential parameters (auto-generated)\n\n"
        f"C C {vals}\n",
        encoding="utf-8",
    )


@dataclass
class TwistResult:
    theta: float
    traj_path: Path
    coeffs: np.ndarray  # A1..A12


def prepare_potential_files(
    *,
    out_dir: Path,
    rebo_npz: Path = REBO_EST,
    kc_npz: Path = KC_EST,
    kc_cutoff: float = 10.0,
) -> Tuple[Path, Path]:
    """Write CH.rebo / kc.KC from estimate npz files; return their paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rebo_path = out_dir / "CH.rebo"
    kc_path = out_dir / "kc.KC"

    rebo_data = np.load(rebo_npz)
    rebo_params = np.asarray(rebo_data["params"][:7], dtype=float)
    _write_rebo_file_local(rebo_path, rebo_params, REBO_TEMPLATE)
    print(
        f"Wrote REBO potential {rebo_path} from {rebo_npz.name} "
        f"(n={rebo_params.size})",
        flush=True,
    )

    kc_data = np.load(kc_npz)
    kc_params = np.asarray(kc_data["params"][:8], dtype=float)
    _write_kc_file_local(kc_path, kc_params, cutoff=float(kc_cutoff))
    print(
        f"Wrote KC potential {kc_path} from {kc_npz.name} "
        f"(n={kc_params.size})",
        flush=True,
    )
    return rebo_path, kc_path


def traj_path_for_theta(out_root: Path, theta: float) -> Path:
    return (
        Path(out_root)
        / f"theta{float(theta):g}deg"
        / f"{MODEL_TAG}_theta{float(theta):g}deg_relaxed.traj"
    )


def ensure_relaxed(
    theta: float,
    *,
    out_root: Path,
    rebo_file: Path,
    kc_file: Path,
    ftol: float = 1e-4,
    maxiter: int = 20_000,
    force: bool = False,
) -> Path:
    """Build flat TBLG, relax with REBO+KC, return traj path (2 frames)."""
    path = traj_path_for_theta(out_root, theta)
    if path.is_file() and not force:
        print(f"  θ={theta:g}°  using existing {path}", flush=True)
        return path

    print(f"  θ={theta:g}°  building flat TBLG …", flush=True)
    atoms = build_tblg_atoms(float(theta), sep=3.35)
    log_path = path.with_suffix(".log")
    print(f"  θ={theta:g}°  relaxing REBO+KC → {path}", flush=True)
    relax_rebo_kc(
        atoms,
        traj_path=path,
        rebo_file=rebo_file,
        kc_file=kc_file,
        etol=0.0,
        ftol=float(ftol),
        maxiter=int(maxiter),
        maxeval=int(maxiter),
        log_path=log_path,
    )
    return path


def elastic_coeffs_from_traj(traj_path: Path) -> np.ndarray:
    """Return top-layer ``A₁…A₁₂`` (Å) from a two-frame relaxation traj."""
    frames = read(str(traj_path), index=":")
    if len(frames) < 2:
        raise ValueError(f"Need ≥2 frames in {traj_path}, got {len(frames)}")
    initial, relaxed = frames[0], frames[-1]
    coeffs = np.asarray(
        top_layer_elastic_coeffs(initial, relaxed, num_mode=3),
        dtype=float,
    )
    if coeffs.size != N_ELASTIC:
        raise ValueError(
            f"Expected {N_ELASTIC} elastic coeffs, got {coeffs.size} from {traj_path}"
        )
    return coeffs


def twist_result_to_angle_stats(results: Sequence[TwistResult]) -> List[AngleStats]:
    """Pack single-structure coeffs into AngleStats (std = 0)."""
    out: List[AngleStats] = []
    for r in results:
        st = AngleStats(theta=float(r.theta))
        st.elastic_mean = np.asarray(r.coeffs, dtype=float).copy()
        st.elastic_std = np.zeros_like(st.elastic_mean)
        st.elastic_n = 1
        out.append(st)
    return out


def write_inplane_elastic_figures(
    stats_list: List[AngleStats],
    out_dir: Path,
    *,
    dpi: int = 150,
    tem_pld_points=None,
) -> None:
    """Write only the in-plane ``A₁…A₆`` figures (TEM on A123)."""
    for stem, coeff_indices, ylabel in INPLANE_GROUP_SPECS:
        _plot_elastic_group_vs_twist(
            stats_list,
            coeff_indices,
            ylabel=ylabel,
            out_path=out_dir / f"{stem}.png",
            dpi=dpi,
            tem_pld_points=(
                tem_pld_points if coeff_indices == (1, 2, 3) else None
            ),
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--twists",
        type=float,
        nargs="+",
        default=list(DEFAULT_TWISTS),
        help="Twist angles in degrees (default: 0.66…1.47 grid).",
    )
    p.add_argument("--rebo-npz", type=Path, default=REBO_EST)
    p.add_argument("--kc-npz", type=Path, default=KC_EST)
    p.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    p.add_argument("--pot-dir", type=Path, default=DEFAULT_POT_DIR)
    p.add_argument("--ftol", type=float, default=1e-4)
    p.add_argument("--maxiter", type=int, default=20_000)
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument(
        "--force-relax",
        action="store_true",
        help="Re-relax even when traj files already exist.",
    )
    p.add_argument(
        "--skip-relax",
        action="store_true",
        help="Only plot from existing trajs (fail if missing).",
    )
    p.add_argument("--tem-pld-xlsx", type=Path, default=DEFAULT_TEM_PLD_XLSX)
    p.add_argument("--no-tem-pld", action="store_true")
    args = p.parse_args(argv)

    os.chdir(UQ_DIR)
    out_root = Path(args.out_root)
    if not out_root.is_absolute():
        out_root = UQ_DIR / out_root
    pot_dir = Path(args.pot_dir)
    if not pot_dir.is_absolute():
        pot_dir = UQ_DIR / pot_dir

    rebo_file, kc_file = prepare_potential_files(
        out_dir=pot_dir,
        rebo_npz=Path(args.rebo_npz),
        kc_npz=Path(args.kc_npz),
    )

    twists = [float(t) for t in args.twists]
    results: List[TwistResult] = []
    for theta in twists:
        if args.skip_relax:
            path = traj_path_for_theta(out_root, theta)
            if not path.is_file():
                raise FileNotFoundError(path)
        else:
            path = ensure_relaxed(
                theta,
                out_root=out_root,
                rebo_file=rebo_file,
                kc_file=kc_file,
                ftol=float(args.ftol),
                maxiter=int(args.maxiter),
                force=bool(args.force_relax),
            )
        coeffs = elastic_coeffs_from_traj(path)
        print(
            f"  θ={theta:g}°  A1={coeffs[0]:.4f}  A2={coeffs[1]:.4f}  "
            f"A3={coeffs[2]:.4f} Å",
            flush=True,
        )
        results.append(TwistResult(theta=theta, traj_path=path, coeffs=coeffs))

    stats = twist_result_to_angle_stats(results)
    fig_dir = out_root
    fig_dir.mkdir(parents=True, exist_ok=True)

    tem_points = None
    if not args.no_tem_pld:
        tem_path = Path(args.tem_pld_xlsx)
        if not tem_path.is_absolute():
            tem_path = REPO_ROOT / tem_path
        tem_points = load_tem_pld_A1_data(tem_path)
        if tem_points:
            print(
                f"Loaded {len(tem_points)} TEM PLD A₁ point(s) from {tem_path}",
                flush=True,
            )

    write_inplane_elastic_figures(
        stats,
        fig_dir,
        dpi=int(args.dpi),
        tem_pld_points=tem_points,
    )
    # Also dump numeric table for reference.
    table = fig_dir / "inplane_elastic_coeffs_vs_twist.csv"
    with open(table, "w", encoding="utf-8") as fh:
        hdr = ["theta_deg"] + [f"A{i}" for i in range(1, 7)]
        fh.write(",".join(hdr) + "\n")
        for r in results:
            row = [f"{r.theta:.6g}"] + [f"{r.coeffs[i - 1]:.8g}" for i in range(1, 7)]
            fh.write(",".join(row) + "\n")
    print(f"Wrote {table}", flush=True)
    print("Done.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
