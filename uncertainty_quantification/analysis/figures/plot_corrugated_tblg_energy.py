#!/usr/bin/env python3
"""Plot DFT + POD-CV ensemble energy vs elastic-plate in-plane amplitude.

Reads the Quantum ESPRESSO runs ``carbon_config_corrugated_tblg_<i>`` under
``data/validation_data/tblg_corrugation``, indexed as::

    for A in linspace(0, 0.05, 10):          # in-plane
        for D in linspace(0, 0.03, 10):      # out-of-plane
            for theta in (21.78, 13.17):
                ...

DFT energies come from QE ``.scf.out``.  The POD overlay uses the within-SE
CV ensemble (:mod:`blg_model_builder.analysis.cv_ensemble`; one parameter
vector per selected architecture and fold).  For each out-of-plane ``D``,
``fill_between`` shows the ensemble min–max ``ΔE(A)``.  Ensemble energies are
cached in ``figures/corrugated_tblg/`` under the results directory.

Also writes range-normalized residual histograms per twist angle.  At each
configuration *i* with ensemble predictions ``y_pred_i[j]``::

    μ_i = mean_j(y_pred_i[j])
    s_i = |max_j(y_pred_i[j]) - min_j(y_pred_i[j])|
    z_pred_{i,j} = (y_pred_i[j] - μ_i) / s_i
    z_emp_i      = (y_data_i - μ_i) / s_i

All ``(A, D)`` points at a fixed twist are pooled into one predictive vs
empirical density histogram.

Example
-------
::

    python plot_corrugated_tblg_energy.py
    python plot_corrugated_tblg_energy.py --histograms-only
    python plot_corrugated_tblg_energy.py --force-recompute-pod
    python plot_corrugated_tblg_energy.py --skip-pod --absolute
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from ase import Atoms
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from blg_model_builder.analysis.cv_ensemble import (
    DEFAULT_CV_DIR,
    DEFAULT_CV_SUMMARY,
    evaluate_cv_ensemble_total_energies,
)
from blg_model_builder.paths import DATA_DIR, enter_results_dir

DEFAULT_DATA_DIR = DATA_DIR / "validation_data" / "tblg_corrugation"
DEFAULT_FIG_DIR = Path("figures") / "corrugated_tblg"
DEFAULT_POD_CACHE = DEFAULT_FIG_DIR / "pod_cv_ensemble_energies.npz"

EV_PER_RY = 13.605693122994
_TOTAL_E_RE = re.compile(r"!\s+total energy\s+=\s+([-\d.Ee+]+)\s+Ry")
_NAT_RE = re.compile(r"number of atoms/cell\s*=\s*(\d+)")
_NAT_IN_RE = re.compile(r"nat\s*=\s*(\d+)", re.I)
_CELL_RE = re.compile(
    r"CELL_PARAMETERS\s+\S+\s*((?:\s*[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s*){3})",
    re.I,
)
_POS_RE = re.compile(
    r"ATOMIC_POSITIONS\s+\S+\s*((?:\s*\S+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s*)+)",
    re.I,
)

THETA = np.array([21.78, 13.17], dtype=float)
INPLANE = np.linspace(0.0, 0.05, 10)
OUTOFPLANE = np.linspace(0.0, 0.03, 10)
N_CONFIGS = len(INPLANE) * len(OUTOFPLANE) * len(THETA)

CSFONT = {"fontname": "sans-serif", "size": 16}


def config_amplitudes(index: int) -> Tuple[float, float, float]:
    """Map flat config index → ``(theta, A_inplane, D_outofplane)``."""
    i_theta = index % 2
    i_out = (index // 2) % 10
    i_in = index // 20
    return float(THETA[i_theta]), float(INPLANE[i_in]), float(OUTOFPLANE[i_out])


def parse_energy_ev_per_atom(out_path: Path, in_path: Optional[Path] = None) -> Optional[float]:
    if not out_path.is_file():
        return None
    text = out_path.read_text(errors="ignore")
    hits = _TOTAL_E_RE.findall(text)
    if not hits:
        return None
    e_ry = float(hits[-1])
    nat_m = _NAT_RE.search(text)
    if nat_m is not None:
        nat = int(nat_m.group(1))
    elif in_path is not None and in_path.is_file():
        tin = in_path.read_text(errors="ignore")
        nat_in = _NAT_IN_RE.search(tin)
        if nat_in is None:
            return None
        nat = int(nat_in.group(1))
    else:
        return None
    if nat <= 0:
        return None
    return e_ry * EV_PER_RY / float(nat)


def read_qe_atoms(in_path: Path) -> Atoms:
    """Build an ASE ``Atoms`` object from a QE ``.scf.in`` (Å units)."""
    text = in_path.read_text(errors="ignore")
    cell_m = _CELL_RE.search(text)
    pos_m = _POS_RE.search(text)
    if cell_m is None or pos_m is None:
        raise ValueError(f"Could not parse cell/positions in {in_path}")
    cell = np.fromstring(cell_m.group(1), sep=" ").reshape(3, 3)
    symbols: List[str] = []
    positions: List[List[float]] = []
    for line in pos_m.group(1).strip().splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        symbols.append(parts[0])
        positions.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return Atoms(
        symbols=symbols,
        positions=np.asarray(positions, dtype=float),
        cell=cell,
        pbc=True,
    )


def load_dft_records(data_dir: Path) -> List[Dict[str, float]]:
    records: List[Dict[str, float]] = []
    missing = 0
    for idx in range(N_CONFIGS):
        name = f"carbon_config_corrugated_tblg_{idx}"
        d = data_dir / name
        out_path = d / f"{name}.scf.out"
        in_path = d / f"{name}.scf.in"
        e = parse_energy_ev_per_atom(out_path, in_path)
        theta, A, D = config_amplitudes(idx)
        if e is None:
            missing += 1
            continue
        records.append(
            {
                "index": float(idx),
                "theta": theta,
                "A": A,
                "D": D,
                "energy_eV_per_atom": e,
            }
        )
    if missing:
        print(f"Warning: missing/failed SCF energy for {missing} configs", flush=True)
    return records


def load_config_atoms(data_dir: Path) -> Tuple[List[int], List[Atoms]]:
    """Return ``(config_indices, atoms)`` for every readable corrugated config."""
    indices: List[int] = []
    atoms_list: List[Atoms] = []
    for idx in range(N_CONFIGS):
        name = f"carbon_config_corrugated_tblg_{idx}"
        in_path = data_dir / name / f"{name}.scf.in"
        if not in_path.is_file():
            continue
        try:
            atoms = read_qe_atoms(in_path)
        except Exception as exc:
            print(f"  skip atoms {name}: {type(exc).__name__}: {exc}", flush=True)
            continue
        indices.append(idx)
        atoms_list.append(atoms)
    if not atoms_list:
        raise RuntimeError(f"No corrugated TBLG structures found under {data_dir}")
    return indices, atoms_list


def compute_pod_ensemble_energies(
    data_dir: Path,
    *,
    cv_dir: Path,
    cv_summary: Path,
) -> np.ndarray:
    """Return ``E[n_members, N_CONFIGS]`` in eV/atom for the within-SE CV ensemble."""
    indices, atoms_list = load_config_atoms(data_dir)
    energy, _used = evaluate_cv_ensemble_total_energies(
        atoms_list, cv_dir=cv_dir, cv_summary=cv_summary,
    )
    n_atoms = np.array([len(a) for a in atoms_list], dtype=float)
    E = np.full((energy.shape[1], N_CONFIGS), np.nan, dtype=float)
    E[:, indices] = energy.T / n_atoms[None, :]
    return E


def load_or_compute_pod_energies(
    data_dir: Path,
    cache_path: Path,
    *,
    force: bool,
    cv_dir: Path,
    cv_summary: Path,
) -> np.ndarray:
    if cache_path.is_file() and not force:
        z = np.load(cache_path)
        E = np.asarray(z["energy_eV_per_atom"], dtype=float)
        print(f"Loaded POD ensemble cache {cache_path}  shape={E.shape}", flush=True)
        return E

    E = compute_pod_ensemble_energies(data_dir, cv_dir=cv_dir, cv_summary=cv_summary)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    meta_arr = np.asarray(
        [(idx, *config_amplitudes(idx)) for idx in range(N_CONFIGS)], dtype=float,
    )
    np.savez_compressed(
        cache_path,
        energy_eV_per_atom=E,
        config_meta=meta_arr,  # columns: index, theta, A, D
        inplane=INPLANE,
        outofplane=OUTOFPLANE,
        theta=THETA,
    )
    print(f"Wrote POD ensemble cache {cache_path}  shape={E.shape}", flush=True)
    return E


def relative_energy_matrix(
    E: np.ndarray,
    theta: float,
    *,
    indices: np.ndarray,
    A: np.ndarray,
    D: np.ndarray,
) -> np.ndarray:
    """Per-member ΔE relative to that member's A=D=0 energy at ``theta``."""
    ref_local = np.where(np.isclose(A, 0.0) & np.isclose(D, 0.0))[0]
    if ref_local.size == 0:
        raise RuntimeError(f"Missing A=0,D=0 reference configs for theta={theta}")
    ref_cfg = int(indices[int(ref_local[0])])
    E_ref = E[:, ref_cfg][:, None]
    return E[:, indices.astype(int)] - E_ref


def range_normalized_residual_samples(
    y_data: np.ndarray,
    Y_pred: np.ndarray,
    eps: float = 1e-15,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Pool range-normalized predictive and empirical residuals.

    Parameters
    ----------
    y_data :
        Reference values, shape ``(n_obs,)``.
    Y_pred :
        Ensemble predictions, shape ``(n_ensemble, n_obs)``.

    Returns
    -------
    z_pred, z_emp, n_excluded
        Flattened predictive samples, per-point empirical residuals, and the
        number of observations dropped for vanishing ensemble range.
    """
    y_data = np.asarray(y_data, dtype=float).ravel()
    Y_pred = np.asarray(Y_pred, dtype=float)
    if Y_pred.ndim != 2:
        raise ValueError("Y_pred must be 2D (n_ensemble, n_obs)")
    if Y_pred.shape[1] != y_data.size:
        raise ValueError(
            f"Y_pred width {Y_pred.shape[1]} != y_data length {y_data.size}"
        )
    mu = np.mean(Y_pred, axis=0)
    span = np.abs(np.max(Y_pred, axis=0) - np.min(Y_pred, axis=0))
    valid = np.isfinite(y_data) & np.isfinite(mu) & np.isfinite(span) & (span > eps)
    n_excluded = int(y_data.size - np.count_nonzero(valid))
    if not np.any(valid):
        raise ValueError("No observations with finite non-zero ensemble range")
    scale = span[valid]
    z_emp = (y_data[valid] - mu[valid]) / scale
    z_pred = (Y_pred[:, valid] - mu[valid]) / scale
    return z_pred.ravel(), z_emp, n_excluded


def plot_range_normalized_histograms(
    records: List[Dict[str, float]],
    theta: float,
    pod_E: np.ndarray,
    fig_dir: Path,
    *,
    relative: bool = True,
    n_bins: int = 40,
    dpi: int = 150,
) -> Path:
    """Predictive vs empirical histogram for one twist (all A, D pooled)."""
    subset = [r for r in records if np.isclose(r["theta"], theta, atol=1e-6)]
    if not subset:
        raise RuntimeError(f"No DFT records for theta={theta}")

    indices = np.array([int(r["index"]) for r in subset], dtype=int)
    A = np.array([r["A"] for r in subset], dtype=float)
    D = np.array([r["D"] for r in subset], dtype=float)
    y_abs = np.array([r["energy_eV_per_atom"] for r in subset], dtype=float)
    Y_abs = np.asarray(pod_E[:, indices], dtype=float)

    if relative:
        y = relative_dft_energy(y_abs, A, D, theta)
        Y = relative_energy_matrix(pod_E, theta, indices=indices, A=A, D=D)
        xlabel = (
            r"$(y - \mu_i)/|\max y^{\mathrm{pred}}_i - \min y^{\mathrm{pred}}_i|$"
            "\n"
            r"($y=\Delta E$ eV/atom)"
        )
        tag = "dE"
    else:
        y = y_abs
        Y = Y_abs
        xlabel = (
            r"$(y - \mu_i)/|\max y^{\mathrm{pred}}_i - \min y^{\mathrm{pred}}_i|$"
            "\n"
            r"($y=E$ eV/atom)"
        )
        tag = "E"

    z_pred, z_emp, n_excl = range_normalized_residual_samples(y, Y)
    z_pred_f = z_pred[np.isfinite(z_pred)]
    z_emp_f = z_emp[np.isfinite(z_emp)]
    print(
        f"  theta={theta:.2f}° hist: n_obs={len(subset)}  excluded={n_excl}  "
        f"n_pred={z_pred_f.size}  n_emp={z_emp_f.size}",
        flush=True,
    )

    z_all = np.concatenate([z_pred_f, z_emp_f])
    lo = float(np.min(z_all))
    hi = float(np.max(z_all))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = -0.5, 0.5

    # Probe density, then keep the largest contiguous dens>0.01 window.
    bins_probe = np.linspace(lo, hi, 201)
    dens_pred, _ = np.histogram(z_pred_f, bins=bins_probe, density=True)
    dens_emp, _ = np.histogram(z_emp_f, bins=bins_probe, density=True)
    dens_max = np.maximum(dens_pred, dens_emp)
    above = dens_max > 0.01
    keep = np.flatnonzero(above)
    if keep.size:
        splits = np.flatnonzero(np.diff(keep) > 1) + 1
        runs = np.split(keep, splits)
        keep = max(runs, key=len)
        x_lo = float(bins_probe[int(keep[0])])
        x_hi = float(bins_probe[int(keep[-1]) + 1])
        if x_hi <= x_lo:
            x_lo, x_hi = lo, hi
    else:
        x_lo, x_hi = lo, hi

    bins_view = np.linspace(x_lo, x_hi, int(n_bins) + 1)
    widths = np.diff(bins_view)
    centers = 0.5 * (bins_view[:-1] + bins_view[1:])
    counts_pred, _ = np.histogram(z_pred_f, bins=bins_view)
    counts_emp, _ = np.histogram(z_emp_f, bins=bins_view)
    dens_pred_v = counts_pred / max(z_pred_f.size, 1) / widths
    dens_emp_v = counts_emp / max(z_emp_f.size, 1) / widths

    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    ax.bar(
        centers,
        dens_pred_v,
        width=widths,
        align="center",
        alpha=0.45,
        color="C0",
        label="predictive",
        zorder=2,
    )
    ax.bar(
        centers,
        dens_emp_v,
        width=widths,
        align="center",
        alpha=0.45,
        color="C1",
        label="empirical",
        zorder=3,
    )
    ax.set_xlim(x_lo, x_hi)
    ax.set_xlabel(xlabel, fontdict=CSFONT)
    ax.set_ylabel("density", fontdict=CSFONT)
    ax.set_title(rf"$\theta = {theta:.2f}^\circ$", fontdict=CSFONT)
    ax.tick_params(labelsize=CSFONT["size"] - 2)
    ax.legend(prop={"family": CSFONT["fontname"], "size": CSFONT["size"] - 2})
    ax.grid(True, alpha=0.25, zorder=0)
    fig.tight_layout()

    fig_dir.mkdir(parents=True, exist_ok=True)
    theta_tag = f"{theta:.2f}".replace(".", "p")
    out = fig_dir / (
        f"corrugated_tblg_range_norm_hist_theta{theta_tag}_{tag}.png"
    )
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}", flush=True)
    return out


def relative_dft_energy(
    E: np.ndarray,
    A: np.ndarray,
    D: np.ndarray,
    theta: float,
) -> np.ndarray:
    """DFT ΔE relative to A=D=0 at ``theta``."""
    ref = np.isclose(A, 0.0) & np.isclose(D, 0.0)
    if not np.any(ref):
        raise RuntimeError(f"Missing DFT A=0,D=0 reference for theta={theta}")
    return np.asarray(E, dtype=float) - float(E[ref][0])


def plot_energy_vs_inplane(
    records: List[Dict[str, float]],
    theta: float,
    fig_dir: Path,
    *,
    pod_E: Optional[np.ndarray] = None,
    relative: bool = True,
    dpi: int = 150,
) -> Path:
    subset = [r for r in records if np.isclose(r["theta"], theta, atol=1e-6)]
    if not subset:
        raise RuntimeError(f"No records for theta={theta}")

    A = np.array([r["A"] for r in subset], dtype=float)
    D = np.array([r["D"] for r in subset], dtype=float)
    E = np.array([r["energy_eV_per_atom"] for r in subset], dtype=float)
    indices = np.array([int(r["index"]) for r in subset], dtype=int)

    if relative:
        ref_mask = np.isclose(A, 0.0) & np.isclose(D, 0.0)
        if not np.any(ref_mask):
            raise RuntimeError(f"Missing A=0,D=0 reference for theta={theta}")
        E0 = float(E[ref_mask][0])
        y = E - E0
        ylabel = r"$\Delta E$ (eV/atom)"
        tag = "dE"
    else:
        y = E
        ylabel = r"$E$ (eV/atom)"
        tag = "E"

    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    norm = Normalize(vmin=float(OUTOFPLANE.min()), vmax=float(OUTOFPLANE.max()))
    cmap = plt.get_cmap("viridis")

    # POD CV ensemble min/max bands (per out-of-plane amplitude).
    if pod_E is not None:
        if relative:
            pod_y = relative_energy_matrix(pod_E, theta, indices=indices, A=A, D=D)
        else:
            pod_y = pod_E[:, indices]
        labeled = False
        for d_val in OUTOFPLANE:
            m = np.isclose(D, d_val)
            if not np.any(m):
                continue
            order = np.argsort(A[m])
            A_d = A[m][order]
            Y_d = pod_y[:, np.where(m)[0][order]]
            finite = np.isfinite(Y_d)
            if not np.any(finite):
                continue
            y_min = np.nanmin(Y_d, axis=0)
            y_max = np.nanmax(Y_d, axis=0)
            color = cmap(norm(float(d_val)))
            ax.fill_between(
                A_d,
                y_min,
                y_max,
                color=color,
                alpha=0.28,
                linewidth=0.0,
                zorder=1,
                label="POD CV ensemble (min–max)" if not labeled else None,
            )
            labeled = True

    ax.scatter(
        A,
        y,
        c=D,
        cmap=cmap,
        norm=norm,
        s=55,
        edgecolors="k",
        linewidths=0.4,
        zorder=3,
        label="DFT",
    )

    for d_val in OUTOFPLANE:
        m = np.isclose(D, d_val)
        if not np.any(m):
            continue
        order = np.argsort(A[m])
        ax.plot(
            A[m][order],
            y[m][order],
            "-",
            color=cmap(norm(float(d_val))),
            lw=1.4,
            alpha=0.9,
            zorder=2,
        )

    cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=0.02)
    cbar.set_label(r"out-of-plane amplitude $D_1$ (Å)", fontdict=CSFONT)
    cbar.ax.tick_params(labelsize=CSFONT["size"] - 2)

    ax.set_xlabel(r"in-plane amplitude $A_1$ (Å)", fontdict=CSFONT)
    ax.set_ylabel(ylabel, fontdict=CSFONT)
    ax.set_title(rf"$\theta = {theta:.2f}^\circ$", fontdict=CSFONT)
    ax.tick_params(labelsize=CSFONT["size"] - 2)
    ax.grid(True, alpha=0.3)

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="k",
            markerfacecolor="0.6",
            markersize=7,
            linestyle="-",
            lw=1.4,
            label="DFT",
        ),
    ]
    if pod_E is not None:
        legend_handles.append(
            Patch(
                facecolor="0.45",
                edgecolor="none",
                alpha=0.35,
                label="POD CV ensemble (min–max)",
            )
        )
    ax.legend(handles=legend_handles, fontsize=CSFONT["size"] - 4, loc="best")
    fig.tight_layout()

    fig_dir.mkdir(parents=True, exist_ok=True)
    theta_tag = f"{theta:.2f}".replace(".", "p")
    suffix = "dft_pod" if pod_E is not None else "dft"
    out = fig_dir / f"corrugated_tblg_energy_vs_A_theta{theta_tag}_{tag}_{suffix}.png"
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}", flush=True)
    return out


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(
        description="Plot DFT + POD-CV ensemble energy of corrugated TBLG vs in-plane amplitude.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument(
        "--fig-dir", type=Path, default=DEFAULT_FIG_DIR,
        help="Output directory, relative to the results directory.",
    )
    p.add_argument("--pod-cache", type=Path, default=DEFAULT_POD_CACHE)
    p.add_argument("--cv-dir", type=Path, default=DEFAULT_CV_DIR)
    p.add_argument("--cv-summary", type=Path, default=DEFAULT_CV_SUMMARY)
    p.add_argument(
        "--force-recompute-pod",
        action="store_true",
        help="Ignore POD energy cache and re-evaluate the CV ensemble.",
    )
    p.add_argument(
        "--skip-pod",
        action="store_true",
        help="Plot DFT only (no POD ensemble overlay or residual histograms).",
    )
    p.add_argument(
        "--absolute",
        action="store_true",
        help="Plot absolute eV/atom instead of ΔE relative to A=D=0.",
    )
    p.add_argument(
        "--histograms-only",
        action="store_true",
        help="Only write range-normalized residual histograms (skip energy curves).",
    )
    p.add_argument(
        "--no-histograms",
        action="store_true",
        help="Skip range-normalized residual histograms.",
    )
    p.add_argument(
        "--hist-bins",
        type=int,
        default=40,
        help="Number of bins for residual histograms (default: 40).",
    )
    args = p.parse_args(argv)
    if args.histograms_only and args.skip_pod:
        p.error("--histograms-only requires the POD ensemble (omit --skip-pod)")

    data_dir = args.data_dir.resolve()
    enter_results_dir()
    records = load_dft_records(data_dir)
    print(f"Loaded {len(records)} / {N_CONFIGS} corrugated TBLG DFT energies", flush=True)
    if not records:
        print(f"No energies found under {data_dir}", file=sys.stderr)
        return 1

    want_hist = not args.no_histograms and not args.skip_pod
    want_curves = not args.histograms_only

    pod_E = None
    if not args.skip_pod:
        pod_E = load_or_compute_pod_energies(
            data_dir,
            args.pod_cache,
            force=bool(args.force_recompute_pod),
            cv_dir=args.cv_dir,
            cv_summary=args.cv_summary,
        )

    relative = not args.absolute
    if want_curves:
        for theta in THETA:
            plot_energy_vs_inplane(
                records,
                float(theta),
                args.fig_dir,
                pod_E=pod_E,
                relative=relative,
            )

    if want_hist and pod_E is not None:
        for theta in THETA:
            plot_range_normalized_histograms(
                records,
                float(theta),
                pod_E,
                args.fig_dir,
                relative=relative,
                n_bins=int(args.hist_bins),
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
