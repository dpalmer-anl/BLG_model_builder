#!/usr/bin/env python3
"""
plot_arpes_tblg_band_gap.py
===========================
Compare TBLG ARPES-derived p1–p2 band gaps (from UQ band NPZs) to experiment.

Reads ``bands/arpes_band_gap/**/sample*.npz`` written by
``run_uq_propagation_bands.py --arpes-ky-path`` and experimental gaps from
``data/arpes_data_tblg_band_gap_Evolution_of_the_flat_band.csv``.

ARPES intensity (constant matrix-element / orbital-phase form)::

    I(p, E) ∝ ∑_n W^n(p_z) δ(E − E_nk)
    W^n(p_z) = |∑_i c_ni(k) exp(−i p_z z_i)|²

with ``k∥ = p∥`` (first moiré BZ, ``G = 0``).  NPZs from
``run_uq_propagation_bands.py --arpes-ky-path`` store precomputed
``arpes_weights[ik, n] = W^n(p_z)`` at ``arpes_pz`` (default 5.0 Å⁻¹), so
plotting never loads full eigenvectors.  Legacy NPZs that still contain
``evecs`` (+ optional ``positions``) are supported as a fallback.

``exp(−i p_z z_i)`` is the layer-interference factor ``B_l`` of Eq. (1) of
Li et al., Nat. Mater. 23, 1070 (2024).  Experiment: hν = 95–100 eV →
``p_z ≈ 5.0–5.1 Å⁻¹``.

Assumptions
-----------
1. In-plane photoelectron momentum **p∥** is identified with the crystal
   momentum **k∥** used in the TB diagonalization (direct transition).
2. One orbital per carbon site.  Polarization / form factors neglected
   beyond the coherent site sum (already folded into ``arpes_weights``).
3. ``W^n`` is formed in ``run_uq_propagation_bands.py`` from the relaxed
   geometry; plotting only reads ``arpes_weights`` (or rebuilds from
   legacy ``evecs``).
4. The energy δ-function is replaced by a normalized Gaussian of width
   ``--broadening`` (eV).
5. Eigenvalues in the NPZ are already relative to E_F.
6. Default probe is ``(0, 1.6, 0)`` Å⁻¹ (midpoint of cut V).  **p1** / **p2**
   are Gaussians fit to the two strongest peaks in ``I(E)`` there;
   gap = ``|μ_p2 − μ_p1|`` (eV).
7. Intensity maps use the ensemble-mean ``I(s, E)`` along the saved cut.
8. Per-θ diagnostics under each ``theta*deg/``; gap-vs-twist summary in the
   parent config directory after all θ are processed.  Gap-vs-twist also
   reports a twist-interpolated z-score
   ``z = |μ_model − μ_expt| / √(σ_model² + σ_expt²)`` at each in-range
   experimental θ and ⟨z⟩ over those points (saved in the summary NPZ).

Memory
------
Each NPZ is streamed one sample at a time.  Preferred payload is
``evals`` + ``arpes_weights`` (float64, shape ``(nk, nb)``).  Legacy
``evecs`` fallback still uses ``--evec-dtype`` (default ``complex64``).

Examples
--------
::

    python visualizations/plot_arpes_tblg_band_gap.py --theta 9.43
    python visualizations/plot_arpes_tblg_band_gap.py --bands-dir bands/arpes_band_gap
"""
from __future__ import annotations

import argparse
import csv
import gc
import glob
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

CSFONT = {"fontname": "sans-serif", "size": 20}
# Slightly smaller fonts for twist-summary plots (match plot_tblg_bands.py).
SUMMARY_CSFONT = {"fontname": "sans-serif", "size": 14}
LEGEND_FONTSIZE = 10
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

HERE = Path(__file__).resolve().parent
UQ_ROOT = HERE.parent
REPO_ROOT = UQ_ROOT.parent

from zscore_vs_experiment import (  # noqa: E402
    asymmetric_sigma,
    compute_zscores,
    print_zscore_report,
    zscore_arrays,
)

DEFAULT_BANDS_DIR = UQ_ROOT / "bands" / "arpes_band_gap"
DEFAULT_TRAJ_DIR = UQ_ROOT / "trajectories" / "relaxation"
DEFAULT_EXP_CSV = (
    REPO_ROOT / "data" / "arpes_data_tblg_band_gap_Evolution_of_the_flat_band.csv"
)
DEFAULT_A_GRAPHENE = 2.46  # Å
_K_FRAC = np.array([1.0 / 3.0, 2.0 / 3.0, 0.0], dtype=float)
_KP_FRAC = np.array([2.0 / 3.0, 1.0 / 3.0, 0.0], dtype=float)

# Match plot_tblg_structure_v_twist_angle.py legend / color convention.
MODEL_COLOR = "tab:blue"
EXP_COLOR = "black"
MU_PRED_LABEL = r"$\mu_{\mathrm{pred}}$"
SIGMA_LABEL = r"$\sigma$"
EXPERIMENT_LABEL = "experiment"

# Intensity-map energy window (eV)
INTENSITY_YLIM = (-1.25, 0.25)


def _graphene_mid_KK(a: float = DEFAULT_A_GRAPHENE) -> np.ndarray:
    """Cartesian mid(K, K′) for graphene cell matching the band workflow.

    .. warning::
       For the relaxed (m,n)=(11,12) θ=2.88° supercell this point folds onto
       moiré Γ, not a Dirac point.  The p1/p2 probe is the midpoint of the
       ``kx = 0``, ``ky = 1.5 → 1.7 Å⁻¹`` cut instead (see
       ``run_uq_propagation_bands._ky_line_path_cart``).
    """
    cell = np.array(
        [
            [a, 0.0, 0.0],
            [a / 2.0, a * np.sqrt(3.0) / 2.0, 0.0],
            [0.0, 0.0, 20.0],
        ],
        dtype=float,
    )
    a1, a2, a3 = cell[0], cell[1], cell[2]
    vol = float(np.dot(a1, np.cross(a2, a3)))
    b1 = 2 * np.pi * np.cross(a2, a3) / vol
    b2 = 2 * np.pi * np.cross(a3, a1) / vol
    b3 = 2 * np.pi * np.cross(a1, a2) / vol
    recip = np.vstack([b1, b2, b3])
    K = _K_FRAC @ recip
    Kp = _KP_FRAC @ recip
    return 0.5 * (K + Kp)


DEFAULT_PROBE_K = np.array([0.0, 1.6, 0.0], dtype=float)
DEFAULT_BROADENING = 0.025  # eV Gaussian σ
DEFAULT_E_GRID_N = 401
DEFAULT_EVEC_DTYPE = "complex64"
# Out-of-plane photoelectron momentum k⊥ (Å⁻¹).  hν = 95 eV → 5.0 Å⁻¹ in
# Li et al., Nat. Mater. 23, 1070 (2024); p_z = 0 extinguishes the p1 band.
DEFAULT_ARPES_PZ = 5.0


def path_coordinate(kvec: np.ndarray, *, center: Optional[np.ndarray] = None) -> np.ndarray:
    """Signed distance along the k-path (Å⁻¹), zero at *center* or path midpoint."""
    kxy = np.asarray(kvec, dtype=float)[:, :2]
    dk = np.linalg.norm(np.diff(kxy, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(dk)])
    if center is None:
        s0 = 0.5 * (s[0] + s[-1])
    else:
        c = np.asarray(center, dtype=float).reshape(-1)[:2]
        s0 = float(s[int(np.argmin(np.linalg.norm(kxy - c[None, :], axis=1)))])
    return s - s0


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ArpesPathLabels:
    """Labels parsed from the NPZ path (no heavy arrays)."""
    path: Path
    model_name: str
    t_label: str
    tb_label: str
    twist_angle: float
    sample_index: int


@dataclass
class ExpGapPoint:
    theta: float
    gap_eV: float
    err_hi_eV: float
    err_lo_eV: float


# ---------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------

def _safe_part(s: str) -> str:
    return re.sub(r"[^\w.\-+]+", "_", str(s))


def load_experimental_gaps(path: Path) -> list[ExpGapPoint]:
    """Load experimental band gaps; CSV values are meV, stored as eV."""
    if not path.is_file():
        raise FileNotFoundError(path)
    points: list[ExpGapPoint] = []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            theta = float(row["twist angle"])
            gap = float(row["band gap"]) / 1000.0
            hi = float(row["error bar max val"]) / 1000.0
            lo = float(row["error bar min val"]) / 1000.0
            points.append(
                ExpGapPoint(
                    theta=theta,
                    gap_eV=gap,
                    err_hi_eV=max(0.0, hi - gap),
                    err_lo_eV=max(0.0, gap - lo),
                )
            )
    points.sort(key=lambda p: p.theta)
    return points


def _style_summary_axes(ax, *, xlabel: str, ylabel: str) -> None:
    """Apply reduced fonts so long y-labels fit (match plot_tblg_bands)."""
    ax.set_xlabel(xlabel, fontdict=SUMMARY_CSFONT)
    ax.set_ylabel(ylabel, fontdict=SUMMARY_CSFONT)
    ax.tick_params(axis="both", labelsize=SUMMARY_CSFONT["size"])
    ax.xaxis.labelpad = 6
    ax.yaxis.labelpad = 8


def _savefig_summary(fig, out_path: Path, *, dpi: int) -> None:
    """Save with extra padding so y-labels are not clipped."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=1.2)
    fig.savefig(str(out_path), dpi=dpi, bbox_inches="tight", pad_inches=0.30)
    plt.close(fig)


def _parse_sample_index(path: Path) -> int:
    m = re.search(r"sample(\d+)\.npz$", path.name)
    if not m:
        raise ValueError(f"cannot parse sample index from {path}")
    return int(m.group(1))


def _parse_twist_from_dirname(name: str) -> float:
    if not (name.startswith("theta") and name.endswith("deg")):
        raise ValueError(f"not a theta*deg directory name: {name}")
    return float(name[5:-3])


def labels_from_npz_path(npz_path: Path) -> ArpesPathLabels:
    """Map ``.../<model>/T…/<tb>/thetaXdeg/sampleNNNN.npz`` → path labels."""
    theta_dir = npz_path.parent
    tb_dir = theta_dir.parent
    t_dir = tb_dir.parent
    model_dir = t_dir.parent
    return ArpesPathLabels(
        path=npz_path,
        model_name=model_dir.name,
        t_label=t_dir.name,
        tb_label=tb_dir.name,
        twist_angle=_parse_twist_from_dirname(theta_dir.name),
        sample_index=_parse_sample_index(npz_path),
    )


def config_key_from_labels(lab: ArpesPathLabels) -> tuple[str, str, str]:
    return (lab.model_name, lab.t_label, lab.tb_label)


def config_dir_from_path(npz_path: Path) -> Path:
    """Parent of ``theta*deg`` — same level as ``plot_tblg_bands`` summaries."""
    return npz_path.parent.parent


def _traj_dir_for_npz(npz_path: Path, traj_dir: Path) -> Path:
    """Map ``bands/.../thetaXdeg/sampleNNNN.npz`` → relaxation θ folder."""
    lab = labels_from_npz_path(npz_path)
    return traj_dir / lab.model_name / lab.t_label / npz_path.parent.name


def _list_traj_files(traj_folder: Path) -> list[Path]:
    hits = sorted(traj_folder.glob("*_sample*.traj"))
    if not hits:
        hits = sorted(traj_folder.glob("sample*.traj"))
    return [p for p in hits if "_FAIL" not in p.name]


def _mean_positions_from_trajs(traj_files: Sequence[Path]) -> np.ndarray:
    """MIC-average last-frame positions (same construction as bands mean_structure)."""
    from ase.io import read as ase_read

    if not traj_files:
        raise FileNotFoundError("no trajectory files for mean positions")
    atoms0 = ase_read(str(traj_files[0]), index=-1)
    cell = np.asarray(atoms0.get_cell(), dtype=float)
    inv = np.linalg.inv(cell)
    pos0 = np.asarray(atoms0.get_positions(), dtype=float)
    acc = np.zeros_like(pos0)
    n = 0
    for path in traj_files:
        atoms = ase_read(str(path), index=-1)
        pos = np.asarray(atoms.get_positions(), dtype=float)
        if pos.shape != pos0.shape:
            continue
        d = pos - pos0
        frac = d @ inv
        frac[:, :2] -= np.round(frac[:, :2])
        acc += pos0 + frac @ cell
        n += 1
    if n == 0:
        raise RuntimeError(f"no compatible trajs under {traj_files[0].parent}")
    return acc / float(n)


def _positions_fallback_for_theta(
    npz_path: Path,
    traj_dir: Path,
    *,
    n_atoms: int,
    mean_structure: bool,
    cache: dict[Path, np.ndarray],
) -> np.ndarray:
    """
    Geometry for legacy NPZs that lack ``positions``.

    Never requires a traj whose sample index matches the NPZ index (that breaks
    ``--mean-structure`` ARPES runs, where the index is a TB ensemble draw).
    """
    traj_folder = _traj_dir_for_npz(npz_path, traj_dir)
    if traj_folder in cache:
        pos = cache[traj_folder]
    else:
        trajs = _list_traj_files(traj_folder)
        if not trajs:
            raise FileNotFoundError(
                f"NPZ has no positions and no trajs under {traj_folder}"
            )
        if mean_structure or len(trajs) > 1:
            print(
                f"  geometry fallback: mean of {len(trajs)} traj(s) in "
                f"{traj_folder.name}",
                flush=True,
            )
            pos = _mean_positions_from_trajs(trajs)
        else:
            from ase.io import read as ase_read

            pos = np.asarray(
                ase_read(str(trajs[0]), index=-1).get_positions(),
                dtype=np.float64,
            )
            print(
                f"  geometry fallback: {trajs[0].name}",
                flush=True,
            )
        cache[traj_folder] = pos

    if int(pos.shape[0]) != int(n_atoms):
        raise ValueError(
            f"natoms mismatch: evecs/n_atoms={n_atoms} vs geometry "
            f"{pos.shape[0]} ({traj_folder})"
        )
    return np.asarray(pos, dtype=np.float64)


def load_arpes_arrays(
    npz_path: Path,
    traj_dir: Path,
    *,
    evec_dtype: np.dtype,
    geometry_cache: Optional[dict[Path, np.ndarray]] = None,
    p_z: float = DEFAULT_ARPES_PZ,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load one sample's arrays, then close the NPZ.

    Returns ``(evals, arpes_weights, kvec, n_bands_per_k)``.

    Prefer precomputed ``arpes_weights`` from ``--arpes-ky-path``.  Legacy NPZs
    with ``evecs`` rebuild ``W^λ(p_z)`` on the fly (using NPZ ``positions`` or a
    traj fallback).  Eigenvectors are discarded before return.
    """
    data = np.load(npz_path, allow_pickle=False)
    try:
        evals = np.asarray(data["evals"], dtype=np.float64)
        kvec = np.asarray(data["kvec"], dtype=np.float64)
        if "n_bands_per_k" in data.files:
            n_bands = np.asarray(data["n_bands_per_k"], dtype=np.int64)
        else:
            n_bands = np.sum(np.isfinite(evals), axis=1).astype(np.int64)

        if "arpes_weights" in data.files:
            weights = np.asarray(data["arpes_weights"], dtype=np.float64)
            if weights.shape != evals.shape:
                raise ValueError(
                    f"{npz_path}: arpes_weights shape {weights.shape} != "
                    f"evals shape {evals.shape}"
                )
            if "arpes_pz" in data.files:
                saved_pz = float(np.asarray(data["arpes_pz"]).reshape(-1)[0])
                if abs(saved_pz - float(p_z)) > 1e-6:
                    print(
                        f"  note: {npz_path.name} has arpes_pz={saved_pz:g} "
                        f"(plot request p_z={float(p_z):g}); using saved weights",
                        flush=True,
                    )
            return evals, weights, kvec, n_bands

        if "evecs" not in data.files:
            raise ValueError(
                f"{npz_path} has neither arpes_weights nor evecs "
                "(re-run with --arpes-ky-path)"
            )

        evecs = np.asarray(data["evecs"], dtype=evec_dtype)
        mean_structure = bool(
            np.asarray(data["mean_structure"]).reshape(-1)[0]
        ) if "mean_structure" in data.files else False
        if "positions" in data.files:
            pos = np.asarray(data["positions"], dtype=np.float64)
        else:
            cache = geometry_cache if geometry_cache is not None else {}
            pos = _positions_fallback_for_theta(
                npz_path,
                traj_dir,
                n_atoms=int(evecs.shape[1]),
                mean_structure=mean_structure,
                cache=cache,
            )
        if pos.shape[0] != evecs.shape[1]:
            raise ValueError(
                f"natoms mismatch: evecs {evecs.shape[1]} vs positions "
                f"{pos.shape[0]} ({npz_path})"
            )
        weights = _weights_from_evecs(evecs, n_bands, pos, float(p_z))
        del evecs
        return evals, weights, kvec, n_bands
    finally:
        data.close()


def _weights_from_evecs(
    evecs: np.ndarray,
    n_bands_per_k: np.ndarray,
    positions: np.ndarray,
    p_z: float,
) -> np.ndarray:
    """Rebuild ``W^λ(p_z)`` from legacy eigenvectors (atomic gauge, G=0)."""
    nk, natoms, nb_max = evecs.shape
    out = np.full((nk, nb_max), np.nan, dtype=np.float64)
    phases = np.exp(-1j * float(p_z) * np.asarray(positions, dtype=np.float64)[:, 2])
    for ik in range(nk):
        nb = int(n_bands_per_k[ik])
        if nb <= 0:
            continue
        vec = np.asarray(evecs[ik, :, :nb], dtype=np.complex128)
        amp = phases @ vec
        out[ik, :nb] = np.maximum(np.real(amp * np.conjugate(amp)), 0.0)
    return out


# ---------------------------------------------------------------------------
# ARPES intensity
# ---------------------------------------------------------------------------

def gaussian_delta(e_grid: np.ndarray, centers: np.ndarray, sigma: float) -> np.ndarray:
    """Return (n_centers, n_grid) Gaussians normalized to ∫≈1 in eV."""
    sigma = float(sigma)
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise ValueError(f"broadening must be finite and > 0, got {sigma!r}")
    e_grid = np.asarray(e_grid, dtype=np.float64).reshape(-1)
    centers = np.asarray(centers, dtype=np.float64).reshape(-1)
    if centers.size == 0:
        return np.zeros((0, e_grid.size), dtype=np.float64)

    # Clip |E−E_nk|/σ before exp so far-off-grid bands cannot overflow float64.
    # (Doing (ΔE)/σ first can still overflow if centers are non-finite / huge.)
    x = np.subtract(
        e_grid[None, :],
        centers[:, None],
        dtype=np.float64,
    )
    np.divide(x, sigma, out=x)
    np.clip(x, -40.0, 40.0, out=x)
    np.square(x, out=x)
    x *= -0.5
    np.exp(x, out=x)
    x /= sigma * np.sqrt(2.0 * np.pi)
    return x


def discover_arpes_npzs(
    bands_dir: Path,
    *,
    theta: Optional[float] = None,
    model: Optional[str] = None,
) -> list[Path]:
    """Find all ensemble ARPES band NPZs under *bands_dir* (no sample cap).

    Matches ``sampleNNNN.npz`` and ``*_sampleNNNN.npz``.  Summary files such as
    ``arpes_band_gap_vs_twist.npz`` are excluded.
    """
    bands_dir = Path(bands_dir)
    if not bands_dir.is_dir():
        return []

    paths: list[Path] = []
    for p in bands_dir.rglob("*.npz"):
        name = p.name
        if not re.search(r"(?:^|_)sample\d+\.npz$", name, flags=re.I):
            continue
        if model is not None and _safe_part(model) not in p.parts:
            if model not in p.parts and _safe_part(model) not in str(p):
                continue
        if theta is not None:
            if f"theta{theta:g}deg" not in p.parts and f"theta{theta}deg" not in p.parts:
                ok = any(
                    part.startswith("theta") and part.endswith("deg")
                    and abs(float(part[5:-3]) - float(theta)) < 1e-6
                    for part in p.parts
                )
                if not ok:
                    continue
        paths.append(p)
    return sorted(paths, key=lambda q: (str(q.parent), q.name))


def group_npz_paths(
    npz_paths: Sequence[Path],
) -> dict[tuple[str, str, str], dict[float, list[ArpesPathLabels]]]:
    """Group NPZ paths by (model, T, TB) → twist angle → labels (no I/O).

    Within each twist angle, samples are sorted by ``sample_index`` so every
    discovered NPZ is used in index order (no artificial sample cap).
    """
    by_config: dict[tuple[str, str, str], dict[float, list[ArpesPathLabels]]] = {}
    for path in npz_paths:
        lab = labels_from_npz_path(path)
        by_config.setdefault(config_key_from_labels(lab), {}).setdefault(
            float(lab.twist_angle), []
        ).append(lab)
    for by_theta in by_config.values():
        for theta, group in by_theta.items():
            by_theta[theta] = sorted(group, key=lambda g: g.sample_index)
    return by_config


def _count_traj_samples(traj_dir: Path, lab: ArpesPathLabels) -> int:
    """Number of relaxation ``*.traj`` samples for this NPZ's θ folder."""
    folder = traj_dir / lab.model_name / lab.t_label / lab.path.parent.name
    if not folder.is_dir():
        return 0
    return len(_list_traj_files(folder))


def save_gap_metrics_npz(
    model_gaps_eV: dict[float, np.ndarray],
    *,
    out_path: Path,
    zscore_result=None,
) -> None:
    """Write ensemble gap statistics vs twist angle (config-level metrics)."""
    thetas = np.array(sorted(model_gaps_eV), dtype=float)
    means = np.array([float(np.mean(model_gaps_eV[t])) for t in thetas])
    stds = np.array([
        float(np.std(model_gaps_eV[t], ddof=1)) if len(model_gaps_eV[t]) > 1 else 0.0
        for t in thetas
    ])
    ns = np.array([len(model_gaps_eV[t]) for t in thetas], dtype=np.int64)
    max_n = int(ns.max()) if len(ns) else 0
    samples = np.full((len(thetas), max_n), np.nan, dtype=float)
    for i, t in enumerate(thetas):
        g = np.asarray(model_gaps_eV[float(t)], dtype=float)
        samples[i, : g.size] = g
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        twist_angle_deg=thetas,
        gap_mean_eV=means,
        gap_std_eV=stds,
        n_samples=ns,
        gap_samples_eV=samples,
        # Legacy aliases (same values; gaps are stored in eV).
        gap_mean_meV=means * 1000.0,
        gap_std_meV=stds * 1000.0,
        gap_samples_meV=samples * 1000.0,
    )
    if zscore_result is not None:
        payload.update(zscore_arrays(zscore_result))
    np.savez_compressed(out_path, **payload)


def gap_zscore_vs_experiment(
    model_gaps_eV: dict[float, np.ndarray],
    exp_points: Sequence[ExpGapPoint],
):
    """zᵢ for ARPES p1–p2 gap using already-computed ensemble μ, σ vs θ."""
    thetas = np.array(sorted(model_gaps_eV), dtype=float)
    means = np.array([float(np.mean(model_gaps_eV[t])) for t in thetas], dtype=float)
    stds = np.array(
        [
            float(np.std(model_gaps_eV[t], ddof=1)) if len(model_gaps_eV[t]) > 1 else 0.0
            for t in thetas
        ],
        dtype=float,
    )
    return compute_zscores(
        thetas,
        means,
        stds,
        [p.theta for p in exp_points],
        [p.gap_eV for p in exp_points],
        [asymmetric_sigma(p.err_lo_eV, p.err_hi_eV) for p in exp_points],
        metric="ARPES p1–p2 band gap",
    )


def _resolve_evec_dtype(name: str) -> np.dtype:
    key = str(name).strip().lower()
    mapping = {
        "complex64": np.complex64,
        "c8": np.complex64,
        "complex128": np.complex128,
        "c16": np.complex128,
    }
    if key not in mapping:
        raise ValueError(
            f"unsupported --evec-dtype {name!r}; use complex64 or complex128"
        )
    return np.dtype(mapping[key])


def arpes_intensity_spectrum_arrays(
    *,
    evals: np.ndarray,
    arpes_weights: np.ndarray,
    kvec: np.ndarray,
    n_bands_per_k: np.ndarray,
    p_vec: np.ndarray,
    e_grid: np.ndarray,
    broadening: float,
    k_index: Optional[int] = None,
) -> np.ndarray:
    """
    I(E) at photoelectron momentum ``p_vec`` using precomputed ``W^λ(p_z)``.

    If ``k_index`` is None, use the path k nearest to ``p_vec``.
    ``arpes_weights`` has shape ``(nk, nb)``, aligned with ``evals``.
    """
    p = np.asarray(p_vec, dtype=np.float64).reshape(3)
    if k_index is None:
        k_index = int(np.argmin(np.linalg.norm(kvec - p[None, :], axis=1)))
    nb = int(n_bands_per_k[k_index])
    if nb <= 0:
        return np.zeros(e_grid.shape, dtype=np.float64)

    ev = np.asarray(evals[k_index, :nb], dtype=np.float64)
    w = np.asarray(arpes_weights[k_index, :nb], dtype=np.float64)
    finite = np.isfinite(ev) & np.isfinite(w)
    if not np.any(finite):
        return np.zeros(e_grid.shape, dtype=np.float64)
    ev = ev[finite]
    w = np.maximum(w[finite], 0.0)

    G = gaussian_delta(e_grid, ev, broadening)  # (nb, nE)
    intensity = w @ G
    return np.nan_to_num(intensity, nan=0.0, posinf=0.0, neginf=0.0)


def arpes_intensity_map_arrays(
    *,
    evals: np.ndarray,
    arpes_weights: np.ndarray,
    kvec: np.ndarray,
    n_bands_per_k: np.ndarray,
    e_grid: np.ndarray,
    broadening: float,
) -> np.ndarray:
    """I(ky_index, E) for each k on the saved path; p∥ := k_vec[ik]."""
    nk = kvec.shape[0]
    out = np.zeros((nk, e_grid.size), dtype=np.float64)
    for ik in range(nk):
        out[ik] = arpes_intensity_spectrum_arrays(
            evals=evals,
            arpes_weights=arpes_weights,
            kvec=kvec,
            n_bands_per_k=n_bands_per_k,
            p_vec=kvec[ik],
            e_grid=e_grid,
            broadening=broadening,
            k_index=ik,
        )
    return out


def find_two_strongest_peaks(
    e_grid: np.ndarray,
    intensity: np.ndarray,
    *,
    min_separation_eV: float = 0.02,
) -> tuple[float, float, float, float]:
    """
    Return (E1, E2, I1, I2) for the two strongest local maxima.

    Falls back to the two largest intensity samples if <2 peaks are found.
    Energies are sorted ascending (E1 < E2).
    """
    from scipy.signal import find_peaks

    intensity = np.asarray(intensity, dtype=float)
    e_grid = np.asarray(e_grid, dtype=float)
    if intensity.size < 3:
        raise ValueError("intensity spectrum too short for peak finding")
    if not np.isfinite(intensity).any():
        raise ValueError("intensity spectrum is all non-finite")
    intensity = np.nan_to_num(intensity, nan=0.0, posinf=0.0, neginf=0.0)
    if float(np.max(intensity)) <= 0.0:
        raise ValueError("intensity spectrum is identically zero (no finite bands?)")

    i_span = float(np.max(intensity) - np.min(intensity))
    prom = 0.05 * (i_span + 1e-30)
    distance = max(1, int(min_separation_eV / (e_grid[1] - e_grid[0] + 1e-30)))
    peaks, _props = find_peaks(intensity, prominence=prom, distance=distance)
    if peaks.size < 2:
        order = np.argsort(intensity)[::-1]
        chosen: list[int] = []
        for idx in order:
            if all(abs(e_grid[idx] - e_grid[j]) >= min_separation_eV for j in chosen):
                chosen.append(int(idx))
            if len(chosen) == 2:
                break
        if len(chosen) < 2:
            chosen = [int(order[0]), int(order[1])]
        peaks = np.array(sorted(chosen), dtype=int)
        heights = intensity[peaks]
    else:
        heights = intensity[peaks]
        top = np.argsort(heights)[::-1][:2]
        peaks = peaks[top]
        heights = heights[top]
        order = np.argsort(e_grid[peaks])
        peaks = peaks[order]
        heights = heights[order]

    return (
        float(e_grid[peaks[0]]),
        float(e_grid[peaks[1]]),
        float(heights[0]),
        float(heights[1]),
    )


def _gaussian_peak(
    x: np.ndarray,
    baseline: float,
    amplitude: float,
    center: float,
    sigma: float,
) -> np.ndarray:
    return baseline + amplitude * np.exp(-0.5 * ((x - center) / sigma) ** 2)


def fit_two_intensity_gaussians(
    e_grid: np.ndarray,
    intensity: np.ndarray,
    *,
    min_separation_eV: float = 0.02,
    fit_half_width_eV: float = 0.12,
) -> tuple[float, float, float, float]:
    """
    Fit Gaussians to the two strongest ``I(E)`` peaks at the probe k.

    Returns ``(μ1, μ2, I1, I2)`` with ``μ1 < μ2`` (eV).  Peak locations from
    ``find_two_strongest_peaks`` seed each local fit; on fit failure the seed
    peak energy / height is retained.
    """
    e_grid = np.asarray(e_grid, dtype=float)
    intensity = np.asarray(intensity, dtype=float)
    e1_seed, e2_seed, i1_seed, i2_seed = find_two_strongest_peaks(
        e_grid, intensity, min_separation_eV=min_separation_eV,
    )
    de = float(np.median(np.diff(e_grid)))
    if not np.isfinite(de) or de <= 0.0:
        de = float(abs(e_grid[-1] - e_grid[0]) / max(e_grid.size - 1, 1))

    centers = [e1_seed, e2_seed]
    heights = [i1_seed, i2_seed]
    half_sep = 0.5 * abs(e2_seed - e1_seed)
    window = min(float(fit_half_width_eV), max(3.0 * de, 0.45 * half_sep))

    for i, (e0, i0) in enumerate(zip((e1_seed, e2_seed), (i1_seed, i2_seed))):
        mask = np.abs(e_grid - e0) <= window
        x_fit = e_grid[mask]
        y_fit = intensity[mask]
        if x_fit.size < 5:
            continue
        baseline0 = max(0.0, float(np.min(y_fit)))
        amp0 = max(float(i0) - baseline0, np.finfo(float).eps)
        sigma0 = max(2.0 * de, min(window / 2.0, 0.08))
        try:
            popt, _ = curve_fit(
                _gaussian_peak,
                x_fit,
                y_fit,
                p0=(baseline0, amp0, float(e0), sigma0),
                bounds=(
                    (0.0, 0.0, float(e0) - window, de),
                    (
                        max(2.0 * float(i0), 1e-12),
                        max(2.0 * float(i0), 1e-12),
                        float(e0) + window,
                        max(window, 3.0 * de),
                    ),
                ),
                maxfev=10_000,
            )
        except (RuntimeError, ValueError, FloatingPointError):
            continue
        _baseline, amp, mu, _sigma = (float(v) for v in popt)
        centers[i] = mu
        heights[i] = _baseline + amp

    order = np.argsort(centers)
    return (
        float(centers[order[0]]),
        float(centers[order[1]]),
        float(heights[order[0]]),
        float(heights[order[1]]),
    )


def process_one_sample(
    npz_path: Path,
    traj_dir: Path,
    *,
    probe_k: np.ndarray,
    e_grid: np.ndarray,
    broadening: float,
    evec_dtype: np.dtype,
    geometry_cache: Optional[dict[Path, np.ndarray]] = None,
    p_z: float = DEFAULT_ARPES_PZ,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Stream one NPZ: return
    ``(gap_eV, intensity_map, probe_spectrum, kvec, evals)``.

    Prefers ``arpes_weights``; eigenvectors (legacy) are freed before return.
    Gap is the separation of two Gaussians fit to ``I(E)`` at ``probe_k``.
    """
    evals, weights, kvec, n_bands = load_arpes_arrays(
        npz_path,
        traj_dir,
        evec_dtype=evec_dtype,
        geometry_cache=geometry_cache,
        p_z=p_z,
    )
    try:
        imap = arpes_intensity_map_arrays(
            evals=evals,
            arpes_weights=weights,
            kvec=kvec,
            n_bands_per_k=n_bands,
            e_grid=e_grid,
            broadening=broadening,
        )
        spec = arpes_intensity_spectrum_arrays(
            evals=evals,
            arpes_weights=weights,
            kvec=kvec,
            n_bands_per_k=n_bands,
            p_vec=probe_k,
            e_grid=e_grid,
            broadening=broadening,
        )
        try:
            e1, e2, _, _ = fit_two_intensity_gaussians(e_grid, spec)
        except ValueError as exc:
            raise ValueError(f"{npz_path}: {exc}") from exc
        gap = abs(e2 - e1)
        evals_out = np.asarray(evals, dtype=np.float64).copy()
    finally:
        del evals, weights, n_bands
        gc.collect()
    return gap, imap, spec, kvec, evals_out


def _pad_evals_width(
    evals: np.ndarray,
    n_bands: int,
    *,
    fill: float = np.nan,
) -> np.ndarray:
    """Pad ``(nk, nb)`` array on the right to width ``n_bands``."""
    ev = np.asarray(evals, dtype=np.float64)
    if ev.ndim != 2:
        raise ValueError(f"evals must be 2-D, got shape {ev.shape}")
    if ev.shape[1] == n_bands:
        return ev
    out = np.full((ev.shape[0], int(n_bands)), float(fill), dtype=np.float64)
    n = min(ev.shape[1], int(n_bands))
    out[:, :n] = ev[:, :n]
    return out


def accumulate_theta_ensemble(
    group: Sequence[ArpesPathLabels],
    traj_dir: Path,
    *,
    probe_k: np.ndarray,
    e_grid: np.ndarray,
    broadening: float,
    evec_dtype: np.dtype,
    p_z: float = DEFAULT_ARPES_PZ,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Process all samples at one twist angle with O(1-sample) RAM.

    Returns ``(gaps_eV, mean_map, mean_spec, kvec, mean_evals)``.
    Every NPZ in *group* is processed; failures raise (no silent skips).
    """
    gaps: list[float] = []
    sum_map: Optional[np.ndarray] = None
    sum_spec: Optional[np.ndarray] = None
    sum_evals: Optional[np.ndarray] = None
    count_evals: Optional[np.ndarray] = None
    kvec_ref: Optional[np.ndarray] = None
    geometry_cache: dict[Path, np.ndarray] = {}

    for i, lab in enumerate(group):
        gap, imap, spec, kvec, evals = process_one_sample(
            lab.path,
            traj_dir,
            probe_k=probe_k,
            e_grid=e_grid,
            broadening=broadening,
            evec_dtype=evec_dtype,
            geometry_cache=geometry_cache,
            p_z=p_z,
        )

        gaps.append(float(gap))
        if sum_map is None:
            sum_map = np.asarray(imap, dtype=np.float64)
            sum_spec = np.asarray(spec, dtype=np.float64)
            kvec_ref = np.asarray(kvec, dtype=np.float64)
            sum_evals = np.nan_to_num(evals, nan=0.0)
            count_evals = np.isfinite(evals).astype(np.float64)
        else:
            sum_map += imap
            sum_spec += spec
            if evals.shape != sum_evals.shape:
                width = max(int(sum_evals.shape[1]), int(evals.shape[1]))
                sum_evals = _pad_evals_width(sum_evals, width, fill=0.0)
                count_evals = _pad_evals_width(count_evals, width, fill=0.0)
                evals = _pad_evals_width(evals, width, fill=np.nan)
            finite = np.isfinite(evals)
            sum_evals = np.where(finite, sum_evals + np.nan_to_num(evals, nan=0.0), sum_evals)
            count_evals = np.where(finite, count_evals + 1.0, count_evals)
        del imap, spec, kvec, evals
        if (i + 1) % 5 == 0 or (i + 1) == len(group):
            print(
                f"  streamed {i + 1}/{len(group)} samples",
                flush=True,
            )

    if (
        not gaps
        or sum_map is None
        or sum_spec is None
        or kvec_ref is None
        or sum_evals is None
        or count_evals is None
    ):
        raise RuntimeError(f"no samples under {group[0].path.parent}")

    n_ok = len(gaps)
    mean_map = sum_map / float(n_ok)
    mean_spec = sum_spec / float(n_ok)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_evals = np.where(count_evals > 0, sum_evals / count_evals, np.nan)
    return (
        np.asarray(gaps, dtype=float),
        mean_map,
        mean_spec,
        kvec_ref,
        mean_evals,
    )


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _intensity_at_band_points(
    mean_map: np.ndarray,
    s_path: np.ndarray,
    e_grid: np.ndarray,
    evals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sample ``I(s, E)`` at finite eigenvalue locations.

    Returns ``(s_pts, e_pts, intensity_pts)`` for finite ``evals`` entries.
    Intensity is taken from the nearest ``(k, E)`` grid cell of ``mean_map``.
    """
    s_path = np.asarray(s_path, dtype=float).reshape(-1)
    e_grid = np.asarray(e_grid, dtype=float).reshape(-1)
    ev = np.asarray(evals, dtype=float)
    imap = np.asarray(mean_map, dtype=float)
    if imap.shape != (s_path.size, e_grid.size):
        raise ValueError(
            f"mean_map shape {imap.shape} != (n_k={s_path.size}, n_E={e_grid.size})"
        )

    finite = np.isfinite(ev)
    if not np.any(finite):
        empty = np.array([], dtype=float)
        return empty, empty, empty

    ik, ib = np.where(finite)
    s_pts = s_path[ik]
    e_pts = ev[ik, ib]
    ie = np.argmin(np.abs(e_grid[None, :] - e_pts[:, None]), axis=1)
    i_pts = imap[ik, ie]
    return s_pts, e_pts, np.asarray(i_pts, dtype=float)


def plot_bands_with_arpes_intensity(
    *,
    mean_map: np.ndarray,
    mean_evals: np.ndarray,
    kvec: np.ndarray,
    e_grid: np.ndarray,
    twist_angle: float,
    n_samples: int,
    probe_k: np.ndarray,
    out_path: Path,
    dpi: int = 200,
    ylim: tuple[float, float] = INTENSITY_YLIM,
) -> None:
    """
    Plot ensemble-mean eigenvalues colored by ARPES intensity ``I(k_y, E_nk)``.
    """
    ky = np.asarray(kvec, dtype=float)[:, 1]
    e_lo, e_hi = float(ylim[0]), float(ylim[1])
    ev = np.asarray(mean_evals, dtype=float)

    s_pts, e_pts, i_pts = _intensity_at_band_points(mean_map, ky, e_grid, ev)
    in_win = (e_pts >= e_lo) & (e_pts <= e_hi)
    s_pts, e_pts, i_pts = s_pts[in_win], e_pts[in_win], i_pts[in_win]

    fig, ax = plt.subplots(figsize=(6.8, 5.0), constrained_layout=True)
    if s_pts.size:
        ax.scatter(
            s_pts,
            e_pts,
            c=i_pts,
            s=14,
            cmap="viridis",
            linewidths=0,
            zorder=3,
        )
    else:
        ax.text(
            0.5, 0.5, "no finite eigenvalues in window",
            transform=ax.transAxes, ha="center", va="center",
        )

    ax.axvline(float(probe_k[1]), color="0.3", ls="--", lw=1.0, alpha=0.8, zorder=4)
    ax.set_xlabel(r"$K_y$", fontdict=CSFONT)
    ax.set_ylabel(r"$E - E_F$ (eV)", fontdict=CSFONT)
    ax.set_ylim(e_lo, e_hi)
    ax.set_xlim(float(ky.min()), float(ky.max()))
    ax.set_title(rf"$\theta = {twist_angle:g}^\circ$", fontdict=CSFONT)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_intensity_diagnostic(
    *,
    mean_map: np.ndarray,
    mean_spec: np.ndarray,
    kvec: np.ndarray,
    twist_angle: float,
    n_samples: int,
    probe_k: np.ndarray,
    e_grid: np.ndarray,
    out_path: Path,
    dpi: int = 200,
    ylim: tuple[float, float] = INTENSITY_YLIM,
) -> tuple[float, float]:
    """Mean I(k_y, E) color plot + adjacent I(E) EDCs (rotated 90° CW)."""
    e1, e2, i1, i2 = fit_two_intensity_gaussians(e_grid, mean_spec)
    ky = np.asarray(kvec, dtype=float)[:, 1]
    e_lo, e_hi = float(ylim[0]), float(ylim[1])

    fig = plt.figure(figsize=(8.0, 5.0))
    # Color plot wide; cross-section thin and adjacent (EDCs: I vs E).
    gs = fig.add_gridspec(1, 2, width_ratios=[4.0, 1.0], wspace=0.08)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1], sharey=ax0)

    ax0.imshow(
        mean_map.T,
        origin="lower",
        aspect="auto",
        extent=[
            float(ky.min()),
            float(ky.max()),
            float(e_grid.min()),
            float(e_grid.max()),
        ],
        cmap="viridis",
    )
    ax0.axvline(float(probe_k[1]), color="w", ls="--", lw=1.0, alpha=0.9)
    ax0.set_xlabel(r"$K_y$", fontdict=CSFONT)
    ax0.set_ylabel(r"$E - E_F$ (eV)", fontdict=CSFONT)
    ax0.set_ylim(e_lo, e_hi)
    ax0.set_title(rf"$\theta = {twist_angle:g}^\circ$", fontdict=CSFONT)

    # Cross-section rotated 90° CW relative to I(E) vs E: Energy on y, I on x.
    ax1.plot(mean_spec, e_grid, color=MODEL_COLOR, lw=1.5)
    ax1.axhline(e1, color="C3", ls="--", lw=1.2)
    ax1.axhline(e2, color="C1", ls="--", lw=1.2)
    ax1.scatter([i1, i2], [e1, e2], c=["C3", "C1"], zorder=5)
    ax1.set_xlabel(r"$I$", fontdict=CSFONT)
    ax1.tick_params(labelleft=False)
    ax1.set_ylim(e_lo, e_hi)
    # Keep only energy points that fall in the display window for x-limits.
    in_win = (e_grid >= e_lo) & (e_grid <= e_hi)
    if np.any(in_win):
        i_max = float(np.max(mean_spec[in_win]))
        ax1.set_xlim(0.0, i_max * 1.05 if i_max > 0 else 1.0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return e1, e2


def plot_gap_vs_experiment(
    model_gaps_eV: dict[float, np.ndarray],
    exp_points: Sequence[ExpGapPoint],
    *,
    out_path: Path,
    dpi: int = 200,
) -> None:
    """μ_pred ± σ vs experiment (format of plot_tblg_structure_v_twist_angle)."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    thetas = np.array(sorted(model_gaps_eV), dtype=float)
    means = np.array([float(np.mean(model_gaps_eV[t])) for t in thetas], dtype=float)
    stds = np.array(
        [
            float(np.std(model_gaps_eV[t], ddof=1)) if len(model_gaps_eV[t]) > 1 else 0.0
            for t in thetas
        ],
        dtype=float,
    )
    valid = np.isfinite(means)
    labeled_sigma = False
    if valid.any():
        t_v = thetas[valid]
        m_v = means[valid]
        s_v = stds[valid]
        ax.plot(t_v, m_v, "o-", color=MODEL_COLOR, label=MU_PRED_LABEL)
        ax.fill_between(
            t_v, m_v - s_v, m_v + s_v,
            color=MODEL_COLOR, alpha=0.3,
            label=SIGMA_LABEL if not labeled_sigma else None,
        )
        labeled_sigma = True

    if exp_points:
        et = np.array([p.theta for p in exp_points], dtype=float)
        eg = np.array([p.gap_eV for p in exp_points], dtype=float)
        yerr = np.array(
            [
                [p.err_lo_eV for p in exp_points],
                [p.err_hi_eV for p in exp_points],
            ],
            dtype=float,
        )
        order = np.argsort(et)
        ax.errorbar(
            et[order],
            eg[order],
            yerr=yerr[:, order],
            fmt="s-",
            color=EXP_COLOR,
            ms=7,
            lw=1.8,
            capsize=4,
            label=EXPERIMENT_LABEL,
            zorder=5,
        )

    ax.legend(prop={"family": SUMMARY_CSFONT["fontname"], "size": LEGEND_FONTSIZE})
    _style_summary_axes(
        ax,
        xlabel=r"Twist angle $\theta$ (°)",
        ylabel=r"$p_{1}-p_{2}$ band gap (eV)",
    )
    ax.grid(True, alpha=0.3)
    _savefig_summary(fig, out_path, dpi=dpi)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--bands-dir", type=Path, default=DEFAULT_BANDS_DIR)
    p.add_argument("--trajectory-dir", type=Path, default=DEFAULT_TRAJ_DIR)
    p.add_argument("--exp-csv", type=Path, default=DEFAULT_EXP_CSV)
    p.add_argument("--theta", type=float, default=None,
                   help="If set, only write intensity diagnostics for this "
                        "twist angle (skips gap-vs-twist summary).")
    p.add_argument("--model", type=str, default=None,
                   help="Optional model folder filter (e.g. POD+LJ_continuum).")
    p.add_argument(
        "--probe-k",
        type=float,
        nargs=3,
        metavar=("KX", "KY", "KZ"),
        default=None,
        help=(
            "Photoelectron / gap-probe momentum in Å⁻¹. "
            "Default: (0, 1.6, 0) — midpoint of cut V."
        ),
    )
    p.add_argument(
        "--probe-ky",
        type=float,
        default=None,
        help="Deprecated: sets probe to (0, ky, 0). Prefer --probe-k.",
    )
    p.add_argument("--broadening", type=float, default=DEFAULT_BROADENING,
                   help="Gaussian σ (eV) for δ(E−E_nk).")
    p.add_argument("--e-min", type=float, default=INTENSITY_YLIM[0])
    p.add_argument("--e-max", type=float, default=INTENSITY_YLIM[1])
    p.add_argument("--e-grid-n", type=int, default=DEFAULT_E_GRID_N)
    p.add_argument(
        "--p-z",
        type=float,
        default=DEFAULT_ARPES_PZ,
        help=(
            "Out-of-plane photon momentum (Å⁻¹) used only when rebuilding "
            f"W^λ from legacy evecs (default {DEFAULT_ARPES_PZ:g}). "
            "NPZs with arpes_weights always use their saved arpes_pz."
        ),
    )
    p.add_argument(
        "--evec-dtype",
        type=str,
        default=DEFAULT_EVEC_DTYPE,
        help="Legacy evecs fallback dtype: complex64 (default) or complex128.",
    )
    p.add_argument("--output-dir", type=Path, default=None,
                   help="Override directory for gap-vs-twist summary outputs "
                        "(default: each config dir, parent of theta*deg).")
    p.add_argument(
        "--max-samples",
        "--n-samples",
        type=int,
        default=None,
        dest="max_samples",
        help=(
            "Optional cap on NPZs per twist angle after discovery "
            "(default: None = use every sample*.npz in each theta*deg folder). "
            "--n-samples is an alias."
        ),
    )
    p.add_argument("--dpi", type=int, default=200)
    args = p.parse_args(argv)

    os.chdir(UQ_ROOT)
    if args.probe_k is not None:
        probe_k = np.asarray(args.probe_k, dtype=float).reshape(3)
    elif args.probe_ky is not None:
        probe_k = np.array([0.0, float(args.probe_ky), 0.0], dtype=float)
    else:
        probe_k = np.asarray(DEFAULT_PROBE_K, dtype=float).reshape(3).copy()
    print(
        f"Gap probe p = ({probe_k[0]:.6f}, {probe_k[1]:.6f}, {probe_k[2]:.6f}) Å⁻¹",
        flush=True,
    )
    e_grid = np.linspace(args.e_min, args.e_max, int(args.e_grid_n))
    evec_dtype = _resolve_evec_dtype(args.evec_dtype)

    npz_paths = discover_arpes_npzs(
        args.bands_dir, theta=args.theta, model=args.model,
    )
    if not npz_paths:
        print(f"No sample*.npz found under {args.bands_dir}", file=sys.stderr)
        return 1
    print(
        f"Found {len(npz_paths)} ARPES band NPZ(s) "
        f"(prefer arpes_weights; legacy evecs as {evec_dtype.name})",
        flush=True,
    )

    by_config = group_npz_paths(npz_paths)
    if not by_config:
        print("No samples grouped.", file=sys.stderr)
        return 1

    write_vs_twist = args.theta is None
    if not write_vs_twist:
        print(
            "\n--theta set: writing per-θ intensity diagnostics only; "
            "gap-vs-twist summary requires processing all twist angles "
            "(omit --theta).",
            flush=True,
        )

    exp_points: list[ExpGapPoint] = []
    if write_vs_twist:
        try:
            exp_points = load_experimental_gaps(args.exp_csv)
            print(f"Loaded {len(exp_points)} experimental gap point(s)", flush=True)
        except FileNotFoundError:
            print(f"Experimental CSV not found: {args.exp_csv}", file=sys.stderr)

    for (model_name, t_label, tb_label), by_theta in sorted(by_config.items()):
        first_path = next(iter(by_theta.values()))[0].path
        config_dir = config_dir_from_path(first_path)
        print(
            f"\n{'=' * 60}\n"
            f" Config: {model_name}  {t_label}  {tb_label}\n"
            f"{'=' * 60}",
            flush=True,
        )

        model_gaps: dict[float, np.ndarray] = {}
        for theta, group in sorted(by_theta.items()):
            if args.max_samples is not None:
                group = group[: max(0, int(args.max_samples))]
            n_traj = _count_traj_samples(args.trajectory_dir, group[0]) if group else 0
            print(
                f"θ={theta:g}°  streaming n={len(group)} NPZ(s)"
                + (f" (trajs available: {n_traj})" if n_traj else "")
                + " …",
                flush=True,
            )
            if n_traj > len(group):
                print(
                    f"  warning: only {len(group)} band NPZ(s) vs {n_traj} traj(s); "
                    "re-run run_uq_propagation_bands.py without --max-samples "
                    "to fill missing samples.",
                    flush=True,
                )
            gaps, mean_map, mean_spec, kvec, mean_evals = accumulate_theta_ensemble(
                group,
                args.trajectory_dir,
                probe_k=probe_k,
                e_grid=e_grid,
                broadening=args.broadening,
                evec_dtype=evec_dtype,
                p_z=float(args.p_z),
            )

            model_gaps[theta] = gaps
            print(
                f"θ={theta:g}°  n={len(gaps)}  "
                f"gap = {gaps.mean():.4f} ± "
                f"{gaps.std(ddof=1) if len(gaps) > 1 else 0:.4f} eV",
                flush=True,
            )

            theta_out = group[0].path.parent
            diag = theta_out / f"arpes_intensity_theta{theta:g}deg.png"
            e1, e2 = plot_intensity_diagnostic(
                mean_map=mean_map,
                mean_spec=mean_spec,
                kvec=kvec,
                twist_angle=float(theta),
                n_samples=len(gaps),
                probe_k=probe_k,
                e_grid=e_grid,
                out_path=diag,
                dpi=args.dpi,
            )
            print(
                f"  mean-spectrum peaks: E1={e1:.4f} eV  E2={e2:.4f} eV  "
                f"|Δ|={abs(e2 - e1):.4f} eV",
                flush=True,
            )
            print(f"  wrote {diag}", flush=True)

            overlay = theta_out / f"arpes_bands_intensity_theta{theta:g}deg.png"
            plot_bands_with_arpes_intensity(
                mean_map=mean_map,
                mean_evals=mean_evals,
                kvec=kvec,
                e_grid=e_grid,
                twist_angle=float(theta),
                n_samples=len(gaps),
                probe_k=probe_k,
                out_path=overlay,
                dpi=args.dpi,
            )
            print(f"  wrote {overlay}", flush=True)

            legacy = theta_out / "arpes_band_gap_vs_twist.png"
            if legacy.is_file():
                legacy.unlink()
                print(f"  removed legacy {legacy}", flush=True)

            del mean_map, mean_spec, mean_evals, kvec, gaps
            gc.collect()

        if not write_vs_twist:
            continue

        if not model_gaps:
            print("  no gaps for this config; skipping summary", flush=True)
            continue

        summary_dir = Path(args.output_dir) if args.output_dir is not None else config_dir
        gap_fig = summary_dir / "arpes_band_gap_vs_twist.png"
        gap_npz = summary_dir / "arpes_band_gap_vs_twist.npz"
        plot_gap_vs_experiment(
            model_gaps,
            exp_points,
            out_path=gap_fig,
            dpi=args.dpi,
        )
        zres = None
        if exp_points:
            zres = gap_zscore_vs_experiment(model_gaps, exp_points)
            print_zscore_report(zres)
        save_gap_metrics_npz(model_gaps, out_path=gap_npz, zscore_result=zres)
        print(f"wrote {gap_fig}", flush=True)
        print(f"wrote {gap_npz}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
