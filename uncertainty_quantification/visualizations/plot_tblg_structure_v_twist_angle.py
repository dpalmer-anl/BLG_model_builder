#!/usr/bin/env python3
"""
plot_tblg_structure_v_twist_angle.py
=====================================
Structural statistics of relaxed TBLG ensembles as a function of twist angle.

For each (model, temperature) pair found under ``trajectories/relaxation/``,
one figure is written per extracted quantity (no plot titles):

* ``aa_layer_sep_vs_twist_angle.png`` — AA-site layer separation
* ``ab_layer_sep_vs_twist_angle.png`` — AB-site layer separation
* ``mean_layer_sep_vs_twist_angle.png`` — mean top-layer interlayer
  separation over the moiré cell (ARPES experiment overlaid when
  ``data/arpes_extracted_mean_layer_sep_critical_role_lattice_relaxations.csv``
  is present)
* ``mean_z_vs_twist_angle.png`` — mean Cartesian *z* over all atoms
* ``corrugation_amplitude_vs_twist_angle.png`` — AA − AB top-layer
  separation (corrugation amplitude)
* ``dw_width_vs_twist_angle.png`` — domain wall width from the
  intralayer-displacement cross section
* ``max_intralayer_disp_vs_twist_angle.png`` — largest fitted in-plane
  displacement peak on the moiré cross section
* ``local_twist_vs_twist_angle.png`` — local twist angle at AA stacking
  (experiment from ``data/strain_fields_in_tblg_local_twist_aa.csv``)
* ``gamma_max_sp_vs_twist_angle.png`` — mean ``γ_max`` in SP stacking
  regions (``strain_fields`` / ``region_averaged_strain`` from
  ``plot_tblg_strain_fields_twist.py``; experiment from
  ``data/strain_fields_in_tblg_gamma_max_sp.csv``)
* ``rel_uncertainty_vs_twist_angle.png`` — relative uncertainty vs twist
  for AA/AB layer separation (``σ/|μ − d_eq|`` with primitive AA/AB
  bilayer equilibria), local twist at AA (``σ/|μ − θ_initial|``),
  domain wall width, and max intralayer displacement
* ``cell_vector_lengths_vs_twist_angle.png`` — lengths of cell vectors
  ``|a₁|`` and ``|a₂|`` (first sample only; cell is fixed across the ensemble)
* ``elastic_basis_A123_vs_twist_angle.png`` — mean of in-plane sin coefficients
  ``A₁,₂,₃`` (TEM diffraction PLD overlaid when xlsx present)
* ``elastic_basis_A456_vs_twist_angle.png`` — mean of in-plane cos coefficients
  ``A₄,₅,₆``
* ``elastic_basis_A789_vs_twist_angle.png`` — mean of out-of-plane sin coefficients
  ``A₇,₈,₉``
* ``elastic_basis_A101112_vs_twist_angle.png`` — mean of out-of-plane cos
  coefficients ``A₁₀,₁₁,₁₂``

POD / model curves are drawn in **blue** and labeled ``μ_pred`` / ``σ``;
experimental overlays in **black**, labeled ``experiment``.
When experiment is overlaid, a twist-interpolated z-score
``z = |μ_model − μ_expt| / √(σ_model² + σ_expt²)`` is printed per experimental
θ (in-range only) and as ⟨z⟩ over those points.  Also prints the sampled
model−experiment difference ``Δ = X_model − X_expt`` (Gaussian draws at each
θ) as mean±std per θ and averages ⟨Δ⟩ ± ⟨σ_Δ⟩ over twist angles.

All figures are saved in ``trajectories/relaxation/<model_name>/T<label>/``.

Ensemble selection
------------------
Samples are included only when the relaxed frame has saved forces with
``np.max(atoms.get_forces()) ≤ 1e-4`` eV/Å (override with ``--fmax-max``).
Trajectories without forces are omitted with a warning.

Mean *z*
--------
``mean_z = mean_i(z_i)`` over **all** atoms (top and bottom layers) in the
relaxed frame.  Ensemble mean ± std vs twist angle.

Corrugation amplitude
---------------------
``corrugation = sep_AA − sep_AB`` using the same top-layer AA/AB
representatives as the layer-separation figures
(``sep = 2*(z − mean(z))``).  Ensemble mean ± std vs twist angle.

Domain wall width
-----------------
For each sample, the top-layer intralayer displacement magnitude is interpolated
along the moiré diagonal (same path as
``plot_tblg_cross_section_ensemble.get_intralayer_displacement_cross_sect``).
The known AA/AB/SP/BA/AA positions split that path into four intervals.  One
Gaussian peak is fit locally in each interval; the domain wall width is the
path-length difference between the two middle fitted peak centers.

Max intralayer displacement
---------------------------
The maximum of the four locally fitted displacement-peak heights (ensemble
mean ± std vs twist).

Stacking identification
-----------------------
Atoms are classified from the **relaxed frame** (frame 1 of each ``.traj``
file) using the local interlayer separation:

* **AA** site: the top-layer atom with the **largest** interlayer separation
  ``2*(z_i − mean(z))``.  In relaxed TBLG the layers buckle outward at AA
  sites (atoms directly above each other repel), so these atoms sit highest.
* **AB** site: the top-layer atom with the **smallest** interlayer separation.
  AB/SP hollow sites are pulled inward and sit lowest.

Layer separation
----------------
``sep_i = 2 * (z_relaxed[i] − mean(z_relaxed))``

The sign is positive for top-layer atoms.  The value for the single AA (or
AB) representative atom is used directly; the ensemble mean ± std is plotted.

Mean interlayer separation (moiré cell)
---------------------------------------
For every top-layer atom (``z > mean(z)``)::

    sep_i = 2 * |z_i − mean(z)|

then ``mean_layer_sep = mean_i(sep_i)`` over the top layer (moiré-cell average).
Ensemble mean ± std vs twist angle.

Local twist angle
-----------------
For each AA top-layer atom *i*:
1. Find its 3 nearest top-layer neighbours ``j_k`` (within ``--nn-cut``, default 1.65 Å)
   using the unrelaxed positions.
2. Compute the in-plane displacement vectors in the **unrelaxed** frame:
   ``r_k_0 = pos_j_k_0 − pos_i_0``.
3. Compute the same vectors in the **relaxed** frame:
   ``r_k_1 = pos_j_k_1 − pos_i_1``.
4. The rotation of neighbour *k* around atom *i* is
   ``Δφ_k = atan2(cross(r_k_0, r_k_1), dot(r_k_0, r_k_1))``
   (positive = counter-clockwise).
5. ``local_twist_i = θ_initial + mean_k(Δφ_k)``  (degrees)

The ensemble mean ± std of the per-AA-site local twist angles is plotted.

Elastic plate Fourier coefficients (modes 1–3, top layer)
---------------------------------------------------------
Displacements ``u = r_relaxed − r_initial`` on top-layer atoms
(``z_initial > mean(z_initial)``) are projected onto the continuum elastic
plate Fourier basis (see ``elastic_plate_basis.py``, ported from
``Elastic_basis_Dan``).  Twelve coefficients ``A₁…A₁₂`` are reported vs twist
(ensemble mean ± std), grouped into four figures:

* ``A₁, A₂, A₃`` — in-plane sin (modes 1–3)
* ``A₄, A₅, A₆`` — in-plane cos (modes 1–3)
* ``A₇, A₈, A₉`` — out-of-plane sin (modes 1–3)
* ``A₁₀, A₁₁, A₁₂`` — out-of-plane cos (modes 1–3)

TEM diffraction PLD data are overlaid on the ``A₁, A₂, A₃`` figure only.

Examples
--------
::

    python visualizations/plot_tblg_structure_v_twist_angle.py
    python visualizations/plot_tblg_structure_v_twist_angle.py \\
        --trajectories-dir trajectories/relaxation

    # One temperature: all twist angles (glob)::
    python visualizations/plot_tblg_structure_v_twist_angle.py \\
        --trajectories-dir \\
        trajectories/relaxation/POD_energy_POD_index_27_*/T0.65/theta*
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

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

HERE = Path(__file__).resolve().parent
UQ_DIR = HERE.parent
REPO_ROOT = UQ_DIR.parent

from zscore_vs_experiment import (  # noqa: E402
    asymmetric_sigma,
    compute_zscores,
    print_zscore_report,
)
DEFAULT_TRAJ_ROOT = UQ_DIR / "trajectories" / "relaxation"
DEFAULT_TEM_PLD_XLSX = (
    REPO_ROOT / "data" / "pld_amp_data_Torsional_periodic_lattice_distortions.xlsx"
)
DEFAULT_ARPES_MEAN_SEP_CSV = (
    REPO_ROOT
    / "data"
    / "arpes_extracted_mean_layer_sep_critical_role_lattice_relaxations.csv"
)
DEFAULT_LOCAL_TWIST_AA_CSV = (
    REPO_ROOT / "data" / "strain_fields_in_tblg_local_twist_aa.csv"
)
DEFAULT_GAMMA_MAX_SP_CSV = (
    REPO_ROOT / "data" / "strain_fields_in_tblg_gamma_max_sp.csv"
)
PM_TO_ANG = 0.01  # 1 pm = 0.01 Å

# Model vs experiment color convention for all figures in this script.
POD_COLOR = "tab:blue"
CV_COLOR = "red"
EXP_COLOR = "black"
MU_PRED_LABEL = r"$\mu_{\mathrm{pred}}$"
SIGMA_LABEL = r"$\sigma$"

_vis_dir = str(HERE)
if _vis_dir not in sys.path:
    sys.path.insert(0, _vis_dir)

from plot_tblg_cross_section_ensemble import (  # noqa: E402
    DEFAULT_FMAX_MAX,
    DEFAULT_NPOINTS,
    EnsembleGroup,
    LAYER_SEP_MAX_CUT_ANG,
    LAYER_SEP_MIN_CUT_ANG,
    STACKING_FRACTIONS,
    _passes_fmax_gate,
    discover_ensemble_groups,
    ensemble_plot_color,
    expand_trajectory_path_patterns,
    filter_ensemble_groups_by_sample_indices,
    find_bad_layer_sep_sample_indices,
    get_intralayer_displacement_cross_sect,
    read_initial_and_relaxed_frames,
)
from elastic_plate_basis import top_layer_elastic_coeffs  # noqa: E402
from plot_tblg_strain_fields_twist import (  # noqa: E402
    GAMMA_MAX_SP_ATOM_CAP,
    GammaMaxContext,
    SMOOTH_SIGMA,
    build_gamma_max_context,
    gamma_max_sp_from_relaxed,
)

N_ELASTIC_COEFFS = 12
_ELASTIC_GROUP_SPECS: Tuple[Tuple[str, Tuple[int, ...], str], ...] = (
    ("elastic_basis_A123_vs_twist_angle", (1, 2, 3), r"$A_{1,2,3}$ (Å)"),
    ("elastic_basis_A456_vs_twist_angle", (4, 5, 6), r"$A_{4,5,6}$ (Å)"),
    ("elastic_basis_A789_vs_twist_angle", (7, 8, 9), r"$A_{7,8,9}$ (Å)"),
    ("elastic_basis_A101112_vs_twist_angle", (10, 11, 12), r"$A_{10,11,12}$ (Å)"),
)

DEFAULT_NN_CUT: float = 1.65        # Å — in-plane NN cut-off for twist angle
DISP_PEAK_FIT_HALF_WIDTH: float = 8.0  # Å around each section maximum

# Primitive untwisted bilayer equilibrium interlayer separations (Å).
# From ``bilayer_graphene_elastic_constants_structures.xyz`` ``d0`` labels
# used by ``plot_elastic_moduli.py`` / ``calc_elastic_constants.py``.
AA_EQ_LAYER_SEP: float = 3.577
AB_EQ_LAYER_SEP: float = 3.3909


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------

@dataclass
class AngleStats:
    """Per-twist-angle statistics collected from one (model, T) ensemble."""
    theta: float                    # initial twist angle (degrees)

    # Layer separation statistics (Å across ensemble)
    aa_sep_mean: float = np.nan
    aa_sep_std: float = np.nan
    aa_n: int = 0                   # samples with ≥1 AA atom

    ab_sep_mean: float = np.nan
    ab_sep_std: float = np.nan
    ab_n: int = 0

    # Mean top-layer interlayer separation over the moiré cell (Å)
    mean_sep_mean: float = np.nan
    mean_sep_std: float = np.nan
    mean_sep_n: int = 0

    # Mean Cartesian z over all atoms (Å)
    mean_z_mean: float = np.nan
    mean_z_std: float = np.nan
    mean_z_n: int = 0

    # Corrugation amplitude = AA − AB layer separation (Å)
    corr_mean: float = np.nan
    corr_std: float = np.nan
    corr_n: int = 0

    # Domain wall width (Å) from middle two of four fitted peak centers
    dw_mean: float = np.nan
    dw_std: float = np.nan
    dw_n: int = 0

    # Largest of four fitted cross-section displacement peaks (Å)
    max_disp_mean: float = np.nan
    max_disp_std: float = np.nan
    max_disp_n: int = 0

    # Local twist angle statistics
    lt_mean: float = np.nan
    lt_std: float = np.nan
    lt_n: int = 0                   # samples with ≥1 AA site with NNs

    # Mean γ_max over SP stacking sites (fraction; plot as %)
    gamma_max_mean: float = np.nan
    gamma_max_std: float = np.nan
    gamma_max_n: int = 0

    # Elastic plate Fourier coeffs A1..A12 (top layer), Å
    elastic_mean: np.ndarray = field(
        default_factory=lambda: np.full(N_ELASTIC_COEFFS, np.nan),
    )
    elastic_std: np.ndarray = field(
        default_factory=lambda: np.full(N_ELASTIC_COEFFS, np.nan),
    )
    elastic_n: int = 0

    # Cell vector lengths from the first gated sample (Å; cell is fixed)
    a1_len: float = np.nan
    a2_len: float = np.nan

    # Atom count of the TBLG cell (from relaxed frame; same for all samples)
    n_atoms: int = 0


# ---------------------------------------------------------------------------
# PBC-aware 2-D geometry helpers
# ---------------------------------------------------------------------------

def _frac_to_cart_2d(frac: np.ndarray, cell_2d: np.ndarray) -> np.ndarray:
    """Convert (N, 2) fractional → Cartesian using the 2×2 cell matrix."""
    return frac @ cell_2d


def _mic_vectors(
    diffs: np.ndarray,
    cell: np.ndarray,
    *,
    pbc=(True, True, False),
) -> np.ndarray:
    """Minimum-image Cartesian vectors for an ``(N, 3)`` difference array."""
    from ase.geometry import find_mic

    diffs = np.asarray(diffs, dtype=float)
    if diffs.ndim == 1:
        diffs = diffs.reshape(1, -1)
    mic, _ = find_mic(diffs, np.asarray(cell, dtype=float), pbc=list(pbc))
    return np.asarray(mic, dtype=float)


# ---------------------------------------------------------------------------
# Layer split / stacking / separations (single pass over positions)
# ---------------------------------------------------------------------------

def _split_layers(pos: np.ndarray):
    """Return boolean masks for top and bottom layers."""
    z_mean = float(np.mean(pos[:, 2]))
    top_mask = pos[:, 2] > z_mean
    bot_mask = pos[:, 2] < z_mean
    return top_mask, bot_mask, z_mean


def identify_stacking_atoms(relaxed_atoms) -> Tuple[int, int]:
    """Return the AA and AB representative atom indices from the relaxed frame.

    AA site: the top-layer atom with the **largest** interlayer separation
    ``2*(z_i − mean(z))``.  In relaxed TBLG the layers buckle outward at AA
    sites, so these atoms sit highest.

    AB site: the top-layer atom with the **smallest** interlayer separation.
    AB/SP hollow sites are pulled inward and sit lowest.
    """
    pos = np.asarray(relaxed_atoms.get_positions(wrap=False), dtype=float)
    top_mask, _, z_mean = _split_layers(pos)
    top_idx = np.where(top_mask)[0]
    sep = 2.0 * (pos[top_idx, 2] - z_mean)
    aa_idx = int(top_idx[np.argmax(sep)])
    ab_idx = int(top_idx[np.argmin(sep)])
    return aa_idx, ab_idx


def relaxed_layer_metrics(relaxed_atoms) -> Dict:
    """AA/AB sep, mean sep, mean z, corrugation, indices, and atom count."""
    pos = np.asarray(relaxed_atoms.get_positions(wrap=False), dtype=float)
    top_mask, _, z_mean = _split_layers(pos)
    top_idx = np.where(top_mask)[0]
    if top_idx.size < 1:
        raise ValueError("no top-layer atoms found")
    sep_top = 2.0 * (pos[top_idx, 2] - z_mean)
    aa_local = int(np.argmax(sep_top))
    ab_local = int(np.argmin(sep_top))
    aa_sep = float(sep_top[aa_local])
    ab_sep = float(sep_top[ab_local])
    return {
        "aa_idx": int(top_idx[aa_local]),
        "ab_idx": int(top_idx[ab_local]),
        "aa_sep": aa_sep,
        "ab_sep": ab_sep,
        "mean_sep": float(np.mean(np.abs(sep_top))),
        "mean_z": z_mean,
        "corrugation": aa_sep - ab_sep,
        "n_atoms": int(pos.shape[0]),
    }


def layer_sep_for_indices(relaxed_atoms, atom_idx: np.ndarray) -> np.ndarray:
    """Compute ``2*(z[atom_idx] - mean(z))`` (Å) for *atom_idx* atoms."""
    pos = np.asarray(relaxed_atoms.get_positions(wrap=False), dtype=float)
    z_mean = float(np.mean(pos[:, 2]))
    return 2.0 * (pos[atom_idx, 2] - z_mean)


def mean_z_all_atoms(relaxed_atoms) -> float:
    """Mean Cartesian *z* (Å) over all atoms in the relaxed structure."""
    pos = np.asarray(relaxed_atoms.get_positions(wrap=False), dtype=float)
    return float(np.mean(pos[:, 2]))


def mean_top_layer_interlayer_sep(relaxed_atoms) -> float:
    """Mean interlayer separation (Å) over top-layer atoms in the moiré cell."""
    pos = np.asarray(relaxed_atoms.get_positions(wrap=False), dtype=float)
    top_mask, _, z_mean = _split_layers(pos)
    if int(np.count_nonzero(top_mask)) < 1:
        return float("nan")
    sep = 2.0 * np.abs(pos[top_mask, 2] - z_mean)
    return float(np.mean(sep))


def cell_vector_lengths(atoms) -> Tuple[float, float]:
    """Return ``(|a₁|, |a₂|)`` from the first two lattice vectors (Å)."""
    cell = np.asarray(atoms.get_cell(), dtype=float)
    return float(np.linalg.norm(cell[0])), float(np.linalg.norm(cell[1]))


# ---------------------------------------------------------------------------
# Local twist angle
# ---------------------------------------------------------------------------

def _inplane_nn_indices(
    atoms,
    center_idx: int,
    layer_mask: np.ndarray,
    nn_cut: float,
) -> np.ndarray:
    """Global indices of in-plane NNs of *center_idx* within *nn_cut* Å (MIC).

    Only atoms flagged by *layer_mask* are considered.
    """
    pos = np.asarray(atoms.get_positions(wrap=False), dtype=float)
    cell = np.asarray(atoms.get_cell(), dtype=float)

    candidate_idx = np.where(layer_mask)[0]
    candidate_idx = candidate_idx[candidate_idx != center_idx]
    if candidate_idx.size == 0:
        return candidate_idx

    diffs = pos[candidate_idx] - pos[center_idx]
    mic = _mic_vectors(diffs, cell, pbc=(True, True, False))
    dists = np.linalg.norm(mic[:, :2], axis=1)
    return candidate_idx[dists < nn_cut]


def local_twist_at_aa_sites(
    initial_atoms,
    relaxed_atoms,
    aa_top_idx: np.ndarray,
    theta_initial_deg: float,
    nn_cut: float = DEFAULT_NN_CUT,
) -> np.ndarray:
    """Compute the local twist angle (degrees) at each AA-stacking site.

    For each AA top-layer atom *i*:
    1. Find its 3 nearest top-layer neighbours in the *unrelaxed* frame.
    2. For each neighbour *j_k*, compute the in-plane rotation of the bond
       vector ``pos_jk − pos_i`` between the unrelaxed and relaxed frames
       (minimum-image convention / PBC).
    3. The local twist angle is ``θ_initial + mean_k(Δφ_k)``.

    Parameters
    ----------
    initial_atoms, relaxed_atoms : ase.Atoms
        Initial and relaxed frames (must have the same atom ordering).
    aa_top_idx : ndarray
        Global indices of AA top-layer atoms (from identify_stacking_atoms).
    theta_initial_deg : float
        Nominal twist angle of this structure.
    nn_cut : float
        In-plane NN search radius (Å).

    Returns
    -------
    local_twists : ndarray, shape (n_sites,) — one value per AA site.
        Sites with fewer than 2 NNs are skipped (not included in the output).
    """
    pos0 = np.asarray(initial_atoms.get_positions(wrap=False), dtype=float)
    pos1 = np.asarray(relaxed_atoms.get_positions(wrap=False), dtype=float)
    cell0 = np.asarray(initial_atoms.get_cell(), dtype=float)
    cell1 = np.asarray(relaxed_atoms.get_cell(), dtype=float)

    top_mask0 = pos0[:, 2] > float(np.mean(pos0[:, 2]))

    local_twists: List[float] = []

    for i in aa_top_idx:
        # NNs identified from the unrelaxed frame
        nn_idx = _inplane_nn_indices(initial_atoms, int(i), top_mask0, nn_cut)
        if len(nn_idx) < 2:
            continue

        delta_phis: List[float] = []
        for j in nn_idx:
            # Bond vectors with full-cell MIC (handles triclinic PBC correctly)
            d0 = _mic_vectors(pos0[j] - pos0[i], cell0, pbc=(True, True, False))[0, :2]
            d1 = _mic_vectors(pos1[j] - pos1[i], cell1, pbc=(True, True, False))[0, :2]

            # Rotation of bond vector between frames
            cross_z = float(d0[0] * d1[1] - d0[1] * d1[0])
            dot_val = float(np.dot(d0, d1))
            delta_phis.append(np.degrees(np.arctan2(cross_z, dot_val)))

        if delta_phis:
            local_twists.append(theta_initial_deg + float(np.mean(delta_phis)))

    return np.asarray(local_twists, dtype=float)


def gamma_max_in_sp_regions(
    atoms_init,
    atoms_rel,
    theta_deg: float,
    *,
    smooth_sigma: float = SMOOTH_SIGMA,
    gamma_ctx: Optional[GammaMaxContext] = None,
) -> Tuple[float, GammaMaxContext, bool]:
    """Mean ``γ_max`` over GSFE SP sites (fraction, not %).

    Builds ``GammaMaxContext`` once (partners, ``M``, initial stacking,
    ASE neighbor lists) and reuses it for later samples at the same twist.
    Skips bond-twist and SP-wall ``s_xy``/``s_yx`` work.
    """
    del theta_deg  # stacking labels come from relaxed registry, not θ
    if gamma_ctx is None:
        gamma_ctx = build_gamma_max_context(atoms_init, atoms_rel)
    gamma, rejected = gamma_max_sp_from_relaxed(
        atoms_rel, gamma_ctx, smooth_sigma=smooth_sigma,
    )
    return float(gamma), gamma_ctx, bool(rejected)


# ---------------------------------------------------------------------------
# Domain wall width / max intralayer displacement
# ---------------------------------------------------------------------------

def fit_intralayer_displacement_peaks(
    path_len: np.ndarray,
    displacement: np.ndarray,
    *,
    stacking_fractions: np.ndarray = STACKING_FRACTIONS,
    fit_half_width: float = DISP_PEAK_FIT_HALF_WIDTH,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fit one displacement-magnitude peak between each pair of stackings.

    The moiré diagonal has stackings at path fractions
    ``[0, 0.33, 0.5, 0.66, 1]`` (AA, AB, SP, BA, AA), hence four known
    intervals containing one displacement peak each.  In every interval, find
    the sampled maximum and fit ``baseline + amplitude * Gaussian`` to points
    within ``fit_half_width`` Å of it.

    Returns
    -------
    centers, heights
        Fitted peak centers (Å along the path) and fitted peak heights (Å).
        A failed fit falls back to that interval's sampled maximum.
    """
    path_len = np.asarray(path_len, dtype=float).ravel()
    displacement = np.asarray(displacement, dtype=float).ravel()
    m = np.isfinite(path_len) & np.isfinite(displacement)
    path_len, displacement = path_len[m], displacement[m]
    fractions = np.asarray(stacking_fractions, dtype=float).ravel()
    n_peaks = fractions.size - 1
    centers = np.full(n_peaks, np.nan, dtype=float)
    heights = np.full(n_peaks, np.nan, dtype=float)
    if path_len.size < 5 or n_peaks < 1:
        return centers, heights

    total_len = float(path_len[-1])
    dx = float(np.median(np.diff(path_len)))

    def gaussian(
        x: np.ndarray, baseline: float, amplitude: float, center: float, sigma: float,
    ) -> np.ndarray:
        return baseline + amplitude * np.exp(-0.5 * ((x - center) / sigma) ** 2)

    for i, (f_lo, f_hi) in enumerate(zip(fractions[:-1], fractions[1:])):
        x_lo, x_hi = float(f_lo * total_len), float(f_hi * total_len)
        section = (path_len >= x_lo) & (path_len <= x_hi)
        section_idx = np.flatnonzero(section)
        if section_idx.size == 0:
            continue

        peak_idx = int(section_idx[np.argmax(displacement[section_idx])])
        peak_x = float(path_len[peak_idx])
        peak_y = float(displacement[peak_idx])
        fit_mask = section & (np.abs(path_len - peak_x) <= float(fit_half_width))
        x_fit, y_fit = path_len[fit_mask], displacement[fit_mask]

        # Always retain a deterministic section-maximum fallback.
        centers[i], heights[i] = peak_x, peak_y
        if x_fit.size < 5:
            continue

        baseline0 = max(0.0, float(np.min(y_fit)))
        amplitude0 = max(peak_y - baseline0, np.finfo(float).eps)
        interval_width = max(x_hi - x_lo, dx)
        try:
            popt, _ = curve_fit(
                gaussian,
                x_fit,
                y_fit,
                p0=(baseline0, amplitude0, peak_x, min(4.0, interval_width / 4.0)),
                bounds=(
                    (0.0, 0.0, x_lo, max(dx / 2.0, 1e-3)),
                    (
                        max(2.0 * peak_y, 1e-6),
                        max(2.0 * peak_y, 1e-6),
                        x_hi,
                        interval_width,
                    ),
                ),
                maxfev=10_000,
            )
        except (RuntimeError, ValueError, FloatingPointError):
            continue

        centers[i] = float(popt[2])
        heights[i] = float(popt[0] + popt[1])

    return centers, heights


def displacement_metrics_from_peak_fits(
    path_len: np.ndarray,
    displacement: np.ndarray,
) -> Tuple[float, float]:
    """Return ``(domain-wall width, max displacement)`` from four peak fits."""
    centers, heights = fit_intralayer_displacement_peaks(path_len, displacement)
    if centers.size < 4 or not np.all(np.isfinite(centers)):
        dw_width = float("nan")
    else:
        dw_width = float(abs(centers[2] - centers[1]))
    max_disp = (
        float(np.max(heights[np.isfinite(heights)]))
        if np.any(np.isfinite(heights))
        else float("nan")
    )
    return dw_width, max_disp


# ---------------------------------------------------------------------------
# Per-sample processing
# ---------------------------------------------------------------------------

def read_both_frames(traj_path: Path):
    """Return ``(initial_atoms, relaxed_atoms)`` without loading intermediate frames."""
    return read_initial_and_relaxed_frames(traj_path)


def process_sample(
    traj_path: Path,
    theta_deg: float,
    nn_cut: float,
    *,
    npoints: int = DEFAULT_NPOINTS,
    fmax_max: float = DEFAULT_FMAX_MAX,
    gamma_ctx: Optional[GammaMaxContext] = None,
) -> Tuple[Optional[Dict], Optional[GammaMaxContext]]:
    """Extract stacking statistics from one trajectory file.

    Returns ``(result_dict_or_None, gamma_ctx)``.  ``GammaMaxContext``
    (partners, ``M``, neighbors) is built once and reused at this twist.

    Inclusion rule (same as ``plot_tblg_cross_section_ensemble``): require
    saved forces on the relaxed frame with
    ``np.max(atoms.get_forces()) ≤ fmax_max``.
    """
    try:
        initial, relaxed = read_both_frames(traj_path)
    except Exception as exc:
        print(f"    skip {traj_path.name}: {exc}", file=sys.stderr)
        return None, gamma_ctx

    if not _passes_fmax_gate(relaxed, traj_path, fmax_max=fmax_max):
        return None, gamma_ctx

    try:
        layer = relaxed_layer_metrics(relaxed)
    except Exception as exc:
        print(f"    stacking id failed {traj_path.name}: {exc}", file=sys.stderr)
        return None, gamma_ctx

    a1_len, a2_len = cell_vector_lengths(initial)
    result: Dict = {
        "aa_sep": layer["aa_sep"],
        "ab_sep": layer["ab_sep"],
        "mean_sep": layer["mean_sep"],
        "mean_z": layer["mean_z"],
        "corrugation": layer["corrugation"],
        "n_atoms": layer["n_atoms"],
        "a1_len": a1_len,
        "a2_len": a2_len,
        **{f"elastic_A{i}": float("nan") for i in range(1, N_ELASTIC_COEFFS + 1)},
        "dw_width": float("nan"),
        "max_intralayer_disp": float("nan"),
        "local_twist": float("nan"),
        "gamma_max": float("nan"),
        "gamma_max_outlier": False,
    }

    try:
        path_len, disp = get_intralayer_displacement_cross_sect(
            initial, relaxed, npoints=npoints,
        )
        dw_width, max_disp = displacement_metrics_from_peak_fits(path_len, disp)
        result["dw_width"] = dw_width
        result["max_intralayer_disp"] = max_disp
    except Exception as exc:
        print(f"    displacement peak fits failed {traj_path.name}: {exc}", file=sys.stderr)

    try:
        ltwists = local_twist_at_aa_sites(
            initial, relaxed, np.array([layer["aa_idx"]]), theta_deg, nn_cut=nn_cut,
        )
        if len(ltwists) > 0:
            result["local_twist"] = float(np.mean(ltwists))
    except Exception as exc:
        print(f"    twist calc failed {traj_path.name}: {exc}", file=sys.stderr)

    try:
        gamma, gamma_ctx, rejected = gamma_max_in_sp_regions(
            initial, relaxed, theta_deg, gamma_ctx=gamma_ctx,
        )
        result["gamma_max"] = gamma
        result["gamma_max_outlier"] = bool(rejected)
    except Exception as exc:
        print(f"    gamma_max (SP) failed {traj_path.name}: {exc}", file=sys.stderr)

    try:
        coeffs = top_layer_elastic_coeffs(initial, relaxed, num_mode=3)
        for i, val in enumerate(coeffs, start=1):
            result[f"elastic_A{i}"] = float(val)
    except Exception as exc:
        print(f"    elastic basis failed {traj_path.name}: {exc}", file=sys.stderr)

    return result, gamma_ctx


# ---------------------------------------------------------------------------
# Ensemble-level aggregation
# ---------------------------------------------------------------------------

def _values_within_n_std(values: Sequence[float], n_std: float = 5.0) -> List[float]:
    """Drop entries more than ``n_std`` sample stds from the mean."""
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 2:
        return [float(x) for x in arr]
    mu = float(np.mean(arr))
    sig = float(np.std(arr, ddof=1))
    if not np.isfinite(sig) or sig <= 0.0:
        return [float(x) for x in arr]
    keep = np.abs(arr - mu) <= n_std * sig
    return [float(x) for x in arr[keep]]


def _values_within_n_mad(values: Sequence[float], n_mad: float = 5.0) -> List[float]:
    """Drop entries more than ``n_mad`` robust MADs from the median.

    Uses the consistency factor ``1.4826`` so the scale matches a normal
    std.  Falls back to :func:`_values_within_n_std` when MAD is zero.
    """
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 3:
        return [float(x) for x in arr]
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    if not np.isfinite(mad) or mad <= 0.0:
        return _values_within_n_std(arr, n_std=float(n_mad))
    scale = 1.4826 * mad
    keep = np.abs(arr - med) <= float(n_mad) * scale
    n_drop = int(arr.size - int(np.count_nonzero(keep)))
    if n_drop:
        print(
            f"    MAD-clip dropped {n_drop}/{arr.size} outlier(s) "
            f"(n_mad={n_mad:g})",
            flush=True,
        )
    return [float(x) for x in arr[keep]]


def _mean_std_n(values: Sequence[float]) -> Tuple[float, float, int]:
    """Return ``(mean, std, n)``; NaNs if empty. ``std=0`` when ``n==1``."""
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    n = int(arr.size)
    if n == 0:
        return float("nan"), float("nan"), 0
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    return mean, std, n


_SAMPLE_METRIC_KEYS: Tuple[str, ...] = (
    "aa_sep",
    "ab_sep",
    "mean_sep",
    "mean_z",
    "corrugation",
    "dw_width",
    "max_intralayer_disp",
    "local_twist",
    "gamma_max",
    *(f"elastic_A{i}" for i in range(1, N_ELASTIC_COEFFS + 1)),
)

# AngleStats field prefixes for each sample-metric key
# Maps sample-metric bucket key → AngleStats attribute prefix.
# AA/AB use ``aa_n`` / ``ab_n`` (not ``aa_sep_n`` / ``ab_sep_n``).
_STATS_FIELD_PREFIX: Dict[str, Tuple[str, str, str]] = {
    "aa_sep": ("aa_sep_mean", "aa_sep_std", "aa_n"),
    "ab_sep": ("ab_sep_mean", "ab_sep_std", "ab_n"),
    "mean_sep": ("mean_sep_mean", "mean_sep_std", "mean_sep_n"),
    "mean_z": ("mean_z_mean", "mean_z_std", "mean_z_n"),
    "corrugation": ("corr_mean", "corr_std", "corr_n"),
    "dw_width": ("dw_mean", "dw_std", "dw_n"),
    "max_intralayer_disp": ("max_disp_mean", "max_disp_std", "max_disp_n"),
    "local_twist": ("lt_mean", "lt_std", "lt_n"),
    "gamma_max": ("gamma_max_mean", "gamma_max_std", "gamma_max_n"),
}

# Mean±std clip (sensitive to outliers that inflate σ)
_OUTLIER_CLIP_KEYS = frozenset({
    "dw_width", "max_intralayer_disp", "gamma_max",
})
# Robust MAD clip for CV spikes in AA/AB sep and local twist at AA
_OUTLIER_MAD_CLIP_KEYS = frozenset({
    "aa_sep", "ab_sep", "local_twist",
})


def compute_angle_stats(
    traj_paths: List[Path],
    theta_deg: float,
    nn_cut: float,
    *,
    npoints: int = DEFAULT_NPOINTS,
    fmax_max: float = DEFAULT_FMAX_MAX,
) -> AngleStats:
    """Collect per-sample results and compute ensemble mean ± std.

    Each trajectory is read once (initial + final frames only).  γ_max
    geometry / neighbor lists are built once and reused for all samples.
    """
    buckets: Dict[str, List[float]] = {k: [] for k in _SAMPLE_METRIC_KEYS}
    n_atoms = 0
    a1_len = float("nan")
    a2_len = float("nan")
    gamma_ctx: Optional[GammaMaxContext] = None
    n_gamma_outliers = 0
    n_done = 0
    n_paths = len(traj_paths)

    for tp in traj_paths:
        res, gamma_ctx = process_sample(
            tp,
            theta_deg,
            nn_cut,
            npoints=npoints,
            fmax_max=fmax_max,
            gamma_ctx=gamma_ctx,
        )
        n_done += 1
        if n_done == 1 or n_done % 25 == 0 or n_done == n_paths:
            print(
                f"    processed {n_done}/{n_paths} trajectories …",
                flush=True,
            )
        if res is None:
            continue
        if bool(res.get("gamma_max_outlier", False)):
            n_gamma_outliers += 1
        if n_atoms <= 0 and int(res.get("n_atoms", 0)) > 0:
            n_atoms = int(res["n_atoms"])
        if not np.isfinite(a1_len):
            a1_len = float(res.get("a1_len", np.nan))
            a2_len = float(res.get("a2_len", np.nan))
        for key in _SAMPLE_METRIC_KEYS:
            val = res.get(key, np.nan)
            if np.isfinite(val):
                buckets[key].append(float(val))

    if n_gamma_outliers:
        print(
            f"    dropped {n_gamma_outliers} γ_max sample(s) with SP atom "
            f"> {100.0 * GAMMA_MAX_SP_ATOM_CAP:.0f}%",
            flush=True,
        )

    for key in _OUTLIER_CLIP_KEYS:
        buckets[key] = _values_within_n_std(buckets[key])
    for key in _OUTLIER_MAD_CLIP_KEYS:
        buckets[key] = _values_within_n_mad(buckets[key])

    stats = AngleStats(
        theta=theta_deg,
        n_atoms=int(n_atoms),
        a1_len=a1_len,
        a2_len=a2_len,
    )
    for key, (mean_attr, std_attr, n_attr) in _STATS_FIELD_PREFIX.items():
        mean, std, n = _mean_std_n(buckets[key])
        setattr(stats, mean_attr, mean)
        setattr(stats, std_attr, std)
        setattr(stats, n_attr, n)

    elastic_mean = np.full(N_ELASTIC_COEFFS, np.nan, dtype=float)
    elastic_std = np.full(N_ELASTIC_COEFFS, np.nan, dtype=float)
    elastic_n = 0
    for i in range(1, N_ELASTIC_COEFFS + 1):
        mean, std, n = _mean_std_n(buckets[f"elastic_A{i}"])
        elastic_mean[i - 1] = mean
        elastic_std[i - 1] = std
        elastic_n = max(elastic_n, n)
    stats.elastic_mean = elastic_mean
    stats.elastic_std = elastic_std
    stats.elastic_n = elastic_n
    return stats


# ---------------------------------------------------------------------------
# TEM diffraction PLD (experimental A₁)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TemPldA1Point:
    """TEM diffraction PLD in-plane mode-1 amplitude at one twist angle."""
    theta_deg: float
    A1_angstrom: float
    yerr_angstrom: float


def load_tem_pld_A1_data(path: Path) -> List[TemPldA1Point]:
    """
    Load TEM PLD ``A₁`` vs twist from ``pld_amp_data_*.xlsx``.

    Columns: twist angle (degrees), PLD amplitude A1 (picometers),
    errorbar (picometers).  Values are converted to Å for plotting alongside
    the elastic-basis ``A`` coefficient.
    """
    if not path.is_file():
        print(f"  TEM PLD xlsx not found: {path}", file=sys.stderr)
        return []

    try:
        import pandas as pd
    except ImportError:
        print("  TEM PLD: pandas required to read xlsx", file=sys.stderr)
        return []

    try:
        df = pd.read_excel(path)
    except ImportError as exc:
        print(
            f"  TEM PLD: could not read {path.name} ({exc}); "
            "install openpyxl to load xlsx.",
            file=sys.stderr,
        )
        return []
    except Exception as exc:
        print(f"  TEM PLD: failed to read {path}: {exc}", file=sys.stderr)
        return []

    # Normalise column names (strip whitespace).
    df = df.rename(columns={c: str(c).strip() for c in df.columns})
    theta_col = "twist angle (degrees)"
    amp_col = "PLD amplitude, A1 (picometers)"
    err_col = "errorbar (picometers)"

    points: List[TemPldA1Point] = []
    for _, row in df.iterrows():
        try:
            theta = float(row[theta_col])
            amp_pm = float(row[amp_col])
            err_pm = float(row[err_col])
        except (KeyError, TypeError, ValueError) as exc:
            print(f"  skip TEM PLD row: {exc}", file=sys.stderr)
            continue
        if not np.isfinite(err_pm) or err_pm < 0.0:
            print(f"  skip TEM PLD θ={theta:g}°: invalid errorbar", file=sys.stderr)
            continue
        points.append(
            TemPldA1Point(
                theta_deg=theta,
                A1_angstrom=amp_pm * PM_TO_ANG,
                yerr_angstrom=err_pm * PM_TO_ANG,
            )
        )
    return sorted(points, key=lambda p: p.theta_deg)


def overlay_tem_pld_A1(
    ax: plt.Axes,
    tem_points: Sequence[TemPldA1Point],
) -> None:
    """Overlay TEM diffraction PLD ``A₁`` with error bars on *ax*."""
    if not tem_points:
        return
    thetas = np.array([p.theta_deg for p in tem_points], dtype=float)
    y = np.array([p.A1_angstrom for p in tem_points], dtype=float)
    yerr = np.array([p.yerr_angstrom for p in tem_points], dtype=float)
    ax.errorbar(
        thetas,
        y,
        yerr=yerr,
        fmt="D-",
        color=EXP_COLOR,
        ms=7,
        lw=1.8,
        capsize=4,
        label="experiment",
        zorder=4,
    )


# ---------------------------------------------------------------------------
# ARPES mean interlayer separation (experiment)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ArpesMeanLayerSepPoint:
    """ARPES-extracted mean interlayer separation at one twist angle."""
    theta_deg: float
    sep_angstrom: float
    yerr_lower: float
    yerr_upper: float


def load_arpes_mean_layer_sep_data(path: Path) -> List[ArpesMeanLayerSepPoint]:
    """
    Load ARPES mean layer separation vs twist from CSV.

    Columns: twist angle, mean layer separation (angstroms),
    errorbar max (angstroms), errorbar min (angstroms).
    """
    import csv

    if not path.is_file():
        print(f"  ARPES mean layer sep CSV not found: {path}", file=sys.stderr)
        return []

    points: List[ArpesMeanLayerSepPoint] = []
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            try:
                theta = float(str(row["twist angle"]).strip())
                sep = float(str(row["mean layer separation (angstroms)"]).strip())
                hi = float(str(row["errorbar max (angstroms)"]).strip())
                lo = float(str(row["errorbar min (angstroms)"]).strip())
            except (KeyError, TypeError, ValueError) as exc:
                print(f"  skip ARPES mean sep row: {exc}", file=sys.stderr)
                continue
            yerr_lo = sep - lo
            yerr_hi = hi - sep
            if not all(np.isfinite([theta, sep, yerr_lo, yerr_hi])):
                print(f"  skip ARPES θ={theta:g}°: non-finite values", file=sys.stderr)
                continue
            if yerr_lo < 0.0 or yerr_hi < 0.0:
                print(f"  skip ARPES θ={theta:g}°: invalid error bars", file=sys.stderr)
                continue
            points.append(
                ArpesMeanLayerSepPoint(
                    theta_deg=theta,
                    sep_angstrom=sep,
                    yerr_lower=float(yerr_lo),
                    yerr_upper=float(yerr_hi),
                )
            )
    return sorted(points, key=lambda p: p.theta_deg)


def overlay_arpes_mean_layer_sep(
    ax: plt.Axes,
    arpes_points: Sequence[ArpesMeanLayerSepPoint],
) -> None:
    """Overlay ARPES mean interlayer separation with asymmetric error bars."""
    if not arpes_points:
        return
    thetas = np.array([p.theta_deg for p in arpes_points], dtype=float)
    y = np.array([p.sep_angstrom for p in arpes_points], dtype=float)
    yerr = np.array(
        [
            [p.yerr_lower for p in arpes_points],
            [p.yerr_upper for p in arpes_points],
        ],
        dtype=float,
    )
    ax.errorbar(
        thetas,
        y,
        yerr=yerr,
        fmt="^-",
        color=EXP_COLOR,
        ms=7,
        lw=1.8,
        capsize=4,
        label="experiment",
        zorder=4,
    )


# ---------------------------------------------------------------------------
# Experimental local twist at AA / γ_max in SP (Kazmierczak strain fields)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ExpBoundPoint:
    """Experiment point with asymmetric upper/lower bounds."""
    theta_deg: float
    value: float
    yerr_lower: float
    yerr_upper: float


def _load_exp_bound_csv(
    path: Path,
    *,
    theta_col: str,
    value_col: str,
    upper_col: str = "upper bound",
    lower_col: str = "lower bound",
    label: str = "experiment CSV",
) -> List[ExpBoundPoint]:
    """Load ``θ, value, upper, lower`` CSV into asymmetric-error points."""
    import csv

    if not path.is_file():
        print(f"  {label} not found: {path}", file=sys.stderr)
        return []

    points: List[ExpBoundPoint] = []
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        field_map = {
            (str(c).strip().lower() if c is not None else ""): c
            for c in (reader.fieldnames or [])
            if c is not None and str(c).strip()
        }

        def _col(*names: str) -> Optional[str]:
            for n in names:
                key = n.strip().lower()
                if key in field_map:
                    return field_map[key]
            return None

        t_key = _col(theta_col, "initial twist")
        v_key = _col(value_col)
        u_key = _col(upper_col, "upper bound")
        l_key = _col(lower_col, "lower bound")
        if not all((t_key, v_key, u_key, l_key)):
            print(
                f"  {label}: missing columns in {path.name} "
                f"(need θ / value / upper / lower)",
                file=sys.stderr,
            )
            return []

        for row in reader:
            try:
                theta = float(str(row[t_key]).strip())
                val = float(str(row[v_key]).strip())
                upper = float(str(row[u_key]).strip())
                lower = float(str(row[l_key]).strip())
            except (KeyError, TypeError, ValueError) as exc:
                print(f"  skip {label} row: {exc}", file=sys.stderr)
                continue
            points.append(
                ExpBoundPoint(
                    theta_deg=theta,
                    value=val,
                    yerr_lower=max(0.0, val - lower),
                    yerr_upper=max(0.0, upper - val),
                )
            )
    return sorted(points, key=lambda p: p.theta_deg)


def load_local_twist_aa_exp_data(path: Path) -> List[ExpBoundPoint]:
    """Experiment: local twist at AA vs initial twist (degrees)."""
    return _load_exp_bound_csv(
        path,
        theta_col="initial twist",
        value_col="local twist aa (degrees)",
        label="local-twist AA CSV",
    )


def load_gamma_max_sp_exp_data(path: Path) -> List[ExpBoundPoint]:
    """Experiment: ``γ_max`` in SP regions vs initial twist (already in %)."""
    return _load_exp_bound_csv(
        path,
        theta_col="initial twist",
        value_col="gamma_max",
        label="gamma_max SP CSV",
    )


def overlay_exp_bound_points(
    ax: plt.Axes,
    points: Sequence[ExpBoundPoint],
    *,
    label: str = "experiment",
    marker: str = "s",
) -> None:
    """Overlay asymmetric experiment points in black."""
    if not points:
        return
    thetas = np.array([p.theta_deg for p in points], dtype=float)
    y = np.array([p.value for p in points], dtype=float)
    yerr = np.array(
        [[p.yerr_lower for p in points], [p.yerr_upper for p in points]],
        dtype=float,
    )
    ax.errorbar(
        thetas,
        y,
        yerr=yerr,
        fmt=f"{marker}-",
        color=EXP_COLOR,
        ms=7,
        lw=1.8,
        capsize=4,
        label=label,
        zorder=4,
    )


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

# (filename_stem, AngleStats mean attr, std attr, ylabel, marker, y=x ref, scale)
# Ensemble curves use ``color`` (POD blue / CV red); ``scale`` multiplies mean/std.
_MEAN_STD_PLOT_SPECS: Tuple[
    Tuple[str, str, str, str, str, bool, float], ...
] = (
    ("aa_layer_sep_vs_twist_angle", "aa_sep_mean", "aa_sep_std",
     "AA layer separation (Å)", "o", False, 1.0),
    ("ab_layer_sep_vs_twist_angle", "ab_sep_mean", "ab_sep_std",
     "AB layer separation (Å)", "s", False, 1.0),
    ("mean_layer_sep_vs_twist_angle", "mean_sep_mean", "mean_sep_std",
     "mean interlayer separation (Å)", "P", False, 1.0),
    ("mean_z_vs_twist_angle", "mean_z_mean", "mean_z_std",
     r"mean $z$ (Å)", "o", False, 1.0),
    ("corrugation_amplitude_vs_twist_angle", "corr_mean", "corr_std",
     "corrugation amplitude (Å)", "^", False, 1.0),
    ("dw_width_vs_twist_angle", "dw_mean", "dw_std",
     "domain wall width (Å)", "D", False, 1.0),
    ("max_intralayer_disp_vs_twist_angle", "max_disp_mean", "max_disp_std",
     r"max intralayer disp. mag. (Å)", "v", False, 1.0),
    ("local_twist_vs_twist_angle", "lt_mean", "lt_std",
     "twist angle at AA stacking (°)", "o", True, 1.0),
    ("gamma_max_sp_vs_twist_angle", "gamma_max_mean", "gamma_max_std",
     r"mean SP $\gamma_{\mathrm{max}}$ (%)", "o", False, 100.0),
)


def _plot_mean_std_vs_twist(
    thetas: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    *,
    ylabel: str,
    out_path: Path,
    marker: str = "o",
    reference_y_equals_x: bool = False,
    dpi: int = 150,
    scale: float = 1.0,
    color: str = POD_COLOR,
    arpes_mean_sep_points: Optional[Sequence[ArpesMeanLayerSepPoint]] = None,
    exp_bound_points: Optional[Sequence[ExpBoundPoint]] = None,
) -> None:
    """Single ensemble mean ± std curve vs twist; optional black experiment."""
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    xlabel = r"Initial twist angle $\theta$ (°)"
    has_curve = False

    valid = np.isfinite(mean)
    if valid.any():
        has_curve = True
        t_v = thetas[valid]
        m_v = float(scale) * mean[valid]
        s_v = float(scale) * std[valid]
        ax.plot(t_v, m_v, f"{marker}-", color=color, label=MU_PRED_LABEL)
        ax.fill_between(
            t_v, m_v - s_v, m_v + s_v,
            color=color, alpha=0.3, label=SIGMA_LABEL,
        )
        if reference_y_equals_x:
            theta_range = np.array([float(t_v.min()), float(t_v.max())])
            ax.plot(
                theta_range, theta_range, "k--", linewidth=0.8, alpha=0.6,
                label=r"$\theta_\mathrm{local} = \theta_\mathrm{initial}$",
            )

    if arpes_mean_sep_points:
        overlay_arpes_mean_layer_sep(ax, arpes_mean_sep_points)
    if exp_bound_points:
        overlay_exp_bound_points(ax, exp_bound_points)

    if has_curve or arpes_mean_sep_points or exp_bound_points:
        ax.legend(prop={"family": CSFONT["fontname"], "size": LEGEND_FONTSIZE})

    ax.set_xlabel(xlabel, fontdict=CSFONT)
    ax.set_ylabel(ylabel, fontdict=CSFONT)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  Wrote {out_path}", flush=True)


def _report_structure_zscore(
    stem: str,
    thetas: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    *,
    scale: float = 1.0,
    arpes_mean_sep_points: Optional[Sequence[ArpesMeanLayerSepPoint]] = None,
    exp_bound_points: Optional[Sequence[ExpBoundPoint]] = None,
    tem_pld_points: Optional[Sequence[TemPldA1Point]] = None,
    metric_label: Optional[str] = None,
) -> None:
    """Print z-scores when this figure has an experimental overlay."""
    label = metric_label or stem
    if arpes_mean_sep_points:
        zres = compute_zscores(
            thetas,
            mean,
            std,
            [p.theta_deg for p in arpes_mean_sep_points],
            [p.sep_angstrom for p in arpes_mean_sep_points],
            [
                asymmetric_sigma(p.yerr_lower, p.yerr_upper)
                for p in arpes_mean_sep_points
            ],
            metric=label,
            scale=scale,
        )
        print_zscore_report(zres)
        return
    if exp_bound_points:
        zres = compute_zscores(
            thetas,
            mean,
            std,
            [p.theta_deg for p in exp_bound_points],
            [p.value for p in exp_bound_points],
            [
                asymmetric_sigma(p.yerr_lower, p.yerr_upper)
                for p in exp_bound_points
            ],
            metric=label,
            scale=scale,
        )
        print_zscore_report(zres)
        return
    if tem_pld_points:
        zres = compute_zscores(
            thetas,
            mean,
            std,
            [p.theta_deg for p in tem_pld_points],
            [p.A1_angstrom for p in tem_pld_points],
            [p.yerr_angstrom for p in tem_pld_points],
            metric=label,
            scale=scale,
        )
        print_zscore_report(zres)


def write_mean_std_figures(
    stats_list: List[AngleStats],
    out_dir: Path,
    *,
    dpi: int = 150,
    enabled: Optional[Dict[str, bool]] = None,
    color: str = POD_COLOR,
    arpes_mean_sep_points: Optional[Sequence[ArpesMeanLayerSepPoint]] = None,
    local_twist_exp_points: Optional[Sequence[ExpBoundPoint]] = None,
    gamma_max_exp_points: Optional[Sequence[ExpBoundPoint]] = None,
) -> None:
    """Write all standard mean±std vs-twist figures (skips disabled stems)."""
    enabled = enabled or {}
    stats_list = sorted(stats_list, key=lambda s: s.theta)
    thetas = np.array([s.theta for s in stats_list], dtype=float)
    for stem, mean_attr, std_attr, ylabel, marker, yeqx, scale in _MEAN_STD_PLOT_SPECS:
        if not enabled.get(stem, True):
            continue
        mean = np.array([getattr(s, mean_attr) for s in stats_list], dtype=float)
        std = np.array([getattr(s, std_attr) for s in stats_list], dtype=float)
        exp_pts = None
        if stem == "local_twist_vs_twist_angle":
            exp_pts = local_twist_exp_points
        elif stem == "gamma_max_sp_vs_twist_angle":
            exp_pts = gamma_max_exp_points
        _plot_mean_std_vs_twist(
            thetas, mean, std,
            ylabel=ylabel,
            out_path=out_dir / f"{stem}.png",
            marker=marker,
            reference_y_equals_x=yeqx,
            dpi=dpi,
            scale=scale,
            color=color,
            arpes_mean_sep_points=(
                arpes_mean_sep_points
                if stem == "mean_layer_sep_vs_twist_angle"
                else None
            ),
            exp_bound_points=exp_pts,
        )
        _report_structure_zscore(
            stem,
            thetas,
            mean,
            std,
            scale=scale,
            arpes_mean_sep_points=(
                arpes_mean_sep_points
                if stem == "mean_layer_sep_vs_twist_angle"
                else None
            ),
            exp_bound_points=exp_pts,
            metric_label={
                "mean_layer_sep_vs_twist_angle": "mean interlayer separation",
                "local_twist_vs_twist_angle": "local twist at AA",
                "gamma_max_sp_vs_twist_angle": "mean SP γ_max",
            }.get(stem, stem),
        )


def _elastic_group_label(coeff_indices: Sequence[int]) -> str:
    """LaTeX label for a coefficient group, e.g. ``$A_{1,2,3}$``."""
    idx_lab = ",".join(str(int(i)) for i in coeff_indices)
    return rf"$A_{{{idx_lab}}}$"


def _plot_elastic_group_vs_twist(
    stats_list: List[AngleStats],
    coeff_indices: Sequence[int],
    *,
    ylabel: str,
    out_path: Path,
    dpi: int = 150,
    color: str = POD_COLOR,
    tem_pld_points: Optional[Sequence[TemPldA1Point]] = None,
) -> None:
    """Plot mean±std of the group-averaged elastic coefficient vs twist.

    For indices ``(i, j, k)`` the plotted value at each twist is
    ``(A_i + A_j + A_k) / 3``, labeled ``$A_{i,j,k}$``.  Ensemble std is
    the mean of the three per-coefficient stds (modes are near-redundant).
    """
    stats_list = sorted(stats_list, key=lambda s: s.theta)
    thetas = np.array([s.theta for s in stats_list], dtype=float)
    idxs = tuple(int(i) for i in coeff_indices)
    label = _elastic_group_label(idxs)

    means = np.array(
        [
            [s.elastic_mean[i - 1] for i in idxs]
            for s in stats_list
        ],
        dtype=float,
    )
    stds = np.array(
        [
            [s.elastic_std[i - 1] for i in idxs]
            for s in stats_list
        ],
        dtype=float,
    )
    mean = np.nanmean(means, axis=1)
    std = np.nanmean(stds, axis=1)

    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    xlabel = r"Initial twist angle $\theta$ (°)"
    has_curve = False

    valid = np.isfinite(mean)
    if valid.any():
        has_curve = True
        t_v = thetas[valid]
        m_v = mean[valid]
        s_v = std[valid]
        ax.plot(t_v, m_v, "o-", color=color, label=MU_PRED_LABEL)
        ax.fill_between(
            t_v,
            m_v - s_v,
            m_v + s_v,
            color=color,
            alpha=0.25,
            label=SIGMA_LABEL,
        )

    if tem_pld_points and 1 in idxs:
        overlay_tem_pld_A1(ax, tem_pld_points)
        # Compare TEM A₁ to model A₁ (not the A₁₋₃ group average).
        a1_mean = np.array([s.elastic_mean[0] for s in stats_list], dtype=float)
        a1_std = np.array([s.elastic_std[0] for s in stats_list], dtype=float)
        _report_structure_zscore(
            "elastic_A1_vs_TEM_PLD",
            thetas,
            a1_mean,
            a1_std,
            tem_pld_points=tem_pld_points,
            metric_label="elastic A₁ vs TEM PLD",
        )

    if has_curve or tem_pld_points:
        ax.legend(prop={"family": CSFONT["fontname"], "size": LEGEND_FONTSIZE})

    ax.set_xlabel(xlabel, fontdict=CSFONT)
    ax.set_ylabel(ylabel, fontdict=CSFONT)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  Wrote {out_path}", flush=True)


def write_elastic_basis_group_figures(
    stats_list: List[AngleStats],
    out_dir: Path,
    *,
    dpi: int = 150,
    color: str = POD_COLOR,
    tem_pld_points: Optional[Sequence[TemPldA1Point]] = None,
) -> None:
    """Write the four elastic-basis coefficient-group figures."""
    for stem, coeff_indices, ylabel in _ELASTIC_GROUP_SPECS:
        _plot_elastic_group_vs_twist(
            stats_list,
            coeff_indices,
            ylabel=ylabel,
            out_path=out_dir / f"{stem}.png",
            dpi=dpi,
            color=color,
            tem_pld_points=(
                tem_pld_points if coeff_indices == (1, 2, 3) else None
            ),
        )


def _rel_uncertainty(
    mean: np.ndarray,
    std: np.ndarray,
    *,
    offset: float | np.ndarray = 0.0,
) -> np.ndarray:
    """Relative uncertainty ``σ / |μ − offset|``; NaN where the denom is ~0."""
    mean = np.asarray(mean, dtype=float)
    std = np.asarray(std, dtype=float)
    denom = mean - np.asarray(offset, dtype=float)
    out = np.full_like(mean, np.nan, dtype=float)
    ok = np.isfinite(mean) & np.isfinite(std) & np.isfinite(denom) & (np.abs(denom) > 1e-15)
    out[ok] = std[ok] / np.abs(denom[ok])
    return out


def plot_rel_uncertainty_vs_twist(
    stats_list: List[AngleStats],
    out_path: Path,
    dpi: int = 150,
    *,
    color: str = POD_COLOR,
    aa_eq_sep: float = AA_EQ_LAYER_SEP,
    ab_eq_sep: float = AB_EQ_LAYER_SEP,
) -> None:
    """Relative uncertainty vs twist for the main structural metrics.

    AA/AB layer separations use ``σ / |μ − d_eq|`` with the primitive
    untwisted bilayer equilibria ``aa_eq_sep`` / ``ab_eq_sep``.  Local
    twist at AA uses ``σ / |μ − θ_initial|``.  Other quantities use
    ``σ / |μ|``.

    Colors and markers: distinct markers; ensemble color is POD blue / CV red.
    """
    stats_list = sorted(stats_list, key=lambda s: s.theta)
    thetas = np.array([s.theta for s in stats_list], dtype=float)

    # offset: scalar equilibrium / zero, or None → use θ_initial per point
    series = [
        ("AA layer separation", "aa_sep_mean", "aa_sep_std", "o", float(aa_eq_sep)),
        ("AB layer separation", "ab_sep_mean", "ab_sep_std", "s", float(ab_eq_sep)),
        ("twist angle at AA stacking", "lt_mean", "lt_std", "^", None),
        ("domain wall width", "dw_mean", "dw_std", "D", 0.0),
        ("max intralayer disp. mag.", "max_disp_mean", "max_disp_std", "v", 0.0),
    ]

    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    xlabel = r"Initial twist angle $\theta$ (°)"
    for label, mean_attr, std_attr, marker, offset in series:
        mean = np.array([getattr(s, mean_attr) for s in stats_list], dtype=float)
        std = np.array([getattr(s, std_attr) for s in stats_list], dtype=float)
        off = thetas if offset is None else offset
        rel = _rel_uncertainty(mean, std, offset=off)
        valid = np.isfinite(rel)
        if not valid.any():
            continue
        ax.plot(
            thetas[valid],
            rel[valid],
            f"{marker}-",
            color=color,
            label=label,
        )

    ax.set_xlabel(xlabel, fontdict=CSFONT)
    ax.set_ylabel(r"rel. uncertainty", fontdict=CSFONT)
    ax.grid(True, alpha=0.3)
    ax.legend(prop={"family": CSFONT["fontname"], "size": LEGEND_FONTSIZE})
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  Wrote {out_path}", flush=True)


def plot_cell_vector_lengths_vs_twist(
    stats_list: List[AngleStats],
    out_path: Path,
    dpi: int = 150,
    *,
    color: str = POD_COLOR,
) -> None:
    """Plot ``|a₁|`` and ``|a₂|`` vs twist from lengths captured during stats."""
    stats_list = sorted(stats_list, key=lambda s: s.theta)
    thetas = np.array([s.theta for s in stats_list], dtype=float)
    a1_len = np.array([s.a1_len for s in stats_list], dtype=float)
    a2_len = np.array([s.a2_len for s in stats_list], dtype=float)

    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    xlabel = r"Initial twist angle $\theta$ (°)"
    valid = np.isfinite(a1_len) & np.isfinite(a2_len)
    if valid.any():
        ax.plot(
            thetas[valid], a1_len[valid], "o-", color=color,
            label=r"$|\mathbf{a}_1|$",
        )
        ax.plot(
            thetas[valid], a2_len[valid], "s--", color=color,
            label=r"$|\mathbf{a}_2|$",
        )

    ax.set_xlabel(xlabel, fontdict=CSFONT)
    ax.set_ylabel("lattice vector length (Å)", fontdict=CSFONT)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=LEGEND_FONTSIZE)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  Wrote {out_path}", flush=True)


# ---------------------------------------------------------------------------
# Stats cache + multi-ensemble overlays (CV red / MCMC blue)
# ---------------------------------------------------------------------------

STATS_CACHE_NAME = "structure_angle_stats.npz"


def _ensemble_short_label(model_name: str) -> str:
    if "CV_within_SE" in model_name or model_name.upper().startswith("POD_ENERGY_CV"):
        return "CV"
    if "POD_index_" in model_name:
        return "POD_index_" + model_name.split("POD_index_", 1)[1].split("_", 1)[0]
    return "MCMC"


def save_angle_stats_cache(
    stats_list: Sequence[AngleStats],
    path: Path,
    *,
    model_name: str,
    temperature_label: str,
) -> None:
    """Persist ``AngleStats`` rows for later overlay / reuse."""
    stats_list = sorted(stats_list, key=lambda s: s.theta)
    payload: Dict[str, np.ndarray] = {
        "theta": np.array([s.theta for s in stats_list], dtype=float),
        "elastic_mean": np.vstack([s.elastic_mean for s in stats_list]),
        "elastic_std": np.vstack([s.elastic_std for s in stats_list]),
        "model_name": np.asarray(model_name),
        "temperature_label": np.asarray(temperature_label),
    }
    scalar_attrs = [
        "aa_sep_mean", "aa_sep_std", "aa_n",
        "ab_sep_mean", "ab_sep_std", "ab_n",
        "mean_sep_mean", "mean_sep_std", "mean_sep_n",
        "mean_z_mean", "mean_z_std", "mean_z_n",
        "corr_mean", "corr_std", "corr_n",
        "dw_mean", "dw_std", "dw_n",
        "max_disp_mean", "max_disp_std", "max_disp_n",
        "lt_mean", "lt_std", "lt_n",
        "gamma_max_mean", "gamma_max_std", "gamma_max_n",
        "elastic_n", "a1_len", "a2_len", "n_atoms",
    ]
    for attr in scalar_attrs:
        payload[attr] = np.array(
            [getattr(s, attr) for s in stats_list], dtype=float,
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)
    print(f"  Wrote stats cache {path}", flush=True)


def load_angle_stats_cache(path: Path) -> Tuple[str, str, List[AngleStats]]:
    """Load ``(model_name, temperature_label, stats_list)`` from cache."""
    z = np.load(path, allow_pickle=True)
    model_name = str(z["model_name"])
    t_label = str(z["temperature_label"])
    n = int(z["theta"].shape[0])
    int_attrs = (
        "aa_n", "ab_n", "mean_sep_n", "mean_z_n", "corr_n", "dw_n",
        "max_disp_n", "lt_n", "gamma_max_n", "elastic_n", "n_atoms",
    )
    float_attrs = (
        "aa_sep_mean", "aa_sep_std", "ab_sep_mean", "ab_sep_std",
        "mean_sep_mean", "mean_sep_std", "mean_z_mean", "mean_z_std",
        "corr_mean", "corr_std", "dw_mean", "dw_std",
        "max_disp_mean", "max_disp_std", "lt_mean", "lt_std",
        "gamma_max_mean", "gamma_max_std", "a1_len", "a2_len",
    )
    stats: List[AngleStats] = []
    for i in range(n):
        st = AngleStats(theta=float(z["theta"][i]))
        for attr in int_attrs:
            setattr(st, attr, int(z[attr][i]))
        for attr in float_attrs:
            setattr(st, attr, float(z[attr][i]))
        st.elastic_mean = np.asarray(z["elastic_mean"][i], dtype=float)
        st.elastic_std = np.asarray(z["elastic_std"][i], dtype=float)
        stats.append(st)
    return model_name, t_label, stats


def _plot_mean_std_vs_twist_compare(
    series: Sequence[Tuple[str, np.ndarray, np.ndarray, np.ndarray, str, str]],
    *,
    ylabel: str,
    out_path: Path,
    dpi: int = 150,
    scale: float = 1.0,
    reference_y_equals_x: bool = False,
    arpes_mean_sep_points: Optional[Sequence[ArpesMeanLayerSepPoint]] = None,
    exp_bound_points: Optional[Sequence[ExpBoundPoint]] = None,
) -> None:
    """Overlay multiple ensemble mean±std curves (CV red / MCMC blue)."""
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    xlabel = r"Initial twist angle $\theta$ (°)"
    has_curve = False
    for label, thetas, mean, std, color, marker in series:
        valid = np.isfinite(mean)
        if not valid.any():
            continue
        has_curve = True
        t_v = thetas[valid]
        m_v = float(scale) * mean[valid]
        s_v = float(scale) * std[valid]
        ax.plot(t_v, m_v, f"{marker}-", color=color, label=f"{label} mean")
        ax.fill_between(
            t_v, m_v - s_v, m_v + s_v,
            color=color, alpha=0.25, label=f"{label} std",
        )
    if reference_y_equals_x and has_curve:
        all_t = np.concatenate([t[np.isfinite(m)] for _, t, m, _, _, _ in series])
        if all_t.size:
            theta_range = np.array([float(all_t.min()), float(all_t.max())])
            ax.plot(
                theta_range, theta_range, "k--", linewidth=0.8, alpha=0.6,
                label=r"$\theta_\mathrm{local} = \theta_\mathrm{initial}$",
            )
    if arpes_mean_sep_points:
        overlay_arpes_mean_layer_sep(ax, arpes_mean_sep_points)
    if exp_bound_points:
        overlay_exp_bound_points(ax, exp_bound_points)
    if has_curve or arpes_mean_sep_points or exp_bound_points:
        ax.legend(prop={"family": CSFONT["fontname"], "size": LEGEND_FONTSIZE})
    ax.set_xlabel(xlabel, fontdict=CSFONT)
    ax.set_ylabel(ylabel, fontdict=CSFONT)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  Wrote {out_path}", flush=True)


def write_compare_structure_figures(
    series_stats: Sequence[Tuple[str, str, List[AngleStats]]],
    out_dir: Path,
    *,
    dpi: int = 150,
    enabled: Optional[Dict[str, bool]] = None,
    arpes_mean_sep_points: Optional[Sequence[ArpesMeanLayerSepPoint]] = None,
    local_twist_exp_points: Optional[Sequence[ExpBoundPoint]] = None,
    gamma_max_exp_points: Optional[Sequence[ExpBoundPoint]] = None,
    tem_pld_points: Optional[Sequence[TemPldA1Point]] = None,
    no_elastic_basis: bool = False,
    no_rel_uncertainty: bool = False,
    no_cell_lengths: bool = False,
) -> None:
    """Write overlaid structure figures for multiple ensembles.

    ``series_stats`` entries are ``(label, color, stats_list)``.
    """
    enabled = enabled or {}
    out_dir.mkdir(parents=True, exist_ok=True)
    markers = ("o", "s", "^", "D", "v", "P")

    for stem, mean_attr, std_attr, ylabel, _marker, yeqx, scale in _MEAN_STD_PLOT_SPECS:
        if not enabled.get(stem, True):
            continue
        series = []
        for i, (label, color, stats_list) in enumerate(series_stats):
            stats_list = sorted(stats_list, key=lambda s: s.theta)
            thetas = np.array([s.theta for s in stats_list], dtype=float)
            mean = np.array([getattr(s, mean_attr) for s in stats_list], dtype=float)
            std = np.array([getattr(s, std_attr) for s in stats_list], dtype=float)
            series.append(
                (label, thetas, mean, std, color, markers[i % len(markers)]),
            )
        exp_pts = None
        if stem == "local_twist_vs_twist_angle":
            exp_pts = local_twist_exp_points
        elif stem == "gamma_max_sp_vs_twist_angle":
            exp_pts = gamma_max_exp_points
        _plot_mean_std_vs_twist_compare(
            series,
            ylabel=ylabel,
            out_path=out_dir / f"{stem}.png",
            dpi=dpi,
            scale=scale,
            reference_y_equals_x=yeqx,
            arpes_mean_sep_points=(
                arpes_mean_sep_points
                if stem == "mean_layer_sep_vs_twist_angle"
                else None
            ),
            exp_bound_points=exp_pts,
        )
        metric_label = {
            "mean_layer_sep_vs_twist_angle": "mean interlayer separation",
            "local_twist_vs_twist_angle": "local twist at AA",
            "gamma_max_sp_vs_twist_angle": "mean SP γ_max",
        }.get(stem)
        if metric_label is not None:
            for label, thetas, mean, std, _color, _marker in series:
                print(f"  [{label}] {metric_label}", flush=True)
                _report_structure_zscore(
                    stem,
                    thetas,
                    mean,
                    std,
                    scale=scale,
                    arpes_mean_sep_points=(
                        arpes_mean_sep_points
                        if stem == "mean_layer_sep_vs_twist_angle"
                        else None
                    ),
                    exp_bound_points=exp_pts,
                    metric_label=f"{label} {metric_label}",
                )

    if not no_elastic_basis:
        for stem, coeff_indices, ylabel in _ELASTIC_GROUP_SPECS:
            fig, ax = plt.subplots(figsize=(7.0, 4.5))
            for i, (label, color, stats_list) in enumerate(series_stats):
                stats_list = sorted(stats_list, key=lambda s: s.theta)
                thetas = np.array([s.theta for s in stats_list], dtype=float)
                idxs = tuple(int(j) for j in coeff_indices)
                means = np.array(
                    [[s.elastic_mean[j - 1] for j in idxs] for s in stats_list],
                    dtype=float,
                )
                stds = np.array(
                    [[s.elastic_std[j - 1] for j in idxs] for s in stats_list],
                    dtype=float,
                )
                mean = np.nanmean(means, axis=1)
                std = np.nanmean(stds, axis=1)
                valid = np.isfinite(mean)
                if not valid.any():
                    continue
                ax.plot(
                    thetas[valid], mean[valid], f"{markers[i % len(markers)]}-",
                    color=color, label=f"{label} mean",
                )
                ax.fill_between(
                    thetas[valid], mean[valid] - std[valid], mean[valid] + std[valid],
                    color=color, alpha=0.25, label=f"{label} std",
                )
            if tem_pld_points and coeff_indices == (1, 2, 3):
                overlay_tem_pld_A1(ax, tem_pld_points)
            ax.set_xlabel(r"Initial twist angle $\theta$ (°)", fontdict=CSFONT)
            ax.set_ylabel(ylabel, fontdict=CSFONT)
            ax.grid(True, alpha=0.3)
            ax.legend(prop={"family": CSFONT["fontname"], "size": LEGEND_FONTSIZE})
            fig.tight_layout()
            out = out_dir / f"{stem}.png"
            fig.savefig(out, dpi=dpi, bbox_inches="tight")
            plt.close(fig)
            print(f"  Wrote {out}", flush=True)
            if tem_pld_points and coeff_indices == (1, 2, 3):
                for label, _color, stats_list in series_stats:
                    stats_list = sorted(stats_list, key=lambda s: s.theta)
                    thetas = np.array([s.theta for s in stats_list], dtype=float)
                    a1_mean = np.array(
                        [s.elastic_mean[0] for s in stats_list], dtype=float,
                    )
                    a1_std = np.array(
                        [s.elastic_std[0] for s in stats_list], dtype=float,
                    )
                    print(f"  [{label}] elastic A₁ vs TEM PLD", flush=True)
                    _report_structure_zscore(
                        "elastic_A1_vs_TEM_PLD",
                        thetas,
                        a1_mean,
                        a1_std,
                        tem_pld_points=tem_pld_points,
                        metric_label=f"{label} elastic A₁ vs TEM PLD",
                    )

    if not no_rel_uncertainty:
        fig, ax = plt.subplots(figsize=(7.0, 4.5))
        metric_series = [
            ("AA sep", "aa_sep_mean", "aa_sep_std", "o", float(AA_EQ_LAYER_SEP)),
            ("AB sep", "ab_sep_mean", "ab_sep_std", "s", float(AB_EQ_LAYER_SEP)),
            ("local θ", "lt_mean", "lt_std", "^", None),
            ("DW", "dw_mean", "dw_std", "D", 0.0),
            ("max ‖Δr‖", "max_disp_mean", "max_disp_std", "v", 0.0),
        ]
        for label, color, stats_list in series_stats:
            stats_list = sorted(stats_list, key=lambda s: s.theta)
            thetas = np.array([s.theta for s in stats_list], dtype=float)
            for mlabel, mean_attr, std_attr, marker, offset in metric_series:
                mean = np.array([getattr(s, mean_attr) for s in stats_list], dtype=float)
                std = np.array([getattr(s, std_attr) for s in stats_list], dtype=float)
                off = thetas if offset is None else offset
                rel = _rel_uncertainty(mean, std, offset=off)
                valid = np.isfinite(rel)
                if not valid.any():
                    continue
                ax.plot(
                    thetas[valid], rel[valid], f"{marker}-",
                    color=color, alpha=0.9,
                    label=f"{label} {mlabel}",
                )
        ax.set_xlabel(r"Initial twist angle $\theta$ (°)", fontdict=CSFONT)
        ax.set_ylabel(r"rel. uncertainty", fontdict=CSFONT)
        ax.grid(True, alpha=0.3)
        ax.legend(prop={"family": CSFONT["fontname"], "size": LEGEND_FONTSIZE})
        fig.tight_layout()
        out = out_dir / "rel_uncertainty_vs_twist_angle.png"
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"  Wrote {out}", flush=True)

    if not no_cell_lengths:
        fig, ax = plt.subplots(figsize=(7.0, 4.5))
        for label, color, stats_list in series_stats:
            stats_list = sorted(stats_list, key=lambda s: s.theta)
            thetas = np.array([s.theta for s in stats_list], dtype=float)
            a1 = np.array([s.a1_len for s in stats_list], dtype=float)
            a2 = np.array([s.a2_len for s in stats_list], dtype=float)
            valid = np.isfinite(a1) & np.isfinite(a2)
            if not valid.any():
                continue
            ax.plot(
                thetas[valid], a1[valid], "o-", color=color,
                label=rf"{label} $|\mathbf{{a}}_1|$",
            )
            ax.plot(
                thetas[valid], a2[valid], "s--", color=color,
                label=rf"{label} $|\mathbf{{a}}_2|$",
            )
        ax.set_xlabel(r"Initial twist angle $\theta$ (°)", fontdict=CSFONT)
        ax.set_ylabel("lattice vector length (Å)", fontdict=CSFONT)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=LEGEND_FONTSIZE)
        fig.tight_layout()
        out = out_dir / "cell_vector_lengths_vs_twist_angle.png"
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"  Wrote {out}", flush=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(
        description=(
            "Structural statistics of relaxed TBLG ensembles vs twist angle."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--trajectories-dir",
        nargs="+",
        default=[str(DEFAULT_TRAJ_ROOT)],
        metavar="PATH",
        help="Trajectory root(s) or glob(s). May be the relaxation root, a "
        "model dir, a T* dir, theta*deg dirs, or a pattern such as "
        ".../T0.65/theta* (shell-expanded paths also work). "
        f"Default: {DEFAULT_TRAJ_ROOT}.",
    )
    p.add_argument(
        "--nn-cut",
        type=float,
        default=DEFAULT_NN_CUT,
        help=(
            f"In-plane NN search radius (Å) for local twist angle calculation "
            f"(default: {DEFAULT_NN_CUT})."
        ),
    )
    p.add_argument(
        "--fmax-max",
        type=float,
        default=DEFAULT_FMAX_MAX,
        help=(
            "Only ensemble criterion: drop samples with "
            f"np.max(forces) above this (eV/Å). Default {DEFAULT_FMAX_MAX:g}. "
            "Trajectories without saved forces are omitted with a warning."
        ),
    )
    p.add_argument(
        "--skip-theta",
        type=float,
        nargs="*",
        default=[],
        metavar="DEG",
        help="Twist angles (degrees) to omit from all figures. "
        "Default: 1.05 1.08. Pass with no values to skip none.",
    )
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument(
        "--no-layer-sep",
        action="store_true",
        help="Skip AA/AB layer separation figures.",
    )
    p.add_argument(
        "--no-mean-layer-sep",
        action="store_true",
        help="Skip mean top-layer interlayer separation vs twist angle figure.",
    )
    p.add_argument(
        "--no-mean-z",
        action="store_true",
        help="Skip mean-z vs twist angle figure.",
    )
    p.add_argument(
        "--no-corrugation",
        action="store_true",
        help="Skip corrugation amplitude (AA − AB) figure.",
    )
    p.add_argument(
        "--no-dw-width",
        action="store_true",
        help="Skip domain wall width figure.",
    )
    p.add_argument(
        "--no-max-intralayer-disp",
        action="store_true",
        help="Skip max intralayer displacement magnitude figure.",
    )
    p.add_argument(
        "--no-local-twist",
        action="store_true",
        help="Skip local twist angle figure.",
    )
    p.add_argument(
        "--no-gamma-max",
        action="store_true",
        help="Skip mean SP γ_max vs twist angle figure.",
    )
    p.add_argument(
        "--no-rel-uncertainty",
        action="store_true",
        help=(
            "Skip relative-uncertainty overlay vs twist angle "
            "(AA/AB sep, DW width, local twist, max intralayer disp)."
        ),
    )
    p.add_argument(
        "--no-cell-lengths",
        action="store_true",
        help="Skip cell vector length (|a1|, |a2|) vs twist angle figure.",
    )
    p.add_argument(
        "--no-elastic-basis",
        action="store_true",
        help=(
            "Skip elastic-plate Fourier coefficient figures "
            "(top-layer A₁…A₁₂ grouped into four plots)."
        ),
    )
    p.add_argument(
        "--tem-pld-xlsx",
        type=Path,
        default=DEFAULT_TEM_PLD_XLSX,
        help=(
            "TEM diffraction PLD data for overlay on the "
            f"A₁,A₂,A₃ elastic-basis figure (default: {DEFAULT_TEM_PLD_XLSX.name})."
        ),
    )
    p.add_argument(
        "--no-tem-pld",
        action="store_true",
        help="Do not overlay TEM diffraction PLD data on the A₁,A₂,A₃ elastic-basis figure.",
    )
    p.add_argument(
        "--arpes-mean-sep-csv",
        type=Path,
        default=DEFAULT_ARPES_MEAN_SEP_CSV,
        help=(
            "ARPES mean interlayer separation vs twist for overlay on "
            f"mean_layer_sep figure (default: {DEFAULT_ARPES_MEAN_SEP_CSV.name})."
        ),
    )
    p.add_argument(
        "--no-arpes-mean-sep",
        action="store_true",
        help="Do not overlay ARPES mean layer separation on the mean sep figure.",
    )
    p.add_argument(
        "--local-twist-aa-csv",
        type=Path,
        default=DEFAULT_LOCAL_TWIST_AA_CSV,
        help=(
            "Experimental local twist at AA vs initial twist for overlay on "
            f"local_twist figure (default: {DEFAULT_LOCAL_TWIST_AA_CSV.name})."
        ),
    )
    p.add_argument(
        "--no-local-twist-exp",
        action="store_true",
        help="Do not overlay experimental local twist at AA.",
    )
    p.add_argument(
        "--gamma-max-sp-csv",
        type=Path,
        default=DEFAULT_GAMMA_MAX_SP_CSV,
        help=(
            "Experimental γ_max in SP regions vs twist for overlay "
            f"(default: {DEFAULT_GAMMA_MAX_SP_CSV.name})."
        ),
    )
    p.add_argument(
        "--no-gamma-max-exp",
        action="store_true",
        help="Do not overlay experimental SP γ_max.",
    )
    p.add_argument(
        "--npoints",
        type=int,
        default=DEFAULT_NPOINTS,
        help=(
            "Number of points along the moiré diagonal for the intralayer "
            f"displacement cross section / DW width (default: {DEFAULT_NPOINTS})."
        ),
    )
    p.add_argument(
        "--use-stats-cache",
        action="store_true",
        help=(
            f"If {{T}}/{STATS_CACHE_NAME} exists, load AngleStats from it "
            "instead of recomputing from trajectories."
        ),
    )
    p.add_argument(
        "--compare-out-dir",
        type=Path,
        default=None,
        help=(
            "When both CV and MCMC ensembles are present, write overlaid "
            "figures here (default: figures/CV_<mcmc_tag>_structure)."
        ),
    )
    args = p.parse_args()

    os.chdir(UQ_DIR)
    roots = expand_trajectory_path_patterns(args.trajectories_dir, base_dir=UQ_DIR)
    if not roots:
        p.error(
            "No paths matched --trajectories-dir "
            f"{args.trajectories_dir!r} (cwd={UQ_DIR})"
        )

    groups = discover_ensemble_groups(roots)
    if not groups:
        p.error(
            "No TBLG relaxation ensembles found under "
            + ", ".join(str(r) for r in roots)
        )

    skip_theta = [float(t) for t in (args.skip_theta or [])]

    tem_pld_path = Path(args.tem_pld_xlsx)
    if not tem_pld_path.is_absolute():
        tem_pld_path = REPO_ROOT / tem_pld_path
    tem_pld_points: Optional[List[TemPldA1Point]] = None
    if not args.no_tem_pld:
        tem_pld_points = load_tem_pld_A1_data(tem_pld_path)
        if tem_pld_points:
            print(
                f"Loaded {len(tem_pld_points)} TEM PLD A₁ point(s) from {tem_pld_path}",
                flush=True,
            )

    arpes_sep_path = Path(args.arpes_mean_sep_csv)
    if not arpes_sep_path.is_absolute():
        arpes_sep_path = REPO_ROOT / arpes_sep_path
    arpes_mean_sep_points: Optional[List[ArpesMeanLayerSepPoint]] = None
    if not args.no_arpes_mean_sep:
        arpes_mean_sep_points = load_arpes_mean_layer_sep_data(arpes_sep_path)
        if arpes_mean_sep_points:
            print(
                f"Loaded {len(arpes_mean_sep_points)} ARPES mean layer sep point(s) "
                f"from {arpes_sep_path}",
                flush=True,
            )

    local_twist_csv = Path(args.local_twist_aa_csv)
    if not local_twist_csv.is_absolute():
        local_twist_csv = REPO_ROOT / local_twist_csv
    local_twist_exp_points: Optional[List[ExpBoundPoint]] = None
    if not args.no_local_twist_exp:
        local_twist_exp_points = load_local_twist_aa_exp_data(local_twist_csv)
        if local_twist_exp_points:
            print(
                f"Loaded {len(local_twist_exp_points)} local-twist AA experiment "
                f"point(s) from {local_twist_csv}",
                flush=True,
            )

    gamma_csv = Path(args.gamma_max_sp_csv)
    if not gamma_csv.is_absolute():
        gamma_csv = REPO_ROOT / gamma_csv
    gamma_max_exp_points: Optional[List[ExpBoundPoint]] = None
    if not args.no_gamma_max_exp:
        gamma_max_exp_points = load_gamma_max_sp_exp_data(gamma_csv)
        if gamma_max_exp_points:
            print(
                f"Loaded {len(gamma_max_exp_points)} γ_max(SP) experiment "
                f"point(s) from {gamma_csv}",
                flush=True,
            )

    def _skip_this_theta(theta: float) -> bool:
        return any(abs(float(theta) - s) < 1e-6 for s in skip_theta)

    n_before = len(groups)
    skipped = sorted({g.twist_angle for g in groups if _skip_this_theta(g.twist_angle)})
    groups = [g for g in groups if not _skip_this_theta(g.twist_angle)]
    if skipped:
        print(
            f"Skipping {n_before - len(groups)} ensemble group(s) at θ="
            + ", ".join(f"{t:g}°" for t in skipped)
            + ".",
            flush=True,
        )

    if not groups:
        p.error(
            "No TBLG relaxation ensembles remain after --skip-theta "
            f"{skip_theta!r}."
        )

    print(
        f"Found {len(groups)} ensemble group(s) from {len(roots)} path(s) across "
        f"{len({g.twist_angle for g in groups})} twist angle(s) "
        f"(fmax≤{args.fmax_max:g} eV/Å).",
        flush=True,
    )

    # Group by (model_name, temperature_label)
    by_model_t: Dict[Tuple[str, str], List[EnsembleGroup]] = {}
    for g in groups:
        key = (g.model_name, g.temperature_label)
        by_model_t.setdefault(key, []).append(g)

    collected: List[Tuple[str, str, List[AngleStats]]] = []

    for (model_name, t_label), angle_groups in sorted(by_model_t.items()):
        bad = find_bad_layer_sep_sample_indices(
            angle_groups, fmax_max=args.fmax_max,
        )
        angle_groups = filter_ensemble_groups_by_sample_indices(
            angle_groups, bad,
        )
        if bad:
            print(
                f"  Discarding sample index(es) {sorted(bad)} "
                f"(max sep>{LAYER_SEP_MAX_CUT_ANG:g} Å and "
                f"min sep<{LAYER_SEP_MIN_CUT_ANG:g} Å at any θ) "
                f"from all twist angles.",
                flush=True,
            )
        if not angle_groups:
            print(
                f"\n{'='*60}\n Model: {model_name}  T={t_label}  "
                f"— no ensembles remain after layer-sep filter\n{'='*60}",
                flush=True,
            )
            continue

        curve_color = ensemble_plot_color(model_name)
        out_dir = angle_groups[0].directory.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        cache_path = out_dir / STATS_CACHE_NAME

        print(
            f"\n{'='*60}\n Model: {model_name}  T={t_label}  "
            f"({len(angle_groups)} twist angle(s), color={curve_color})\n"
            f"{'='*60}",
            flush=True,
        )

        stats_list: List[AngleStats] = []
        if args.use_stats_cache and cache_path.is_file():
            _mn, _tl, stats_list = load_angle_stats_cache(cache_path)
            print(
                f"  Loaded {len(stats_list)} twist angle(s) from {cache_path}",
                flush=True,
            )
        else:
            for grp in sorted(angle_groups, key=lambda g: g.twist_angle):
                theta = grp.twist_angle
                n_traj = len(grp.trajectory_paths)
                print(
                    f"  θ={theta:g}°  {n_traj} trajectory file(s) …",
                    flush=True,
                )
                st = compute_angle_stats(
                    list(grp.trajectory_paths),
                    theta,
                    nn_cut=args.nn_cut,
                    npoints=args.npoints,
                    fmax_max=args.fmax_max,
                )
                stats_list.append(st)
                print(
                    f"    n_atoms={st.n_atoms}  "
                    f"AA sep={st.aa_sep_mean:.3f}±{st.aa_sep_std:.3f} Å "
                    f"(n={st.aa_n})  "
                    f"AB sep={st.ab_sep_mean:.3f}±{st.ab_sep_std:.3f} Å "
                    f"(n={st.ab_n})  "
                    f"⟨sep⟩={st.mean_sep_mean:.3f}±{st.mean_sep_std:.3f} Å "
                    f"(n={st.mean_sep_n})  "
                    f"⟨z⟩={st.mean_z_mean:.3f}±{st.mean_z_std:.3f} Å "
                    f"(n={st.mean_z_n})  "
                    f"corr={st.corr_mean:.3f}±{st.corr_std:.3f} Å "
                    f"(n={st.corr_n})  "
                    f"DW={st.dw_mean:.3f}±{st.dw_std:.3f} Å (n={st.dw_n})  "
                    f"max‖Δr‖={st.max_disp_mean:.3f}±{st.max_disp_std:.3f} Å "
                    f"(n={st.max_disp_n})  "
                    f"local θ={st.lt_mean:.3f}±{st.lt_std:.3f}° (n={st.lt_n})  "
                    f"γ_max(SP)={100*st.gamma_max_mean:.3f}±"
                    f"{100*st.gamma_max_std:.3f}% (n={st.gamma_max_n})  "
                    f"A₁={st.elastic_mean[0]:.4g}±{st.elastic_std[0]:.4g}  "
                    f"A₁₀={st.elastic_mean[9]:.4g}±{st.elastic_std[9]:.4g} "
                    f"(n={st.elastic_n})",
                    flush=True,
                )
            if stats_list:
                save_angle_stats_cache(
                    stats_list, cache_path,
                    model_name=model_name, temperature_label=t_label,
                )

        if not stats_list:
            continue

        short = _ensemble_short_label(model_name)
        collected.append((short, curve_color, stats_list))

        enabled = {
            "aa_layer_sep_vs_twist_angle": not args.no_layer_sep,
            "ab_layer_sep_vs_twist_angle": not args.no_layer_sep,
            "mean_layer_sep_vs_twist_angle": not args.no_mean_layer_sep,
            "mean_z_vs_twist_angle": not args.no_mean_z,
            "corrugation_amplitude_vs_twist_angle": not args.no_corrugation,
            "dw_width_vs_twist_angle": not args.no_dw_width,
            "max_intralayer_disp_vs_twist_angle": not args.no_max_intralayer_disp,
            "local_twist_vs_twist_angle": not args.no_local_twist,
            "gamma_max_sp_vs_twist_angle": not args.no_gamma_max,
        }
        write_mean_std_figures(
            stats_list, out_dir, dpi=args.dpi, enabled=enabled,
            color=curve_color,
            arpes_mean_sep_points=arpes_mean_sep_points,
            local_twist_exp_points=local_twist_exp_points,
            gamma_max_exp_points=gamma_max_exp_points,
        )
        if not args.no_elastic_basis:
            write_elastic_basis_group_figures(
                stats_list,
                out_dir,
                dpi=args.dpi,
                color=curve_color,
                tem_pld_points=tem_pld_points,
            )

        if not args.no_rel_uncertainty:
            plot_rel_uncertainty_vs_twist(
                stats_list,
                out_path=out_dir / "rel_uncertainty_vs_twist_angle.png",
                dpi=args.dpi,
                color=curve_color,
            )

        if not args.no_cell_lengths:
            plot_cell_vector_lengths_vs_twist(
                stats_list,
                out_path=out_dir / "cell_vector_lengths_vs_twist_angle.png",
                dpi=args.dpi,
                color=curve_color,
            )

    # Overlay CV (red) + MCMC (blue) when both are present.
    cv_series = [s for s in collected if s[0] == "CV"]
    mcmc_series = [s for s in collected if s[0] != "CV"]
    if cv_series and mcmc_series:
        # Prefer one CV + one MCMC for the overlay; plot labels CV / MCMC.
        mcmc_tag = mcmc_series[0][0]
        overlay = [
            ("CV", cv_series[0][1], cv_series[0][2]),
            ("MCMC", mcmc_series[0][1], mcmc_series[0][2]),
        ]
        compare_dir = args.compare_out_dir
        if compare_dir is None:
            compare_dir = UQ_DIR / "figures" / f"CV_{mcmc_tag}_structure"
        elif not compare_dir.is_absolute():
            compare_dir = UQ_DIR / compare_dir
        print(
            f"\n{'='*60}\n Overlay: CV + MCMC ({mcmc_tag}) → {compare_dir}\n"
            f"{'='*60}",
            flush=True,
        )
        enabled = {
            "aa_layer_sep_vs_twist_angle": not args.no_layer_sep,
            "ab_layer_sep_vs_twist_angle": not args.no_layer_sep,
            "mean_layer_sep_vs_twist_angle": not args.no_mean_layer_sep,
            "mean_z_vs_twist_angle": not args.no_mean_z,
            "corrugation_amplitude_vs_twist_angle": not args.no_corrugation,
            "dw_width_vs_twist_angle": not args.no_dw_width,
            "max_intralayer_disp_vs_twist_angle": not args.no_max_intralayer_disp,
            "local_twist_vs_twist_angle": not args.no_local_twist,
            "gamma_max_sp_vs_twist_angle": not args.no_gamma_max,
        }
        write_compare_structure_figures(
            overlay,
            compare_dir,
            dpi=args.dpi,
            enabled=enabled,
            arpes_mean_sep_points=arpes_mean_sep_points,
            local_twist_exp_points=local_twist_exp_points,
            gamma_max_exp_points=gamma_max_exp_points,
            tem_pld_points=tem_pld_points,
            no_elastic_basis=args.no_elastic_basis,
            no_rel_uncertainty=args.no_rel_uncertainty,
            no_cell_lengths=args.no_cell_lengths,
        )

    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
