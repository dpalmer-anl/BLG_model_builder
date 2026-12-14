"""
Poisson ratios and Young's moduli of bilayer graphene from MCMC ensembles of ``POD_energy``
or a classical potential (see :mod:`blg_model_builder.models.baseline_models`).

For each ensemble selected with ``--models`` (glob wildcards allowed):

* Shuffle the MCMC ensemble and evaluate draws until ``--n-samples`` succeed
  (failed LAMMPS evaluations are skipped; stop early if the ensemble runs out).
* Evaluate energies of AB and AA bilayers on an in-plane strain / interlayer
  separation grid.
* Poisson ratios ``ν_xz``, ``ν_yz`` (separation response to in-plane strain)
  and ``ν_xy`` (in-plane response) from polynomial fits evaluated at zero strain.
* Young's moduli from quadratic energy-strain fits: 2D stress
  :math:`\\sigma = \\partial e / \\partial\\varepsilon` and
  :math:`Y = \\partial\\sigma/\\partial\\varepsilon` (eV/atom; also printed in
  N/m per layer).
* Write per-model stress-strain / coupling plots and an
  ``<model>_elasticity_summary.json`` (ensemble mean and std) under
  ``--figures-dir/<model>/``.

With ``--include-dft`` the same quantities are extracted from the discrete
rVV10 DFT structures in ``data/strained_bilayer_graphene_rVV10.xyz``: at each
in-plane strain the equilibrium separation ``l`` comes from a quadratic fit
through the five lowest-energy points, and ``ν = -(l - l₀) / ε`` is evaluated
as a polynomial derivative at zero strain.

Examples
--------
::

    python uncertainty_quantification/analysis/propagation/run_uq_propagation_elasticity.py \\
        --models 'POD_energy_POD_index*' --temperature 0.5 --n-samples 100 --include-dft

    python uncertainty_quantification/analysis/propagation/run_uq_propagation_elasticity.py \\
        --models POD_energy_POD_index_15_8bb97b2162397248 --n-samples 50 --no-plots
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import matplotlib.pyplot as plt
from ase import Atoms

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
    is_uq_energy_model,
    shuffle_ensemble,
)
from blg_model_builder.cli.hyperparams import add_hyperparam_args
from blg_model_builder.cli.model_names import (
    add_energy_models_arg,
    collect_workflow_hyperparams,
)
from blg_model_builder.data.strain_data import (
    LAT_CON,
    STRAIN_RANGE,
    load_strained_data,
    parabolic_min,
)

STACKINGS_ELASTIC = ("AB", "AA")
DEFAULT_N_SAMPLES = 100
DEFAULT_STRAIN_RANGE = STRAIN_RANGE
DEFAULT_POLY_DEGREE = 2

# Bilayer geometry of the model strain grid.
A0 = LAT_CON
C_VACUUM = 20.0
AB_D_GRID = (3.35, 3.5)
AA_D_GRID = (3.5, 3.8)

# DFT strain / separation grid of strained_bilayer_graphene_rVV10.xyz: each
# in-plane strain in linspace(-0.02, 0.02, 5) scales one lattice vector by
# (1 + strain).
DFT_STRAIN_DECIMALS = 4
DFT_CROSS_STRAIN_ATOL = 0.003   # other in-plane strain held ≈ 0
DFT_SEP_BAND_ATOL = 0.02        # Å, fixed-separation slice for E(sep)
DFT_N_LOCAL_QUAD = 5            # points in quadratic fit near E minimum
DFT_STRAIN_GRID = np.linspace(-0.02, 0.02, 5)
DFT_LAYER_SEP_GRID = np.array(
    [3.0, 3.1, 3.2, 3.3, 3.35, 3.43, 3.5, 3.65, 3.75, 4.0, 4.25, 4.5, 4.75, 5.0],
)


# ---------------------------------------------------------------------------
# Geometry builders
# ---------------------------------------------------------------------------


def _apply_biaxial_inplane_strain(base: Atoms, eps1: float, eps2: float) -> Atoms:
    a = base.copy()
    s = a.get_scaled_positions()
    c = np.asarray(a.get_cell(), dtype=float)
    c[0] *= 1.0 + float(eps1)
    c[1] *= 1.0 + float(eps2)
    a.set_cell(c, scale_atoms=False)
    a.set_scaled_positions(s)
    return a


def _bilayer_builder(stacking: str) -> Callable[[float, float, float], Atoms]:
    from blg_model_builder.data.geom_tools import get_aa_bilayer_atoms, get_bilayer_atoms

    def build(d: float, eps1: float = 0.0, eps2: float = 0.0) -> Atoms:
        if stacking == "AB":
            b = get_bilayer_atoms(d, 0.0, a=float(A0), c=C_VACUUM, sc=1, zshift="CM")
        else:
            b = get_aa_bilayer_atoms(d, a=float(A0), c=C_VACUUM, sc=1, zshift="CM")
        return _apply_biaxial_inplane_strain(b, eps1, eps2)

    return build


def _hex_cell_area(a0: float = A0) -> float:
    """In-plane area of the primitive hex cell (Å²)."""
    return float(a0 * a0 * np.sqrt(3.0) / 2.0)


# Y [eV/atom] -> 2D modulus per graphene layer [N/m] for the 4-atom, 2-layer
# primitive bilayer cell (1 eV/Å² = 16.0218 N/m).
_EV_PER_ATOM_TO_N_PER_M = (4 / 2) / _hex_cell_area() * 16.0218


# ---------------------------------------------------------------------------
# Polynomial fits at zero strain
# ---------------------------------------------------------------------------


def _poly_derivative_at_zero(x: np.ndarray, y: np.ndarray, degree: int = DEFAULT_POLY_DEGREE) -> float:
    """Return dy/dx at x=0 from a polynomial least-squares fit."""
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if x.size < degree + 1:
        return float("nan")
    p = np.polyfit(x, y, degree)
    return float(np.polyval(np.polyder(p), 0.0))


def _poisson_nu_out_of_plane(
    strain_g: np.ndarray,
    sep_g: np.ndarray,
    energy: np.ndarray,
    sep0: float,
    degree: int,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """``(ν, sep*, ε_z)`` with ν = −dε_z/dε|₀ from ``energy[i_strain, i_sep]``."""
    sep_star = np.array([
        parabolic_min(sep_g, energy[i, :], int(np.argmin(energy[i, :])))
        for i in range(len(strain_g))
    ])
    eps_z = (sep_star - sep0) / sep0
    nu = -_poly_derivative_at_zero(strain_g, eps_z, degree)
    return float(nu), sep_star, eps_z


def _poisson_nu_xy(dx_g: np.ndarray, dy_g: np.ndarray, E_xy: np.ndarray, degree: int) -> Tuple[float, np.ndarray]:
    """``(ν_xy, ε_y*)`` with ν_xy = −dε_y*/dε_x|₀ from ``E_xy[i_x, i_y]``."""
    dy_star = np.array([
        parabolic_min(dy_g, E_xy[i, :], int(np.argmin(E_xy[i, :])))
        for i in range(len(dx_g))
    ])
    nu = -_poly_derivative_at_zero(dx_g, dy_star, degree)
    return float(nu), dy_star


def young_modulus_from_strain_energy(strains: np.ndarray, e_per_atom: np.ndarray, degree: int = 2) -> Tuple[float, np.ndarray]:
    """
    Fit E/atom(ε) with a polynomial; return Y = d²(E/atom)/dε² at ε=0 and
    σ = d(E/atom)/dε at every input strain (both in eV/atom).

    To convert Y to the 2D Young's modulus in N/m per graphene layer::

        n_layers = 2          # BLG
        n_atoms  = 4          # primitive bilayer cell
        A_cell   = a0**2 * sqrt(3)/2   # Å²
        Y_2D_per_layer [N/m] = Y [eV/atom] * (n_atoms / n_layers) / A_cell * 16.0218
    """
    s = np.asarray(strains, dtype=float).ravel()
    e = np.asarray(e_per_atom, dtype=float).ravel()
    m = np.isfinite(s) & np.isfinite(e)
    s, e = s[m], e[m]
    strains_out = np.asarray(strains, dtype=float).ravel()
    if s.size < degree + 1:
        return float("nan"), np.full_like(strains_out, np.nan, dtype=float)
    p = np.polyfit(s, e, degree)
    Y = float(2.0 * p[0]) if degree >= 2 else float("nan")
    stress = np.polyval(np.polyder(p), strains_out)
    return Y, stress


def _is_lammps_error(exc: BaseException) -> bool:
    """True if ``exc`` (or its cause chain) is a LAMMPS failure."""
    cur: Optional[BaseException] = exc
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if "lammps" in type(cur).__module__.lower():
            return True
        msg = str(cur).lower()
        if "lammps" in msg or "lmp_" in msg:
            return True
        cur = cur.__cause__ if cur.__cause__ is not None else cur.__context__
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        if "lammps" in msg or "relax_structure" in msg:
            return True
    return False


# ---------------------------------------------------------------------------
# Energy grid for one ensemble member
# ---------------------------------------------------------------------------


def _build_elasticity_atom_list(
    stacking: str,
    strain_range: float,
    n_strain: int,
    n_sep: int,
) -> Tuple[List[Atoms], Dict[str, Any]]:
    """All unique structures for the xz / yz / xy slices and uniaxial stress curves.

    ``meta`` maps grid indices to positions in the returned atoms list.
    """
    builder = _bilayer_builder(stacking)
    sep_range = AB_D_GRID if stacking == "AB" else AA_D_GRID
    dx_g = np.linspace(-strain_range, strain_range, n_strain)
    dy_g = dx_g.copy()
    sep_g = np.linspace(sep_range[0], sep_range[1], n_sep)
    sep_mid = float(0.5 * (sep_range[0] + sep_range[1]))

    atoms_list: List[Atoms] = []

    def _add(atoms: Atoms) -> int:
        atoms_list.append(atoms)
        return len(atoms_list) - 1

    meta_xz = [
        (i, j, _add(builder(sep, dx, 0.0)))
        for i, dx in enumerate(dx_g) for j, sep in enumerate(sep_g)
    ]
    meta_yz = [
        (j, k, _add(builder(sep, 0.0, dy)))
        for j, dy in enumerate(dy_g) for k, sep in enumerate(sep_g)
    ]
    meta_xy = [
        (i, j, _add(builder(sep_mid, dx, dy)))
        for i, dx in enumerate(dx_g) for j, dy in enumerate(dy_g)
    ]
    meta_sx = [_add(builder(sep_mid, eps, 0.0)) for eps in dx_g]
    meta_sy = [_add(builder(sep_mid, 0.0, eps)) for eps in dy_g]
    meta_sz = [_add(builder(sep, 0.0, 0.0)) for sep in sep_g]

    meta = {
        "dx_g": dx_g,
        "dy_g": dy_g,
        "sep_g": sep_g,
        "meta_xz": meta_xz,
        "meta_yz": meta_yz,
        "meta_xy": meta_xy,
        "meta_sx": meta_sx,
        "meta_sy": meta_sy,
        "meta_sz": meta_sz,
        "n_strain": n_strain,
        "n_sep": n_sep,
    }
    return atoms_list, meta


def _energies_per_atom(
    calc_obj,
    theta: np.ndarray,
    n_atoms: int,
    set_params_fn: Optional[Callable[[np.ndarray], None]] = None,
) -> np.ndarray:
    apply_uq_parameters(calc_obj, theta, set_params_fn)
    energies, _ = calc_obj.evaluate_batch()
    e = np.asarray(energies, dtype=float).ravel()
    return e / float(n_atoms)


def _analyze_member_from_energies(
    stacking: str,
    e_pa: np.ndarray,
    meta: Dict[str, Any],
    poly_degree: int,
) -> Dict[str, Any]:
    n_strain = meta["n_strain"]
    n_sep = meta["n_sep"]
    dx_g = meta["dx_g"]
    dy_g = meta["dy_g"]
    sep_g = meta["sep_g"]

    E_xz = np.full((n_strain, n_sep), np.nan)
    for i, j, aidx in meta["meta_xz"]:
        E_xz[i, j] = e_pa[aidx]
    E_yz = np.full((n_strain, n_sep), np.nan)
    for j, k, aidx in meta["meta_yz"]:
        E_yz[j, k] = e_pa[aidx]
    E_xy = np.full((n_strain, n_strain), np.nan)
    for i, j, aidx in meta["meta_xy"]:
        E_xy[i, j] = e_pa[aidx]

    # Equilibrium separation from the 1-D scan at zero in-plane strain.
    e_1d = np.array([e_pa[aidx] for aidx in meta["meta_sz"]])
    sep0 = float(sep_g[int(np.nanargmin(e_1d))])

    nu_xz, sep_xz, eps_z_xz = _poisson_nu_out_of_plane(dx_g, sep_g, E_xz, sep0, poly_degree)
    nu_yz, sep_yz, eps_z_yz = _poisson_nu_out_of_plane(dy_g, sep_g, E_yz, sep0, poly_degree)
    # ν_xy uses the E(ε_x, ε_y) slice at the mid separation of the grid.
    nu_xy, dy_xy = _poisson_nu_xy(dx_g, dy_g, E_xy, poly_degree)
    dx_xy = np.asarray(dx_g[: len(dy_xy)], dtype=float)

    strains = dx_g

    def _uniaxial(meta_idx: List[int]) -> Tuple[float, np.ndarray]:
        e2d = np.array([e_pa[i] for i in meta_idx], dtype=float)
        return young_modulus_from_strain_energy(strains, e2d, poly_degree)

    Y_x, sig_x = _uniaxial(meta["meta_sx"])
    Y_y, sig_y = _uniaxial(meta["meta_sy"])
    eps_z = (sep_g - sep0) / sep0
    e2d_z = np.array([e_pa[i] for i in meta["meta_sz"]], dtype=float)
    Y_z, sig_z = young_modulus_from_strain_energy(eps_z, e2d_z, poly_degree)

    return {
        "stacking": stacking,
        "sep0": sep0,
        "nu_xz": nu_xz,
        "nu_yz": nu_yz,
        "nu_xy": nu_xy,
        "Y_x": Y_x,
        "Y_y": Y_y,
        "Y_z": Y_z,
        "dx_g": dx_g,
        "dy_g": dy_g,
        "sep_g": sep_g,
        "sep_xz": sep_xz,
        "sep_yz": sep_yz,
        "dx_xy": dx_xy,
        "dy_xy": dy_xy,
        "eps_z_xz": eps_z_xz,
        "eps_z_yz": eps_z_yz,
        "E_xz": E_xz,
        "E_yz": E_yz,
        "E_xy": E_xy,
        "strains": strains,
        "strains_x": strains,
        "strains_y": dy_g,
        "stress_x": sig_x,
        "stress_y": sig_y,
        "stress_z": sig_z,
        "eps_z": eps_z,
        "area": _hex_cell_area(),
    }


def analyze_ensemble_stacking(
    calc_obj,
    ensemble_shuffled: np.ndarray,
    n_target: int,
    stacking: str,
    strain_range: float,
    n_strain: int,
    n_sep: int,
    poly_degree: int,
    set_params_fn: Optional[Callable[[np.ndarray], None]] = None,
) -> List[Dict[str, Any]]:
    """
    Evaluate up to ``n_target`` successful members from a shuffled ensemble.

    Skips LAMMPS failures and non-finite energies; stops when ``n_target``
    successes are collected or the shuffled list is exhausted.  Returns one
    result dict per successful member (Poisson ratios, moduli and curves).
    """
    atoms_list, meta = _build_elasticity_atom_list(stacking, strain_range, n_strain, n_sep)
    if getattr(calc_obj, "has_lj_continuum", False):
        # Bilayer on the fixed continuum substrate (bottom layer at z_eq above it).
        from blg_model_builder.models.lj_continuum import (  # noqa: PLC0415
            LJ_SUBSTRATE_Z_EQ,
            place_atoms_on_lj_substrate,
        )

        for atoms in atoms_list:
            place_atoms_on_lj_substrate(
                atoms, z_eq=LJ_SUBSTRATE_Z_EQ, substrate_z=calc_obj._lj["substrate_z"],
            )
    n_atoms = len(atoms_list[0])
    calc_obj.prepare_batch(list(atoms_list))
    results: List[Dict[str, Any]] = []
    n_skipped = 0
    n_tried = 0

    for theta in ensemble_shuffled:
        if len(results) >= n_target:
            break
        n_tried += 1
        try:
            e_pa = _energies_per_atom(calc_obj, theta, n_atoms, set_params_fn)
            if not np.all(np.isfinite(e_pa)):
                n_skipped += 1
                print(
                    f"    [{stacking}] skip ensemble member {n_tried}: "
                    f"non-finite energies",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            results.append(
                _analyze_member_from_energies(stacking, e_pa, meta, poly_degree)
            )
        except Exception as exc:
            if not _is_lammps_error(exc):
                raise
            n_skipped += 1
            print(
                f"    [{stacking}] skip ensemble member {n_tried}: "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            continue

        if len(results) == 1 or len(results) % 10 == 0:
            print(
                f"    [{stacking}] {len(results)}/{n_target} successful "
                f"(tried {n_tried})",
                flush=True,
            )

    print(
        f"    [{stacking}] done: {len(results)} successful, {n_skipped} skipped, "
        f"{n_tried} tried (pool size {ensemble_shuffled.shape[0]})",
        flush=True,
    )
    return results


def _aggregate_scalar(samples: Sequence[Dict[str, Any]], key: str) -> Tuple[float, float]:
    vals = np.array([r[key] for r in samples if np.isfinite(r.get(key, np.nan))], dtype=float)
    if vals.size == 0:
        return float("nan"), float("nan")
    return float(np.mean(vals)), float(np.std(vals))


# ---------------------------------------------------------------------------
# DFT Poisson ratios from discrete structures (quadratic fit near E minimum)
# ---------------------------------------------------------------------------


def _match_strain(values: np.ndarray, target: float, decimals: int = DFT_STRAIN_DECIMALS) -> np.ndarray:
    return np.isclose(values, float(target), atol=10.0 ** (-decimals))


def _strain_near(values: np.ndarray, target: float = 0.0) -> np.ndarray:
    """True where recovered strain is ≈ ``target`` (hold other in-plane strain fixed)."""
    return np.abs(np.asarray(values, dtype=float) - float(target)) <= DFT_CROSS_STRAIN_ATOL


def _unique_strain_values(values: np.ndarray, decimals: int = DFT_STRAIN_DECIMALS) -> np.ndarray:
    if values.size == 0:
        return np.array([], dtype=float)
    return np.sort(np.unique(np.round(values, decimals)))


def _local_quadratic_minimum(
    x: np.ndarray,
    energy: np.ndarray,
    n_local: int = DFT_N_LOCAL_QUAD,
) -> float:
    """
    Position of the minimum of E(x) from a quadratic fit near the lowest energies.

    Fits E = a·x² + b·x + c through the ``n_local`` lowest-energy points and
    returns the parabola vertex; falls back to the lowest-energy point when
    the fit is not convex or its vertex lies outside the fitted range.
    """
    x = np.asarray(x, dtype=float).ravel()
    energy = np.asarray(energy, dtype=float).ravel()
    m = np.isfinite(x) & np.isfinite(energy)
    x, energy = x[m], energy[m]
    if x.size < 3:
        return float(x[np.argmin(energy)]) if x.size else float("nan")
    ix = np.argsort(energy)[: min(int(n_local), x.size)]
    xs = x[ix]
    ys = energy[ix]
    j = np.argsort(xs)
    xs, ys = xs[j], ys[j]
    try:
        a2, a1, _ = np.polyfit(xs - np.mean(xs), ys, 2, rcond=None)
        x_min = float(np.mean(xs) - 0.5 * a1 / a2)
    except np.linalg.LinAlgError:
        return float(xs[np.argmin(ys)])
    if a2 <= 0 or x_min < xs.min() or x_min > xs.max():
        return float(xs[np.argmin(ys)])
    return x_min


def _l0_from_zero_strain_slice(data: np.ndarray, n_local: int = DFT_N_LOCAL_QUAD) -> float:
    """Equilibrium separation at ε_x = ε_y = 0 from all separations in the dataset."""
    z = _match_strain(data[:, 0], 0.0) & _match_strain(data[:, 1], 0.0)
    if not np.any(z):
        return float("nan")
    return _local_quadratic_minimum(data[z, 2], data[z, 3], n_local=n_local)


def _poisson_nu_at_zero_from_l(
    strains: np.ndarray,
    l_eq: np.ndarray,
    l0: float,
    poly_degree: int,
) -> Tuple[float, np.ndarray]:
    """
    Poisson ratio at ε = 0 from equilibrium separations l(ε).

    Returns ``(ν, ν_raw)``: ``ν_raw(ε) = -(l(ε) - l₀) / ε`` at every strain and
    the scalar ``ν = -dl/dε|₀`` from a polynomial fit to l(ε) (its
    small-strain limit).
    """
    eps = np.asarray(strains, dtype=float).ravel()
    l = np.asarray(l_eq, dtype=float).ravel()
    m = np.isfinite(eps) & np.isfinite(l)
    eps, l = eps[m], l[m]
    nu_raw = np.full(eps.size, np.nan, dtype=float)
    nz = np.abs(eps) > 1e-12
    nu_raw[nz] = -(l[nz] - l0) / eps[nz]
    if eps.size < 2:
        return float("nan"), nu_raw
    deg = min(poly_degree, int(eps.size) - 1)
    p = np.polyfit(eps, l, deg)
    return -float(np.polyval(np.polyder(p), 0.0)), nu_raw


def _poisson_nu_xy_at_zero(dx_g: np.ndarray, dy_star: np.ndarray, poly_degree: int) -> float:
    """In-plane ν_xy = -dε_y*/dε_x|₀ from equilibrium ε_y*(ε_x) at fixed sep ≈ sep₀."""
    dx = np.asarray(dx_g, dtype=float).ravel()
    dy = np.asarray(dy_star, dtype=float).ravel()
    m = np.isfinite(dx) & np.isfinite(dy)
    dx, dy = dx[m], dy[m]
    if dx.size < 2:
        return float("nan")
    deg = min(poly_degree, int(dx.size) - 1)
    p = np.polyfit(dx, dy, deg)
    return -float(np.polyval(np.polyder(p), 0.0))


def _out_of_plane_l_path(
    data: np.ndarray,
    fixed_strain_col: int,
    free_strain_col: int,
    n_local: int = DFT_N_LOCAL_QUAD,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Out-of-plane path: hold the strain in ``free_strain_col`` at 0, scan
    ``fixed_strain_col``; at each strain fit l from E(sep) over all separations.

    Returns ``(strain_values, l_eq, l0)``.
    """
    sub = data[_match_strain(data[:, free_strain_col], 0.0)]
    if sub.size == 0:
        return np.array([]), np.array([]), float("nan")

    l0 = _l0_from_zero_strain_slice(data, n_local=n_local)

    l_list: List[float] = []
    s_list: List[float] = []
    for s in DFT_STRAIN_GRID:
        if np.abs(s) <= DFT_CROSS_STRAIN_ATOL:
            continue
        block = sub[_match_strain(sub[:, fixed_strain_col], float(s))]
        if block.shape[0] < 3:
            continue
        s_list.append(float(s))
        l_list.append(_local_quadratic_minimum(block[:, 2], block[:, 3], n_local=n_local))

    return np.asarray(s_list), np.asarray(l_list), l0


def _inplane_dy_star_path(
    data: np.ndarray,
    sep0: float,
    n_local: int = DFT_N_LOCAL_QUAD,
) -> Tuple[np.ndarray, np.ndarray]:
    """At sep ≈ sep₀, for each ε_x find ε_y* minimizing E(ε_y) via local quadratic fit."""
    sep_snap = float(DFT_LAYER_SEP_GRID[np.argmin(np.abs(DFT_LAYER_SEP_GRID - sep0))])
    sub = data[np.isclose(data[:, 2], sep_snap, atol=0.04)]
    if sub.size == 0:
        return np.array([]), np.array([])

    dy_list: List[float] = []
    dx_list: List[float] = []
    for dx in DFT_STRAIN_GRID:
        block = sub[_match_strain(sub[:, 0], float(dx))]
        if block.shape[0] < 3:
            continue
        dx_list.append(float(dx))
        dy_list.append(_local_quadratic_minimum(block[:, 1], block[:, 3], n_local=n_local))
    return np.asarray(dx_list), np.asarray(dy_list)


def analyze_dft_stacking_discrete(
    stacking: str,
    data: np.ndarray,
    poly_degree: int,
    n_local: int = DFT_N_LOCAL_QUAD,
) -> Dict[str, Any]:
    """
    DFT Poisson ratios and Young's moduli from discrete rVV10 structures.

    ``data`` rows are ``[ε_x, ε_y, sep, E_per_atom]``.

    Out-of-plane (ε_x loading, ε_y = 0): for each ε_x, group structures with
    that strain and varying sep; quadratic fit on the ``n_local`` lowest-E
    points gives l(ε_x).  Similarly for ε_y loading.

    In-plane: at sep ≈ sep₀, for each ε_x group varying ε_y, quadratic fit →
    ε_y*(ε_x); ν_xy = -dε_y*/dε_x|₀.

    ν = -(l - l₀) / ε (small-strain limit: ν = -dl/dε|₀ from polynomial fit).
    """
    data = np.asarray(data, dtype=float)
    if data.ndim != 2 or data.shape[1] < 4:
        raise ValueError("data must be (N, 4): [dx, dy, sep, E_per_atom]")

    def _eps_z(sep: np.ndarray, l0: float) -> np.ndarray:
        if np.isfinite(l0) and l0 > 0:
            return (sep - l0) / l0
        return np.full_like(sep, np.nan)

    dx_g, sep_xz, l0 = _out_of_plane_l_path(data, fixed_strain_col=0, free_strain_col=1, n_local=n_local)
    nu_xz, nu_raw_xz = _poisson_nu_at_zero_from_l(dx_g, sep_xz, l0, poly_degree)

    dy_g, sep_yz, _ = _out_of_plane_l_path(data, fixed_strain_col=1, free_strain_col=0, n_local=n_local)
    nu_yz, nu_raw_yz = _poisson_nu_at_zero_from_l(dy_g, sep_yz, l0, poly_degree)

    dx_xy, dy_xy = _inplane_dy_star_path(data, l0, n_local=n_local)
    nu_xy = _poisson_nu_xy_at_zero(dx_xy, dy_xy, poly_degree)

    def _e_eq_along(fixed_col: int, free_col: int, strain_vals: np.ndarray) -> np.ndarray:
        """Lowest energy over separations at each strain (other strain ≈ 0)."""
        out = []
        cross = _strain_near(data[:, free_col], 0.0)
        for s in strain_vals:
            block = data[cross & _match_strain(data[:, fixed_col], float(s))]
            out.append(float(np.min(block[:, 3])) if block.shape[0] >= 3 else np.nan)
        return np.asarray(out, dtype=float)

    nan_fit = (float("nan"), np.array([]))
    Y_x, sig_x = (
        young_modulus_from_strain_energy(dx_g, _e_eq_along(0, 1, dx_g), poly_degree)
        if dx_g.size else nan_fit
    )
    Y_y, sig_y = (
        young_modulus_from_strain_energy(dy_g, _e_eq_along(1, 0, dy_g), poly_degree)
        if dy_g.size else nan_fit
    )

    sub_z = data[_strain_near(data[:, 0], 0.0) & _strain_near(data[:, 1], 0.0)]
    sep_g = _unique_strain_values(sub_z[:, 2]) if sub_z.size else np.array([])
    e_z = []
    for sep in sep_g:
        blk = sub_z[np.isclose(sub_z[:, 2], sep, atol=DFT_SEP_BAND_ATOL)]
        e_z.append(float(np.min(blk[:, 3])) if blk.size else np.nan)
    sep_g = np.asarray(sep_g, dtype=float)
    e_z = np.asarray(e_z, dtype=float)
    eps_z = _eps_z(sep_g, l0)
    Y_z, sig_z = young_modulus_from_strain_energy(eps_z, e_z, poly_degree) if sep_g.size else nan_fit

    print(
        f"  [DFT discrete {stacking}]  N={data.shape[0]} configs,  "
        f"l₀={l0:.4f} Å,  ν_xz={nu_xz:.4f},  ν_yz={nu_yz:.4f},  ν_xy={nu_xy:.4f}  "
        f"(quadratic fit on {n_local} lowest-E points per strain)",
        flush=True,
    )

    return {
        "stacking": stacking,
        "sep0": l0,
        "nu_xz": nu_xz,
        "nu_yz": nu_yz,
        "nu_xy": nu_xy,
        "Y_x": Y_x,
        "Y_y": Y_y,
        "Y_z": Y_z,
        "dx_g": dx_g,
        "dy_g": dy_g,
        "sep_g": sep_g,
        "sep_xz": sep_xz,
        "sep_yz": sep_yz,
        "dx_xy": dx_xy,
        "dy_xy": dy_xy,
        "eps_z_xz": _eps_z(sep_xz, l0),
        "eps_z_yz": _eps_z(sep_yz, l0),
        "nu_raw_xz": nu_raw_xz,
        "nu_raw_yz": nu_raw_yz,
        "strains": dx_g,
        "strains_x": dx_g,
        "strains_y": dy_g,
        "stress_x": sig_x,
        "stress_y": sig_y,
        "stress_z": sig_z,
        "eps_z": eps_z,
        "area": _hex_cell_area(),
        "source": "DFT_discrete",
    }


# ---------------------------------------------------------------------------
# Printing and plots
# ---------------------------------------------------------------------------


def print_elastic_summary(label: str, res: Dict[str, Any]) -> None:
    """Print Poisson ratios and Young's moduli of one result dict."""
    nu_note = (
        "ν from discrete DFT: quadratic on 5 lowest-E points, ν=-(l-l₀)/ε → dl/dε|₀"
        if res.get("source") == "DFT_discrete"
        else "ν (poly @ ε=0)"
    )

    def _fmt_Y(key: str) -> str:
        v = float(res.get(key, float("nan")))
        if not np.isfinite(v):
            return f"{key}=nan"
        return f"{key}={v:.4f} eV/atom ({v * _EV_PER_ATOM_TO_N_PER_M:.1f} N/m per layer)"

    print(
        f"\n{label} ({res['stacking']})  sep0={res['sep0']:.4f} Å\n"
        f"  {nu_note}:  ν_xz={res['nu_xz']:.4f}  ν_yz={res['nu_yz']:.4f}  ν_xy={res['nu_xy']:.4f}\n"
        f"  Young's modulus:  {_fmt_Y('Y_x')}  {_fmt_Y('Y_y')}  {_fmt_Y('Y_z')}",
        flush=True,
    )


def print_ensemble_summary(model_name: str, stacking: str, samples: List[Dict[str, Any]]) -> None:
    """Print ensemble mean / std of the Poisson ratios and Young's moduli."""
    print(f"\n=== Ensemble summary: {model_name} / {stacking} (n={len(samples)}) ===")
    for key in ("nu_xz", "nu_yz", "nu_xy"):
        mu, sd = _aggregate_scalar(samples, key)
        print(f"  {key:8s}:  mean={mu:+.5f}  std={sd:.5f}  (dimensionless)")
    for key in ("Y_x", "Y_y", "Y_z"):
        mu, sd = _aggregate_scalar(samples, key)
        print(
            f"  {key:8s}:  mean={mu:+.5f} eV/atom ({mu * _EV_PER_ATOM_TO_N_PER_M:.1f} N/m per layer)  "
            f"std={sd:.5f} eV/atom ({sd * _EV_PER_ATOM_TO_N_PER_M:.1f} N/m per layer)"
        )


def _aligned_curve_stats(
    samples: List[Dict[str, Any]],
    x_key: str,
    y_key: str,
    x_scale: float = 1.0,
    y_scale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pair (x, y) per sample, align lengths, return (x_ref, mean(y), std(y))."""
    pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    for r in samples:
        x = np.asarray(r.get(x_key, []), dtype=float).ravel() * x_scale
        y = np.asarray(r.get(y_key, []), dtype=float).ravel() * y_scale
        if x.size == 0 or y.size == 0:
            continue
        n = int(min(x.size, y.size))
        pairs.append((x[:n], y[:n]))
    if not pairs:
        return np.array([]), np.array([]), np.array([])
    n_min = min(p[0].size for p in pairs)
    x_ref = pairs[0][0][:n_min]
    ys = np.vstack([p[1][:n_min] for p in pairs])
    return x_ref, np.nanmean(ys, axis=0), np.nanstd(ys, axis=0)


def _save_figure(fig, path: str, **kwargs) -> None:
    fig.savefig(path, dpi=150, **kwargs)
    plt.close(fig)
    print(f"  Wrote {path}", flush=True)


def _plot_stress_strain_ensemble(
    model_name: str,
    stacking: str,
    samples: List[Dict[str, Any]],
    out_dir: str,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    directions = [
        ("x", "strains_x", "stress_x", r"$\varepsilon_x$"),
        ("y", "strains_y", "stress_y", r"$\varepsilon_y$"),
        ("z", "eps_z", "stress_z", r"$\varepsilon_z$"),
    ]
    for ax, (tag, strain_key, stress_key, xlab) in zip(axes, directions):
        x_ref, mu, sd = _aligned_curve_stats(samples, strain_key, stress_key, x_scale=100.0)
        ax.grid(True, alpha=0.3)
        if x_ref.size == 0:
            ax.set_title(f"stress–strain ({tag}) — no data")
            continue
        mfin = np.isfinite(mu)
        if not np.any(mfin):
            ax.set_title(f"stress–strain ({tag}) — no finite data")
            continue
        ax.plot(x_ref[mfin], mu[mfin], "C0-", lw=2, label="mean")
        ax.fill_between(
            x_ref[mfin], (mu - sd)[mfin], (mu + sd)[mfin],
            color="C0", alpha=0.25, label=r"$\pm 1\sigma$",
        )
        ax.set_xlabel(xlab + " (%)")
        ax.set_ylabel(r"$\sigma$ (eV/atom)")
        ax.set_title(f"stress–strain ({tag})")
        ax.legend(fontsize=7)
    fig.suptitle(f"{model_name} — {stacking} ensemble stress–strain", fontsize=11)
    fig.tight_layout()
    _save_figure(
        fig, os.path.join(out_dir, f"{model_name}_{stacking}_stress_strain.png"),
        bbox_inches="tight",
    )


def _plot_coupling_panel(
    ax,
    samples: List[Dict[str, Any]],
    x_key: str,
    y_key: str,
    xlab: str,
    ylab: str,
    title: str,
    x_scale: float = 100.0,
    y_scale: float = 1.0,
) -> None:
    x_ref, mu, sd = _aligned_curve_stats(samples, x_key, y_key, x_scale, y_scale)
    ax.grid(True, alpha=0.3)
    if x_ref.size == 0 or not np.any(np.isfinite(mu)):
        ax.set_title(f"{title} — no data")
        return
    m = np.isfinite(mu)
    ax.plot(x_ref[m], mu[m], "o-", ms=3, lw=1.5)
    if np.any(np.isfinite(sd)):
        ax.fill_between(
            x_ref[m], (mu - sd)[m], (mu + sd)[m], alpha=0.25, label=r"$\pm 1\sigma$",
        )
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.set_title(title)


def _plot_coupling_ensemble(
    model_name: str,
    stacking: str,
    samples: List[Dict[str, Any]],
    out_dir: str,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    _plot_coupling_panel(
        axes[0], samples, "dx_g", "sep_xz",
        r"$\varepsilon_x$ (%)", "sep* (Å)", r"$\nu_{xz}$ path",
    )
    _plot_coupling_panel(
        axes[1], samples, "dy_g", "sep_yz",
        r"$\varepsilon_y$ (%)", "sep* (Å)", r"$\nu_{yz}$ path",
    )
    _plot_coupling_panel(
        axes[2], samples, "dx_xy", "dy_xy",
        r"$\varepsilon_x$ (%)", r"$\varepsilon_y^*$ (%)",
        r"$\nu_{xy}$ at sep$\approx$sep$_0$",
        y_scale=100.0,
    )
    fig.suptitle(f"{model_name} — {stacking} in-plane / out-of-plane coupling", fontsize=11)
    fig.tight_layout()
    _save_figure(
        fig, os.path.join(out_dir, f"{model_name}_{stacking}_coupling.png"),
        bbox_inches="tight",
    )


def _plot_dft_vs_ensemble_nu(
    model_name: str,
    dft_res: Dict[str, Dict[str, Any]],
    ens_res: Dict[str, List[Dict[str, Any]]],
    out_dir: str,
) -> None:
    keys = ("nu_xz", "nu_yz", "nu_xy")
    fig, ax = plt.subplots(figsize=(7, 4))
    xlabels = []
    xpos = 0
    width = 0.35
    for stacking in STACKINGS_ELASTIC:
        if stacking not in dft_res or stacking not in ens_res:
            continue
        d = dft_res[stacking]
        for key in keys:
            mu, sd = _aggregate_scalar(ens_res[stacking], key)
            first = xpos == 0
            ax.bar(xpos - width / 2, d[key], width, color="C2", label="DFT" if first else "")
            ax.bar(xpos + width / 2, mu, width, yerr=sd, color="C0", capsize=3,
                   label="ensemble" if first else "")
            xlabels.append(f"{stacking}\n{key}")
            xpos += 1
    ax.set_xticks(np.arange(len(xlabels)))
    ax.set_xticklabels(xlabels, fontsize=8)
    ax.set_ylabel(r"Poisson ratio (@ $\varepsilon=0$)")
    ax.set_title(f"{model_name} vs DFT — Poisson ratios")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    _save_figure(fig, os.path.join(out_dir, f"{model_name}_poisson_compare.png"))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _run_dft_reference(args) -> Dict[str, Dict[str, Any]]:
    """Poisson ratios / moduli of the rVV10 reference for every stacking."""
    print("\n--- DFT (rVV10) reference ---", flush=True)
    strained = load_strained_data()
    dft_results: Dict[str, Dict[str, Any]] = {}
    for stacking in STACKINGS_ELASTIC:
        if stacking not in strained:
            print(f"  skip DFT {stacking}: no data", file=sys.stderr)
            continue
        res = analyze_dft_stacking_discrete(
            stacking, strained[stacking], args.poly_degree, n_local=DFT_N_LOCAL_QUAD,
        )
        dft_results[stacking] = res
        print_elastic_summary("DFT", res)
        if not args.no_plots:
            dft_out = os.path.join(args.figures_dir, "DFT_rVV10")
            os.makedirs(dft_out, exist_ok=True)
            _plot_stress_strain_ensemble("DFT_rVV10", stacking, [res], dft_out)
            _plot_coupling_ensemble("DFT_rVV10", stacking, [res], dft_out)
    for stacking in sorted(dft_results):
        res = dft_results[stacking]
        parts = [
            f"{key}={float(res[key]):.4f}"
            for key in ("nu_xz", "nu_yz", "nu_xy")
            if np.isfinite(float(res[key]))
        ]
        print(
            f"  {res['source']} ({stacking})  sep0={float(res['sep0']):.4f} Å"
            + ("  " + "  ".join(parts) if parts else ""),
            flush=True,
        )
    return dft_results


def main() -> None:
    p = argparse.ArgumentParser(
        description="Elasticity / Poisson UQ propagation from POD_energy MCMC ensembles.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    add_energy_models_arg(p)
    p.add_argument("--ensemble-dir", default="ensembles")
    p.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="MCMC temperature weight T for ensemble pickle (nearest match). "
        "Default: T that minimizes miscalibration_area in --calibration-metrics-dir.",
    )
    p.add_argument(
        "--calibration-metrics-dir",
        default=DEFAULT_CALIBRATION_METRICS_DIR,
        help="Directory with calibration_*.npz from plot_calibration_metrics.py --calculate.",
    )
    p.add_argument(
        "--calibration-target",
        default="energy",
        help="Target key in calibration npz (default: energy).",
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
        help="RNG seed for ensemble shuffle (must match run_uq_propagation_relaxation.py).",
    )
    p.add_argument("--n-grid", type=int, default=30, help="Grid points per strain axis.")
    p.add_argument("--n-sep", type=int, default=80, help="Grid points along separation axis.")
    p.add_argument("--strain-range", type=float, default=DEFAULT_STRAIN_RANGE)
    p.add_argument("--poly-degree", type=int, default=DEFAULT_POLY_DEGREE,
                   help="Polynomial degree for ν and stress fits at zero strain.")
    p.add_argument("--figures-dir", default="figures/elasticity")
    p.add_argument("--include-dft", action="store_true", help="Also run DFT (rVV10) reference.")
    p.add_argument("--no-plots", action="store_true")
    add_hyperparam_args(p)
    args, unknown = p.parse_known_args()
    cli_hyperparams = collect_workflow_hyperparams(args, unknown)
    if cli_hyperparams:
        print(f"  CLI hyperparameters: {cli_hyperparams}", flush=True)

    models = expand_model_patterns(args.models, args.ensemble_dir)
    if not models:
        p.error("No models matched --models patterns.")
    print(f"Models: {models}", flush=True)

    dft_results = _run_dft_reference(args) if args.include_dft else {}

    for model_name in models:
        print(f"\n--- Model: {model_name} ---", flush=True)
        if not is_uq_energy_model(model_name):
            print(
                f"  Warning: unsupported model (need a POD_energy ensemble or a classical model); "
                f"skipping {model_name!r}.",
                file=sys.stderr,
            )
            continue

        pkl_path, t_used = resolve_ensemble_pickle(
            model_name,
            args.ensemble_dir,
            args.temperature,
            calibration_metrics_dir=args.calibration_metrics_dir,
            calibration_target=args.calibration_target,
        )
        print(f"  Ensemble pickle: {pkl_path}  (T={t_used:g})", flush=True)
        ensemble = np.asarray(load_ensemble_pickle(pkl_path)["ensemble"]["energy"], dtype=float)
        ensemble_shuffled = shuffle_ensemble(ensemble, args.seed)
        print(
            f"  Shuffled ensemble (seed={args.seed}): {ensemble.shape[0]} members; "
            f"target {args.n_samples} successful per stacking",
            flush=True,
        )

        calc_obj, set_params_fn, load_name = build_uq_calculator(
            model_name, extra_kw=cli_hyperparams or None,
        )
        print(f"  LAMMPS calculator: {load_name}", flush=True)

        out_dir = os.path.join(args.figures_dir, model_name)
        os.makedirs(out_dir, exist_ok=True)
        ens_by_stacking: Dict[str, List[Dict[str, Any]]] = {}

        for stacking in STACKINGS_ELASTIC:
            print(f"  Stacking {stacking} …", flush=True)
            samples = analyze_ensemble_stacking(
                calc_obj,
                ensemble_shuffled,
                args.n_samples,
                stacking,
                args.strain_range,
                args.n_grid,
                args.n_sep,
                args.poly_degree,
                set_params_fn=set_params_fn,
            )
            ens_by_stacking[stacking] = samples
            print_ensemble_summary(model_name, stacking, samples)
            if not args.no_plots:
                _plot_stress_strain_ensemble(model_name, stacking, samples, out_dir)
                _plot_coupling_ensemble(model_name, stacking, samples, out_dir)

        summary = {
            "model_name": model_name,
            "temperature": t_used,
            "pkl_path": pkl_path,
            "n_samples_target": int(args.n_samples),
            "n_samples_success": {st: len(s) for st, s in ens_by_stacking.items()},
            "strain_range": args.strain_range,
            "poly_degree": args.poly_degree,
            "per_stacking": {
                st: {
                    key: dict(zip(("mean", "std"), _aggregate_scalar(s, key)))
                    for key in ("nu_xz", "nu_yz", "nu_xy", "Y_x", "Y_y", "Y_z")
                }
                for st, s in ens_by_stacking.items()
            },
        }
        summary_path = os.path.join(out_dir, f"{model_name}_elasticity_summary.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"  Wrote {summary_path}", flush=True)

        if dft_results and not args.no_plots:
            _plot_dft_vs_ensemble_nu(model_name, dft_results, ens_by_stacking, out_dir)

        calc_obj.close()


if __name__ == "__main__":
    main()
