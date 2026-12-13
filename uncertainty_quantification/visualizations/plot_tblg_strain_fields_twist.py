#!/usr/bin/env python3
"""
plot_tblg_strain_fields_twist.py
================================
Reproduce Kazmierczak / Van Winkle et al. (Nat. Mater. 20, 956, 2021)
reconstruction metrics from atomistic TBLG relaxation ensembles.

Local twist is measured from in-plane bond rotations (same-layer nearest
neighbors, unrelaxed→relaxed).  Interlayer stacking uses the GSFE
fractional registry on the *oriented* graphene lattice (``u_inter`` from
AA via same-sublattice Bravais partners), with AA/SP/AB labels by nearest
torus reference.  Fields are evaluated at bottom-layer atom sites (no
continuum grid interpolation).

Figures (ensemble mean ± std via ``fill_between``), written under each
``T<label>/`` directory:

* ``r_AA_w_SP_vs_twist_angle.png`` — Fig. 2e analogue
* ``theta_T_R_AA_vs_twist_angle.png`` — Fig. 3f analogue
* ``theta_R_AB_SP_vs_twist_angle.png`` — Fig. 3h analogue
* ``gamma_sxy_syx_vs_twist_angle.png`` — Fig. 3g analogue
* ``stacking_area_fractions_vs_twist_angle.png`` — Fig. 4a analogue

Also writes ``strain_field_metrics_vs_twist.csv``.

CLI mirrors ``plot_tblg_structure_v_twist_angle.py``.

Example::

    cd uncertainty_quantification
    python visualizations/plot_tblg_strain_fields_twist.py \\
        --trajectories-dir trajectories/relaxation/POD_energy_POD_index_15_8bb97b2162397248
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ase.geometry import find_mic
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
UQ_DIR = HERE.parent
REPO_ROOT = UQ_DIR.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(UQ_DIR))

from plot_tblg_cross_section_ensemble import (  # noqa: E402
    DEFAULT_FMAX_MAX,
    EnsembleGroup,
    _passes_fmax_gate,
    discover_ensemble_groups,
    expand_trajectory_path_patterns,
    read_initial_and_relaxed_frames,
)

# ---------------------------------------------------------------------------
# Style (match structure-vs-twist script)
# ---------------------------------------------------------------------------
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

DEFAULT_TRAJ_ROOT = UQ_DIR / "trajectories" / "relaxation"
A_GRAPHENE = 2.46  # Å
ROI_NM = 10.0  # Å ≈ 1 nm ROI radius (paper)
SMOOTH_SIGMA = 2.0  # Å Gaussian neighbor weight before derivatives
SMOOTH_K = 24  # neighbors for Gaussian smoothing of u_inter
GRAD_K = 18  # neighbors for local LS gradient
# Drop ensemble samples whose SP-region γ_max includes any atom above this
# (fraction; 0.10 = 10%). Experimental SP γ_max is ~0.4–0.7%.
GAMMA_MAX_SP_ATOM_CAP = 0.10
AA_FIT_RADIUS_MIN = 12.0  # Å
AA_FIT_RADIUS_FRAC = 0.35  # fraction of mean cell vector
SP_PROFILE_HALF = 25.0  # Å

# GSFE stacking references in graphene fractional coords [0, 1)^2
# (oriented so columns of M are the local graphene a1, a2).
# AB/BA at honeycomb B-sites; SP at triangular-lattice AA–AA edge midpoints.
STACK_AA_FRAC = np.array([[0.0, 0.0]], dtype=float)
STACK_AB_FRAC = np.array(
    [
        [1.0 / 3.0, 1.0 / 3.0],
        [2.0 / 3.0, 2.0 / 3.0],
    ],
    dtype=float,
)
STACK_SP_FRAC = np.array(
    [
        [0.5, 0.0],
        [0.0, 0.5],
        [0.5, 0.5],
    ],
    dtype=float,
)


# ---------------------------------------------------------------------------
# Graphene lattice / MIC helpers
# ---------------------------------------------------------------------------
def graphene_lattice_vectors(a: float = A_GRAPHENE) -> Tuple[np.ndarray, np.ndarray]:
    a1 = np.array([a, 0.0], dtype=float)
    a2 = np.array([0.5 * a, 0.5 * np.sqrt(3.0) * a], dtype=float)
    return a1, a2


def graphene_M(a: float = A_GRAPHENE) -> np.ndarray:
    """Canonical columns ``(a1, a2)`` with ``a1`` along +x (fallback only)."""
    a1, a2 = graphene_lattice_vectors(a)
    return np.column_stack([a1, a2])


def detect_graphene_M(xy: np.ndarray, cell_xy: np.ndarray) -> np.ndarray:
    """Infer graphene ``M = [a1|a2]`` from same-sublattice neighbor vectors."""
    xy = np.asarray(xy, dtype=float)
    nn = _periodic_nn_indices(xy, xy, cell_xy, k=10)
    vecs: List[np.ndarray] = []
    for i in range(xy.shape[0]):
        for j in nn[i, 1:]:
            v = mic_xy(xy[int(j)] - xy[i], cell_xy)
            L = float(np.linalg.norm(v))
            if 2.30 < L < 2.65:
                vecs.append(v)
    if len(vecs) < 50:
        return graphene_M(A_GRAPHENE)
    vecs_a = np.asarray(vecs, dtype=float)
    angs = np.mod(np.arctan2(vecs_a[:, 1], vecs_a[:, 0]), 2.0 * np.pi)
    bin_id = np.floor(angs / (np.pi / 3.0)).astype(int) % 6
    centers = []
    for b in range(6):
        sel = vecs_a[bin_id == b]
        if sel.shape[0] < 10:
            return graphene_M(A_GRAPHENE)
        centers.append(sel.mean(axis=0))
    centers_a = np.asarray(centers, dtype=float)
    best = None
    for i in range(6):
        for j in range(i + 1, 6):
            cross = float(
                centers_a[i, 0] * centers_a[j, 1]
                - centers_a[i, 1] * centers_a[j, 0]
            )
            if cross <= 0.0:
                continue
            ang = np.rad2deg(
                np.arctan2(cross, float(np.dot(centers_a[i], centers_a[j])))
            )
            if 50.0 < ang < 70.0:
                score = abs(ang - 60.0) + abs(
                    np.linalg.norm(centers_a[i]) - np.linalg.norm(centers_a[j])
                )
                if best is None or score < best[0]:
                    best = (score, centers_a[i], centers_a[j])
    if best is None:
        return graphene_M(A_GRAPHENE)
    return np.column_stack([best[1], best[2]])


def bipartite_sublattice(xy: np.ndarray, cell_xy: np.ndarray) -> np.ndarray:
    """Honeycomb 0/1 coloring via 3 nearest bond neighbors."""
    xy = np.asarray(xy, dtype=float)
    n = int(xy.shape[0])
    color = np.full(n, -1, dtype=int)
    if n == 0:
        return color
    nn = _periodic_nn_indices(xy, xy, cell_xy, k=min(4, n))
    if nn.ndim == 1:
        nn = nn.reshape(n, 1)
    for seed in range(n):
        if color[seed] >= 0:
            continue
        color[seed] = 0
        stack = [seed]
        while stack:
            i = stack.pop()
            for j in nn[i, 1:]:
                j = int(j)
                if j == i:
                    continue
                L = float(np.linalg.norm(mic_xy(xy[j] - xy[i], cell_xy)))
                if not (1.20 < L < 1.65):
                    continue
                if color[j] < 0:
                    color[j] = 1 - color[i]
                    stack.append(j)
    # Any uncolored (rare) → nearest colored
    missing = np.flatnonzero(color < 0)
    if missing.size and np.any(color >= 0):
        known = np.flatnonzero(color >= 0)
        for i in missing:
            j = int(_periodic_nn_indices(xy[i : i + 1], xy[known], cell_xy, k=1)[0])
            color[i] = color[known[j]]
    return color


def layer_masks_from_atoms(atoms) -> Tuple[np.ndarray, np.ndarray]:
    """``(bottom, top)`` masks; prefer ``mol-id``, else z midplane."""
    if atoms.has("mol-id"):
        mol = np.asarray(atoms.get_array("mol-id"), dtype=int).ravel()
        u = np.unique(mol)
        if u.size >= 2:
            return mol == int(np.min(u)), mol == int(np.max(u))
    z = np.asarray(atoms.get_positions(wrap=False), dtype=float)[:, 2]
    mid = float(np.median(z))
    return z < mid, z >= mid


def _cell3_from_xy(cell_xy: np.ndarray) -> np.ndarray:
    cell = np.eye(3, dtype=float)
    cell[:2, :2] = np.asarray(cell_xy, dtype=float)
    return cell


def mic_xy(dxy: np.ndarray, cell_xy: np.ndarray) -> np.ndarray:
    """In-plane MIC for ``(N, 2)`` or ``(2,)`` displacement vectors."""
    dxy = np.asarray(dxy, dtype=float)
    single = dxy.ndim == 1
    if single:
        dxy = dxy.reshape(1, 2)
    d3 = np.zeros((dxy.shape[0], 3), dtype=float)
    d3[:, :2] = dxy
    mic, _ = find_mic(d3, _cell3_from_xy(cell_xy), pbc=[True, True, False])
    out = np.asarray(mic, dtype=float)[:, :2]
    return out[0] if single else out


def _rotation_matrix_2d(theta_deg: float) -> np.ndarray:
    th = np.deg2rad(float(theta_deg))
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s], [s, c]], dtype=float)


def _tile_offsets() -> np.ndarray:
    return np.array(
        [[i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)], dtype=float
    )


@dataclass(frozen=True)
class PeriodicNeighborCache:
    """Cached periodic neighbors for strain smoothing / gradients.

    Built once with ``ase.neighborlist.NeighborList`` from the (shared)
    initial bottom-layer XY.  ``idxs`` are original atom indices; ``dxy`` are
    MIC displacement vectors (Å) from atom ``i`` to each neighbor image.
    """
    dist: np.ndarray  # (n, k)
    idxs: np.ndarray  # (n, k)
    dxy: np.ndarray  # (n, k, 2)
    n: int
    k: int
    cutoff: float = 0.0


@dataclass(frozen=True)
class StrainNeighborCaches:
    """Neighbor lists for ``smooth_vector_field`` and ``local_gradient``.

    Built once per twist angle from the (shared) initial bottom-layer XY;
    reused across ensemble samples.
    """
    smooth: PeriodicNeighborCache
    grad: PeriodicNeighborCache


def _neighbor_cutoff_for_k(xy: np.ndarray, cell_xy: np.ndarray, k: int) -> float:
    """Cutoff large enough to enclose ~``k`` neighbors (with slack)."""
    n = int(xy.shape[0])
    area = abs(float(np.linalg.det(np.asarray(cell_xy, dtype=float))))
    rho = float(n) / max(area, 1e-30)
    r_k = float(np.sqrt(max(int(k), 1) / (np.pi * rho + 1e-30)))
    return max(3.0, 1.75 * r_k)


def build_periodic_neighbor_cache(
    xy: np.ndarray,
    cell_xy: np.ndarray,
    *,
    k: int,
    cutoff: Optional[float] = None,
) -> PeriodicNeighborCache:
    """Build a periodic k-NN cache via ``ase.neighborlist.NeighborList``."""
    from ase import Atoms
    from ase.neighborlist import NeighborList

    xy = np.asarray(xy, dtype=float)
    cell_xy = np.asarray(cell_xy, dtype=float)
    n = int(xy.shape[0])
    if n == 0:
        return PeriodicNeighborCache(
            dist=np.zeros((0, 0), dtype=float),
            idxs=np.zeros((0, 0), dtype=int),
            dxy=np.zeros((0, 0, 2), dtype=float),
            n=0,
            k=0,
            cutoff=0.0,
        )
    k_use = int(min(max(int(k), 1), n))
    if cutoff is None:
        cutoff = _neighbor_cutoff_for_k(xy, cell_xy, k_use)
    cutoff = float(cutoff)

    cell3 = _cell3_from_xy(cell_xy)
    pos = np.zeros((n, 3), dtype=float)
    pos[:, :2] = xy
    atoms = Atoms(
        numbers=np.full(n, 6, dtype=int),
        positions=pos,
        cell=cell3,
        pbc=(True, True, False),
    )
    # NeighborList cutoffs are per-atom radii; pair if d < r_i + r_j.
    nl = NeighborList(
        [0.5 * cutoff] * n,
        self_interaction=True,
        bothways=True,
        skin=0.0,
    )
    if not nl.update(atoms):
        # ASE returns False when the list did not need rebuilding; still valid.
        pass

    dist = np.full((n, k_use), np.inf, dtype=float)
    idxs = np.zeros((n, k_use), dtype=int)
    dxy = np.zeros((n, k_use, 2), dtype=float)
    for i in range(n):
        idxs[i, :] = i
        neigh, offsets = nl.get_neighbors(i)
        if len(neigh) == 0:
            dist[i, 0] = 0.0
            continue
        vecs = pos[neigh] - pos[i] + offsets.astype(float) @ cell3
        d = np.linalg.norm(vecs, axis=1)
        order = np.argsort(d)[:k_use]
        m = int(order.size)
        dist[i, :m] = d[order]
        idxs[i, :m] = np.asarray(neigh, dtype=int)[order]
        dxy[i, :m] = vecs[order, :2]

    return PeriodicNeighborCache(
        dist=dist, idxs=idxs, dxy=dxy, n=n, k=k_use, cutoff=cutoff,
    )


def build_strain_neighbor_caches(
    xy: np.ndarray,
    cell_xy: np.ndarray,
    *,
    smooth_k: int = SMOOTH_K,
    grad_k: int = GRAD_K,
) -> StrainNeighborCaches:
    """Neighbor caches for γ_max strain pipeline (one per twist angle)."""
    # One ASE NeighborList at the larger cutoff, then trim to each k.
    k_max = int(max(smooth_k, grad_k))
    cutoff = _neighbor_cutoff_for_k(xy, cell_xy, k_max)
    full = build_periodic_neighbor_cache(xy, cell_xy, k=k_max, cutoff=cutoff)

    def _trim(cache: PeriodicNeighborCache, k: int) -> PeriodicNeighborCache:
        k_use = int(min(max(int(k), 1), cache.k))
        return PeriodicNeighborCache(
            dist=cache.dist[:, :k_use].copy(),
            idxs=cache.idxs[:, :k_use].copy(),
            dxy=cache.dxy[:, :k_use, :].copy(),
            n=cache.n,
            k=k_use,
            cutoff=cache.cutoff,
        )

    return StrainNeighborCaches(
        smooth=_trim(full, smooth_k),
        grad=_trim(full, grad_k),
    )


def _periodic_xy_tree(xy: np.ndarray, cell_xy: np.ndarray) -> cKDTree:
    offs = _tile_offsets()
    tiles = []
    for o in offs:
        shift = o[0] * cell_xy[0] + o[1] * cell_xy[1]
        tiles.append(xy + shift)
    return cKDTree(np.vstack(tiles))


def _periodic_nn_indices(
    query_xy: np.ndarray, ref_xy: np.ndarray, cell_xy: np.ndarray, *, k: int = 1
) -> np.ndarray:
    offs = _tile_offsets()
    n = int(ref_xy.shape[0])
    tiles = []
    for o in offs:
        shift = o[0] * cell_xy[0] + o[1] * cell_xy[1]
        tiles.append(ref_xy + shift)
    tree = cKDTree(np.vstack(tiles))
    _, idx = tree.query(query_xy, k=k)
    idx = np.asarray(idx, dtype=int)
    if k == 1:
        return idx % n
    return idx % n


def _periodic_min_dist(
    query: np.ndarray, ref: np.ndarray, cell_xy: np.ndarray
) -> np.ndarray:
    if ref.size == 0:
        return np.full(query.shape[0], np.inf)
    tree = _periodic_xy_tree(ref, cell_xy)
    d, _ = tree.query(query, k=1)
    return np.asarray(d, dtype=float)


# ---------------------------------------------------------------------------
# 1. Local twist (bond rotation)
# ---------------------------------------------------------------------------
def local_bond_rotations_deg(
    pos0: np.ndarray,
    pos1: np.ndarray,
    cell_xy: np.ndarray,
    layer_mask: np.ndarray,
) -> np.ndarray:
    """Mean in-plane bond rotation ``Δφ`` (deg) for atoms in ``layer_mask``.

    Neighbors are the 3 nearest same-layer atoms in the *unrelaxed* frame
    (periodic MIC).  Bond directions are compared unrelaxed→relaxed.
    Returns a length-``N_layer`` array aligned with ``where(layer_mask)``.
    """
    idx = np.flatnonzero(np.asarray(layer_mask, dtype=bool))
    n = int(idx.size)
    out = np.zeros(n, dtype=float)
    if n == 0:
        return out
    xy0 = np.asarray(pos0, dtype=float)[idx, :2]
    xy1 = np.asarray(pos1, dtype=float)[idx, :2]
    k_nn = int(min(3, n - 1)) if n > 1 else 0
    if k_nn <= 0:
        return out

    # Exclude self: query k+1 and drop zero-distance hit.
    nn = _periodic_nn_indices(xy0, xy0, cell_xy, k=k_nn + 1)
    if nn.ndim == 1:
        nn = nn.reshape(n, 1)
    for ii in range(n):
        neigh = []
        for j in nn[ii]:
            j = int(j)
            if j == ii:
                continue
            neigh.append(j)
            if len(neigh) >= k_nn:
                break
        if not neigh:
            continue
        phis = []
        for j in neigh:
            v0 = mic_xy(xy0[j] - xy0[ii], cell_xy)
            v1 = mic_xy(xy1[j] - xy1[ii], cell_xy)
            n0 = float(np.linalg.norm(v0))
            n1 = float(np.linalg.norm(v1))
            if n0 < 1e-12 or n1 < 1e-12:
                continue
            u0 = v0 / n0
            u1 = v1 / n1
            cross = float(u0[0] * u1[1] - u0[1] * u1[0])
            dot = float(np.dot(u0, u1))
            phis.append(np.rad2deg(np.arctan2(cross, dot)))
        if phis:
            out[ii] = float(np.mean(phis))
    return out


def compute_delta_phi_all(atoms_init, atoms_rel) -> Tuple[np.ndarray, np.ndarray]:
    """Per-atom bond-rotation ``Δφ`` (deg) and in-plane cell ``(2, 2)``."""
    pos0 = np.asarray(atoms_init.get_positions(wrap=False), dtype=float)
    pos1 = np.asarray(atoms_rel.get_positions(wrap=False), dtype=float)
    cell = np.asarray(atoms_rel.get_cell(), dtype=float)
    cell_xy = cell[:2, :2].copy()
    bot, top = layer_masks_from_atoms(atoms_init)
    delta = np.zeros(pos0.shape[0], dtype=float)
    delta[bot] = local_bond_rotations_deg(pos0, pos1, cell_xy, bot)
    delta[top] = local_bond_rotations_deg(pos0, pos1, cell_xy, top)
    return delta, cell_xy


# ---------------------------------------------------------------------------
# 2. GSFE stacking / u_inter
# ---------------------------------------------------------------------------
def pair_same_sublattice_partners(
    xy_bot: np.ndarray,
    xy_top: np.ndarray,
    top_global_idx: np.ndarray,
    cell_xy: np.ndarray,
    col_bot: np.ndarray,
    col_top: np.ndarray,
    *,
    flip_top: bool = False,
) -> np.ndarray:
    """Nearest same-sublattice top index for each bottom atom (Bravais partners)."""
    partner = np.empty(xy_bot.shape[0], dtype=int)
    for c in (0, 1):
        b_loc = np.flatnonzero(col_bot == c)
        t_c = (1 - c) if flip_top else c
        t_loc = np.flatnonzero(col_top == t_c)
        if b_loc.size == 0:
            continue
        if t_loc.size == 0:
            t_loc = np.flatnonzero(col_top == (1 - t_c))
        nn = _periodic_nn_indices(xy_bot[b_loc], xy_top[t_loc], cell_xy, k=1)
        partner[b_loc] = top_global_idx[t_loc[nn]]
    return partner


def align_sublattice_pairing(
    xy_bot: np.ndarray,
    xy_top: np.ndarray,
    top_global_idx: np.ndarray,
    cell_xy: np.ndarray,
    col_bot: np.ndarray,
    col_top: np.ndarray,
    *,
    pos_all_rel: Optional[np.ndarray] = None,
    bot_idx: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, bool]:
    """Choose top-color flip so Bravais partners track geometric AA.

    Prefer the flip that places the largest fraction of high interlayer-
    separation sites into the AA Voronoi cell (buckling diagnostic).
    """
    trials = []
    for flip in (False, True):
        partner = pair_same_sublattice_partners(
            xy_bot,
            xy_top,
            top_global_idx,
            cell_xy,
            col_bot,
            col_top,
            flip_top=flip,
        )
        trials.append((flip, partner))

    if pos_all_rel is not None and bot_idx is not None:
        best = None
        M = detect_graphene_M(xy_bot, cell_xy)
        for flip, partner in trials:
            sep = np.abs(
                pos_all_rel[partner, 2] - pos_all_rel[bot_idx, 2]
            )
            thr = float(np.quantile(sep, 0.90))
            hi = sep >= thr
            if not np.any(hi):
                continue
            frac = stacking_frac_from_pairs(
                pos_all_rel[bot_idx, :2], pos_all_rel[partner, :2], M
            )
            lab = classify_stacking_frac(frac, M)
            score = float(np.mean(lab[hi] == 0))
            if best is None or score > best[0]:
                best = (score, flip, partner)
        if best is not None:
            return best[2], best[1]

    best_flip = False
    best_partner = trials[0][1]
    best_n = -1
    inv = {int(g): i for i, g in enumerate(top_global_idx)}
    for flip, partner in trials:
        d = np.array(
            [
                np.linalg.norm(
                    mic_xy(xy_top[inv[int(partner[i])]] - xy_bot[i], cell_xy)
                )
                for i in range(xy_bot.shape[0])
            ]
        )
        n_aa = int(np.sum(d < 0.15))
        if n_aa > best_n:
            best_n = n_aa
            best_flip = flip
            best_partner = partner
    return best_partner, best_flip


def stacking_frac_from_pairs(
    r_bot_xy: np.ndarray,
    r_top_xy: np.ndarray,
    M: np.ndarray,
) -> np.ndarray:
    """Fractional stacking ``M^{-1}(r_top − r_bot)`` folded into ``[0, 1)``."""
    Minv = np.linalg.inv(np.asarray(M, dtype=float))
    d = np.asarray(r_top_xy, dtype=float) - np.asarray(r_bot_xy, dtype=float)
    frac = (Minv @ d.T).T
    return np.mod(frac, 1.0)


def u_inter_from_frac(frac: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Cartesian stacking vector from AA (Å), centered to nearest lattice image."""
    frac = np.asarray(frac, dtype=float)
    f_c = frac - np.round(frac)
    return (np.asarray(M, dtype=float) @ f_c.T).T


def _torus_dist_cart(
    frac: np.ndarray, ref: np.ndarray, M: np.ndarray
) -> np.ndarray:
    """Min Cartesian distance on the graphene torus for each ``frac`` vs one ref."""
    frac = np.asarray(frac, dtype=float)
    ref = np.asarray(ref, dtype=float).reshape(2)
    best = np.full(frac.shape[0], np.inf)
    for n0 in (-1, 0, 1):
        for n1 in (-1, 0, 1):
            d = frac - ref - np.array([n0, n1], dtype=float)
            cart = (M @ d.T).T
            dist = np.linalg.norm(cart, axis=1)
            best = np.minimum(best, dist)
    return best


def classify_stacking_frac(frac: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Labels ``0=AA, 1=SP, 2=AB/BA`` by nearest GSFE reference (torus)."""
    frac = np.asarray(frac, dtype=float)
    M = np.asarray(M, dtype=float)
    d_aa = np.min(
        [_torus_dist_cart(frac, r, M) for r in STACK_AA_FRAC], axis=0
    )
    d_sp = np.min(
        [_torus_dist_cart(frac, r, M) for r in STACK_SP_FRAC], axis=0
    )
    d_ab = np.min(
        [_torus_dist_cart(frac, r, M) for r in STACK_AB_FRAC], axis=0
    )
    dists = np.stack([d_aa, d_sp, d_ab], axis=1)
    return np.argmin(dists, axis=1).astype(int)


def stacking_area_fractions_from_labels(
    labels: np.ndarray,
) -> Tuple[float, float, float]:
    """``(A_AA%, A_SP%, A_AB%)`` from atom-count labels."""
    lab = np.asarray(labels, dtype=int).ravel()
    n = max(lab.size, 1)
    aa = 100.0 * float(np.mean(lab == 0))
    sp = 100.0 * float(np.mean(lab == 1))
    ab = 100.0 * float(np.mean(lab == 2))
    return aa, sp, ab


def _ab_cartesian_endpoints(M: np.ndarray) -> np.ndarray:
    """AB/BA stacking vectors (Å) for SP-wall frame alignment."""
    M = np.asarray(M, dtype=float)
    vecs = []
    for fr in STACK_AB_FRAC:
        fc = fr - np.round(fr)
        vecs.append(M @ fc)
    return np.asarray(vecs, dtype=float)


# ---------------------------------------------------------------------------
# Stacking field at bottom sites
# ---------------------------------------------------------------------------
@dataclass
class StackingField:
    """GSFE stacking + bond-rotation fields at bottom-layer atom sites."""

    xy: np.ndarray  # (N, 2) unrelaxed bottom xy
    stack_frac: np.ndarray  # (N, 2) relaxed fractional stacking
    u_inter: np.ndarray  # (N, 2) relaxed stacking cart from AA
    u_inter_init: np.ndarray  # (N, 2) unrelaxed / rigid stacking cart
    labels: np.ndarray  # (N,) 0=AA, 1=SP, 2=AB
    labels_init: np.ndarray  # (N,) rigid-frame labels
    partner_top_idx: np.ndarray  # (N,) global top AA-partner indices
    cell_xy: np.ndarray  # (2, 2)
    M: np.ndarray  # (2, 2) graphene lattice matrix
    delta_phi_all: np.ndarray  # (N_atoms,) bond Δφ (deg)
    theta_R_site: np.ndarray  # (N,) relative layer rotation (deg)
    theta_T_site: np.ndarray  # (N,) θ_m + θ_R (deg)
    theta_deg: float = 0.0


def build_stacking_field(
    atoms_init,
    atoms_rel,
    theta_deg: float,
    *,
    origin: Optional[np.ndarray] = None,
    compute_twist: bool = True,
) -> StackingField:
    """Build GSFE stacking + local-twist fields at bottom atoms.

    Stacking uses same-sublattice (Bravais) partners so ``u_inter`` is the
    GSFE shift from AA on the graphene torus.  Local twist is the mean
    in-plane bond rotation (same 3 NN indices unrelaxed→relaxed); the
    interlayer reconstruction angle is ``θ_R = Δφ_top − Δφ_bot``.
    """
    del origin  # pairing is sublattice-based, not global untwist
    bot, top = layer_masks_from_atoms(atoms_init)
    pos0 = np.asarray(atoms_init.get_positions(wrap=False), dtype=float)
    pos1 = np.asarray(atoms_rel.get_positions(wrap=False), dtype=float)
    cell = np.asarray(atoms_rel.get_cell(), dtype=float)
    cell_xy = cell[:2, :2].copy()

    bot_idx = np.flatnonzero(bot)
    top_idx = np.flatnonzero(top)
    xy_b = pos0[bot_idx, :2]
    xy_t = pos0[top_idx, :2]

    M = detect_graphene_M(xy_b, cell_xy)
    col_b = bipartite_sublattice(xy_b, cell_xy)
    col_t = bipartite_sublattice(xy_t, cell_xy)
    partner, _ = align_sublattice_pairing(
        xy_b,
        xy_t,
        top_idx,
        cell_xy,
        col_b,
        col_t,
        pos_all_rel=pos1,
        bot_idx=bot_idx,
    )

    frac = stacking_frac_from_pairs(pos1[bot_idx, :2], pos1[partner, :2], M)
    u_inter = u_inter_from_frac(frac, M)
    labels = classify_stacking_frac(frac, M)

    frac0 = stacking_frac_from_pairs(pos0[bot_idx, :2], pos0[partner, :2], M)
    u_init = u_inter_from_frac(frac0, M)
    labels_init = classify_stacking_frac(frac0, M)

    n_atoms = pos0.shape[0]
    if compute_twist:
        delta_phi, _ = compute_delta_phi_all(atoms_init, atoms_rel)
        theta_R = delta_phi[partner] - delta_phi[bot_idx]
        theta_T = float(theta_deg) + theta_R
    else:
        delta_phi = np.full(n_atoms, np.nan, dtype=float)
        theta_R = np.full(bot_idx.size, np.nan, dtype=float)
        theta_T = np.full(bot_idx.size, np.nan, dtype=float)

    return StackingField(
        xy=xy_b,
        stack_frac=frac,
        u_inter=u_inter,
        u_inter_init=u_init,
        labels=labels,
        labels_init=labels_init,
        partner_top_idx=partner,
        cell_xy=cell_xy,
        M=M,
        delta_phi_all=delta_phi,
        theta_R_site=theta_R,
        theta_T_site=theta_T,
        theta_deg=float(theta_deg),
    )


def smooth_vector_field(
    xy: np.ndarray,
    u: np.ndarray,
    cell_xy: np.ndarray,
    *,
    sigma: float = SMOOTH_SIGMA,
    k: int = SMOOTH_K,
    neighbor_cache: Optional[PeriodicNeighborCache] = None,
) -> np.ndarray:
    """Periodic Gaussian-weighted k-NN average of a 2-vector field."""
    xy = np.asarray(xy, dtype=float)
    u = np.asarray(u, dtype=float)
    n = xy.shape[0]
    if n == 0:
        return u.copy()
    if neighbor_cache is not None:
        if int(neighbor_cache.n) != n:
            raise ValueError(
                f"neighbor cache n={neighbor_cache.n} != xy n={n}"
            )
        dist = neighbor_cache.dist
        idxs = neighbor_cache.idxs
    else:
        k_use = int(min(max(k, 4), n))
        cache = build_periodic_neighbor_cache(xy, cell_xy, k=k_use)
        dist = cache.dist
        idxs = cache.idxs

    sig2 = float(sigma) * float(sigma)
    # Vectorized: w_ij = exp(-d²/2σ²) for finite distances.
    finite = np.isfinite(dist)
    w = np.zeros_like(dist, dtype=float)
    w[finite] = np.exp(-0.5 * (dist[finite] * dist[finite]) / sig2)
    wsum = w.sum(axis=1, keepdims=True)
    u_nb = u[idxs]  # (n, k, 2)
    out = (w[:, :, None] * u_nb).sum(axis=1)
    good = wsum[:, 0] > 1e-30
    out[good] /= wsum[good]
    out[~good] = u[~good]
    return out


def local_gradient(
    xy: np.ndarray,
    u: np.ndarray,
    cell_xy: np.ndarray,
    *,
    k: int = GRAD_K,
    neighbor_cache: Optional[PeriodicNeighborCache] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Local LS gradients ``(dux_dx, dux_dy, duy_dx, duy_dy)`` at each point.

    Ill-conditioned fits are returned as NaN so callers can use nanmean/nanmedian.
    Vectorized over atoms via batched 2×2 normal equations.
    """
    xy = np.asarray(xy, dtype=float)
    u = np.asarray(u, dtype=float)
    n = xy.shape[0]
    if n == 0:
        empty = np.full(0, np.nan)
        return empty, empty, empty, empty
    if neighbor_cache is not None:
        if int(neighbor_cache.n) != n:
            raise ValueError(
                f"neighbor cache n={neighbor_cache.n} != xy n={n}"
            )
        idxs = neighbor_cache.idxs
        dX = neighbor_cache.dxy
    else:
        k_use = int(min(max(k, 4), n))
        cache = build_periodic_neighbor_cache(xy, cell_xy, k=k_use)
        idxs = cache.idxs
        dX = cache.dxy

    dU = u[idxs] - u[:, None, :]  # (n, k, 2)
    # Drop self / zero-length MIC images.
    w = (np.sum(dX * dX, axis=2) > 1e-12).astype(float)  # (n, k)
    n_eff = w.sum(axis=1)
    Xw = dX * w[:, :, None]
    XtX = np.einsum("nki,nkj->nij", Xw, Xw)  # (n, 2, 2)
    rhs_x = np.einsum("nki,nk->ni", Xw, dU[:, :, 0] * w)
    rhs_y = np.einsum("nki,nk->ni", Xw, dU[:, :, 1] * w)

    det = XtX[:, 0, 0] * XtX[:, 1, 1] - XtX[:, 0, 1] * XtX[:, 1, 0]
    # Match prior cond(XᵀX) > 1e8 rejection via |det| vs Frobenius scale.
    fro2 = np.einsum("nij,nij->n", XtX, XtX)
    ok = (n_eff >= 4.0) & np.isfinite(det) & (np.abs(det) > fro2 / 1e8 + 1e-30)

    dux_dx = np.full(n, np.nan)
    dux_dy = np.full(n, np.nan)
    duy_dx = np.full(n, np.nan)
    duy_dy = np.full(n, np.nan)
    if not np.any(ok):
        return dux_dx, dux_dy, duy_dx, duy_dy

    # Analytic 2×2 inverse (avoids batched np.linalg.solve shape quirks).
    a = XtX[ok, 0, 0]
    b = XtX[ok, 0, 1]
    c = XtX[ok, 1, 0]
    d = XtX[ok, 1, 1]
    inv_det = 1.0 / det[ok]
    inv00 = d * inv_det
    inv01 = -b * inv_det
    inv10 = -c * inv_det
    inv11 = a * inv_det
    rx0, rx1 = rhs_x[ok, 0], rhs_x[ok, 1]
    ry0, ry1 = rhs_y[ok, 0], rhs_y[ok, 1]
    dux_dx[ok] = inv00 * rx0 + inv01 * rx1
    dux_dy[ok] = inv10 * rx0 + inv11 * rx1
    duy_dx[ok] = inv00 * ry0 + inv01 * ry1
    duy_dy[ok] = inv10 * ry0 + inv11 * ry1
    return dux_dx, dux_dy, duy_dx, duy_dy


# ---------------------------------------------------------------------------
# AA radius / SP width / ROI
# ---------------------------------------------------------------------------
def find_aa_centers(
    xy: np.ndarray,
    labels: np.ndarray,
    cell_xy: np.ndarray,
) -> np.ndarray:
    """Cluster AA-labeled atoms into AA centers (periodic)."""
    labels = np.asarray(labels, dtype=int)
    seed = labels == 0
    if not np.any(seed):
        return xy[:1].copy() if xy.shape[0] else np.zeros((0, 2))

    xy_s = xy[seed]
    L = 0.5 * (np.linalg.norm(cell_xy[0]) + np.linalg.norm(cell_xy[1]))
    merge = max(8.0, 0.15 * L)
    centers: List[np.ndarray] = []
    used = np.zeros(xy_s.shape[0], dtype=bool)
    tree = _periodic_xy_tree(xy_s, cell_xy)
    order = np.arange(xy_s.shape[0])
    for oi in order:
        if used[oi]:
            continue
        inds = tree.query_ball_point(xy_s[oi], r=merge)
        inds = [j % xy_s.shape[0] for j in inds]
        inds = [j for j in inds if not used[j]]
        if not inds:
            continue
        for j in inds:
            used[j] = True
        centers.append(np.mean(xy_s[inds], axis=0))
    if not centers:
        return xy_s[:1].copy()
    return np.asarray(centers, dtype=float)


def fit_aa_radius(
    xy: np.ndarray,
    labels: np.ndarray,
    cell_xy: np.ndarray,
    *,
    fit_radius: float | None = None,
) -> float:
    """Mean ``r_AA`` (Å): max distance of AA-labeled atoms about each center."""
    centers = find_aa_centers(xy, labels, cell_xy)
    if centers.size == 0:
        return float("nan")
    L = 0.5 * (np.linalg.norm(cell_xy[0]) + np.linalg.norm(cell_xy[1]))
    if fit_radius is None:
        fit_radius = max(AA_FIT_RADIUS_MIN, AA_FIT_RADIUS_FRAC * L)
    tree = _periodic_xy_tree(xy, cell_xy)
    offs = _tile_offsets()
    tiled_xy = np.vstack(
        [xy + o[0] * cell_xy[0] + o[1] * cell_xy[1] for o in offs]
    )
    tiled_lab = np.tile(np.asarray(labels, dtype=int), len(offs))
    radii: List[float] = []
    r_max_ok = 0.45 * L
    for c in centers:
        inds = tree.query_ball_point(c, r=float(fit_radius))
        if not inds:
            continue
        inds = np.asarray(inds, dtype=int)
        aa = tiled_lab[inds] == 0
        if int(aa.sum()) < 2:
            continue
        pts = tiled_xy[inds][aa]
        r = np.linalg.norm(pts - c, axis=1)
        r_aa = float(np.max(r))
        if 0.5 < r_aa < r_max_ok:
            radii.append(r_aa)
    if not radii:
        return float("nan")
    return float(np.mean(radii))


def measure_sp_width(
    xy: np.ndarray,
    labels: np.ndarray,
    cell_xy: np.ndarray,
) -> float:
    """Median SP wall width (Å) from SP-labeled atoms across AA–AA edges."""
    centers = find_aa_centers(xy, labels, cell_xy)
    if centers.shape[0] < 2:
        return float("nan")
    labels = np.asarray(labels, dtype=int)
    tree_c = _periodic_xy_tree(centers, cell_xy)
    L = 0.5 * (np.linalg.norm(cell_xy[0]) + np.linalg.norm(cell_xy[1]))
    pair_cut = 0.85 * L
    widths: List[float] = []
    seen = set()
    offs = _tile_offsets()
    tiled_c = np.vstack(
        [centers + o[0] * cell_xy[0] + o[1] * cell_xy[1] for o in offs]
    )

    for i, c in enumerate(centers):
        idxs = tree_c.query_ball_point(c, r=pair_cut)
        for jtile in idxs:
            j = int(jtile) % centers.shape[0]
            if j == i:
                continue
            key = (min(i, j), max(i, j))
            if key in seen:
                continue
            dvec = tiled_c[jtile] - c
            dist = float(np.linalg.norm(dvec))
            if dist < 1e-6 or dist > pair_cut:
                continue
            seen.add(key)
            tangent = dvec / dist
            normal = np.array([-tangent[1], tangent[0]], dtype=float)
            mid = c + 0.5 * dvec

            rel = xy - mid
            best = rel.copy()
            best_n2 = np.sum(best * best, axis=1)
            for o in offs:
                shift = o[0] * cell_xy[0] + o[1] * cell_xy[1]
                cand = rel - shift
                n2 = np.sum(cand * cand, axis=1)
                take = n2 < best_n2
                best[take] = cand[take]
                best_n2[take] = n2[take]
            along = best @ tangent
            across = best @ normal
            half = min(SP_PROFILE_HALF, 0.45 * dist)
            band = (
                (np.abs(along) < 0.25 * dist)
                & (np.abs(across) < half)
                & (labels == 1)
            )
            if int(band.sum()) < 4:
                continue
            x = across[band]
            order = np.argsort(x)
            xp = x[order]
            if xp.size >= 2:
                gaps = np.diff(xp)
                med = float(np.median(gaps)) if gaps.size else 1.0
                breaks = np.where(gaps > max(2.0, 3.0 * med))[0]
                segments = np.split(xp, breaks + 1)
                chosen = None
                for seg in segments:
                    if seg.size and seg.min() <= 0.0 <= seg.max():
                        chosen = seg
                        break
                if chosen is None:
                    chosen = xp
                w = float(chosen.max() - chosen.min())
            else:
                w = float(xp.max() - xp.min()) if xp.size else float("nan")
            if np.isfinite(w) and 0.5 < w < 0.8 * L:
                widths.append(w)
    if not widths:
        return float("nan")
    return float(np.median(widths))


def _sp_wall_distance(
    xy: np.ndarray,
    centers: np.ndarray,
    cell_xy: np.ndarray,
) -> np.ndarray:
    """Distance (Å) from each point to the nearest AA–AA edge (SP wall)."""
    n = xy.shape[0]
    if centers.shape[0] < 2:
        return np.full(n, np.inf)
    tree_c = _periodic_xy_tree(centers, cell_xy)
    L = 0.5 * (np.linalg.norm(cell_xy[0]) + np.linalg.norm(cell_xy[1]))
    pair_cut = 0.85 * L
    offs = _tile_offsets()
    tiled_c = np.vstack(
        [centers + o[0] * cell_xy[0] + o[1] * cell_xy[1] for o in offs]
    )
    d_wall = np.full(n, np.inf)
    seen = set()
    for i, c in enumerate(centers):
        idxs = tree_c.query_ball_point(c, r=pair_cut)
        for jtile in idxs:
            j = int(jtile) % centers.shape[0]
            if j <= i:
                continue
            key = (i, j)
            if key in seen:
                continue
            dvec = tiled_c[jtile] - c
            dist = float(np.linalg.norm(dvec))
            if dist < 1e-6 or dist > pair_cut:
                continue
            seen.add(key)
            tangent = dvec / dist
            normal = np.array([-tangent[1], tangent[0]], dtype=float)
            mid = c + 0.5 * dvec
            rel = xy - mid
            best = rel.copy()
            best_n2 = np.sum(best * best, axis=1)
            for o in offs:
                shift = o[0] * cell_xy[0] + o[1] * cell_xy[1]
                cand = rel - shift
                n2 = np.sum(cand * cand, axis=1)
                take = n2 < best_n2
                best[take] = cand[take]
                best_n2[take] = n2[take]
            along = best @ tangent
            across = best @ normal
            along_c = np.clip(along, -0.5 * dist, 0.5 * dist)
            d_seg = np.sqrt((along - along_c) ** 2 + across**2)
            d_wall = np.minimum(d_wall, d_seg)
    return d_wall


def _roi_masks(
    xy: np.ndarray,
    labels: np.ndarray,
    cell_xy: np.ndarray,
    *,
    roi: float = ROI_NM,
) -> Dict[str, np.ndarray]:
    """AA / SP / AB ROI masks (Kazmierczak Methods)."""
    centers = find_aa_centers(xy, labels, cell_xy)
    n = xy.shape[0]
    d_aa = (
        _periodic_min_dist(xy, centers, cell_xy)
        if centers.size
        else np.full(n, np.inf)
    )
    d_sp = _sp_wall_distance(xy, centers, cell_xy)

    aa_mask = d_aa <= float(roi)
    sp_mask = (d_sp <= float(roi)) & (~aa_mask)
    aa_wide = d_aa <= 1.5 * float(roi)
    sp_wide = d_sp <= 1.5 * float(roi)
    ab_mask = (~aa_wide) & (~sp_wide)
    return {"AA": aa_mask, "SP": sp_mask, "AB": ab_mask}


def _robust_mean(values: np.ndarray, *, soft_clip: Optional[float] = None) -> float:
    """Nan-aware median; optional absolute soft-clip before averaging."""
    v = np.asarray(values, dtype=float).ravel()
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan")
    if soft_clip is not None and soft_clip > 0:
        v = v[np.abs(v) <= float(soft_clip)]
        if v.size == 0:
            return float("nan")
    return float(np.median(v))


def region_averaged_rotation(
    xy: np.ndarray,
    labels: np.ndarray,
    cell_xy: np.ndarray,
    theta_t: np.ndarray,
    theta_r: np.ndarray,
    *,
    theta_deg: float,
) -> Dict[str, float]:
    """Medians of θ_T / θ_R over GSFE-labeled AA / AB / SP sites."""
    del xy, cell_xy  # label-based regions (GSFE nearest-ref)
    labels = np.asarray(labels, dtype=int)
    clip = max(5.0, 5.0 * abs(float(theta_deg)))
    out: Dict[str, float] = {}
    for key, lab_id in (("AA", 0), ("SP", 1), ("AB", 2)):
        mask = labels == lab_id
        if not np.any(mask):
            out[f"theta_T_{key}"] = float("nan")
            out[f"theta_R_{key}"] = float("nan")
            continue
        out[f"theta_T_{key}"] = _robust_mean(theta_t[mask], soft_clip=clip)
        out[f"theta_R_{key}"] = _robust_mean(theta_r[mask], soft_clip=clip)
    return out


def strain_fields(
    xy: np.ndarray,
    u_inter_smooth: np.ndarray,
    cell_xy: np.ndarray,
    *,
    neighbor_cache: Optional[PeriodicNeighborCache] = None,
) -> Dict[str, np.ndarray]:
    """Strain from ``u_intra ≈ u_inter / 2`` (relaxed stacking cart)."""
    u_intra = 0.5 * np.asarray(u_inter_smooth, dtype=float)
    dux_dx, dux_dy, duy_dx, duy_dy = local_gradient(
        xy, u_intra, cell_xy, neighbor_cache=neighbor_cache,
    )
    eps_xx = dux_dx
    eps_yy = duy_dy
    s_xy = dux_dy
    s_yx = duy_dx
    eps_xy = 0.5 * (s_xy + s_yx)
    mean = 0.5 * (eps_xx + eps_yy)
    radius = np.sqrt(((eps_xx - eps_yy) * 0.5) ** 2 + eps_xy**2)
    eps_max = mean + radius
    eps_min = mean - radius
    gamma_max = eps_max - eps_min
    return {
        "eps_xx": eps_xx,
        "eps_yy": eps_yy,
        "s_xy": s_xy,
        "s_yx": s_yx,
        "eps_xy": eps_xy,
        "gamma_max": gamma_max,
        "dux_dx": dux_dx,
        "dux_dy": dux_dy,
        "duy_dx": duy_dx,
        "duy_dy": duy_dy,
    }


def region_averaged_strain(
    xy: np.ndarray,
    labels: np.ndarray,
    cell_xy: np.ndarray,
    strain: Dict[str, np.ndarray],
    M: np.ndarray,
    *,
    gamma_max_atom_cap: float = GAMMA_MAX_SP_ATOM_CAP,
) -> Dict[str, float]:
    """Mean ``γ_max``, ``s_xy``, ``s_yx`` over GSFE SP-labeled sites only.

    ``s_xy`` / ``s_yx`` are evaluated in frames with *x* along each SP wall
    (AB→BA edge directions) and then averaged over those wall orientations.

    If any finite SP-site ``γ_max`` exceeds ``gamma_max_atom_cap`` (default
    10%), the sample is treated as an outlier and ``gamma_max`` is returned
    as NaN so ensemble aggregation drops it.
    """
    del xy, cell_xy  # SP region = stacking label, not geographic ROI
    labels = np.asarray(labels, dtype=int)
    sp = labels == 1
    out: Dict[str, float] = {
        "gamma_max": float("nan"),
        "s_xy": float("nan"),
        "s_yx": float("nan"),
    }
    if not np.any(sp):
        return out

    g = np.asarray(strain["gamma_max"], dtype=float)[sp]
    g = g[np.isfinite(g)]
    if g.size == 0:
        return out
    if float(np.max(g)) > float(gamma_max_atom_cap):
        # Contaminated SP strain field — exclude from ensemble mean.
        out["gamma_max"] = float("nan")
    else:
        out["gamma_max"] = float(np.mean(g))

    ab = _ab_cartesian_endpoints(M)
    ab_ang = np.arctan2(ab[:, 1], ab[:, 0])
    uniq: List[float] = []
    for a0 in ab_ang:
        if not any(
            abs(np.arctan2(np.sin(a0 - u), np.cos(a0 - u))) < 1e-6 for u in uniq
        ):
            uniq.append(float(a0))
    # SP walls run at 30° to AB stacking vectors
    sp_wall_ang = np.asarray(uniq, dtype=float) + np.pi / 6.0
    sxy_vals: List[float] = []
    syx_vals: List[float] = []
    Gxx = strain["dux_dx"][sp]
    Gxy = strain["dux_dy"][sp]
    Gyx = strain["duy_dx"][sp]
    Gyy = strain["duy_dy"][sp]
    for alpha in sp_wall_ang:
        c, s = np.cos(alpha), np.sin(alpha)
        ex = np.array([s, -c])
        ey = np.array([c, s])
        Gu_x = Gxx * ey[0] + Gxy * ey[1]
        Gu_y = Gyx * ey[0] + Gyy * ey[1]
        s_xy_p = ex[0] * Gu_x + ex[1] * Gu_y
        Gv_x = Gxx * ex[0] + Gxy * ex[1]
        Gv_y = Gyx * ex[0] + Gyy * ex[1]
        s_yx_p = ey[0] * Gv_x + ey[1] * Gv_y
        s_xy_p = np.asarray(s_xy_p, dtype=float)
        s_yx_p = np.asarray(s_yx_p, dtype=float)
        s_xy_p = s_xy_p[np.isfinite(s_xy_p)]
        s_yx_p = s_yx_p[np.isfinite(s_yx_p)]
        if s_xy_p.size:
            sxy_vals.append(float(np.mean(s_xy_p)))
        if s_yx_p.size:
            syx_vals.append(float(np.mean(s_yx_p)))
    if sxy_vals:
        out["s_xy"] = float(np.mean(sxy_vals))
    if syx_vals:
        out["s_yx"] = float(np.mean(syx_vals))
    return out


def mean_sp_gamma_max(
    labels: np.ndarray,
    gamma_max: np.ndarray,
    *,
    gamma_max_atom_cap: float = GAMMA_MAX_SP_ATOM_CAP,
) -> Tuple[float, bool]:
    """SP-region mean ``γ_max`` and outlier flag (any SP atom above cap)."""
    labels = np.asarray(labels, dtype=int)
    g_all = np.asarray(gamma_max, dtype=float)
    sp = labels == 1
    if not np.any(sp):
        return float("nan"), False
    g = g_all[sp]
    g = g[np.isfinite(g)]
    if g.size == 0:
        return float("nan"), False
    if float(np.max(g)) > float(gamma_max_atom_cap):
        return float("nan"), True
    return float(np.mean(g)), False


@dataclass
class GammaMaxContext:
    """Geometry reused across ensemble samples at one twist angle.

    Partners, graphene ``M``, initial stacking, XY, and neighbor lists are
    fixed from the first accepted sample; only relaxed ``u_inter`` changes.
    """
    bot_idx: np.ndarray
    partner: np.ndarray
    M: np.ndarray
    Minv: np.ndarray
    xy: np.ndarray
    cell_xy: np.ndarray
    u_inter_init: np.ndarray
    neighbors: StrainNeighborCaches


def build_gamma_max_context(atoms_init, atoms_rel) -> GammaMaxContext:
    """One-time setup for fast per-sample ``γ_max`` (skips bond-twist)."""
    bot, _top = layer_masks_from_atoms(atoms_init)
    bot_idx = np.flatnonzero(bot)
    field = build_stacking_field(
        atoms_init, atoms_rel, 0.0, compute_twist=False,
    )
    neighbors = build_strain_neighbor_caches(field.xy, field.cell_xy)
    M = np.asarray(field.M, dtype=float)
    return GammaMaxContext(
        bot_idx=np.asarray(bot_idx, dtype=int),
        partner=np.asarray(field.partner_top_idx, dtype=int),
        M=M,
        Minv=np.linalg.inv(M),
        xy=np.asarray(field.xy, dtype=float),
        cell_xy=np.asarray(field.cell_xy, dtype=float),
        u_inter_init=np.asarray(field.u_inter_init, dtype=float),
        neighbors=neighbors,
    )


def gamma_max_sp_from_relaxed(
    atoms_rel,
    ctx: GammaMaxContext,
    *,
    smooth_sigma: float = SMOOTH_SIGMA,
) -> Tuple[float, bool]:
    """Fast ``γ_max`` using cached partners / neighbors (no twist, no s_xy)."""
    pos1 = np.asarray(atoms_rel.get_positions(wrap=False), dtype=float)
    bot = ctx.bot_idx
    partner = ctx.partner
    frac = stacking_frac_from_pairs(pos1[bot, :2], pos1[partner, :2], ctx.M)
    u_inter = u_inter_from_frac(frac, ctx.M)
    labels = classify_stacking_frac(frac, ctx.M)

    u_rec = u_inter - ctx.u_inter_init
    f = (ctx.Minv @ u_rec.T).T
    f -= np.round(f)
    u_rec = (ctx.M @ f.T).T

    u_s = smooth_vector_field(
        ctx.xy, u_rec, ctx.cell_xy, sigma=float(smooth_sigma),
        neighbor_cache=ctx.neighbors.smooth,
    )
    strain = strain_fields(
        ctx.xy, u_s, ctx.cell_xy, neighbor_cache=ctx.neighbors.grad,
    )
    return mean_sp_gamma_max(labels, strain["gamma_max"])


# ---------------------------------------------------------------------------
# Per-sample metrics
# ---------------------------------------------------------------------------
@dataclass
class SampleMetrics:
    r_AA: float = float("nan")
    w_SP: float = float("nan")
    theta_T_AA: float = float("nan")
    theta_R_AA: float = float("nan")
    theta_R_AB: float = float("nan")
    theta_R_SP: float = float("nan")
    gamma_max: float = float("nan")
    s_xy: float = float("nan")
    s_yx: float = float("nan")
    A_AA: float = float("nan")
    A_SP: float = float("nan")
    A_AB: float = float("nan")
    A_AA_rigid: float = float("nan")
    A_SP_rigid: float = float("nan")
    A_AB_rigid: float = float("nan")


def compute_sample_metrics(
    atoms_init,
    atoms_rel,
    theta_deg: float,
    *,
    smooth_sigma: float = SMOOTH_SIGMA,
    neighbor_caches: Optional[StrainNeighborCaches] = None,
) -> Tuple[SampleMetrics, StrainNeighborCaches]:
    """Return ``(metrics, neighbor_caches)``; caches are built if not supplied."""
    field = build_stacking_field(atoms_init, atoms_rel, theta_deg)
    xy = field.xy
    cell_xy = field.cell_xy
    labels = field.labels

    if neighbor_caches is None:
        neighbor_caches = build_strain_neighbor_caches(xy, cell_xy)

    m = SampleMetrics()
    m.r_AA = fit_aa_radius(xy, labels, cell_xy)
    m.w_SP = measure_sp_width(xy, labels, cell_xy)
    m.A_AA, m.A_SP, m.A_AB = stacking_area_fractions_from_labels(labels)
    m.A_AA_rigid, m.A_SP_rigid, m.A_AB_rigid = stacking_area_fractions_from_labels(
        field.labels_init
    )

    rot = region_averaged_rotation(
        xy,
        labels,
        cell_xy,
        field.theta_T_site,
        field.theta_R_site,
        theta_deg=theta_deg,
    )
    m.theta_T_AA = rot.get("theta_T_AA", float("nan"))
    m.theta_R_AA = rot.get("theta_R_AA", float("nan"))
    m.theta_R_AB = rot.get("theta_R_AB", float("nan"))
    m.theta_R_SP = rot.get("theta_R_SP", float("nan"))

    # Reconstruction stacking only (remove rigid-twist registry gradient).
    u_rec = field.u_inter - field.u_inter_init
    # Unwrap each component onto (−a/2, a/2] via graphene torus
    Minv = np.linalg.inv(field.M)
    f = (Minv @ u_rec.T).T
    f -= np.round(f)
    u_rec = (field.M @ f.T).T
    u_s = smooth_vector_field(
        xy, u_rec, cell_xy, sigma=smooth_sigma,
        neighbor_cache=neighbor_caches.smooth,
    )
    strain = strain_fields(
        xy, u_s, cell_xy, neighbor_cache=neighbor_caches.grad,
    )
    st = region_averaged_strain(xy, labels, cell_xy, strain, field.M)
    m.gamma_max = st["gamma_max"]
    m.s_xy = st["s_xy"]
    m.s_yx = st["s_yx"]
    return m, neighbor_caches


def _process_traj_worker(args):
    """Picklable worker: ``(traj_path, theta_deg, fmax_max, smooth_sigma)``.

    Neighbor caches are rebuilt per worker call (safe for ProcessPool).  The
    sequential ensemble path passes a shared cache instead.
    """
    traj_path, theta_deg, fmax_max, smooth_sigma = args
    try:
        initial, relaxed = read_initial_and_relaxed_frames(Path(traj_path))
        if not _passes_fmax_gate(relaxed, Path(traj_path), fmax_max=fmax_max):
            return None
        m, _caches = compute_sample_metrics(
            initial, relaxed, float(theta_deg), smooth_sigma=smooth_sigma
        )
        return m
    except Exception as exc:
        warnings.warn(f"skip {traj_path}: {exc}")
        return None


# ---------------------------------------------------------------------------
# Ensemble aggregation / plotting
# ---------------------------------------------------------------------------
METRIC_KEYS = (
    "r_AA",
    "w_SP",
    "theta_T_AA",
    "theta_R_AA",
    "theta_R_AB",
    "theta_R_SP",
    "gamma_max",
    "s_xy",
    "s_yx",
    "A_AA",
    "A_SP",
    "A_AB",
    "A_AA_rigid",
    "A_SP_rigid",
    "A_AB_rigid",
)


@dataclass
class AngleStrainStats:
    theta: float
    n: int = 0
    mean: Dict[str, float] = field(default_factory=dict)
    std: Dict[str, float] = field(default_factory=dict)


def _mean_std(values: Sequence[float]) -> Tuple[float, float, int]:
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return float("nan"), float("nan"), 0
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    return mean, std, n


def aggregate_angle_stats(
    theta: float, samples: Sequence[SampleMetrics]
) -> AngleStrainStats:
    st = AngleStrainStats(theta=float(theta))
    if not samples:
        for k in METRIC_KEYS:
            st.mean[k] = float("nan")
            st.std[k] = float("nan")
        return st
    ns = []
    for k in METRIC_KEYS:
        vals = [getattr(s, k) for s in samples]
        mean, std, n = _mean_std(vals)
        st.mean[k] = mean
        st.std[k] = std
        ns.append(n)
    st.n = int(max(ns) if ns else 0)
    return st


def compute_angle_ensemble(
    group: EnsembleGroup,
    *,
    fmax_max: float = DEFAULT_FMAX_MAX,
    smooth_sigma: float = SMOOTH_SIGMA,
    max_samples: Optional[int] = None,
    n_workers: int = 1,
) -> AngleStrainStats:
    paths = list(group.trajectory_paths)
    if max_samples is not None and max_samples > 0:
        paths = paths[: int(max_samples)]
    theta = float(group.twist_angle)
    print(
        f"  Î¸={theta:g}Â°  {len(paths)} trajectory file(s) "
        f"(workers={n_workers}) â€¦",
        flush=True,
    )
    tasks = [
        (str(p), theta, float(fmax_max), float(smooth_sigma)) for p in paths
    ]
    samples: List[SampleMetrics] = []
    if n_workers <= 1:
        neighbor_caches: Optional[StrainNeighborCaches] = None
        for p in paths:
            try:
                initial, relaxed = read_initial_and_relaxed_frames(Path(p))
                if not _passes_fmax_gate(relaxed, Path(p), fmax_max=fmax_max):
                    continue
                m, neighbor_caches = compute_sample_metrics(
                    initial,
                    relaxed,
                    theta,
                    smooth_sigma=smooth_sigma,
                    neighbor_caches=neighbor_caches,
                )
                samples.append(m)
            except Exception as exc:
                warnings.warn(f"skip {p}: {exc}")
    else:
        with ProcessPoolExecutor(max_workers=int(n_workers)) as ex:
            futs = [ex.submit(_process_traj_worker, t) for t in tasks]
            for fut in as_completed(futs):
                m = fut.result()
                if m is not None:
                    samples.append(m)
    st = aggregate_angle_stats(theta, samples)
    print(
        f"    kept {st.n} samples  "
        f"r_AA={st.mean.get('r_AA', float('nan')):.3g}Â±"
        f"{st.std.get('r_AA', float('nan')):.3g}  "
        f"w_SP={st.mean.get('w_SP', float('nan')):.3g}Â±"
        f"{st.std.get('w_SP', float('nan')):.3g}",
        flush=True,
    )
    return st


def _plot_fill(
    ax,
    thetas: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    *,
    color: str,
    marker: str,
    label: str,
) -> None:
    valid = np.isfinite(mean)
    if not valid.any():
        return
    t, m, s = thetas[valid], mean[valid], std[valid]
    ax.plot(t, m, f"{marker}-", color=color, label=label)
    ax.fill_between(t, m - s, m + s, color=color, alpha=0.3)


def write_strain_figures(
    stats_list: List[AngleStrainStats],
    out_dir: Path,
    *,
    dpi: int = 150,
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats_list = sorted(stats_list, key=lambda s: s.theta)
    thetas = np.array([s.theta for s in stats_list], dtype=float)

    def series(key: str) -> Tuple[np.ndarray, np.ndarray]:
        mean = np.array([s.mean.get(key, np.nan) for s in stats_list], float)
        std = np.array([s.std.get(key, np.nan) for s in stats_list], float)
        return mean, std

    # Fig 2e: r_AA, w_SP
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    m, s = series("r_AA")
    _plot_fill(ax, thetas, m, s, color="C0", marker="o", label=r"$r_\mathrm{AA}$")
    m, s = series("w_SP")
    _plot_fill(ax, thetas, m, s, color="C1", marker="s", label=r"$w_\mathrm{SP}$")
    ax.set_xlabel(r"Initial twist angle $\theta$ (Â°)", fontdict=CSFONT)
    ax.set_ylabel(r"length (Ã…)", fontdict=CSFONT)
    ax.grid(True, alpha=0.3)
    ax.legend(prop={"family": CSFONT["fontname"], "size": LEGEND_FONTSIZE})
    fig.tight_layout()
    path = out_dir / "r_AA_w_SP_vs_twist_angle.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  Wrote {path}", flush=True)

    # Fig 3f: Î¸_T^AA, Î¸_R^AA
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    m, s = series("theta_T_AA")
    _plot_fill(
        ax, thetas, m, s, color="C0", marker="o", label=r"$\theta_T^\mathrm{AA}$"
    )
    m, s = series("theta_R_AA")
    _plot_fill(
        ax, thetas, m, s, color="C3", marker="s", label=r"$\theta_R^\mathrm{AA}$"
    )
    ax.axhline(0.0, color="k", lw=0.6, alpha=0.5)
    ax.set_xlabel(r"Initial twist angle $\theta$ (Â°)", fontdict=CSFONT)
    ax.set_ylabel(r"rotation (Â°)", fontdict=CSFONT)
    ax.grid(True, alpha=0.3)
    ax.legend(prop={"family": CSFONT["fontname"], "size": LEGEND_FONTSIZE})
    fig.tight_layout()
    path = out_dir / "theta_T_R_AA_vs_twist_angle.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  Wrote {path}", flush=True)

    # Fig 3h: Î¸_R^AB, Î¸_R^SP
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    m, s = series("theta_R_AB")
    _plot_fill(
        ax, thetas, m, s, color="C0", marker="o", label=r"$\theta_R^\mathrm{AB}$"
    )
    m, s = series("theta_R_SP")
    _plot_fill(
        ax, thetas, m, s, color="C1", marker="s", label=r"$\theta_R^\mathrm{SP}$"
    )
    if thetas.size:
        t_line = np.linspace(float(thetas.min()), float(thetas.max()), 50)
        ax.plot(
            t_line,
            -t_line,
            "k--",
            lw=0.9,
            alpha=0.7,
            label=r"$\theta_R^\mathrm{AB}=-\theta_m$",
        )
    ax.axhline(0.0, color="k", lw=0.6, alpha=0.5)
    ax.set_xlabel(r"Initial twist angle $\theta$ (Â°)", fontdict=CSFONT)
    ax.set_ylabel(r"rotation (Â°)", fontdict=CSFONT)
    ax.grid(True, alpha=0.3)
    ax.legend(prop={"family": CSFONT["fontname"], "size": LEGEND_FONTSIZE})
    fig.tight_layout()
    path = out_dir / "theta_R_AB_SP_vs_twist_angle.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  Wrote {path}", flush=True)

    # Fig 3g: γ_max, s_xy, s_yx — mean over SP stacking regions (plot as %)
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    for key, color, marker, lab in (
        ("gamma_max", "C0", "o", r"$\gamma_\mathrm{max}$"),
        ("s_xy", "C1", "s", r"$s_{xy}$"),
        ("s_yx", "C2", "^", r"$s_{yx}$"),
    ):
        m, s = series(key)
        _plot_fill(
            ax,
            thetas,
            100.0 * m,
            100.0 * s,
            color=color,
            marker=marker,
            label=lab,
        )
    ax.axhline(0.0, color="k", lw=0.6, alpha=0.5)
    ax.set_xlabel(r"Initial twist angle $\theta$ (°)", fontdict=CSFONT)
    ax.set_ylabel(r"mean SP strain (%)", fontdict=CSFONT)
    ax.grid(True, alpha=0.3)
    ax.legend(prop={"family": CSFONT["fontname"], "size": LEGEND_FONTSIZE})
    fig.tight_layout()
    path = out_dir / "gamma_sxy_syx_vs_twist_angle.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  Wrote {path}", flush=True)

    # Fig 4a: area fractions + rigid references
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    for key, color, marker, lab in (
        ("A_AA", "C0", "o", r"$A_\mathrm{AA}$"),
        ("A_SP", "C1", "s", r"$A_\mathrm{SP}$"),
        ("A_AB", "C2", "^", r"$A_\mathrm{AB}$"),
    ):
        m, s = series(key)
        _plot_fill(ax, thetas, m, s, color=color, marker=marker, label=lab)
    # Rigid reference = ensemble-mean rigid fractions (â‰ˆ flat vs Î¸).
    for key, color, lab in (
        ("A_AA_rigid", "C0", r"$A_\mathrm{AA}$ rigid"),
        ("A_SP_rigid", "C1", r"$A_\mathrm{SP}$ rigid"),
        ("A_AB_rigid", "C2", r"$A_\mathrm{AB}$ rigid"),
    ):
        m, _ = series(key)
        valid = np.isfinite(m)
        if valid.any():
            y = float(np.nanmean(m[valid]))
            ax.axhline(
                y, color=color, ls="--", lw=1.0, alpha=0.7, label=lab
            )
    ax.set_xlabel(r"Initial twist angle $\theta$ (Â°)", fontdict=CSFONT)
    ax.set_ylabel(r"area fraction (%)", fontdict=CSFONT)
    ax.grid(True, alpha=0.3)
    ax.legend(
        prop={"family": CSFONT["fontname"], "size": LEGEND_FONTSIZE},
        loc="best",
        ncol=2,
    )
    fig.tight_layout()
    path = out_dir / "stacking_area_fractions_vs_twist_angle.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  Wrote {path}", flush=True)


def write_metrics_csv(
    stats_list: List[AngleStrainStats], out_path: Path
) -> None:
    stats_list = sorted(stats_list, key=lambda s: s.theta)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hdr = ["theta_deg", "n"]
    for k in METRIC_KEYS:
        hdr += [f"{k}_mean", f"{k}_std"]
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(",".join(hdr) + "\n")
        for s in stats_list:
            row = [f"{s.theta:.6g}", str(int(s.n))]
            for k in METRIC_KEYS:
                row.append(f"{s.mean.get(k, float('nan')):.8g}")
                row.append(f"{s.std.get(k, float('nan')):.8g}")
            fh.write(",".join(row) + "\n")
    print(f"  Wrote {out_path}", flush=True)


def print_validation_notes(stats_list: List[AngleStrainStats]) -> None:
    stats_list = sorted(stats_list, key=lambda s: s.theta)
    if len(stats_list) < 2:
        return
    thetas = np.array([s.theta for s in stats_list])
    r_aa = np.array([s.mean.get("r_AA", np.nan) for s in stats_list])
    w_sp = np.array([s.mean.get("w_SP", np.nan) for s in stats_list])
    thr = np.array([s.mean.get("theta_R_SP", np.nan) for s in stats_list])
    a_ab = np.array([s.mean.get("A_AB", np.nan) for s in stats_list])
    a_sp = np.array([s.mean.get("A_SP", np.nan) for s in stats_list])

    print("\nValidation notes (vs Kazmierczak / Van Winkle trends):", flush=True)
    # crossover r_AA vs w_SP
    valid = np.isfinite(r_aa) & np.isfinite(w_sp)
    if valid.sum() >= 2:
        diff = r_aa[valid] - w_sp[valid]
        # sign change of r-w
        cross = np.where(np.diff(np.sign(diff)))[0]
        if cross.size:
            i = int(cross[0])
            t_c = 0.5 * (thetas[valid][i] + thetas[valid][i + 1])
            print(
                f"  â€¢ r_AA / w_SP crossover near Î¸â‰ˆ{t_c:.2f}Â° "
                f"(paper ~1Â°).",
                flush=True,
            )
        else:
            print(
                f"  â€¢ No r_AAâ†”w_SP crossover in range; "
                f"r_AA[{thetas[0]:g}Â°]={r_aa[0]:.2f} Ã…, "
                f"w_SP={w_sp[0]:.2f} Ã….",
                flush=True,
            )
    valid = np.isfinite(thr)
    if valid.sum() >= 2:
        # sign change of Î¸_R^SP
        sgn = np.sign(thr[valid])
        flips = np.where(np.diff(sgn) != 0)[0]
        if flips.size:
            i = int(flips[0])
            t_c = 0.5 * (thetas[valid][i] + thetas[valid][i + 1])
            print(
                f"  â€¢ Î¸_R^SP sign change near Î¸â‰ˆ{t_c:.2f}Â° "
                f"(paper ~0.5Â°).",
                flush=True,
            )
        else:
            print(
                f"  â€¢ Î¸_R^SP does not change sign in this Î¸ range "
                f"(values {thr[valid][0]:.3g} â€¦ {thr[valid][-1]:.3g}Â°).",
                flush=True,
            )
    # area divergence: below ~0.5â€“1Â°, AB and SP should diverge
    low = thetas < 1.0
    high = thetas >= 1.0
    if low.any() and high.any() and np.isfinite(a_ab).any():
        gap_low = float(np.nanmean(np.abs(a_ab[low] - a_sp[low])))
        gap_high = float(np.nanmean(np.abs(a_ab[high] - a_sp[high])))
        print(
            f"  â€¢ |A_ABâˆ’A_SP| mean: {gap_low:.1f}% for Î¸<1Â°, "
            f"{gap_high:.1f}% for Î¸â‰¥1Â° "
            f"(paper: stronger AB/SP divergence below ~0.5â€“1Â°).",
            flush=True,
        )
    thr_aa = np.array([s.mean.get("theta_R_AA", np.nan) for s in stats_list])
    if np.isfinite(thr_aa).any():
        print(
            f"  â€¢ Î¸_R^AA at lowest Î¸={thetas[0]:g}Â°: "
            f"{thr_aa[0]:.3g}Â° (paper â†’ ~1.2Â° as Î¸â†’0).",
            flush=True,
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(
        description=(
            "TBLG reconstruction strain-field metrics vs twist angle "
            "(Kazmierczak / Van Winkle analogue) from relaxation ensembles."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--trajectories-dir",
        nargs="+",
        default=[str(DEFAULT_TRAJ_ROOT)],
        metavar="PATH",
        help="Trajectory root(s) or glob(s). Same semantics as "
        "plot_tblg_structure_v_twist_angle.py.",
    )
    p.add_argument(
        "--fmax-max",
        type=float,
        default=DEFAULT_FMAX_MAX,
        help=f"Drop samples with max|F| above this (default {DEFAULT_FMAX_MAX:g}).",
    )
    p.add_argument(
        "--skip-theta",
        type=float,
        nargs="*",
        default=[],
        metavar="DEG",
        help="Twist angles to omit. Default: skip none.",
    )
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on trajectories per Î¸ (for smoke tests).",
    )
    p.add_argument(
        "--n-workers",
        type=int,
        default=2,
        help="Process-pool workers for per-sample metrics (default 2).",
    )
    p.add_argument(
        "--smooth-sigma",
        type=float,
        default=SMOOTH_SIGMA,
        help=f"Gaussian smooth Ïƒ (Ã…) before derivatives (default {SMOOTH_SIGMA}).",
    )
    args = p.parse_args(argv)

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

    def _skip(theta: float) -> bool:
        return any(abs(float(theta) - s) < 1e-6 for s in skip_theta)

    groups = [g for g in groups if not _skip(g.twist_angle)]
    if not groups:
        p.error(f"No ensembles remain after --skip-theta {skip_theta!r}.")

    # Group by (model, T)
    by_mt: Dict[Tuple[str, str], List[EnsembleGroup]] = {}
    for g in groups:
        by_mt.setdefault((g.model_name, g.temperature_label), []).append(g)

    for (model, tlabel), mgroups in sorted(by_mt.items()):
        print(
            f"\n=== {model}  T={tlabel}  ({len(mgroups)} twist angles) ===",
            flush=True,
        )
        stats_list: List[AngleStrainStats] = []
        for g in sorted(mgroups, key=lambda x: x.twist_angle):
            st = compute_angle_ensemble(
                g,
                fmax_max=float(args.fmax_max),
                smooth_sigma=float(args.smooth_sigma),
                max_samples=args.max_samples,
                n_workers=int(args.n_workers),
            )
            stats_list.append(st)

        out_dir = mgroups[0].directory.parent  # T<label>/
        write_strain_figures(stats_list, out_dir, dpi=int(args.dpi))
        write_metrics_csv(stats_list, out_dir / "strain_field_metrics_vs_twist.csv")
        print_validation_notes(stats_list)

    print("Done.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
