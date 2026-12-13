#!/usr/bin/env python3
"""Classify AA / SP / AB regions in a TBLG moiré cell from relaxation.

AA disks
--------
Centered at moiré-cell corners (AA lattice).  The radius ``R`` is the
distance from a corner to the first maximum of the top-layer intralayer
displacement magnitude along the cell edge ``0 → a₁`` (and ``0 → a₂``);
``R`` is the mean of those two measurements.  AA diameter = ``2 R``.

SP (domain-wall) corridors
--------------------------
Segments connecting neighbouring AA sites (six nearest neighbours of the
triangular AA lattice), with half-width ``w/2`` where ``w`` is the domain-wall
width from ``displacement_metrics_from_peak_fits`` on the moiré diagonal
(same as ``plot_tblg_structure_v_twist_angle``).

AB
--
The remainder of the cell.

Areas are estimated by classifying a dense fractional-coordinate grid.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from ase.geometry import find_mic, wrap_positions
from scipy.signal import find_peaks
from scipy.spatial import cKDTree

from plot_tblg_cross_section_ensemble import (  # noqa: E402
    DEFAULT_NPOINTS,
)
from plot_tblg_structure_v_twist_angle import (  # noqa: E402
    displacement_metrics_from_peak_fits,
)

# Stacking labels for classification maps
STACK_AA = 0
STACK_SP = 1
STACK_AB = 2
STACK_NAMES = {STACK_AA: "AA", STACK_SP: "SP", STACK_AB: "AB"}
STACK_COLORS = {
    STACK_AA: "#d62728",  # red
    STACK_SP: "#2ca02c",  # green
    STACK_AB: "#1f77b4",  # blue
}


def cell_area_xy(cell: np.ndarray) -> float:
    a1 = np.asarray(cell, dtype=float)[0, :2]
    a2 = np.asarray(cell, dtype=float)[1, :2]
    return float(abs(a1[0] * a2[1] - a1[1] * a2[0]))


def aa_neighbor_vectors(cell: np.ndarray) -> np.ndarray:
    """Nearest AA–AA bond vectors for a ~60° moiré cell (unique up to sign)."""
    a1 = np.asarray(cell, dtype=float)[0, :2]
    a2 = np.asarray(cell, dtype=float)[1, :2]
    L = float(np.linalg.norm(a1))
    cands = np.array(
        [a1, -a1, a2, -a2, a1 - a2, a2 - a1, a1 + a2, -(a1 + a2)],
        dtype=float,
    )
    keep = []
    seen = []
    for v in cands:
        n = float(np.linalg.norm(v))
        if n < 1e-9 or abs(n - L) > 0.25 * L:
            continue
        key = tuple(np.round(v / L, 6))
        key_m = tuple(np.round(-v / L, 6))
        if key in seen or key_m in seen:
            continue
        seen.append(key)
        keep.append(v)
    if len(keep) < 3:
        keep = [a1, a2]
    return np.asarray(keep, dtype=float)


def _top_layer_disp_kdtree(
    cell: np.ndarray,
    init_raw: np.ndarray,
    pos_raw: np.ndarray,
) -> Optional[Tuple[cKDTree, np.ndarray]]:
    """Return ``(tree, vals)`` for top-layer ‖Δr_xy‖ with ±1 cell images."""
    cell = np.asarray(cell, dtype=float)
    pos_raw = np.asarray(pos_raw, dtype=float)
    init_raw = np.asarray(init_raw, dtype=float)
    if pos_raw.shape != init_raw.shape:
        return None

    mic_disp, _ = find_mic(pos_raw - init_raw, cell, pbc=[True, True, False])
    dist_all = np.linalg.norm(np.asarray(mic_disp, dtype=float)[:, :2], axis=1)
    pos = wrap_positions(pos_raw, cell, pbc=True)
    mean_z = float(np.mean(pos[:, 2]))
    top = pos[:, 2] > mean_z
    top_pos = pos[top]
    dist = dist_all[top]
    if top_pos.shape[0] < 3:
        return None

    a1 = cell[0, :2]
    a2 = cell[1, :2]
    pts = []
    vals = []
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            shift = i * a1 + j * a2
            pts.append(top_pos[:, :2] + shift[None, :])
            vals.append(dist)
    return cKDTree(np.vstack(pts)), np.concatenate(vals)


def _query_disp_path(tree: cKDTree, vals: np.ndarray, path_xy: np.ndarray) -> np.ndarray:
    """IDW (k=3) query of displacement magnitude on ``path_xy``."""
    path_xy = np.asarray(path_xy, dtype=float).reshape(-1, 2)
    dd, ii = tree.query(path_xy, k=3)
    dd = np.atleast_2d(dd)
    ii = np.atleast_2d(ii)
    w = 1.0 / np.maximum(dd, 1e-12) ** 2
    w /= np.sum(w, axis=1, keepdims=True)
    return np.sum(w * vals[ii], axis=1)


def _interp_disp_on_path_xy(
    cell: np.ndarray,
    init_raw: np.ndarray,
    pos_raw: np.ndarray,
    path_xy: np.ndarray,
) -> np.ndarray:
    """Interpolate top-layer ‖Δr_xy‖ onto ``path_xy`` (periodic KDTree + IDW)."""
    path_xy = np.asarray(path_xy, dtype=float).reshape(-1, 2)
    built = _top_layer_disp_kdtree(cell, init_raw, pos_raw)
    if built is None:
        return np.full(path_xy.shape[0], np.nan)
    tree, vals = built
    return _query_disp_path(tree, vals, path_xy)


def intralayer_disp_along_edge(
    initial,
    relaxed,
    *,
    edge: int = 0,
    npoints: int = DEFAULT_NPOINTS,
) -> Tuple[np.ndarray, np.ndarray]:
    """Top-layer ‖Δr_xy‖ along ``0 → a_{edge+1}`` (Å path length, magnitude)."""
    cell = np.asarray(relaxed.get_cell(), dtype=float)
    pos_raw = np.asarray(relaxed.get_positions(wrap=False), dtype=float)
    init_raw = np.asarray(initial.get_positions(wrap=False), dtype=float)
    end = np.asarray(cell[int(edge), :2], dtype=float)
    mesh = np.linspace(0.0, 1.0, int(npoints))
    path_xy = mesh[:, None] * end[None, :]
    path_len = mesh * float(np.linalg.norm(end))
    disp = _interp_disp_on_path_xy(cell, init_raw, pos_raw, path_xy)
    return path_len, disp


def aa_radius_from_edge_profile(
    path_len: np.ndarray,
    disp: np.ndarray,
) -> float:
    """
    Distance from the path start (AA corner) to the first displacement maximum.

    Also measures from the far AA corner and averages the two radii.
    """
    path_len = np.asarray(path_len, dtype=float).ravel()
    disp = np.asarray(disp, dtype=float).ravel()
    m = np.isfinite(path_len) & np.isfinite(disp)
    path_len, disp = path_len[m], disp[m]
    if path_len.size < 5:
        return float("nan")
    L = float(path_len[-1])
    if L <= 0:
        return float("nan")

    prom = 0.15 * float(np.nanmax(disp) - np.nanmin(disp))
    prom = max(prom, 1e-4)
    peaks, _ = find_peaks(disp, prominence=prom, distance=max(3, path_len.size // 20))
    if peaks.size == 0:
        mid = path_len < 0.5 * L
        if not np.any(mid) or not np.any(~mid):
            return float("nan")
        i0 = int(np.argmax(disp[mid]))
        i1 = int(np.flatnonzero(~mid)[np.argmax(disp[~mid])])
        r0 = float(path_len[np.flatnonzero(mid)[i0]])
        r1 = float(L - path_len[i1])
        return 0.5 * (r0 + r1)

    r0 = float(path_len[int(peaks[0])])
    r1 = float(L - path_len[int(peaks[-1])])
    return 0.5 * (r0 + r1)


def _segment_distances_2d(
    xy: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
) -> np.ndarray:
    """Euclidean distances from points ``xy`` (N, 2) to segment ``a–b``."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    a = np.asarray(a, dtype=float).ravel()[:2]
    b = np.asarray(b, dtype=float).ravel()[:2]
    ab = b - a
    lab2 = float(np.dot(ab, ab))
    if lab2 < 1e-18:
        return np.linalg.norm(xy - a[None, :], axis=1)
    t = ((xy - a[None, :]) @ ab) / lab2
    t = np.clip(t, 0.0, 1.0)
    proj = a[None, :] + t[:, None] * ab[None, :]
    return np.linalg.norm(xy - proj, axis=1)


def classify_points_xy(
    xy: np.ndarray,
    cell: np.ndarray,
    *,
    aa_radius: float,
    dw_width: float,
) -> np.ndarray:
    """
    Classify (N, 2) Cartesian points → {AA, SP, AB} using PBC images.

    Priority: AA disk → SP corridor → AB.
    """
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    cell = np.asarray(cell, dtype=float)
    a1 = cell[0, :2]
    a2 = cell[1, :2]
    R = float(aa_radius)
    half_w = 0.5 * float(dw_width)
    neigh = aa_neighbor_vectors(cell)

    aa_sites = np.asarray(
        [i * a1 + j * a2 for i in range(-1, 3) for j in range(-1, 3)],
        dtype=float,
    )

    segs = []
    seen = set()
    for p0 in aa_sites:
        for d in neigh:
            p1 = p0 + d
            key = tuple(np.round(np.sort(np.stack([p0, p1], axis=0), axis=0).ravel(), 6))
            if key in seen:
                continue
            seen.add(key)
            segs.append((p0, p1))

    d_aa = np.min(
        np.linalg.norm(xy[:, None, :] - aa_sites[None, :, :], axis=2),
        axis=1,
    )
    labels = np.full(xy.shape[0], STACK_AB, dtype=np.int8)
    is_aa = d_aa <= R
    labels[is_aa] = STACK_AA

    if np.isfinite(half_w) and half_w > 0 and segs:
        d_sp = np.full(xy.shape[0], np.inf)
        for a, b in segs:
            d_sp = np.minimum(d_sp, _segment_distances_2d(xy, a, b))
        is_sp = (~is_aa) & (d_sp <= half_w)
        labels[is_sp] = STACK_SP
    return labels


def stacking_region_metrics(
    initial,
    relaxed,
    *,
    n_grid: int = 64,
    npoints: int = DEFAULT_NPOINTS,
) -> Dict[str, float]:
    """
    Return AA diameter, areas, and AB/AA area ratio for one relaxed sample.

    Keys
    ----
    aa_radius, aa_diameter, dw_width,
    aa_area, sp_area, ab_area, cell_area, ab_aa_area_ratio,
    frac_aa, frac_sp, frac_ab
    """
    cell = np.asarray(relaxed.get_cell(), dtype=float)
    area = cell_area_xy(cell)
    pos_raw = np.asarray(relaxed.get_positions(wrap=False), dtype=float)
    init_raw = np.asarray(initial.get_positions(wrap=False), dtype=float)

    built = _top_layer_disp_kdtree(cell, init_raw, pos_raw)
    if built is None:
        raise RuntimeError("failed to build top-layer displacement field")
    tree, vals = built

    def _path(end_xy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mesh = np.linspace(0.0, 1.0, int(npoints))
        path_xy = mesh[:, None] * end_xy[None, :]
        path_len = mesh * float(np.linalg.norm(end_xy))
        disp = _query_disp_path(tree, vals, path_xy)
        return path_len, disp

    path_d, disp_d = _path(cell[0, :2] + cell[1, :2])
    dw_width, _max_disp = displacement_metrics_from_peak_fits(path_d, disp_d)

    radii = []
    for edge in (0, 1):
        pl, d = _path(cell[int(edge), :2])
        r = aa_radius_from_edge_profile(pl, d)
        if np.isfinite(r) and r > 0:
            radii.append(r)
    if not radii:
        raise RuntimeError("failed to determine AA radius from edge profiles")
    aa_radius = float(np.mean(radii))
    aa_diameter = 2.0 * aa_radius

    ng = int(n_grid)
    u = (np.arange(ng) + 0.5) / ng
    v = (np.arange(ng) + 0.5) / ng
    uu, vv = np.meshgrid(u, v, indexing="xy")
    a1 = cell[0, :2]
    a2 = cell[1, :2]
    xy = uu.ravel()[:, None] * a1[None, :] + vv.ravel()[:, None] * a2[None, :]
    labels = classify_points_xy(
        xy, cell, aa_radius=aa_radius, dw_width=float(dw_width),
    )
    frac_aa = float(np.mean(labels == STACK_AA))
    frac_sp = float(np.mean(labels == STACK_SP))
    frac_ab = float(np.mean(labels == STACK_AB))
    aa_area = frac_aa * area
    sp_area = frac_sp * area
    ab_area = frac_ab * area
    ratio = ab_area / aa_area if aa_area > 1e-12 else float("nan")

    return {
        "aa_radius": aa_radius,
        "aa_diameter": aa_diameter,
        "dw_width": float(dw_width),
        "aa_area": aa_area,
        "sp_area": sp_area,
        "ab_area": ab_area,
        "cell_area": area,
        "ab_aa_area_ratio": ratio,
        "frac_aa": frac_aa,
        "frac_sp": frac_sp,
        "frac_ab": frac_ab,
    }


def classification_map(
    initial,
    relaxed,
    *,
    n_grid: int = 200,
    npoints: int = DEFAULT_NPOINTS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Return ``(X, Y, labels_2d, metrics)`` for plotting one cell.

    ``X, Y`` are Cartesian meshgrids covering the parallelogram cell.
    """
    # Metrics use a coarser area grid; classification map uses ``n_grid``.
    metrics = stacking_region_metrics(
        initial, relaxed, n_grid=64, npoints=npoints,
    )
    cell = np.asarray(relaxed.get_cell(), dtype=float)
    a1 = cell[0, :2]
    a2 = cell[1, :2]
    ng = int(n_grid)
    u = (np.arange(ng) + 0.5) / ng
    v = (np.arange(ng) + 0.5) / ng
    uu, vv = np.meshgrid(u, v, indexing="xy")
    X = uu * a1[0] + vv * a2[0]
    Y = uu * a1[1] + vv * a2[1]
    xy = np.column_stack([X.ravel(), Y.ravel()])
    labels = classify_points_xy(
        xy, cell,
        aa_radius=metrics["aa_radius"],
        dw_width=metrics["dw_width"],
    ).reshape(X.shape)
    return X, Y, labels, metrics
