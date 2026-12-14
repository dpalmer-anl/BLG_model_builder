#!/usr/bin/env python3
"""
example_tblg_sp_gamma_max.py
============================
Minimal example: mean SP γ_max for TBLG.

Builds a flat TBLG with ``flatgraphene``, applies an example mode-1
elastic-plate displacement field, extracts mean γ_max in SP regions, and
compares to Kazmierczak et al. experiment
(``strain_fields_in_tblg_gamma_max_sp.csv`` next to this script).

Usage
-----
::

    python example_tblg_sp_gamma_max.py                # demo at theta = 1.2 deg
    python example_tblg_sp_gamma_max.py --theta 1.5

Definition
----------
γ_max is the local **maximum (principal) shear strain** of the graphene
lattice (Kazmierczak et al., Fig. 3g).  From the in-plane displacement
``u = (u_x, u_y)`` (intralayer; here taken as half the interlayer
reconstruction field)::

    ε_xx = ∂u_x/∂x
    ε_yy = ∂u_y/∂y
    ε_xy = ½ (∂u_x/∂y + ∂u_y/∂x)

    ε_max/min = (ε_xx + ε_yy)/2  ±  √[((ε_xx − ε_yy)/2)² + ε_xy²]

    γ_max = ε_max − ε_min
          = √[(ε_xx − ε_yy)² + 4 ε_xy²]
          = √[(∂u_x/∂x − ∂u_y/∂y)² + (∂u_x/∂y + ∂u_y/∂x)²]

The reported value is the mean of γ_max over SP-stacked sites
(fraction; the experimental CSV stores percent).

Citation
--------
N. P. Kazmierczak, M. Van Winkle, C. Ophus, K. C. Bustillo, S. Carr,
H. G. Brown, J. Ciston, T. Taniguchi, K. Watanabe & D. K. Bediako,
"Strain fields in twisted bilayer graphene,"
Nat. Mater. **20**, 956–963 (2021).
https://doi.org/10.1038/s41563-021-00973-w
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import flatgraphene as fg
import numpy as np
from ase.geometry import find_mic

HERE = Path(__file__).resolve().parent
GAMMA_MAX_CSV = HERE / "strain_fields_in_tblg_gamma_max_sp.csv"
A_GRAPHENE = 2.46  # Å
GRAD_K = 18        # neighbours for local least-squares gradient

# GSFE reference stackings in fractional graphene coords (AA / SP / AB)
STACK_AA = np.array([[0.0, 0.0]])
STACK_SP = np.array([[0.5, 0.0], [0.0, 0.5], [0.5, 0.5]])
STACK_AB = np.array([[1.0 / 3.0, 1.0 / 3.0], [2.0 / 3.0, 2.0 / 3.0]])


# ---------------------------------------------------------------------------
# Geometry + example "relaxation"
# ---------------------------------------------------------------------------

def get_twist_geom(theta_deg: float, *, lat_con: float = 2.46, sep: float = 3.35):
    """Unrelaxed commensurate TBLG via ``flatgraphene``."""

    # a_tol: absolute tolerance (°) between desired θ and the commensurate (p,q) angle
    p, q, theta_comp = fg.twist.find_p_q(float(theta_deg), a_tol=1e-2)
    atoms = fg.twist.make_graphene(
        cell_type="hex", n_layer=2, p=p, q=q, lat_con=lat_con,
        sym=["C", "C"], mass=[12.01, 12.01], sep=sep, h_vac=20.0,
    )
    print(
        f"TBLG θ_req={theta_deg:g}° → θ_comp={theta_comp:g}° "
        f"(p={p}, q={q}, N={len(atoms)})",
        flush=True,
    )
    return atoms, float(theta_comp)


def apply_mode1_field(atoms, *, A1: float = 0.08, D1: float = 0.02):
    """Stand-in for lattice relaxation: mode-1 elastic-plate field (Å)."""
    out = atoms.copy()
    pos = np.asarray(out.get_positions(wrap=False), float)
    cell = np.asarray(out.get_cell(), float)
    L_AA = float(np.linalg.norm(cell[0]))
    q = 4.0 * np.pi / np.sqrt(3.0) / (L_AA * 1e-10)
    G1 = q * np.array([0.0, 1.0])
    d1 = np.array([-1.0, 0.0])

    top = pos[:, 2] > float(np.mean(pos[:, 2]))
    bot = ~top
    for mask, sign in ((top, +1.0), (bot, -1.0)):
        phase = (pos[mask, :2] / 1e10) @ G1
        pos[mask, 0] += sign * float(A1) * d1[0] * np.sin(phase)
        pos[mask, 1] += sign * float(A1) * d1[1] * np.sin(phase)
        pos[mask, 2] += sign * float(D1) * np.cos(phase)
    out.set_positions(pos)
    return out


# ---------------------------------------------------------------------------
# Helpers: MIC, graphene lattice, stacking labels
# ---------------------------------------------------------------------------

def mic_xy(dxy: np.ndarray, cell_xy: np.ndarray) -> np.ndarray:
    """In-plane minimum-image vectors. ``dxy`` is ``(N,2)`` or ``(2,)``."""
    dxy = np.asarray(dxy, float)
    single = dxy.ndim == 1
    if single:
        dxy = dxy.reshape(1, 2)
    cell = np.eye(3)
    cell[:2, :2] = cell_xy
    d3 = np.zeros((dxy.shape[0], 3))
    d3[:, :2] = dxy
    mic, _ = find_mic(d3, cell, pbc=[True, True, False])
    out = np.asarray(mic, float)[:, :2]
    return out[0] if single else out


def graphene_M(a: float = A_GRAPHENE) -> np.ndarray:
    """Graphene lattice matrix ``M = [a1 | a2]`` (Å)."""
    a1 = np.array([a, 0.0])
    a2 = np.array([0.5 * a, 0.5 * np.sqrt(3.0) * a])
    return np.column_stack([a1, a2])


def _torus_dist(frac: np.ndarray, ref: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Min Cartesian distance on the graphene torus to one reference stacking."""
    best = np.full(frac.shape[0], np.inf)
    for n0 in (-1, 0, 1):
        for n1 in (-1, 0, 1):
            d = frac - ref - np.array([n0, n1], float)
            best = np.minimum(best, np.linalg.norm((M @ d.T).T, axis=1))
    return best


def classify_stacking(frac: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Labels ``0=AA, 1=SP, 2=AB`` by nearest GSFE reference."""
    d_aa = np.min([_torus_dist(frac, r, M) for r in STACK_AA], axis=0)
    d_sp = np.min([_torus_dist(frac, r, M) for r in STACK_SP], axis=0)
    d_ab = np.min([_torus_dist(frac, r, M) for r in STACK_AB], axis=0)
    return np.argmin(np.stack([d_aa, d_sp, d_ab], axis=1), axis=1)


# ---------------------------------------------------------------------------
# Strain field → γ_max
# ---------------------------------------------------------------------------

def _periodic_knn(xy: np.ndarray, cell_xy: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Periodic k-NN via 3×3 tiling. Returns ``(idxs, dxy)`` each ``(N, k, …)``."""
    n = xy.shape[0]
    k = int(min(max(k, 4), n))
    offs = np.array([[i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)], float)
    images = (xy[:, None, :] + (offs @ cell_xy.T)[None, :, :]).reshape(-1, 2)  # (9N, 2)
    # Chunked pairwise distances to limit memory
    idxs = np.empty((n, k), dtype=int)
    dxy_out = np.empty((n, k, 2), float)
    chunk = 256
    for i0 in range(0, n, chunk):
        i1 = min(i0 + chunk, n)
        # (chunk, 9N)
        diff = images[None, :, :] - xy[i0:i1, None, :]
        dist = np.linalg.norm(diff, axis=2)
        # For each query, walk sorted tiles and keep first k unique atom ids
        order = np.argsort(dist, axis=1)
        for row, i in enumerate(range(i0, i1)):
            seen, pick, vecs = {}, [], []
            for t in order[row]:
                j = int(t) % n
                if j in seen:
                    continue
                seen[j] = True
                pick.append(j)
                vecs.append(diff[row, t])
                if len(pick) == k:
                    break
            idxs[i] = pick
            dxy_out[i] = vecs
    return idxs, dxy_out


def local_gradient(xy: np.ndarray, u: np.ndarray, cell_xy: np.ndarray, k: int = GRAD_K):
    """Local LS fit of ``∇u`` at each site → ``(dux_dx, dux_dy, duy_dx, duy_dy)``."""
    xy = np.asarray(xy, float)
    u = np.asarray(u, float)
    n = xy.shape[0]
    idxs, dX_all = _periodic_knn(xy, cell_xy, k)
    dux_dx = np.full(n, np.nan)
    dux_dy = np.full(n, np.nan)
    duy_dx = np.full(n, np.nan)
    duy_dy = np.full(n, np.nan)

    for i in range(n):
        dX = dX_all[i]
        dU = u[idxs[i]] - u[i]
        keep = np.sum(dX * dX, axis=1) > 1e-12
        dX, dU = dX[keep], dU[keep]
        if dX.shape[0] < 4:
            continue
        XtX = dX.T @ dX
        if abs(np.linalg.det(XtX)) < 1e-18:
            continue
        # G rows = (∂/∂x, ∂/∂y); columns = (u_x, u_y)
        G = np.linalg.solve(XtX, dX.T @ dU)
        dux_dx[i], duy_dx[i] = G[0, 0], G[0, 1]
        dux_dy[i], duy_dy[i] = G[1, 0], G[1, 1]
    return dux_dx, dux_dy, duy_dx, duy_dy


def gamma_max_from_u(xy, u, cell_xy) -> np.ndarray:
    """Pointwise ``γ_max = √[(ε_xx−ε_yy)² + 4 ε_xy²]`` from displacement ``u``."""
    dux_dx, dux_dy, duy_dx, duy_dy = local_gradient(xy, u, cell_xy)
    eps_xx, eps_yy = dux_dx, duy_dy
    eps_xy = 0.5 * (dux_dy + duy_dx)
    return np.sqrt((eps_xx - eps_yy) ** 2 + 4.0 * eps_xy ** 2)


def mean_sp_gamma_max(atoms_init, atoms_rel) -> float:
    """Mean γ_max (fraction) over SP-stacked bottom-layer sites.

    Pipeline
    --------
    1. Pair each bottom atom with its nearest top atom (MIC).
    2. Interlayer shift ``u_inter`` from graphene fractional stacking;
       reconstruction field = relaxed − unrelaxed.
    3. Intralayer displacement ``u ≈ u_inter_rec / 2``.
    4. Local strain → γ_max; average over SP sites.
    """
    pos0 = np.asarray(atoms_init.get_positions(wrap=False), float)
    pos1 = np.asarray(atoms_rel.get_positions(wrap=False), float)
    cell = np.asarray(atoms_rel.get_cell(), float)
    cell_xy = cell[:2, :2].copy()
    M = graphene_M()
    Minv = np.linalg.inv(M)

    bot = pos0[:, 2] <= float(np.mean(pos0[:, 2]))
    top = ~bot
    bot_idx = np.flatnonzero(bot)
    top_idx = np.flatnonzero(top)
    xy_b = pos0[bot_idx, :2]
    xy_t = pos0[top_idx, :2]

    # Nearest top partner for each bottom atom (unrelaxed frame, MIC)
    # Tile top atoms once, then chunked nearest-neighbour search.
    offs = np.array([[i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)], float)
    top_img = (xy_t[:, None, :] + (offs @ cell_xy.T)[None, :, :]).reshape(-1, 2)
    partner_loc = np.empty(bot_idx.size, dtype=int)
    for i0 in range(0, bot_idx.size, 256):
        i1 = min(i0 + 256, bot_idx.size)
        diff = top_img[None, :, :] - xy_b[i0:i1, None, :]
        dist = np.linalg.norm(diff, axis=2)
        partner_loc[i0:i1] = np.argmin(dist, axis=1) % xy_t.shape[0]
    partner = top_idx[partner_loc]

    def stacking_u(pos):
        dxy = pos[partner, :2] - pos[bot_idx, :2]
        frac = np.mod((Minv @ dxy.T).T, 1.0)
        f_c = frac - np.round(frac)          # centered on AA
        u_inter = (M @ f_c.T).T
        labels = classify_stacking(frac, M)
        return u_inter, labels

    u0, _ = stacking_u(pos0)
    u1, labels = stacking_u(pos1)
    u_rec = u1 - u0                         # reconstruction (Å)
    # Wrap large jumps via fractional coords
    f = (Minv @ u_rec.T).T
    f -= np.round(f)
    u_rec = (M @ f.T).T

    u_intra = 0.5 * u_rec
    g = gamma_max_from_u(xy_b, u_intra, cell_xy)
    sp = (labels == 1) & np.isfinite(g)
    if not np.any(sp):
        return float("nan")
    return float(np.mean(g[sp]))


# ---------------------------------------------------------------------------
# Experimental CSV
# ---------------------------------------------------------------------------

def load_exp_gamma_max(path: Path = GAMMA_MAX_CSV):
    """Return ``[(θ, γ_max_%, lower, upper), ...]`` (CSV already in percent)."""
    rows = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                th = float(row["initial twist"])
                val = float(row["gamma_max"])
                lo = float(row["lower bound"])
                hi = float(row["upper bound"])
            except Exception:
                continue
            if np.isfinite(th) and np.isfinite(val):
                rows.append((th, val, lo, hi))
    return sorted(rows, key=lambda t: t[0])


def nearest_exp(points, theta_deg: float):
    """Experimental point whose initial twist is closest to *theta_deg*."""
    ths = np.array([p[0] for p in points], float)
    return points[int(np.argmin(np.abs(ths - float(theta_deg))))]


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Mean SP gamma_max: toy relaxation vs Kazmierczak et al.",
    )
    ap.add_argument("--theta", type=float, default=1.2, help="Twist angle in degrees (default: 1.2).")
    theta_req = ap.parse_args().theta

    print(
        "Demo: mean SP γ_max vs Kazmierczak et al. "
        "(Nat. Mater. 20, 956, 2021).\n",
        flush=True,
    )

    # 1. Build an unrelaxed commensurate TBLG (reference geometry).
    atoms0, theta_comp = get_twist_geom(theta_req)

    # 2. Artificial mode-1 displacement as a stand-in for lattice relaxation.
    #    One could instead load a relaxed TBLG structure and pass
    #    (atoms_unrelaxed, atoms_relaxed) into mean_sp_gamma_max below.
    atoms1 = apply_mode1_field(atoms0, A1=0.08, D1=0.02)
    print("Applied example mode-1 field (A1=0.08 Å, D1=0.02 Å)")

    # 3. Mean γ_max over SP sites from the reconstruction displacement field.
    print("\nComputing mean SP γ_max …", flush=True)
    gamma = mean_sp_gamma_max(atoms0, atoms1)
    gamma_pct = 100.0 * gamma if np.isfinite(gamma) else float("nan")
    print(f"Mean SP γ_max:  {gamma:.6f}  ({gamma_pct:.3f} %)")

    # 4. Compare to Kazmierczak / Van Winkle experiment (nearest twist).
    th_g, val_g, lo_g, hi_g = nearest_exp(load_exp_gamma_max(), theta_comp)
    print(
        f"Experiment (nearest θ={th_g:.4f}°): "
        f"γ_max = {val_g:.4f} %  [{lo_g:.4f}, {hi_g:.4f}]"
    )
    if np.isfinite(gamma_pct):
        print(f"  Δ = γ_model − γ_exp = {gamma_pct - val_g:+.4f} %")
    print(f"\nCSV source: {GAMMA_MAX_CSV.name}")


if __name__ == "__main__":
    main()
