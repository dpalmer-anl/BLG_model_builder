#!/usr/bin/env python
"""
Publication-quality 3D render of relaxed tBLG from ASE trajectories.

Data note
---------
``POD+LJ_continuum`` relaxes TBLG above a *continuum* LJ 9–3 hBN bulk
substrate (no atomistic B/N in the ``.traj``).  This script renders the
**actual carbon bilayer** from the final relaxed frame and does **not**
invent an atomistic hBN slab.

Workflow
--------
1. Load the final relaxed frame (correct moiré cell).
2. Identify the AA site (top-layer atom with largest outward buckle).
3. Build a small supercell, then cut an axis-aligned rectangle whose
   **corner sits on AA** and whose sides span to the neighbouring AA images
   (one moiré period along ``a₁`` / cell height).
4. Exaggerate graphene ``z`` relative to each layer mean.
5. Color each atom by its (pre-exaggeration) layer-relative displacement
   ``u_z = z - z̄_layer`` with a blue–white–red map.

Usage
-----
::

    cd uncertainty_quantification
    conda run -n blg_uq python visualizations/render_tblg_hbn.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# =============================================================================
# Visualization parameters (edit here)
# =============================================================================

CORRUGATION_SCALE = 140.0  # z_render = z̄ + A * (z - z̄); raise for more relief

GRAPHENE_ATOM_RADIUS = 0.32  # Å
GRAPHENE_BOND_RADIUS = 0.08  # Å
GRAPHENE_BOND_CUTOFF = 1.65  # Å

# Atom color = blue–white–red from u_z (layer-relative). clim = ±FRAC * max|uz|
COLOR_CLIM_FRAC_OF_MAX = 0.85
COLOR_CMAP = "coolwarm"

# Optional smooth surface under/over atoms (same u_z coloring)
SHOW_CORRUGATION_SURFACE = True
GRAPHENE_SURFACE_OPACITY = 0.45
SURFACE_SMOOTHNESS = 100

CAMERA_AZIMUTH = 35.0
CAMERA_ELEVATION = 45.0  # from horizontal
CAMERA_ORTHOGRAPHIC = False
CAMERA_PERSPECTIVE_VIEW_ANGLE = 30.0
CAMERA_PARALLEL_SCALE_FACTOR = 0.45

RENDER_RESOLUTION = 2800

# Continuum LJ half-space indicator (NOT atomistic hBN)
SHOW_CONTINUUM_SUBSTRATE = True
CONTINUUM_SUBSTRATE_Z = 0.0
CONTINUUM_SUBSTRATE_THICKNESS = 40.0  # Å (needs to be large vs ~130 Å lateral span)
CONTINUUM_SUBSTRATE_OPACITY = 0.55
CONTINUUM_SUBSTRATE_COLOR = (0.55, 0.78, 0.95)  # light blue

# Supercell before AA–AA rectangular cutout
SUPERCELL_REP = (2, 2, 1)

# Input / output
TRAJ_DIR = Path("trajectories/relaxation/POD+LJ_continuum/T0.1/theta1.08deg")
TRAJ_GLOB = "POD+LJ_continuum_T0.1_theta1.08deg_sample0000.traj"
OUTPUT_DIR = Path("figures/tblg_hbn_render")
OUTPUT_PNG_NAME = "tblg_continuum_hbn_theta1.08_T0.1_sample0000.png"

# =============================================================================
# End parameters
# =============================================================================

HERE = Path(__file__).resolve().parent
UQ_DIR = HERE.parent
REPO_ROOT = UQ_DIR.parent


def _resolve_traj_dir() -> Path:
    p = TRAJ_DIR
    return p if p.is_absolute() else (UQ_DIR / p)


def _infer_twist_deg(path: Path) -> Optional[float]:
    m = re.search(r"theta([0-9]+(?:\.[0-9]+)?)deg", str(path), flags=re.I)
    return float(m.group(1)) if m else None


def select_trajectory(traj_dir: Path) -> Path:
    hits = sorted(traj_dir.glob(TRAJ_GLOB)) or sorted(traj_dir.glob("*.traj"))
    if not hits:
        raise FileNotFoundError(f"No .traj files under {traj_dir}")
    ok = [h for h in hits if "_FAIL" not in h.name]
    return (ok or hits)[0]


def load_final_relaxed_atoms(traj_path: Path):
    from ase.io import read

    frames = read(str(traj_path), index=":")
    if not isinstance(frames, list):
        frames = [frames]
    if not frames:
        raise RuntimeError(f"Empty trajectory: {traj_path}")
    atoms = frames[-1]
    for fr in reversed(frames):
        if str(fr.info.get("frame", "")).lower() == "relaxed":
            atoms = fr
            break
    return atoms, len(frames)


def split_carbon_layers(pos: np.ndarray, symbols: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    c = symbols == "C"
    if not np.any(c):
        raise RuntimeError("No carbon atoms in structure.")
    z = pos[:, 2]
    zmid = float(np.median(z[c]))
    bottom = np.flatnonzero(c & (z < zmid))
    top = np.flatnonzero(c & (z >= zmid))
    if top.size == 0 or bottom.size == 0:
        raise RuntimeError("Failed to identify two graphene layers.")
    if float(np.mean(pos[top, 2])) < float(np.mean(pos[bottom, 2])):
        top, bottom = bottom, top
    return top, bottom


def identify_aa_index(pos: np.ndarray, top_idx: np.ndarray) -> int:
    """Top-layer atom with largest outward buckle (AA)."""
    z_all = pos[:, 2]
    z_mean = float(np.mean(z_all))
    sep = 2.0 * (pos[top_idx, 2] - z_mean)
    return int(top_idx[int(np.argmax(sep))])


def make_supercell(atoms, rep: Tuple[int, int, int]):
    from ase.build import make_supercell as ase_make_supercell

    P = np.diag([int(rep[0]), int(rep[1]), int(rep[2])])
    return ase_make_supercell(atoms, P)


def aa_aa_rectangle(
    aa_xy: np.ndarray,
    cell: np.ndarray,
) -> Tuple[float, float, float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Axis-aligned **1×2** moiré cutout with all four corners on AA sites.

      BL = AA
      BR = AA + a₁
      TL = AA − a₁ + 2 a₂   (same x as BL)
      TR = AA + 2 a₂         (same x as BR)

    Width = one |a₁| period; height = two cell heights (needed so the top
    corners land on AA given the skewed a₂).
    Returns ``(x0, y0, w, h, aa_bl, aa_br, aa_tl, aa_tr)``.
    """
    cell3 = np.asarray(cell, dtype=float)[:3, :3]
    a1 = cell3[0, :2]
    a2 = cell3[1, :2]
    aa = np.asarray(aa_xy, dtype=float).ravel()[:2]
    w1 = float(np.linalg.norm(a1))
    area = abs(float(a1[0] * a2[1] - a1[1] * a2[0]))
    h1 = area / max(w1, 1e-9)
    w = w1
    h = 2.0 * h1
    aa_bl = aa
    aa_br = aa + a1
    aa_tl = aa - a1 + 2.0 * a2
    aa_tr = aa + 2.0 * a2
    x0, y0 = float(aa_bl[0]), float(aa_bl[1])
    return x0, y0, w, h, aa_bl, aa_br, aa_tl, aa_tr


def cutout_rectangle(
    pos: np.ndarray,
    symbols: np.ndarray,
    cell: np.ndarray,
    *,
    x0: float,
    y0: float,
    w: float,
    h: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Tile the traj moiré cell and keep carbons inside the AA→AA rectangle.

    ``pos`` / ``symbols`` must be the **unit-cell** traj atoms (not a supercell).
    Returns positions, symbols, top-mask, bottom-mask for the cutout.
    """
    cell3 = np.asarray(cell, dtype=float)[:3, :3]
    # Enough images to cover the axis-aligned AA→AA window.
    a1 = cell3[0, :2]
    a2 = cell3[1, :2]
    # Conservative integer bounds from rectangle corners in lattice coords.
    corners = np.array(
        [[x0, y0], [x0 + w, y0], [x0, y0 + h], [x0 + w, y0 + h]],
        dtype=float,
    )
    # Solve corner = i*a1 + j*a2  →  [a1 a2] [i;j] = corner
    A = np.column_stack([a1, a2])
    ij = np.linalg.solve(A, corners.T).T  # (4, 2)
    i_min = int(np.floor(ij[:, 0].min())) - 1
    i_max = int(np.ceil(ij[:, 0].max())) + 1
    j_min = int(np.floor(ij[:, 1].min())) - 1
    j_max = int(np.ceil(ij[:, 1].max())) + 1

    chunks = []
    sym_chunks = []
    for i in range(i_min, i_max + 1):
        for j in range(j_min, j_max + 1):
            shift = i * cell3[0] + j * cell3[1]
            chunks.append(pos + shift)
            sym_chunks.append(symbols)
    all_pos = np.vstack(chunks)
    all_sym = np.concatenate(sym_chunks)
    keep = (
        (all_pos[:, 0] >= x0)
        & (all_pos[:, 0] < x0 + w)
        & (all_pos[:, 1] >= y0)
        & (all_pos[:, 1] < y0 + h)
        & (all_sym == "C")
    )
    p = all_pos[keep]
    s = all_sym[keep]
    if p.size == 0:
        raise RuntimeError("Rectangular cutout is empty.")
    # Deduplicate near-identical images on cell boundaries
    key = np.round(p, decimals=6)
    _, uniq = np.unique(key, axis=0, return_index=True)
    uniq = np.sort(uniq)
    p = p[uniq]
    s = s[uniq]

    top, bottom = split_carbon_layers(p, s)
    top_mask = np.zeros(len(p), dtype=bool)
    bot_mask = np.zeros(len(p), dtype=bool)
    top_mask[top] = True
    bot_mask[bottom] = True
    return p, s, top_mask, bot_mask


def layer_uz(pos: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, float]:
    """Per-atom u_z = z - mean(z) on the layer; 0 elsewhere."""
    uz = np.zeros(len(pos), dtype=float)
    if not np.any(mask):
        return uz, 0.0
    zbar = float(np.mean(pos[mask, 2]))
    uz[mask] = pos[mask, 2] - zbar
    return uz, zbar


def exaggerate_layers(
    pos: np.ndarray,
    top_mask: np.ndarray,
    bot_mask: np.ndarray,
    scale: float,
):
    """Return rendered positions, uz, zbars, and peak-to-peak (actual/rendered)."""
    out = pos.copy()
    uz_top, zbar_top = layer_uz(pos, top_mask)
    uz_bot, zbar_bot = layer_uz(pos, bot_mask)
    out[top_mask, 2] = zbar_top + scale * uz_top[top_mask]
    out[bot_mask, 2] = zbar_bot + scale * uz_bot[bot_mask]
    pp_top = float(np.ptp(pos[top_mask, 2])) if np.any(top_mask) else 0.0
    pp_bot = float(np.ptp(pos[bot_mask, 2])) if np.any(bot_mask) else 0.0
    pp_top_r = float(np.ptp(out[top_mask, 2])) if np.any(top_mask) else 0.0
    pp_bot_r = float(np.ptp(out[bot_mask, 2])) if np.any(bot_mask) else 0.0
    uz = uz_top + uz_bot  # disjoint masks
    return out, uz, zbar_top, zbar_bot, pp_top, pp_bot, pp_top_r, pp_bot_r


def bonds_cartesian(pos: np.ndarray, mask: np.ndarray, cutoff: float) -> np.ndarray:
    from scipy.spatial import cKDTree

    idx = np.flatnonzero(mask)
    if idx.size < 2:
        return np.zeros((0, 2), dtype=int)
    tree = cKDTree(pos[idx])
    pairs = tree.query_pairs(r=float(cutoff), output_type="ndarray")
    if pairs.size == 0:
        return np.zeros((0, 2), dtype=int)
    a = np.minimum(pairs[:, 0], pairs[:, 1])
    b = np.maximum(pairs[:, 0], pairs[:, 1])
    ab = np.unique(np.stack([a, b], axis=1), axis=0)
    return np.stack([idx[ab[:, 0]], idx[ab[:, 1]]], axis=1)


def surface_from_atoms(
    pos: np.ndarray,
    uz: np.ndarray,
    mask: np.ndarray,
    *,
    zbar: float,
    scale: float,
    rect: Tuple[float, float, float, float],
    n_grid: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from scipy.interpolate import CloughTocher2DInterpolator

    x0, y0, w, h = rect
    xy = pos[mask, :2]
    u = uz[mask]
    interp = CloughTocher2DInterpolator(xy, u, fill_value=np.nan)
    nx = int(n_grid)
    ny = max(8, int(round(n_grid * h / max(w, 1e-9))))
    xs = np.linspace(x0 + 1e-6, x0 + w - 1e-6, nx)
    ys = np.linspace(y0 + 1e-6, y0 + h - 1e-6, ny)
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    U = interp(X, Y)
    if np.any(~np.isfinite(U)):
        fill = float(np.nanmean(U)) if np.any(np.isfinite(U)) else 0.0
        U = np.where(np.isfinite(U), U, fill)
    Z = zbar + scale * U + 0.2
    return X, Y, Z, U


def render_pyvista(
    *,
    pos_render: np.ndarray,
    uz: np.ndarray,
    top_mask: np.ndarray,
    bot_mask: np.ndarray,
    bonds_top: np.ndarray,
    bonds_bot: np.ndarray,
    surf_top,
    surf_bot,
    uz_vmax: float,
    rect: Tuple[float, float, float, float],
    aa_bl: np.ndarray,
    aa_br: np.ndarray,
    aa_tl: np.ndarray,
    aa_tr: np.ndarray,
    out_png: Path,
) -> Path:
    import pyvista as pv

    pv.global_theme.allow_empty_mesh = True
    pl = pv.Plotter(
        off_screen=True,
        window_size=(int(RENDER_RESOLUTION), int(RENDER_RESOLUTION * 0.78)),
        lighting="three lights",
    )
    pl.set_background("white")
    pl.enable_anti_aliasing("ssaa")

    def add_atoms(mask: np.ndarray, radius: float, name: str) -> None:
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return
        cloud = pv.PolyData(pos_render[idx])
        cloud["uz"] = np.asarray(uz[idx], dtype=float)
        glyphs = cloud.glyph(
            scale=False,
            orient=False,
            geom=pv.Sphere(radius=radius, theta_resolution=18, phi_resolution=18),
        )
        pl.add_mesh(
            glyphs,
            scalars="uz",
            cmap=COLOR_CMAP,
            clim=[-uz_vmax, uz_vmax],
            smooth_shading=True,
            specular=0.35,
            ambient=0.28,
            show_scalar_bar=False,
            name=name,
        )

    def add_bonds(pairs: np.ndarray, color, radius: float, name: str) -> None:
        if pairs.size == 0:
            return
        lines = []
        for i, j in pairs:
            p0, p1 = pos_render[int(i)], pos_render[int(j)]
            if np.linalg.norm(p1 - p0) > GRAPHENE_BOND_CUTOFF * 1.25:
                continue
            lines.append(np.vstack([p0, p1]))
        if not lines:
            return
        pts = np.vstack(lines)
        poly = pv.PolyData(pts)
        cells = []
        for k in range(len(lines)):
            cells.extend([2, 2 * k, 2 * k + 1])
        poly.lines = np.asarray(cells, dtype=np.int64)
        tube = poly.tube(radius=radius, n_sides=8, capping=True)
        pl.add_mesh(tube, color=color, smooth_shading=True, ambient=0.3, name=name)

    def add_surface(surf, name: str, opacity: float) -> None:
        if surf is None:
            return
        X, Y, Z, U = surf
        grid = pv.StructuredGrid(X, Y, Z)
        grid["uz"] = np.asarray(U, dtype=float).ravel(order="F")
        pl.add_mesh(
            grid,
            scalars="uz",
            cmap=COLOR_CMAP,
            clim=[-uz_vmax, uz_vmax],
            opacity=opacity,
            smooth_shading=True,
            show_scalar_bar=False,
            name=name,
        )

    # Bottom then top
    add_atoms(bot_mask, GRAPHENE_ATOM_RADIUS * 1.02, "C_bottom")
    add_bonds(bonds_bot, (0.55, 0.55, 0.58), GRAPHENE_BOND_RADIUS * 0.9, "bonds_bot")
    if SHOW_CORRUGATION_SURFACE:
        add_surface(surf_bot, "surf_bot", min(0.25, GRAPHENE_SURFACE_OPACITY))

    add_atoms(top_mask, GRAPHENE_ATOM_RADIUS, "C_top")
    add_bonds(bonds_top, (0.25, 0.25, 0.28), GRAPHENE_BOND_RADIUS, "bonds_top")
    if SHOW_CORRUGATION_SURFACE:
        add_surface(surf_top, "surf_top", GRAPHENE_SURFACE_OPACITY)

    if SHOW_CONTINUUM_SUBSTRATE:
        x0, y0, w, h = rect
        thickness = float(CONTINUUM_SUBSTRATE_THICKNESS)
        corners = np.array(
            [
                [x0, y0, CONTINUUM_SUBSTRATE_Z],
                [x0 + w, y0, CONTINUUM_SUBSTRATE_Z],
                [x0 + w, y0 + h, CONTINUUM_SUBSTRATE_Z],
                [x0, y0 + h, CONTINUUM_SUBSTRATE_Z],
            ],
            dtype=float,
        )
        top = pv.PolyData(corners, faces=np.hstack([[4, 0, 1, 2, 3]]))
        slab = top.extrude([0, 0, -thickness], capping=True)
        pl.add_mesh(
            slab,
            color=CONTINUUM_SUBSTRATE_COLOR,
            opacity=CONTINUUM_SUBSTRATE_OPACITY,
            smooth_shading=True,
            ambient=0.4,
            name="continuum_hbn",
        )

    # Continuum LJ half-space (no AA markers in the final figure)
    center = pos_render.mean(axis=0)
    span = float(np.max(np.ptp(pos_render[:, :2], axis=0)))
    pl.add_light(pv.Light(position=(center[0], center[1], center[2] + span), intensity=0.55))
    pl.add_light(
        pv.Light(
            position=(center[0] + span, center[1] - span, center[2] + 0.4 * span),
            intensity=0.25,
        )
    )
    pl.add_text("Twisted bilayer graphene", position="upper_left", font_size=14, color="black", font="arial")
    pl.add_text(
        "continuum LJ hBN (not atomistic)",
        position="lower_left",
        font_size=11,
        color="black",
        font="arial",
    )
    pl.add_text("atoms colored by u_z", position="upper_right", font_size=11, color="black", font="arial")
    pl.add_text("AA→AA cutout", position="lower_right", font_size=11, color="black", font="arial")

    # Camera last
    az, el = np.deg2rad(CAMERA_AZIMUTH), np.deg2rad(CAMERA_ELEVATION)
    direction = np.array(
        [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)],
        dtype=float,
    )
    direction /= max(float(np.linalg.norm(direction)), 1e-12)
    dist = span * (2.8 if CAMERA_ORTHOGRAPHIC else 3.6)
    cam_pos = center + direction * dist
    pl.camera.position = cam_pos
    pl.camera.focal_point = center
    pl.camera.up = (0.0, 0.0, 1.0)
    if CAMERA_ORTHOGRAPHIC:
        pl.enable_parallel_projection()
        pl.camera.parallel_scale = span * float(CAMERA_PARALLEL_SCALE_FACTOR)
    else:
        pl.disable_parallel_projection()
        pl.camera.view_angle = float(CAMERA_PERSPECTIVE_VIEW_ANGLE)
    view = np.asarray(center) - np.asarray(pl.camera.position)
    look_elev = float(np.degrees(np.arctan2(view[2], np.linalg.norm(view[:2]))))
    print(
        f"  camera look_elev     : {look_elev:.1f}° (target {-CAMERA_ELEVATION:g}°)",
        flush=True,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_png.with_suffix(".tmp.png")
    pl.screenshot(str(tmp), transparent_background=False)
    pl.close()
    tmp.replace(out_png)
    return out_png


def main() -> int:
    traj_dir = _resolve_traj_dir()
    if not traj_dir.is_dir():
        print(f"ERROR: trajectory directory not found: {traj_dir}", file=sys.stderr)
        return 1

    traj_path = select_trajectory(traj_dir)
    atoms, n_frames = load_final_relaxed_atoms(traj_path)
    pos0 = np.asarray(atoms.get_positions(wrap=False), dtype=float)
    sym0 = np.asarray(atoms.get_chemical_symbols())
    if set(sym0) != {"C"}:
        print(f"  species present: {sorted(set(sym0))}", flush=True)

    top0, bot0 = split_carbon_layers(pos0, sym0)
    aa_idx = identify_aa_index(pos0, top0)
    aa_xy = pos0[aa_idx, :2].copy()
    cell0 = np.asarray(atoms.get_cell(), dtype=float)

    atoms_sc = make_supercell(atoms, SUPERCELL_REP)
    x0, y0, w, h, aa_bl, aa_br, aa_tl, aa_tr = aa_aa_rectangle(aa_xy, cell0)
    rect = (x0, y0, w, h)

    pos_c, sym_c, top_mask, bot_mask = cutout_rectangle(
        pos0, sym0, cell0, x0=x0, y0=y0, w=w, h=h
    )

    pos_r, uz, zbar_top, zbar_bot, pp_top, pp_bot, pp_top_r, pp_bot_r = exaggerate_layers(
        pos_c, top_mask, bot_mask, CORRUGATION_SCALE
    )
    u_abs_max = float(np.max(np.abs(uz))) if uz.size else 1e-6
    uz_vmax = max(COLOR_CLIM_FRAC_OF_MAX * u_abs_max, 1e-9)

    bonds_top = bonds_cartesian(pos_r, top_mask, GRAPHENE_BOND_CUTOFF)
    bonds_bot = bonds_cartesian(pos_r, bot_mask, GRAPHENE_BOND_CUTOFF)

    surf_top = surf_bot = None
    if SHOW_CORRUGATION_SURFACE:
        surf_top = surface_from_atoms(
            pos_c, uz, top_mask, zbar=zbar_top, scale=CORRUGATION_SCALE,
            rect=rect, n_grid=SURFACE_SMOOTHNESS,
        )
        surf_bot = surface_from_atoms(
            pos_c, uz, bot_mask, zbar=zbar_bot, scale=CORRUGATION_SCALE,
            rect=rect, n_grid=SURFACE_SMOOTHNESS,
        )

    twist = _infer_twist_deg(traj_path)
    out_dir = OUTPUT_DIR if OUTPUT_DIR.is_absolute() else (UQ_DIR / OUTPUT_DIR)
    out_png = out_dir / OUTPUT_PNG_NAME

    print("=" * 72, flush=True)
    print("tBLG render — AA→AA rectangular cutout of traj moiré cell", flush=True)
    print("=" * 72, flush=True)
    print(f"  input file          : {traj_path}", flush=True)
    print(f"  frames / status     : {n_frames} / {atoms.info.get('relaxation_status')} / {atoms.info.get('frame')}", flush=True)
    print(f"  traj atoms (C)      : {len(atoms)}  (top={top0.size}, bottom={bot0.size})", flush=True)
    print(f"  AA atom index       : {aa_idx}  xy={aa_xy.round(3).tolist()}", flush=True)
    print(f"  supercell           : {SUPERCELL_REP} → {len(atoms_sc)} atoms", flush=True)
    print(
        f"  cutout rectangle    : corner(AA)=({x0:.2f},{y0:.2f})  "
        f"W×H={w:.2f}×{h:.2f} Å  (1×2 AA-cornered)\n"
        f"                        BL={aa_bl.round(2).tolist()}  "
        f"BR={aa_br.round(2).tolist()}  "
        f"TL={aa_tl.round(2).tolist()}  "
        f"TR={aa_tr.round(2).tolist()}",
        flush=True,
    )
    print(f"  cutout C atoms      : {len(pos_c)}  top={int(top_mask.sum())} bottom={int(bot_mask.sum())}", flush=True)
    print(f"  mean z top / bottom : {zbar_top:.4f} / {zbar_bot:.4f} Å", flush=True)
    print(f"  actual pp (Å)       : top={pp_top:.4f}  bottom={pp_bot:.4f}", flush=True)
    print(f"  rendered pp (Å)     : top={pp_top_r:.4f}  bottom={pp_bot_r:.4f}  A={CORRUGATION_SCALE:g}", flush=True)
    print(f"  atom color clim     : ±{uz_vmax:.4e} Å  (= {COLOR_CLIM_FRAC_OF_MAX:g}×max|uz|)", flush=True)
    print(f"  twist               : {twist} deg", flush=True)
    print(f"  NOTE                : no atomistic B/N (continuum LJ hBN only)", flush=True)
    print(f"  output              : {out_png}", flush=True)
    print("=" * 72, flush=True)

    render_pyvista(
        pos_render=pos_r,
        uz=uz,
        top_mask=top_mask,
        bot_mask=bot_mask,
        bonds_top=bonds_top,
        bonds_bot=bonds_bot,
        surf_top=surf_top,
        surf_bot=surf_bot,
        uz_vmax=uz_vmax,
        rect=rect,
        aa_bl=aa_bl,
        aa_br=aa_br,
        aa_tl=aa_tl,
        aa_tr=aa_tr,
        out_png=out_png,
    )
    print(f"Wrote {out_png}", flush=True)
    return 0


if __name__ == "__main__":
    if str(UQ_DIR) not in sys.path:
        sys.path.insert(0, str(UQ_DIR))
    if str(REPO_ROOT / "src") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src"))
    raise SystemExit(main())
