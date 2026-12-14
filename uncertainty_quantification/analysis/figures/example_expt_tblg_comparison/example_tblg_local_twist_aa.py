#!/usr/bin/env python3
"""
example_tblg_local_twist_aa.py
==============================
Minimal example: local twist angle at AA stacking for TBLG.

Builds a flat TBLG with ``flatgraphene``, applies an example mode-1
elastic-plate displacement field, extracts the local twist at AA, and
compares to Kazmierczak et al. experiment
(``strain_fields_in_tblg_local_twist_aa.csv`` next to this script).

Usage
-----
::

    python example_tblg_local_twist_aa.py              # demo at theta = 1.2 deg
    python example_tblg_local_twist_aa.py --theta 1.5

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

HERE = Path(__file__).resolve().parent
LOCAL_TWIST_CSV = HERE / "strain_fields_in_tblg_local_twist_aa.csv"
NN_CUT = 1.65  # Å — in-plane nearest-neighbour search radius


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
    """Stand-in for lattice relaxation: mode-1 elastic-plate field (Å).

    Top layer:  ``u = A1 d1 sin(G1·r)``, ``w = D1 cos(G1·r)``
    Bottom layer gets the opposite displacement (antisymmetric bilayer).
    """
    out = atoms.copy()
    pos = np.asarray(out.get_positions(wrap=False), float)
    cell = np.asarray(out.get_cell(), float)
    L_AA = float(np.linalg.norm(cell[0]))
    q = 4.0 * np.pi / np.sqrt(3.0) / (L_AA * 1e-10)
    G1 = q * np.array([0.0, 1.0])          # first-star G₁
    d1 = np.array([-1.0, 0.0])             # in-plane direction d₁

    top = pos[:, 2] > float(np.mean(pos[:, 2]))
    bot = ~top
    for mask, sign in ((top, +1.0), (bot, -1.0)):
        xy = pos[mask, :2] / 1e10
        phase = xy @ G1
        pos[mask, 0] += sign * float(A1) * d1[0] * np.sin(phase)
        pos[mask, 1] += sign * float(A1) * d1[1] * np.sin(phase)
        pos[mask, 2] += sign * float(D1) * np.cos(phase)
    out.set_positions(pos)
    return out


# ---------------------------------------------------------------------------
# Local twist at AA
# ---------------------------------------------------------------------------

def _mic_xy(diff: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """Minimum-image in-plane vector (Å)."""
    from ase.geometry import find_mic

    mic, _ = find_mic(np.atleast_2d(diff), cell, pbc=[True, True, False])
    return np.asarray(mic, float)[0, :2]


def aa_top_atom_index(relaxed_atoms) -> int:
    """AA proxy: top-layer atom with largest local interlayer separation."""
    pos = np.asarray(relaxed_atoms.get_positions(wrap=False), float)
    z_mean = float(np.mean(pos[:, 2]))
    top = np.where(pos[:, 2] > z_mean)[0]
    sep = 2.0 * (pos[top, 2] - z_mean)
    return int(top[int(np.argmax(sep))])


def local_twist_at_aa(atoms_init, atoms_rel, theta_initial_deg: float) -> float:
    """Local twist (°) at the AA site.

    1. Pick the AA top atom.
    2. Find its in-plane top-layer neighbours in the **unrelaxed** frame.
    3. Measure how much each bond rotates between frames.
    4. ``θ_local = θ_initial + mean(Δφ)``.
    """
    pos0 = np.asarray(atoms_init.get_positions(wrap=False), float)
    pos1 = np.asarray(atoms_rel.get_positions(wrap=False), float)
    cell0 = np.asarray(atoms_init.get_cell(), float)
    cell1 = np.asarray(atoms_rel.get_cell(), float)
    top0 = pos0[:, 2] > float(np.mean(pos0[:, 2]))

    i = aa_top_atom_index(atoms_rel)
    cand = np.where(top0)[0]
    cand = cand[cand != i]
    dxy = np.array([_mic_xy(pos0[j] - pos0[i], cell0) for j in cand])
    nn = cand[np.linalg.norm(dxy, axis=1) < NN_CUT]
    if nn.size < 2:
        return float("nan")

    dphi = []
    for j in nn:
        v0 = _mic_xy(pos0[j] - pos0[i], cell0)
        v1 = _mic_xy(pos1[j] - pos1[i], cell1)
        cross = float(v0[0] * v1[1] - v0[1] * v1[0])
        dot = float(np.dot(v0, v1))
        dphi.append(np.degrees(np.arctan2(cross, dot)))
    return float(theta_initial_deg) + float(np.mean(dphi))


# ---------------------------------------------------------------------------
# Experimental CSV
# ---------------------------------------------------------------------------

def load_exp_local_twist(path: Path = LOCAL_TWIST_CSV):
    """Return ``[(θ, θ_AA, lower, upper), ...]`` sorted by twist."""
    rows = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                th = float(row["initial twist"])
                val = float(row["local twist aa (degrees)"])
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
        description="Local twist at AA: toy relaxation vs Kazmierczak et al.",
    )
    ap.add_argument("--theta", type=float, default=1.2, help="Twist angle in degrees (default: 1.2).")
    theta_req = ap.parse_args().theta

    print(
        "Demo: local twist at AA vs Kazmierczak et al. "
        "(Nat. Mater. 20, 956, 2021).\n",
        flush=True,
    )

    # 1. Build an unrelaxed commensurate TBLG (reference geometry).
    atoms0, theta_comp = get_twist_geom(theta_req)

    # 2. Artificial mode-1 displacement as a stand-in for lattice relaxation.
    #    One could instead load a relaxed TBLG structure and pass
    #    (atoms_unrelaxed, atoms_relaxed) into local_twist_at_aa below.
    atoms1 = apply_mode1_field(atoms0, A1=0.08, D1=0.02)
    print("Applied example mode-1 field (A1=0.08 Å, D1=0.02 Å)")

    # 3. Extract local twist at the AA site from the bond-vector rotation.
    theta_aa = local_twist_at_aa(atoms0, atoms1, theta_comp)
    print(
        f"\nLocal twist at AA:  θ_local = {theta_aa:.4f}°  "
        f"(θ_initial = {theta_comp:.4f}°)"
    )

    # 4. Compare to Kazmierczak / Van Winkle experiment (nearest twist).
    th_e, val_e, lo_e, hi_e = nearest_exp(load_exp_local_twist(), theta_comp)
    print(
        f"Experiment (nearest θ={th_e:.4f}°): "
        f"θ_AA = {val_e:.4f}°  [{lo_e:.4f}, {hi_e:.4f}]"
    )
    print(f"  Δ = θ_local − θ_exp = {theta_aa - val_e:+.4f}°")
    print(f"\nCSV source: {LOCAL_TWIST_CSV.name}")


if __name__ == "__main__":
    main()
