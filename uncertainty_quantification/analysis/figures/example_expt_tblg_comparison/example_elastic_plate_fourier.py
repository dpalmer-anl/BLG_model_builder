#!/usr/bin/env python3
"""
example_elastic_plate_fourier.py
================================
Elastic-plate Fourier amplitudes for twisted bilayer graphene (minimal example).

Builds a flat TBLG with ``flatgraphene``, applies a known mode-1 displacement
field, projects onto the elastic-plate basis, and compares mode-1 ``A_1`` to
TEM PLD amplitudes in ``pld_amp_data_Torsional_periodic_lattice_distortions.csv``
(next to this script).  Needs only ``flatgraphene`` and ``numpy``.

Usage
-----
::

    python example_elastic_plate_fourier.py            # demo at theta = 1.1 deg
    python example_elastic_plate_fourier.py --theta 1.5

Basis (Choi et al. / document naming)
-------------------------------------
* moiré length ``L_AA = |a1|``
* wave vectors ``G_k``, directions ``d_k``
* in-plane:     ``u(r) = Σ_k [ A_k d_k sin(G_k·r) + B_k d_k cos(G_k·r) ]``
* out-of-plane: ``w(r) = Σ_k [ C_k sin(G_k·r) + D_k cos(G_k·r) ]``

Citations
---------
Choi, M.-k., Sung, S. H., Hovden, R. & Tadmor, E. B.
    Elastic plate basis for the deformation and electron diffraction of
    twisted bilayer graphene on a substrate.
    Phys. Rev. B 110, 024116 (2024).  https://doi.org/10.1103/PhysRevB.110.024116

Sung, S. H. et al.
    Torsional periodic lattice distortions and diffraction of twisted 2D materials.
    Nat. Commun. 13, 7826 (2022).  https://doi.org/10.1038/s41467-022-35477-x
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import flatgraphene as fg
import numpy as np

HERE = Path(__file__).resolve().parent
PLD_CSV = HERE / "pld_amp_data_Torsional_periodic_lattice_distortions.csv"
PM_TO_ANG = 0.01  # 1 pm = 0.01 Å


# ---------------------------------------------------------------------------
# Geometry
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
    return atoms


def top_layer_xy(atoms):
    """Return ``(x, y, L_AA, a1, a2)`` for the top layer (Å)."""
    pos = np.asarray(atoms.get_positions(wrap=False), float)
    cell = np.asarray(atoms.get_cell(), float)
    a1, a2 = cell[0].copy(), cell[1].copy()
    top = pos[:, 2] > float(np.mean(pos[:, 2]))
    return pos[top, 0], pos[top, 1], float(np.linalg.norm(a1)), a1, a2


# ---------------------------------------------------------------------------
# First-star reciprocal vectors G_k and in-plane directions d_k
# ---------------------------------------------------------------------------

def first_star(L_AA: float):
    """Return ``(G_list, d_list)`` for modes k = 1,2,3.

    ``G`` is stored in 1/m so ``G·r`` uses ``r`` converted from Å → m
    (same convention as Choi / Tadmor elastic-plate codes).
    """
    q = 4.0 * np.pi / np.sqrt(3.0) / (float(L_AA) * 1e-10)
    b1 = np.array([0.0, 1.0])
    b2 = np.array([np.sqrt(3.0) / 2.0, -0.5])
    a_hat1 = np.array([1.0, 0.0])
    a_hat2 = np.array([0.5, np.sqrt(3.0) / 2.0])

    def G(m, n):
        return q * (m * b1 + n * b2)

    G_list = [G(1, 0), G(-1, -1), G(0, 1)]
    d_list = [
        -a_hat1 / np.linalg.norm(a_hat1),
        (a_hat1 - a_hat2) / np.linalg.norm(a_hat1 - a_hat2),
        a_hat2 / np.linalg.norm(a_hat2),
    ]
    return G_list, d_list


def example_u_w(x, y, L_AA: float, *, A1: float, D1: float = 0.0):
    """Mode-1 field: ``u = A1 d1 sin(G1·r)``, ``w = D1 cos(G1·r)`` (Å)."""
    G_list, d_list = first_star(L_AA)
    G1, d1 = G_list[0], d_list[0]
    phase = (np.column_stack((x, y)) / 1e10) @ G1
    ux = float(A1) * d1[0] * np.sin(phase)
    uy = float(A1) * d1[1] * np.sin(phase)
    w = float(D1) * np.cos(phase)
    return ux, uy, w


# ---------------------------------------------------------------------------
# Projection onto the elastic-plate basis
# ---------------------------------------------------------------------------

def in_plane(x, y, ux, uy, a1, *, num_mode: int = 3):
    """Return ``(A, B)`` for ``u = Σ [A_k d_k sin(G_k·r) + B_k d_k cos(G_k·r)]``."""
    x, y, ux, uy = map(lambda v: np.asarray(v, float).ravel(), (x, y, ux, uy))
    G_list, d_list = first_star(float(np.linalg.norm(a1)))
    n_mode = min(int(num_mode), len(G_list))
    A, B = np.zeros(n_mode), np.zeros(n_mode)
    u_stack = np.concatenate((ux, uy))
    for k in range(n_mode):
        Gk, dk = G_list[k], d_list[k]
        phase = (np.column_stack((x, y)) / 1e10) @ Gk
        sin_b = np.concatenate((dk[0] * np.sin(phase), dk[1] * np.sin(phase)))
        cos_b = np.concatenate((dk[0] * np.cos(phase), dk[1] * np.cos(phase)))
        ns, nc = float(np.dot(sin_b, sin_b)), float(np.dot(cos_b, cos_b))
        if ns > 0.0:
            A[k] = float(np.dot(u_stack, sin_b) / ns)
        if nc > 0.0:
            B[k] = float(np.dot(u_stack, cos_b) / nc)
    return A, B


def out_of_plane(x, y, w, a1, *, num_mode: int = 3):
    """Return ``(C, D)`` for ``w = Σ [C_k sin(G_k·r) + D_k cos(G_k·r)]``."""
    x, y, w = map(lambda v: np.asarray(v, float).ravel(), (x, y, w))
    G_list, _ = first_star(float(np.linalg.norm(a1)))
    n_mode = min(int(num_mode), len(G_list))
    C, D = np.zeros(n_mode), np.zeros(n_mode)
    for k in range(n_mode):
        phase = (np.column_stack((x, y)) / 1e10) @ G_list[k]
        s, c = np.sin(phase), np.cos(phase)
        ns, nc = float(np.dot(s, s)), float(np.dot(c, c))
        if ns > 0.0:
            C[k] = float(np.dot(w, s) / ns)
        if nc > 0.0:
            D[k] = float(np.dot(w, c) / nc)
    return C, D


def displacements_from_atoms(reference, deformed):
    """Top-layer ``(x, y, ux, uy, w, L_AA, a1)`` from two ASE structures."""
    from ase.geometry import find_mic

    pos0 = np.asarray(reference.get_positions(wrap=False), float)
    pos1 = np.asarray(deformed.get_positions(wrap=False), float)
    cell = np.asarray(reference.get_cell(), float)
    a1 = cell[0].copy()
    top = pos0[:, 2] > float(np.mean(pos0[:, 2]))
    disp, _ = find_mic(pos1 - pos0, cell, pbc=[True, True, False])
    return (
        pos0[top, 0], pos0[top, 1],
        disp[top, 0], disp[top, 1], disp[top, 2],
        float(np.linalg.norm(a1)), a1,
    )


# ---------------------------------------------------------------------------
# Experimental TEM PLD A1
# ---------------------------------------------------------------------------

def load_pld_A1(path: Path = PLD_CSV):
    """Return ``[(θ_deg, A1_Å, err_Å), ...]`` from the torsional-PLD CSV."""
    out = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                th = float(row["twist angle (degrees)"])
                a_pm = float(row["PLD amplitude, A1 (picometers)"])
                e_pm = float(row.get("errorbar (picometers)", "nan"))
            except Exception:
                continue
            if np.isfinite(th) and np.isfinite(a_pm):
                out.append((th, a_pm * PM_TO_ANG, e_pm * PM_TO_ANG))
    return sorted(out, key=lambda t: t[0])


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Elastic-plate Fourier projection demo on a flat TBLG.",
    )
    ap.add_argument("--theta", type=float, default=1.1, help="Twist angle in degrees (default: 1.1).")
    theta_deg = ap.parse_args().theta

    print(
        "Demo: build a flat TBLG, apply a known mode-1 elastic-plate field, "
        "recover (A_k,B_k) and (C_k,D_k), compare A_1 to TEM PLD data.\n",
        flush=True,
    )

    # 1. Build an unrelaxed commensurate TBLG and take top-layer (x, y).
    atoms = get_twist_geom(theta_deg)
    x, y, L_AA, a1, _a2 = top_layer_xy(atoms)
    print(f"L_AA = |a1| = {L_AA:.4f} Å  (n_top={len(x)})")

    # 2. Artificial mode-1 displacement field with known amplitudes.
    #    (In practice, replace this with u,w from a relaxed TBLG vs its
    #    unrelaxed reference — e.g. via displacements_from_atoms below.)
    A1_true, D1_true = 0.078, 0.020  # Å; ~7.8 pm near magic angle
    ux, uy, w = example_u_w(x, y, L_AA, A1=A1_true, D1=D1_true)

    # 3. Project (ux,uy) and w onto the elastic-plate Fourier basis.
    A, B = in_plane(x, y, ux, uy, a1)
    C, D = out_of_plane(x, y, w, a1)

    # 4. Print recovered coefficients; A1/D1 should match the inputs above.
    print("\nIn-plane  A_k (sin), B_k (cos) [Å]:")
    for k in range(len(A)):
        print(f"  k={k + 1}:  A={A[k]:+.6f}   B={B[k]:+.6f}")
    print("Out-of-plane  C_k (sin), D_k (cos) [Å]:")
    for k in range(len(C)):
        print(f"  k={k + 1}:  C={C[k]:+.6f}   D={D[k]:+.6f}")
    print(f"\nRecovered A_1={A[0]:.6f} Å (true {A1_true})")
    print(f"Recovered D_1={D[0]:.6f} Å (true {D1_true})")

    # 5. Same projection starting from a reference / deformed Atoms pair
    #    (the pattern you would use for a real relaxed TBLG trajectory).
    from ase import Atoms

    pos = np.asarray(atoms.get_positions(wrap=False), float)
    top = pos[:, 2] > float(np.mean(pos[:, 2]))
    pos_def = pos.copy()
    pos_def[top, 0] += ux
    pos_def[top, 1] += uy
    pos_def[top, 2] += w
    deformed = Atoms(
        numbers=atoms.get_atomic_numbers(), positions=pos_def,
        cell=atoms.get_cell(), pbc=atoms.get_pbc(),
    )
    x2, y2, ux2, uy2, _w2, _L, a1b = displacements_from_atoms(atoms, deformed)
    A2, _ = in_plane(x2, y2, ux2, uy2, a1b)
    print(f"From Atoms pair: A_1={A2[0]:.6f} Å")

    # 6. Compare demo A_1 to experimental TEM PLD amplitudes (nearest θ).
    print(f"\nExperimental A1 from {PLD_CSV.name}:")
    exp = load_pld_A1()
    print(f"  {'θ (°)':>8}  {'A1 (Å)':>10}  {'err (Å)':>10}")
    for th, a1e, err in exp:
        print(f"  {th:8.4f}  {a1e:10.5f}  {err:10.5f}")
    ths = np.array([p[0] for p in exp])
    j = int(np.argmin(np.abs(ths - theta_deg)))
    th_e, a1_e, err_e = exp[j]
    print(
        f"\nNearest to θ={theta_deg:g}°: θ={th_e:g}°, "
        f"A1_exp={a1_e:.5f}±{err_e:.5f} Å "
        f"({a1_e / PM_TO_ANG:.2f}±{err_e / PM_TO_ANG:.2f} pm); "
        f"demo A_1={A[0]:.5f} Å ({A[0] / PM_TO_ANG:.2f} pm)"
    )


if __name__ == "__main__":
    main()
