"""Elastic-plate Fourier basis coefficients for twisted bilayer graphene (TBLG).

Projects the top-layer relaxation displacement field onto the first-star
elastic-plate basis of Choi et al. (see
``example_expt_tblg_comparison/elastic_plate_basis_definition.pdf``)::

    u(r) = Σ_k [ A_k d_k sin(G_k·r) + B_k d_k cos(G_k·r) ]    (in-plane)
    w(r) = Σ_k [ C_k sin(G_k·r) + D_k cos(G_k·r) ]            (out-of-plane)

with the three first-star moiré reciprocal vectors ``G_k`` (1/m, so positions
are converted Å → m in ``G_k·r``) and in-plane directions ``d_k``.  Coordinates
and displacements are in Å; ``L_AA`` is the moiré cell vector length ``|a₁|``.

Example::

    from ase.io import read
    from elastic_plate_basis import top_layer_elastic_coeffs

    initial, relaxed = read("sample0000.traj", index=0), read("sample0000.traj", index=-1)
    coeffs = top_layer_elastic_coeffs(initial, relaxed)   # A1…A12 (Å)
"""
from __future__ import annotations

import numpy as np


def _first_star(L_AA: float) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """First-star ``G_k`` (1/m) and unit in-plane directions ``d_k`` for k = 1, 2, 3."""
    q = 4.0 * np.pi / np.sqrt(3.0) / (float(L_AA) * 1e-10)
    a1 = np.array([1.0, 0.0])
    a2 = np.array([0.5, np.sqrt(3) / 2])
    b1 = np.array([0.0, 1.0])
    b2 = np.array([np.sqrt(3) / 2, -0.5])

    def G(m: int, n: int) -> np.ndarray:
        return q * (m * b1 + n * b2)

    G_list = [G(1, 0), G(-1, -1), G(0, 1)]
    d_list = [
        -a1 / np.linalg.norm(a1),
        (a1 - a2) / np.linalg.norm(a1 - a2),
        a2 / np.linalg.norm(a2),
    ]
    return G_list, d_list


def in_plane(
    top_x,
    top_y,
    top_ux,
    top_uy,
    L_AA: float,
    num_mode: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(A, B)`` in-plane Fourier coefficients (sin, cos) per mode."""
    r_m = np.column_stack((np.ravel(top_x), np.ravel(top_y))) / 1e10
    u = np.concatenate((np.ravel(top_ux), np.ravel(top_uy))).astype(float)
    G_list, d_list = _first_star(L_AA)

    A = np.zeros(num_mode)
    B = np.zeros(num_mode)
    for k in range(min(num_mode, len(G_list))):
        phase = r_m @ G_list[k]
        d = d_list[k]
        sin_basis = np.concatenate((d[0] * np.sin(phase), d[1] * np.sin(phase)))
        cos_basis = np.concatenate((d[0] * np.cos(phase), d[1] * np.cos(phase)))
        norm_sin = float(np.dot(sin_basis, sin_basis))
        norm_cos = float(np.dot(cos_basis, cos_basis))
        if norm_sin <= 0.0 or norm_cos <= 0.0:
            continue
        A[k] = float(np.dot(u, sin_basis)) / norm_sin
        B[k] = float(np.dot(u, cos_basis)) / norm_cos
    return A, B


def out_of_plane(
    top_x,
    top_y,
    top_uz,
    L_AA: float,
    num_mode: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(C, D)`` out-of-plane Fourier coefficients (sin, cos) per mode."""
    r_m = np.column_stack((np.ravel(top_x), np.ravel(top_y))) / 1e10
    w = np.ravel(top_uz).astype(float)
    G_list, _ = _first_star(L_AA)

    C = np.zeros(num_mode)
    D = np.zeros(num_mode)
    for k in range(min(num_mode, len(G_list))):
        phase = r_m @ G_list[k]
        s, c = np.sin(phase), np.cos(phase)
        norm_sin = float(np.dot(s, s))
        norm_cos = float(np.dot(c, c))
        if norm_sin <= 0.0 or norm_cos <= 0.0:
            continue
        C[k] = float(np.dot(w, s)) / norm_sin
        D[k] = float(np.dot(w, c)) / norm_cos
    return C, D


def top_layer_elastic_coeffs(
    initial,
    relaxed,
    *,
    num_mode: int = 3,
) -> np.ndarray:
    """Return top-layer elastic-plate Fourier coefficients ``A1…A12`` (Å).

    With ``num_mode=3`` the layout is:

    * ``A1–A3`` — in-plane sin (modes 1–3)
    * ``A4–A6`` — in-plane cos (modes 1–3)
    * ``A7–A9`` — out-of-plane sin (modes 1–3)
    * ``A10–A12`` — out-of-plane cos (modes 1–3)

    Layer assignment and reference coordinates use the **initial** (unrelaxed)
    frame; displacements are the minimum-image ``r_relaxed − r_initial``.
    ``L_AA = |a₁|`` from the initial cell.
    """
    from ase.geometry import find_mic

    pos0 = np.asarray(initial.get_positions(wrap=False), dtype=float)
    pos1 = np.asarray(relaxed.get_positions(wrap=False), dtype=float)
    if pos0.shape != pos1.shape:
        raise ValueError(
            f"initial/relaxed shape mismatch: {pos0.shape} vs {pos1.shape}"
        )

    cell = np.asarray(initial.get_cell(), dtype=float)
    L_AA = float(np.linalg.norm(cell[0]))
    if not np.isfinite(L_AA) or L_AA <= 0.0:
        raise ValueError(f"Invalid L_AA={L_AA} from cell[0]")

    top = pos0[:, 2] > float(np.mean(pos0[:, 2]))
    if int(np.count_nonzero(top)) < 3:
        raise ValueError("Fewer than 3 top-layer atoms for elastic basis fit")

    mic_disp, _ = find_mic(pos1 - pos0, cell, pbc=[True, True, False])
    mic_disp = np.asarray(mic_disp, dtype=float)

    x, y = pos0[top, 0], pos0[top, 1]
    A_sin, B_cos = in_plane(x, y, mic_disp[top, 0], mic_disp[top, 1], L_AA, num_mode=num_mode)
    C_sin, D_cos = out_of_plane(x, y, mic_disp[top, 2], L_AA, num_mode=num_mode)
    return np.concatenate((A_sin, B_cos, C_sin, D_cos)).astype(float)
