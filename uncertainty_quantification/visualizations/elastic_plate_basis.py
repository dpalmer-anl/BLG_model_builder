"""Elastic plate Fourier basis coefficients for bilayer graphene (TBLG).

Ported from ``Elastic_basis_Dan/utils.py`` (``in_plane``, ``out_of_plane``)
as used by ``basis_coeff.py``.  Coordinates / displacements are in Å;
``L_AA`` is the moiré cell vector length ``|a₁|`` in Å.
"""
from __future__ import annotations

import numpy as np


def in_plane(
    top_x,
    top_y,
    top_ux,
    top_uy,
    L_AA: float,
    num_mode: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(A, B)`` in-plane Fourier coefficients for each mode."""
    numa = len(top_x)
    L_AA_m = float(L_AA) * 1e-10
    q = 4.0 * np.pi / np.sqrt(3.0) / L_AA_m

    a1 = np.array([1.0, 0.0])
    a2 = np.array([0.5, np.sqrt(3) / 2])
    b1 = np.array([0.0, 1.0])
    b2 = np.array([np.sqrt(3) / 2, -0.5])

    def G(m: int, n: int) -> np.ndarray:
        return q * (m * b1 + n * b2)

    A1 = -a1 / np.linalg.norm(a1)
    A2 = (a1 - a2) / np.linalg.norm(a1 - a2)
    A3 = a2 / np.linalg.norm(a2)

    q1 = G(1, 0)
    q2 = G(-1, -1)
    q3 = G(0, 1)

    u_mode_vec_1 = np.zeros((num_mode, numa))
    u_mode_vec_2 = np.zeros((num_mode, numa))
    v_mode_vec_1 = np.zeros((num_mode, numa))
    v_mode_vec_2 = np.zeros((num_mode, numa))

    def calculate_for_theta(G_temp, D_temp, mode_INDEX: int) -> None:
        for i in range(numa):
            r = np.array([top_x[i] / 1e10, top_y[i] / 1e10])
            dot_product = np.dot(G_temp, r)
            u_mode_vec_1[mode_INDEX, i] = D_temp[0] * np.sin(dot_product)
            u_mode_vec_2[mode_INDEX, i] = D_temp[0] * np.cos(dot_product)
            v_mode_vec_1[mode_INDEX, i] = D_temp[1] * np.sin(dot_product)
            v_mode_vec_2[mode_INDEX, i] = D_temp[1] * np.cos(dot_product)

    if num_mode >= 1:
        calculate_for_theta(G_temp=q1, D_temp=A1, mode_INDEX=0)
    if num_mode >= 2:
        calculate_for_theta(G_temp=q2, D_temp=A2, mode_INDEX=1)
    if num_mode >= 3:
        calculate_for_theta(G_temp=q3, D_temp=A3, mode_INDEX=2)

    in_plane_1 = np.zeros(num_mode)
    in_plane_2 = np.zeros(num_mode)

    for k in range(num_mode):
        total_1 = np.concatenate((u_mode_vec_1[k, :], v_mode_vec_1[k, :]))
        total_2 = np.concatenate((u_mode_vec_2[k, :], v_mode_vec_2[k, :]))
        norm1_sq = float(np.linalg.norm(total_1) ** 2)
        norm2_sq = float(np.linalg.norm(total_2) ** 2)
        if norm1_sq <= 0.0 or norm2_sq <= 0.0:
            continue
        for j in range(int(numa)):
            u_1 = top_ux[j] * u_mode_vec_1[k, j] / norm1_sq
            u_2 = top_ux[j] * u_mode_vec_2[k, j] / norm2_sq
            v_1 = top_uy[j] * v_mode_vec_1[k, j] / norm1_sq
            v_2 = top_uy[j] * v_mode_vec_2[k, j] / norm2_sq
            in_plane_1[k] += u_1 + v_1
            in_plane_2[k] += u_2 + v_2

    return in_plane_1, in_plane_2


def out_of_plane(
    top_x,
    top_y,
    top_uz,
    L_AA: float,
    num_mode: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(C, D)`` out-of-plane Fourier coefficients (sin, cos) per mode."""
    numa = len(top_x)
    L_AA_m = float(L_AA) * 1e-10
    q = 4.0 * np.pi / np.sqrt(3.0) / L_AA_m

    b1 = np.array([0.0, 1.0])
    b2 = np.array([np.sqrt(3) / 2, -0.5])

    def G(m: int, n: int) -> np.ndarray:
        return q * (m * b1 + n * b2)

    G_vectors = [G(1, 0), G(-1, -1), G(0, 1)]

    w_mode_vec_sin = np.zeros((num_mode, numa))
    w_mode_vec_cos = np.zeros((num_mode, numa))

    for mode_idx in range(min(num_mode, len(G_vectors))):
        G_temp = G_vectors[mode_idx]
        for i in range(numa):
            r = np.array([top_x[i] / 1e10, top_y[i] / 1e10])
            dot_product = np.dot(G_temp, r)
            w_mode_vec_sin[mode_idx, i] = np.sin(dot_product)
            w_mode_vec_cos[mode_idx, i] = np.cos(dot_product)

    out_plane_sin = np.zeros(num_mode)
    out_plane_cos = np.zeros(num_mode)

    for k in range(num_mode):
        denom_sin = float(np.sum(w_mode_vec_sin[k, :] ** 2))
        denom_cos = float(np.sum(w_mode_vec_cos[k, :] ** 2))
        if denom_sin <= 0.0 or denom_cos <= 0.0:
            continue
        for j in range(numa):
            out_plane_sin[k] += top_uz[j] * w_mode_vec_sin[k, j] / denom_sin
            out_plane_cos[k] += top_uz[j] * w_mode_vec_cos[k, j] / denom_cos

    return out_plane_sin, out_plane_cos


def _reciprocal_q(L_AA: float) -> float:
    """Moiré reciprocal scale ``q = 4π / (√3 L_AA)`` in 1/m (``L_AA`` in Å)."""
    L_AA_m = float(L_AA) * 1e-10
    return 4.0 * np.pi / np.sqrt(3.0) / L_AA_m


def _star_G_vectors(L_AA: float) -> list[np.ndarray]:
    """Three first-star moiré reciprocal vectors ``Gᵢ`` (1/m), as in :func:`out_of_plane`."""
    q = _reciprocal_q(L_AA)
    b1 = np.array([0.0, 1.0])
    b2 = np.array([np.sqrt(3) / 2, -0.5])

    def G(m: int, n: int) -> np.ndarray:
        return q * (m * b1 + n * b2)

    return [G(1, 0), G(-1, -1), G(0, 1)]


def _mode1_G_and_dirs(L_AA: float) -> tuple[np.ndarray, np.ndarray]:
    """Mode-1 reciprocal vector ``G`` (1/m) and in-plane direction ``A1`` (unit)."""
    G = _star_G_vectors(L_AA)[0]  # G(1, 0)
    a1 = np.array([1.0, 0.0])
    A1 = -a1 / np.linalg.norm(a1)
    return G, A1


def outofplane_basis_w(
    x: np.ndarray,
    y: np.ndarray,
    L_AA: float,
    *,
    C: np.ndarray | float | None = None,
    D: np.ndarray | float = 0.0,
    num_mode: int = 3,
) -> np.ndarray:
    """Out-of-plane height from the elastic-plate Fourier basis (Å).

    Matches ``Elastic_basis_Dan/basis_coeff.py`` / ``document.pdf``::

        w(r) = Σ_{k=1}^{num_mode} [ C_k sin(G_k·r) + D_k cos(G_k·r) ]

    with the same first-star ``G_k`` and metre-scaled ``r``.  Scalar ``C``/``D``
    broadcast to all modes (C₃-symmetric equal-coefficient field).
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    G_vectors = _star_G_vectors(L_AA)
    n = min(int(num_mode), len(G_vectors))

    if C is None:
        C_arr = np.zeros(n, dtype=float)
    else:
        C_arr = np.broadcast_to(np.asarray(C, dtype=float), (n,)).copy()
    D_arr = np.broadcast_to(np.asarray(D, dtype=float), (n,)).copy()

    w = np.zeros(len(x), dtype=float)
    for i in range(len(x)):
        r = np.array([x[i], y[i]]) / 1e10
        for k in range(n):
            dot = float(np.dot(G_vectors[k], r))
            w[i] += float(C_arr[k]) * np.sin(dot) + float(D_arr[k]) * np.cos(dot)
    return w


def outofplane_star_uz(
    x: np.ndarray,
    y: np.ndarray,
    L_AA: float,
    *,
    D: float = 0.0,
) -> np.ndarray:
    """C₃-symmetric OOP field ``w = D Σᵢ cos(Gᵢ·r)`` (Å); ``C_k = 0``.

    Convenience wrapper around :func:`outofplane_basis_w`.
    """
    return outofplane_basis_w(x, y, L_AA, C=0.0, D=float(D), num_mode=3)


def mode1_displacements(
    x: np.ndarray,
    y: np.ndarray,
    L_AA: float,
    *,
    A: float = 0.0,
    D: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct mode-1 elastic-plate displacements at ``(x, y)`` (Å).

    Matches the basis used by :func:`in_plane` / :func:`out_of_plane`:

    * in-plane (coefficient ``A``): ``u = A · A₁ · sin(G₁ · r)``
    * out-of-plane (coefficient ``D``): ``w = D · cos(G₁ · r)``

    For the full first-star out-of-plane field
    ``w = D Σᵢ cos(Gᵢ·r)``, use :func:`outofplane_star_uz` /
    :func:`apply_elastic_plate_corrugation` instead.

    Returns ``(ux, uy, uz)`` in Å, each shape ``(N,)``.
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    G, A1 = _mode1_G_and_dirs(L_AA)
    r_m = np.column_stack((x / 1e10, y / 1e10))
    phase = r_m @ G
    sin_p = np.sin(phase)
    cos_p = np.cos(phase)
    A = float(A)
    D = float(D)
    ux = A * A1[0] * sin_p
    uy = A * A1[1] * sin_p
    uz = D * cos_p
    return ux, uy, uz


def _split_layers(atoms, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean masks ``(bot, top)`` from ``mol-id`` or mean ``z``."""
    if atoms.has("mol-id"):
        mol = np.asarray(atoms.get_array("mol-id"))
        bot = mol == 1
        top = mol == 2
        if int(np.count_nonzero(top)) == 0 or int(np.count_nonzero(bot)) == 0:
            z_mean = float(np.mean(pos[:, 2]))
            bot = pos[:, 2] <= z_mean
            top = ~bot
    else:
        z_mean = float(np.mean(pos[:, 2]))
        bot = pos[:, 2] <= z_mean
        top = ~bot
    if int(np.count_nonzero(top)) < 1 or int(np.count_nonzero(bot)) < 1:
        raise ValueError("Need atoms in both layers to apply corrugation")
    return bot, top


def _local_seps(pos: np.ndarray, cell: np.ndarray, top, bot) -> np.ndarray:
    """Local top−bottom separation for each top atom (MIC in xy)."""
    from ase.geometry import find_mic

    top_idx = np.where(top)[0]
    bot_idx = np.where(bot)[0]
    local_sep = np.empty(len(top_idx), dtype=float)
    for i, it in enumerate(top_idx):
        dvecs = pos[bot_idx] - pos[it]
        dmic, _ = find_mic(dvecs, cell)
        j = int(np.argmin(np.linalg.norm(dmic[:, :2], axis=1)))
        local_sep[i] = float(pos[it, 2] - pos[bot_idx[j], 2])
    return local_sep


def _set_min_sep(pos: np.ndarray, cell: np.ndarray, top, bot, d0: float) -> None:
    """Rigidly shift layers so **minimum** local top−bottom sep equals ``d0`` (Å)."""
    local_sep = _local_seps(pos, cell, top, bot)
    shift = float(d0) - float(np.min(local_sep))
    top_idx = np.where(top)[0]
    bot_idx = np.where(bot)[0]
    pos[top_idx, 2] += 0.5 * shift
    pos[bot_idx, 2] -= 0.5 * shift


def apply_elastic_plate_corrugation(
    atoms,
    *,
    D: float = 0.0,
    d0: float = 3.39,
    opposite_layers: bool = True,
):
    """Apply first-star elastic-plate corrugation from ``basis_coeff.py``.

    Out-of-plane basis field (``Elastic_basis_Dan/basis_coeff.py``)::

        δw(r) = Σ_{k=1}^{3} [ C_k sin(G_k·r) + D_k cos(G_k·r) ]

    with ``C_k = 0``, ``D_k = D``.  Layers move antisymmetrically by
    ``±δw/2``, then are rigidly shifted so the **minimum** local interlayer
    separation equals ``d0`` (default 3.39 Å)::

        sep(r) = d0 + (δw(r) − min δw)

    For the equal-cos star, ``min δw = −1.5 D``, so
    ``sep = d0 + δw + 1.5 D`` and the top-layer proxy
    ``2(z − ⟨z⟩)`` recovers that separation field.
    """
    out = atoms.copy()
    pos = np.asarray(out.get_positions(wrap=False), dtype=float)
    cell = np.asarray(out.get_cell(), dtype=float)
    L_AA = float(np.linalg.norm(cell[0]))
    if not np.isfinite(L_AA) or L_AA <= 0.0:
        raise ValueError(f"Invalid L_AA={L_AA} from cell[0]")

    bot, top = _split_layers(out, pos)
    # basis_coeff.py: δw = Σ D cos(G_k·r)  (C_k = 0)
    dw_t = outofplane_basis_w(pos[top, 0], pos[top, 1], L_AA, C=0.0, D=float(D))
    if opposite_layers:
        dw_b = outofplane_basis_w(pos[bot, 0], pos[bot, 1], L_AA, C=0.0, D=float(D))
        pos[top, 2] += 0.5 * dw_t
        pos[bot, 2] -= 0.5 * dw_b
    else:
        pos[top, 2] += dw_t

    _set_min_sep(pos, cell, top, bot, d0)
    out.set_positions(pos)
    out.info["D_elastic"] = float(D)
    out.info["d0"] = float(d0)
    out.info["A_mode1"] = 0.0
    out.info["D_mode1"] = float(D)
    return out


def apply_mode1_corrugation(
    atoms,
    *,
    A: float = 0.0,
    D: float = 0.0,
    d0: float = 3.39,
    opposite_layers: bool = True,
):
    """Apply **single-mode** elastic-plate corrugation (mode 1 only).

    Prefer :func:`apply_elastic_plate_corrugation` for the standard first-star
    field ``w = D Σᵢ cos(Gᵢ·r)``.

    Parameters
    ----------
    atoms
        Flat (or already-built) bilayer structure.  Layers are split by ``mol-id``
        if present, otherwise by ``z`` relative to the mean.
    A, D
        Mode-1 in-plane (``A``) and out-of-plane (``D``) amplitudes in Å, as in
        :func:`top_layer_mode1_A_D`.
    d0
        Target **minimum** interlayer separation in Å after corrugation.
    opposite_layers
        If True (default), bottom layer gets ``−(ux,uy,uz)`` so the relative
        field is twice the single-layer amplitude (standard continuum TBLG).

    Returns
    -------
    ase.Atoms
        Copy of ``atoms`` with corrugated positions.
    """
    out = atoms.copy()
    pos = np.asarray(out.get_positions(wrap=False), dtype=float)
    cell = np.asarray(out.get_cell(), dtype=float)
    L_AA = float(np.linalg.norm(cell[0]))
    if not np.isfinite(L_AA) or L_AA <= 0.0:
        raise ValueError(f"Invalid L_AA={L_AA} from cell[0]")

    bot, top = _split_layers(out, pos)

    # Evaluate mode field on each layer's reference (x, y).
    ux_t, uy_t, uz_t = mode1_displacements(
        pos[top, 0], pos[top, 1], L_AA, A=A, D=D,
    )
    pos[top, 0] += ux_t
    pos[top, 1] += uy_t
    pos[top, 2] += uz_t

    if opposite_layers:
        ux_b, uy_b, uz_b = mode1_displacements(
            pos[bot, 0], pos[bot, 1], L_AA, A=A, D=D,
        )
        pos[bot, 0] -= ux_b
        pos[bot, 1] -= uy_b
        pos[bot, 2] -= uz_b

    _set_min_sep(pos, cell, top, bot, d0)

    out.set_positions(pos)
    out.info["A_mode1"] = float(A)
    out.info["D_mode1"] = float(D)
    out.info["d0"] = float(d0)
    return out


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

    z_mean = float(np.mean(pos0[:, 2]))
    top = pos0[:, 2] > z_mean
    if int(np.count_nonzero(top)) < 3:
        raise ValueError("Fewer than 3 top-layer atoms for elastic basis fit")

    mic_disp, _ = find_mic(pos1 - pos0, cell, pbc=[True, True, False])
    mic_disp = np.asarray(mic_disp, dtype=float)

    x = pos0[top, 0]
    y = pos0[top, 1]
    ux = mic_disp[top, 0]
    uy = mic_disp[top, 1]
    uz = mic_disp[top, 2]

    A_sin, B_cos = in_plane(x, y, ux, uy, L_AA, num_mode=num_mode)
    C_sin, D_cos = out_of_plane(x, y, uz, L_AA, num_mode=num_mode)
    return np.concatenate(
        (
            np.asarray(A_sin[:num_mode], dtype=float),
            np.asarray(B_cos[:num_mode], dtype=float),
            np.asarray(C_sin[:num_mode], dtype=float),
            np.asarray(D_cos[:num_mode], dtype=float),
        )
    )


def top_layer_mode1_A_D(
    initial,
    relaxed,
    *,
    num_mode: int = 3,
) -> tuple[float, float]:
    """Mode-1 in-plane ``A`` (``A1``) and out-of-plane ``D`` (``A10``) for the top layer (Å)."""
    coeffs = top_layer_elastic_coeffs(initial, relaxed, num_mode=num_mode)
    return float(coeffs[0]), float(coeffs[3 * num_mode])
