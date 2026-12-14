"""
Atom-centred symmetry-function (ACSF) descriptors for tight-binding hoppings.

For every neighbour pair (i, j) within a cutoff the descriptor combines

* a two-body block: Chebyshev polynomials of the bond length r_ij, and
* a three-body block: Chebyshev polynomials of the neighbouring bond lengths
  weighted by powers of the bond angle cosine, averaged over the environments
  of both i and j so that the descriptor (and hence the hopping) is symmetric
  under i <-> j.

:func:`get_acsf_sk_hopping_descriptors` additionally splits the descriptor into
Slater-Koster-like pp-pi and pp-sigma channels using the bond direction cosine
with the z axis.  The hopping model is linear in these descriptors (see
:func:`blg_model_builder.models.tb_models.get_acsf_hoppings_sk`).

The local-environment tight-binding (LETB, Fang & Kaxiras) descriptors live in the second
half of this module (:func:`get_disp`, :func:`letb_intralayer_descriptors_array`,
:func:`letb_interlayer_descriptors_array`, :func:`get_letb_hopping_descriptors`); the
Moon-Koshino model uses the bond vectors from :func:`get_disp` directly.

The heavy array math runs on the GPU through CuPy when it is available; neighbour
lists and index bookkeeping always run on the CPU with NumPy.
"""
import numpy as np
from ase import Atoms
from ase.neighborlist import NeighborList

# xp = cupy when a GPU is present, numpy otherwise.
cupyx = None
try:
    import cupy as xp
    import cupyx
    _GPU: bool = bool(xp.cuda.is_available())
except Exception:  # cupy missing or no usable CUDA device
    _GPU = False
if not _GPU:
    xp = np


# ── Internal helpers ─────────────────────────────────────────────────────────

def _chebyshev(x, M: int):
    """
    Evaluate Chebyshev polynomials T_1 … T_M at every point in *x*.

    Parameters
    ----------
    x : xp-array, shape (N,)
        Points in [-1, 1].
    M : int
        Number of polynomials.

    Returns
    -------
    T : xp-array, shape (N, M), on the same device as *x*.
    """
    if M < 1:
        raise ValueError("M must be ≥ 1")
    T = xp.empty((len(x), M), dtype=xp.float64)
    T[:, 0] = x
    if M > 1:
        T[:, 1] = 2.0 * x * x - 1.0
    for m in range(2, M):
        T[:, m] = 2.0 * x * T[:, m - 1] - T[:, m - 2]
    return T


def _add_triplet_contributions(
    three_body, p_v_cpu, q_v_cpu, s_v_cpu, pair_v, pair_r, cheb, W: int,
) -> None:
    """
    Accumulate angular (three-body) contributions for a batch of triplets
    into ``three_body`` in-place.

    The index arrays are built on the CPU and only transferred to the device
    here: computing them with CuPy (nonzero, boolean masks on broadcast views)
    can trigger CUDA_ERROR_ILLEGAL_ADDRESS at module teardown.

    Parameters
    ----------
    three_body : xp-array (n_pairs, M, W)
    p_v_cpu    : (n,) int64 — primary bond indices
    q_v_cpu    : (n,) int64 — secondary bond indices
    s_v_cpu    : (n,) float64 — sign (+1 or -1) applied to cos θ
    pair_v     : xp-array (n_pairs, 3) — bond vectors
    pair_r     : xp-array (n_pairs,) — bond lengths
    cheb       : xp-array (n_pairs, M) — envelope-scaled radial basis
    W          : int — number of angular powers
    """
    p_v = xp.asarray(p_v_cpu)
    q_v = xp.asarray(q_v_cpu)
    s_v = xp.asarray(s_v_cpu)

    cos_th = s_v * xp.einsum('nd,nd->n', pair_v[p_v], pair_v[q_v]) / (
        pair_r[p_v] * pair_r[q_v]
    )
    xp.clip(cos_th, -1.0, 1.0, out=cos_th)
    cos_pw = xp.empty((len(p_v), W), dtype=xp.float64)
    cos_pw[:, 0] = cos_th
    for w in range(1, W):
        cos_pw[:, w] = cos_pw[:, w - 1] * cos_th
    contrib = cheb[q_v][:, :, xp.newaxis] * cos_pw[:, xp.newaxis, :]  # (n, M, W)
    if _GPU:
        cupyx.scatter_add(three_body, p_v, contrib)
    else:
        np.add.at(three_body, p_v, contrib)


# ── Public API ───────────────────────────────────────────────────────────────

def get_acsf_hopping_descriptors(
    atoms: Atoms,
    *,
    M: int = 8,
    W: int = 3,
    r_cut: float = 6.0,
    r_inner_cut: float = 1.0,
    use_envelope: bool = True,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Compute two-body and three-body ACSF descriptors for every neighbour pair
    (i, j) within *r_cut* (half neighbour list: each unordered pair once).

    Parameters
    ----------
    atoms : ase.Atoms
        Structure to describe.
    M : int
        Number of Chebyshev radial basis functions (T_1 … T_M).
    W : int
        Number of angular exponents (cos^1 … cos^W).  Use ``W=0`` for a
        two-body-only descriptor (no three-body / angular block).
    r_cut : float
        Cutoff radius in Å.  Pairs with r_ij > r_cut are excluded.
    r_inner_cut : float
        Lower end (Å) of the interval [r_inner_cut, r_cut] that is mapped onto
        [-1, 1] for the Chebyshev polynomials.
    use_envelope : bool
        Multiply radial functions by the smooth cosine envelope
        f_c(r) = 0.5·(cos(π r / r_cut) + 1) so descriptors vanish at r_cut.

    Returns
    -------
    descriptors : ndarray, shape (n_pairs, M + M*W)
        Each row is the descriptor vector for pair (i, j).
        Columns 0…M-1 are the two-body block;
        columns M…M+M·W-1 are the three-body block (empty when ``W=0``).
    pair_indices : (i_array, j_array, v_array)
        ``i_array``, ``j_array``: centre and neighbour indices, shape (n_pairs,) each.
        ``v_array``: bond vectors (Å) row-aligned with ``descriptors``, following the
        ASE ``NeighborList`` convention (minimal image / wrap), shape (n_pairs, 3).
        Used with cell vectors to recover ``(di, dj)`` and match HDF5 tight-binding keys.

    ``descriptors`` and ``v_array`` are CuPy arrays when a GPU is in use; the
    index arrays are always NumPy.
    """
    if M < 1:
        raise ValueError("M must be ≥ 1")
    if W < 0:
        raise ValueError("W must be ≥ 0")

    n_desc = M + M * W

    N = len(atoms)
    pos = atoms.get_positions()
    cell = atoms.get_cell()

    # ── Neighbour list (CPU; ASE is NumPy-only) ─────────────────────────────
    nl = NeighborList(
        [r_cut / 2.0] * N,
        skin=0.0,
        self_interaction=False,
        bothways=False,  # half-list; caller adds H† when building Hamiltonian
    )
    nl.update(atoms)

    i_chunks, j_chunks, r_chunks, vec_chunks = [], [], [], []
    for i in range(N):
        indices, offsets = nl.get_neighbors(i)
        if len(indices) == 0:
            continue
        vecs = pos[indices] - pos[i] + offsets @ cell       # (n_nb, 3)
        rs = np.linalg.norm(vecs, axis=1)                   # (n_nb,)
        i_chunks.append(np.full(len(indices), i, dtype=np.int32))
        j_chunks.append(indices.astype(np.int32))
        r_chunks.append(rs)
        vec_chunks.append(vecs)

    if not i_chunks:
        empty_idx = np.array([], dtype=np.int32)
        empty_v = np.empty((0, 3), dtype=np.float64)
        return np.empty((0, n_desc)), (empty_idx, empty_idx, empty_v)

    # Integer index arrays stay on CPU (used for Hamiltonian scatter indexing)
    pair_i = np.concatenate(i_chunks)   # (n_pairs,) int32
    pair_j = np.concatenate(j_chunks)   # (n_pairs,) int32

    pair_r = xp.asarray(np.concatenate(r_chunks), dtype=xp.float64)    # (n_pairs,)
    pair_v = xp.asarray(np.concatenate(vec_chunks), dtype=xp.float64)  # (n_pairs, 3)
    n_pairs = len(pair_i)

    # ── Chebyshev radial basis ──────────────────────────────────────────────
    x_ij = (2.0 * pair_r - (r_inner_cut + r_cut)) / (r_cut - r_inner_cut)
    cheb = _chebyshev(x_ij, M)                              # (n_pairs, M)
    del x_ij

    if use_envelope:
        fc = 0.5 * (xp.cos(np.pi * pair_r / r_cut) + 1.0)
        cheb = cheb * fc[:, xp.newaxis]
        del fc

    two_body = cheb  # (n_pairs, M); cheb is reused for the three-body block

    if W == 0:
        del pair_r
        return two_body, (pair_i, pair_j, pair_v)

    # ── Three-body block (atom-by-atom loop) ────────────────────────────────
    # Peak memory is O((bonds/atom)² × M × W) rather than O(n_triplets × M × W),
    # which keeps large supercells tractable.
    #
    # For each atom a we form the cross-product of:
    #   Group A — primary bonds p where pair_i[p]==a (a is bond centre)
    #             vs. a's full environment (fwd: sign +1, rev: sign -1)
    #   Group B — primary bonds p where pair_j[p]==a (a is bond target)
    #             vs. a's full environment (fwd: sign -1, rev: sign +1)
    # and scatter-add the angular contributions into three_body[p].
    #
    # Exclude the primary partner *image* (same Cartesian endpoint), not the
    # partner atom index.  Index exclusion would drop other periodic images of j
    # that still lie inside r_cut, which is wrong for small periodic training
    # cells (N=4).

    three_body = xp.zeros((n_pairs, M, W), dtype=xp.float64)

    # CSR bond lookup, built on the CPU (see _add_triplet_contributions).
    order_center = np.argsort(pair_i, kind='stable').astype(np.int64)
    order_target = np.argsort(pair_j, kind='stable').astype(np.int64)
    cnt_c = np.bincount(pair_i, minlength=N).astype(np.int64)
    cnt_t = np.bincount(pair_j, minlength=N).astype(np.int64)
    off_c = np.empty(N, dtype=np.int64); off_c[0] = 0
    off_t = np.empty(N, dtype=np.int64); off_t[0] = 0
    if N > 1:
        np.cumsum(cnt_c[:-1], out=off_c[1:])
        np.cumsum(cnt_t[:-1], out=off_t[1:])

    # Bond vectors on CPU for image-aware k-leg exclusion.
    pair_v_cpu = pair_v.get() if hasattr(pair_v, "get") else pair_v
    pair_v_cpu = np.asarray(pair_v_cpu, dtype=np.float64)
    _same_image_tol2 = 1e-16  # Å²

    for a in range(N):
        n_pc = int(cnt_c[a])   # bonds where pair_i[q]==a
        n_pt = int(cnt_t[a])   # bonds where pair_j[q]==a
        n_env = n_pc + n_pt
        if n_env < 2:
            continue

        # Bond indices for atom a's environment
        c0 = int(off_c[a]); t0 = int(off_t[a])
        pc = order_center[c0 : c0 + n_pc]
        pt = order_target[t0 : t0 + n_pt]

        q_env = np.concatenate([pc, pt]).astype(np.int64)  # (n_env,)
        # Displacement from a to the other end of each env bond.
        k_pos = np.concatenate(
            [pair_v_cpu[pc], -pair_v_cpu[pt]], axis=0,
        )  # (n_env, 3)

        # ── Group A: p ∈ pc (pair_i[p]==a), primary direction = +pair_v[p] ─
        # sign: +1 for fwd secondaries (q∈pc), -1 for rev secondaries (q∈pt)
        if n_pc > 0:
            sign_A = np.concatenate([
                np.ones(n_pc, dtype=np.float64),
                -np.ones(n_pt, dtype=np.float64),
            ])
            j_pos = pair_v_cpu[pc]  # (n_pc, 3)
            d2 = np.sum((k_pos[np.newaxis, :, :] - j_pos[:, np.newaxis, :]) ** 2, axis=2)
            mask_A = d2 > _same_image_tol2
            idx_p, idx_q = np.nonzero(mask_A)
            if idx_p.size > 0:
                _add_triplet_contributions(
                    three_body,
                    pc[idx_p],
                    q_env[idx_q],
                    sign_A[idx_q],
                    pair_v, pair_r, cheb, W,
                )

        # ── Group B: p ∈ pt (pair_j[p]==a), primary direction = −pair_v[p] ─
        # sign: -1 for fwd secondaries (q∈pc), +1 for rev secondaries (q∈pt)
        if n_pt > 0:
            sign_B = np.concatenate([
                -np.ones(n_pc, dtype=np.float64),
                np.ones(n_pt, dtype=np.float64),
            ])
            j_pos = -pair_v_cpu[pt]  # (n_pt, 3)  a → i
            d2 = np.sum((k_pos[np.newaxis, :, :] - j_pos[:, np.newaxis, :]) ** 2, axis=2)
            mask_B = d2 > _same_image_tol2
            idx_p, idx_q = np.nonzero(mask_B)
            if idx_p.size > 0:
                _add_triplet_contributions(
                    three_body,
                    pt[idx_p],
                    q_env[idx_q],
                    sign_B[idx_q],
                    pair_v, pair_r, cheb, W,
                )

    del order_center, order_target, cnt_c, cnt_t, off_c, off_t
    del pair_r

    # The factor of 0.5 averages i's and j's environments (ensures t(i→j) = t(j→i)).
    three_body *= 0.5 * cheb[:, :, xp.newaxis]

    # ── Assemble ────────────────────────────────────────────────────────────
    descriptors = xp.concatenate(
        [two_body, three_body.reshape(n_pairs, M * W)], axis=1
    )
    del three_body
    return descriptors, (pair_i, pair_j, pair_v)


def get_acsf_sk_hopping_descriptors(
    atoms: Atoms,
    *,
    M: int = 8,
    W: int = 3,
    r_cut: float = 6.0,
    r_inner_cut: float = 1.0,
    use_envelope: bool = True,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    ACSF descriptors split into Slater-Koster pp-pi and pp-sigma channels.

    With ``n = z_ij / r_ij`` the direction cosine of bond (i, j) with the z axis,
    the Slater-Koster p_z–p_z hopping is ``V_ppπ (1 - n²) + V_ppσ n²``.  Each
    ACSF descriptor row ``d`` from :func:`get_acsf_hopping_descriptors` is
    therefore expanded to ``[d (1 - n²), d n²]`` so that a single linear model
    learns separate pp-pi and pp-sigma radial/angular dependences.

    Parameters
    ----------
    atoms, M, W, r_cut, r_inner_cut, use_envelope
        Same as :func:`get_acsf_hopping_descriptors`.

    Returns
    -------
    descriptors_sk : ndarray, shape (n_pairs, 2 * (M + M*W))
        ``[descriptors * (1 - n²), descriptors * n²]`` for each pair.
    pair_indices : (i_array, j_array, v_array)
        Same as :func:`get_acsf_hopping_descriptors`.
    """
    descriptors, (pair_i, pair_j, pair_v) = get_acsf_hopping_descriptors(
        atoms, M=M, W=W, r_cut=r_cut, r_inner_cut=r_inner_cut, use_envelope=use_envelope,
    )
    n = pair_v[:, 2] / xp.linalg.norm(pair_v, axis=1)   # direction cosine with ẑ
    n2 = n[:, xp.newaxis] ** 2
    descriptors_sk = xp.concatenate(
        [descriptors * (1.0 - n2), descriptors * n2], axis=1
    )
    return descriptors_sk, (pair_i, pair_j, pair_v)


# ── LETB descriptors (Fang & Kaxiras, Phys. Rev. B 93, 235153 (2016)) ────────
#
# Geometric descriptors for the LETB tight-binding hopping model of
# :mod:`blg_model_builder.models.tb_models`.  Intralayer hoppings are described by
# the first three neighbour shells of graphene (t01, t02, t03), interlayer
# hoppings by the distance and the two relative orientation angles of the
# nearest-neighbour environments.  All pair lists are *directed* (both i->j and
# j->i are present).  Atoms need a ``mol-id`` array (1 = bottom, 2 = top layer).

#: Neighbour shells of the intralayer model: windows of +-5 % around
#: ``a``, ``sqrt(3) a`` and ``2 a`` where ``a`` is the shortest bond of the cell.
LETB_SHELL_TOLERANCE = 0.05


def get_disp(atoms, cutoff=6.0, type="all"):
    """Directed neighbour pairs of ``atoms`` within ``cutoff`` Å.

    The cell is periodic in-plane only (``pbc = [True, True, False]``).

    Parameters
    ----------
    atoms : ase.Atoms
        Needs a ``mol-id`` array when ``type`` is not ``"all"``.
    cutoff : float
        Pair distance cutoff in Å.
    type : {"all", "interlayer", "intralayer"}
        Which pairs to keep.

    Returns
    -------
    disp : ndarray, shape (n_pairs, 3)
        ``di * a1 + dj * a2 + r_j - r_i``.
    i, j : ndarray of int
        Atom indices of each pair.
    di, dj : ndarray of int
        In-plane lattice-vector shifts of atom ``j``.
    """
    if type not in ("all", "interlayer", "intralayer"):
        raise ValueError(f"type must be 'all', 'interlayer' or 'intralayer', got {type!r}")
    from ase.neighborlist import neighbor_list

    periodic = atoms.copy()
    periodic.pbc = [True, True, False]
    i, j, disp, shifts = neighbor_list("ijDS", periodic, float(cutoff))
    di, dj = shifts[:, 0], shifts[:, 1]
    keep = disp[:, 0] ** 2 + disp[:, 1] ** 2 + disp[:, 2] ** 2 > 0.529 ** 2
    if type != "all":
        layer = np.asarray(atoms.get_array("mol-id"))
        same = layer[i] == layer[j]
        keep &= same if type == "intralayer" else ~same
    return disp[keep], i[keep], j[keep], di[keep], dj[keep]


def nnmat(lattice_vectors, atomic_basis):
    """Relative coordinates of the three nearest neighbours of every atom.

    Returns
    -------
    ndarray, shape (n_atoms, 3, 3)
        ``[atom, neighbour, xyz]`` displacement vectors (nearest first).
    """
    lattice_vectors = np.asarray(lattice_vectors)
    atomic_basis = np.asarray(atomic_basis)
    images = np.vstack([
        atomic_basis + lattice_vectors[0] * a + lattice_vectors[1] * b
        for a in (0, -1, 1) for b in (0, -1, 1)
    ])
    out = np.zeros((len(atomic_basis), 3, 3))
    for k in range(len(atomic_basis)):
        displacements = images - atomic_basis[k]
        order = np.argsort(np.linalg.norm(displacements, axis=1))
        out[k] = displacements[order[1:4]]
    return out


def triangle_height(a, base):
    """Height of the triangle spanned by the vectors ``a`` and ``base`` over ``base``."""
    area = np.abs(np.linalg.det(np.asarray([a, base, np.asarray([1, 1, 1])]))) / 2
    return 2 * area / np.linalg.norm(base)


def _pair_vectors(lattice_vectors, atomic_basis, di, dj, ai, aj):
    return (
        di[:, np.newaxis] * lattice_vectors[0] + dj[:, np.newaxis] * lattice_vectors[1]
        + atomic_basis[aj] - atomic_basis[ai]
    )


def t01_descriptors(lattice_vectors, atomic_basis, di, dj, ai, aj):
    """First-neighbour descriptor: the bond length ``a``."""
    lattice_vectors = np.asarray(lattice_vectors)
    atomic_basis = np.asarray(atomic_basis)
    r = _pair_vectors(lattice_vectors, atomic_basis, di, dj, ai, aj)
    return {"a": np.linalg.norm(r, axis=1)}


def t02_descriptors(lattice_vectors, atomic_basis, di, dj, ai, aj):
    """Second-neighbour descriptors ``h1``, ``h2`` (triangle heights) and ``b`` (length)."""
    lattice_vectors = np.asarray(lattice_vectors)
    atomic_basis = np.asarray(atomic_basis)
    r = _pair_vectors(lattice_vectors, atomic_basis, di, dj, ai, aj)
    b = np.linalg.norm(r, axis=1)
    h1, h2 = [], []
    mat = nnmat(lattice_vectors, atomic_basis)
    for k in range(len(r)):
        nn = mat[aj[k]] + r[k]
        ind = np.argsort(np.linalg.norm(nn, axis=1))
        h1.append(triangle_height(nn[ind[0]], r[k]))
        h2.append(triangle_height(nn[ind[1]], r[k]))
    return {"h1": h1, "h2": h2, "b": b}


def t03_descriptors(lattice_vectors, atomic_basis, di, dj, ai, aj):
    """Third-neighbour descriptors ``c`` (length), ``h`` (mean height), ``l`` (mean length)."""
    lattice_vectors = np.asarray(lattice_vectors)
    atomic_basis = np.asarray(atomic_basis)
    r = _pair_vectors(lattice_vectors, atomic_basis, di, dj, ai, aj)
    c = np.linalg.norm(r, axis=1)
    l_mean, h_mean = [], []
    mat = nnmat(lattice_vectors, atomic_basis)
    for k in range(len(r)):
        nn = mat[aj[k]] + r[k]
        nndist = np.linalg.norm(nn, axis=1)
        ind = np.argsort(nndist)
        b, d = nndist[ind[0]], nndist[ind[1]]
        h3 = triangle_height(nn[ind[0]], r[k])
        h4 = triangle_height(nn[ind[1]], r[k])

        nn = r[k] - mat[ai[k]]
        nndist = np.linalg.norm(nn, axis=1)
        ind = np.argsort(nndist)
        a, e = nndist[ind[0]], nndist[ind[1]]
        h1 = triangle_height(nn[ind[0]], r[k])
        h2 = triangle_height(nn[ind[1]], r[k])

        l_mean.append((a + b + d + e) / 4)
        h_mean.append((h1 + h2 + h3 + h4) / 4)
    return {"c": c, "h": h_mean, "l": l_mean}


def letb_intralayer_shells(distances):
    """Boolean masks ``(t01, t02, t03)`` selecting the 1st/2nd/3rd-neighbour shells."""
    distances = np.asarray(distances, dtype=float)
    d0 = float(np.min(distances))
    lo, hi = 1.0 - LETB_SHELL_TOLERANCE, 1.0 + LETB_SHELL_TOLERANCE
    return tuple(
        (distances >= lo * f * d0) & (distances <= hi * f * d0) for f in (1.0, np.sqrt(3.0), 2.0)
    )


def letb_intralayer_descriptors(atoms, cutoff=6.0):
    """Intralayer LETB descriptors of all pairs of ``atoms`` (shell-resolved).

    Returns
    -------
    (t01, t02, t03, distances), i, j, di, dj
        ``t0n`` are the descriptor dicts of the shell-``n`` pairs and
        ``distances`` the bond length of every intralayer pair; ``i, j, di, dj``
        index the pairs (see :func:`get_disp`).
    """
    disp, i, j, di, dj = get_disp(atoms, cutoff=cutoff, type="intralayer")
    distances = np.linalg.norm(disp, axis=1)
    ix1, ix2, ix3 = letb_intralayer_shells(distances)
    cell, pos = atoms.get_cell(), atoms.positions
    t01 = t01_descriptors(cell, pos, di[ix1], dj[ix1], i[ix1], j[ix1])
    t02 = t02_descriptors(cell, pos, di[ix2], dj[ix2], i[ix2], j[ix2])
    t03 = t03_descriptors(cell, pos, di[ix3], dj[ix3], i[ix3], j[ix3])
    return (t01, t02, t03, distances), i, j, di, dj


def letb_intralayer_descriptors_array(lattice_vectors, disp, atomic_basis, di, dj, i, j, nn_val):
    """Shell-``nn_val`` intralayer descriptors for a given list of intralayer pairs.

    Used for the DFT training data, whose pair list is fixed by the reference
    calculation.

    Returns
    -------
    descriptors : ndarray, shape (n_shell_pairs, n_features)
        ``nn_val = 1``: ``[a]``; ``2``: ``[h1, h2, b]``; ``3``: ``[c, h, l]``.
    ix : ndarray of bool, shape (n_pairs,)
        Which of the input pairs belong to the shell.
    """
    if nn_val not in (1, 2, 3):
        raise ValueError(f"nn_val must be 1, 2 or 3; got {nn_val!r}")
    lattice_vectors = np.asarray(lattice_vectors)
    atomic_basis = np.asarray(atomic_basis)
    ix = letb_intralayer_shells(np.linalg.norm(disp, axis=1))[nn_val - 1]
    args = (lattice_vectors, atomic_basis, di[ix], dj[ix], i[ix], j[ix])
    shell = (t01_descriptors, t02_descriptors, t03_descriptors)[nn_val - 1](*args)
    dsc = np.vstack([np.asarray(shell[key], dtype=float) for key in shell]).T
    return dsc, ix


def ix_to_orientation(lattice_vectors, atomic_basis, di, dj, ai, aj):
    """Relative orientation angles ``(theta_12, theta_21)`` of the two layers' NN environments.

    Definition of Fang & Kaxiras, Phys. Rev. B 93, 235153 (2016): ``theta_12`` is the
    orientation of the upper-layer and ``theta_21`` of the lower-layer
    nearest-neighbour environment relative to the bond.
    """
    lattice_vectors = np.asarray(lattice_vectors)
    atomic_basis = np.asarray(atomic_basis)
    displacement_vector = _pair_vectors(lattice_vectors, atomic_basis, di, dj, ai, aj)
    mat = nnmat(lattice_vectors, atomic_basis)
    theta_12, theta_21 = [], []
    for disp, inn, jnn in zip(displacement_vector, mat[ai], mat[aj]):
        # z-component of the 2-D cross product (np.cross on 2-vectors is removed in NumPy 2)
        theta_jnn = np.arctan2(jnn[:, 0] * disp[1] - jnn[:, 1] * disp[0], np.dot(jnn[:, :2], disp[:2]))
        theta_inn = np.arctan2(inn[:, 0] * disp[1] - inn[:, 1] * disp[0], np.dot(inn[:, :2], disp[:2]))
        theta_12.append(np.pi - theta_jnn[0])
        theta_21.append(theta_inn[0])
    return np.asarray(theta_12), np.asarray(theta_21)


def letb_interlayer_descriptors_array(lattice_vectors, disp, atomic_basis, di, dj, i, j):
    """Interlayer LETB descriptors ``[d, theta_12, theta_21]`` for a list of interlayer pairs."""
    out = np.zeros((len(i), 3))
    out[:, 0] = np.linalg.norm(disp, axis=1)
    out[:, 1], out[:, 2] = ix_to_orientation(lattice_vectors, atomic_basis, di, dj, i, j)
    return out


def get_letb_hopping_descriptors(atoms, cutoff=6.0):
    """Combined LETB descriptors (intralayer + interlayer) of an ``Atoms`` object.

    Pair order is all intralayer pairs followed by all interlayer pairs.  Pass the
    returned ``descriptors`` to :func:`blg_model_builder.models.tb_models.get_letb_hoppings`.

    Parameters
    ----------
    atoms : ase.Atoms
        Structure with a ``mol-id`` array for the layer index.
    cutoff : float
        Neighbour cutoff in Å.

    Returns
    -------
    descriptors : dict
        ``{"intra": (t01, t02, t03, distances), "inter": ndarray (n_inter, 3),
        "n_intra": int, "n_inter": int}`` where the ``inter`` columns are
        ``[d, theta_12, theta_21]``.  The data loader may add a boolean
        ``pair_mask`` to restrict the predictions to pairs with a reference hopping.
    (pair_i, pair_j, pair_v)
        Atom indices and bond vectors, in hopping evaluation order.
    """
    cell = np.asarray(atoms.get_cell(), dtype=float)
    pos = np.asarray(atoms.positions, dtype=float)

    intra_dsc, i_intra, j_intra, di_intra, dj_intra = letb_intralayer_descriptors(atoms, cutoff=cutoff)
    disp_intra = _pair_vectors(cell, pos, di_intra, dj_intra, i_intra, j_intra)

    disp_inter, i_inter, j_inter, di_inter, dj_inter = get_disp(atoms, cutoff=cutoff, type="interlayer")
    inter_arr = letb_interlayer_descriptors_array(cell, disp_inter, pos, di_inter, dj_inter, i_inter, j_inter)

    pair_i = np.concatenate([i_intra, i_inter]).astype(np.int64)
    pair_j = np.concatenate([j_intra, j_inter]).astype(np.int64)
    pair_v = np.vstack([disp_intra, disp_inter]).astype(float)
    descriptors = {
        "intra": intra_dsc,
        "inter": inter_arr,
        "n_intra": int(len(intra_dsc[3])),
        "n_inter": int(inter_arr.shape[0]),
    }
    return descriptors, (pair_i, pair_j, pair_v)