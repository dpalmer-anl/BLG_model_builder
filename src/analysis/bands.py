"""
Tight-binding band structures of relaxed TBLG with ``ACSF_hoppings_sk`` / ``MK`` / ``LETB`` ensembles.

For each energy model (``POD_energy`` or classical potential) in ``--models`` and twist angle ``--twist-angle``:

1. Locate the relaxed trajectories written by
   ``run_uq_propagation_relaxation.py`` under ``--trajectory-dir``
   (``<model>/T<T>/theta<θ>deg/*_sampleNNNN.traj``; ``T`` is the POD ensemble
   temperature, chosen as in the relaxation run).
2. Load the MCMC ensemble of the hopping model ``--tb-model`` (the Slater-Koster ACSF model,
   e.g. ``ACSF_hoppings_sk_M_9_W_6``, or the Moon-Koshino / local-environment models ``MK``,
   ``LETB``, ``LETB_interlayer``, ``LETB_intralayer_NN_val_<n>``) at ``--tb-temperature``
   and shuffle it with ``--seed``.
3. Pair each relaxed structure ``*_sampleNNNN.traj`` with hopping draw ``NNNN``.
4. Build the Bloch Hamiltonian at every k-point and diagonalize it (CuPy on a
   GPU when available, NumPy otherwise).
5. Save eigenvalues and k-path metadata to
   ``<output-dir>/<model>/T<T>/<tb-model>_tbT<T_tb>/theta<θ>deg/sampleNNNN.npz``.

Options::

    --mean-structure   MIC-average of the last frames of all trajectories,
                       evaluated with every hopping draw
    --mean-tb          mean hopping-parameter vector for every structure
    --k-mesh NX NY NZ  Gamma-centered mesh instead of the K–Γ–M–K path
    --arpes-ky-path    ARPES "cut V": kx = 0, ky = 1.5 → 1.7 Å⁻¹ (Cartesian);
                       saves eigenvalues within |E − E_F| ≤ 2 eV and ARPES
                       weights W^λ(p_z) = |∑_i c_i^λ exp(−i p_z z_i)|²
                       (output under bands/arpes_band_gap by default)
    --arpes-pz         out-of-plane photon momentum for W^λ (default 5.0 Å⁻¹)
    --save-eigenvectors  also store eigenvectors of the saved bands

When ``--temperature`` / ``--tb-temperature`` are omitted, the temperature
minimising ``miscalibration_area`` in ``--calibration-metrics-dir`` is used
(lowest temperature on disk if no calibration metrics exist).

Examples
--------
::

    python uncertainty_quantification/analysis/propagation/run_uq_propagation_bands.py \\
        --models 'POD_energy_POD_index*' --temperature 0.1 --twist-angle 9.43

    python uncertainty_quantification/analysis/propagation/run_uq_propagation_bands.py \\
        --models POD_energy_POD_index_15_8bb97b2162397248 \\
        --tb-model ACSF_hoppings_sk_M_9_W_6 --twist-angle 2.88 --arpes-ky-path

    python uncertainty_quantification/analysis/propagation/run_uq_propagation_bands.py \\
        --models 'POD_energy_POD_index*' --tb-model LETB --twist-angle 9.43
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys
from typing import List, Optional, Tuple

import numpy as np
from ase.geometry import find_mic
from ase.io import read as ase_read

from blg_model_builder.analysis.ensemble_io import (
    DEFAULT_CALIBRATION_METRICS_DIR,
    expand_model_patterns,
    load_ensemble_pickle,
    resolve_ensemble_pickle,
)
from blg_model_builder.analysis.model_runtime import (
    DEFAULT_ENSEMBLE_SHUFFLE_SEED,
    shuffle_ensemble as _shuffle_ensemble,
)
from blg_model_builder.analysis.relaxation import (
    DEFAULT_OUTPUT_DIR as DEFAULT_TRAJECTORY_DIR,
    _ensure_mol_id_from_z,
    relaxation_output_dir,
)
from blg_model_builder.cli.hyperparams import add_hyperparam_args
from blg_model_builder.cli.model_names import (
    add_energy_models_arg,
    add_tb_model_arg,
    collect_workflow_hyperparams,
)
from blg_model_builder.models.registry import canonical_name, is_hopping_model
from blg_model_builder.models.tb_descriptors import get_acsf_sk_hopping_descriptors
from blg_model_builder.models.tb_models import (
    create_tb_model,
    get_acsf_hoppings_sk,
    get_recip_cell,
    k_path,
    k_uniform_mesh,
)

# xp = CuPy when a GPU is present, NumPy otherwise.  _scatter_add / _to_cpu
# hide the differences between the two libraries.
try:
    import cupy as xp
    import cupyx
    _GPU: bool = bool(xp.cuda.is_available())
except Exception:
    _GPU = False
if not _GPU:
    xp = np


def _scatter_add(target, idx, src) -> None:
    """``target[idx] += src`` with repeated indices accumulated."""
    if not _GPU:
        np.add.at(target, idx, src)
    elif target.dtype.kind == "c":
        # cupyx.scatter_add only supports real dtypes; add real / imag views separately.
        cupyx.scatter_add(target.real, idx, src.real)
        cupyx.scatter_add(target.imag, idx, src.imag)
    else:
        cupyx.scatter_add(target, idx, src)


def _to_cpu(arr) -> np.ndarray:
    return np.asarray(arr.get() if _GPU else arr, dtype=np.float64)


def _to_cpu_complex(arr) -> np.ndarray:
    return np.asarray(arr.get() if _GPU else arr)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_TB_MODEL = "ACSF_hoppings_sk_M_9_W_6"
DEFAULT_TB_RCUT: float = 6.0
DEFAULT_TWIST_ANGLE: float = 9.43
DEFAULT_NK: int = 60
DEFAULT_N_BANDS_EACH_SIDE: int = 25
DEFAULT_OUTPUT_DIR = "bands/propagation"
DEFAULT_ARPES_OUTPUT_DIR = "bands/arpes_band_gap"
# Graphene primitive lattice constant used to place Cartesian K / K′.
DEFAULT_ARPES_A_GRAPHENE = 2.46  # Å
DEFAULT_ARPES_KY_NPTS = 50
DEFAULT_ARPES_ENERGY_WINDOW_EV = 2.0
# "Cut V" of Li et al., Nat. Mater. 23, 1070 (2024): kx = 0 with ky through the
# midpoint of the two layers' Dirac points.  In the relaxed (m,n)=(11,12)
# supercell the moiré vector a1 lies along +x, which rotates the layers to
# -31.437° / -28.563° and places their K corners at 88.563° / 91.437°.  The
# +ky axis therefore bisects Kt and Kb, and kx = 0 is the cut that shows the
# p1 / p2 remote-band splitting.
#
# Do NOT centre this cut on mid(K, K′) of the *ideal* unrotated graphene frame:
# mid(K, K′) is a moiré reciprocal lattice vector of this supercell, i.e. it
# folds onto moiré Γ, not onto a Dirac point.
DEFAULT_ARPES_KY_MIN = 1.5
DEFAULT_ARPES_KY_MAX = 1.7
# Out-of-plane photoelectron momentum k⊥ (Å⁻¹) used for ARPES weights
# W^λ(p_z)=|∑_i c_i^λ exp(−i p_z z_i)|².  hν≈95 eV → 5.0 Å⁻¹
# (Li et al., Nat. Mater. 23, 1070 (2024)).
DEFAULT_ARPES_PZ = 5.0

# k-path nodes in reduced coordinates of the hexagonal cell
# a1 = [a, 0, 0], a2 = [a/2, a√3/2, 0].
_K_NODE = [1 / 3, 2 / 3, 0.0]
_KPRIME_NODE = [2 / 3, 1 / 3, 0.0]
_M_NODE = [1 / 2, 0.0, 0.0]
_GAMMA_NODE = [0.0, 0.0, 0.0]
_SYM_PTS = [_K_NODE, _GAMMA_NODE, _M_NODE, _K_NODE]
_SYM_LABELS = ["K", "\u0393", "M", "K"]


# ---------------------------------------------------------------------------
# TB model name / ensemble
# ---------------------------------------------------------------------------

_TB_NAME_RE = re.compile(r"(?i)acsf[_\-]hoppings[_\-]sk[_\-]m[_\-](\d+)[_\-]w[_\-](\d+)")


def _parse_tb_model_name(name: str) -> Tuple[Optional[int], Optional[int], str]:
    """Parse a hopping-model name and return ``(M, W, canonical_name)``.

    ``ACSF_hoppings_sk_M_<M>_W_<W>`` (case-insensitive, ``-`` accepted) gives
    ``(M, W, "ACSF_hoppings_sk_M_<M>_W_<W>")``.  The ``MK`` / ``LETB`` models
    (``MK``, ``LETB``, ``LETB_interlayer``, ``LETB_intralayer_NN_val_<n>`` and their legacy
    aliases) have no ``M`` / ``W``: they give ``(None, None, canonical_name)``.
    """
    m = _TB_NAME_RE.search(name)
    if m is not None:
        M, W = int(m.group(1)), int(m.group(2))
        return M, W, f"ACSF_hoppings_sk_M_{M}_W_{W}"
    if not name.lower().startswith(("acsf", "pod")) and is_hopping_model(name):
        return None, None, canonical_name(name)  # MK / LETB*
    raise ValueError(
        f"Cannot parse TB model name {name!r}; expected ACSF_hoppings_sk_M_<M>_W_<W> "
        "(e.g. ACSF_hoppings_sk_M_9_W_6), MK, LETB, LETB_interlayer or "
        "LETB_intralayer_NN_val_<1|2|3>."
    )


def _resolve_tb_ensemble(
    tb_model_name: str,
    ensemble_dir: str,
    temperature: Optional[float],
    *,
    calibration_metrics_dir: str,
    calibration_technique: str = "mcmc",
    calibration_target: str = "hopping",
) -> Tuple[str, float]:
    """Hopping ensemble pickle path and the temperature used.

    :func:`resolve_ensemble_pickle` for the canonical TB model name; with
    ``temperature=None`` the temperature minimising ``miscalibration_area``
    is selected.
    """
    _, _, canonical = _parse_tb_model_name(tb_model_name)
    return resolve_ensemble_pickle(
        canonical,
        ensemble_dir,
        temperature,
        calibration_metrics_dir=calibration_metrics_dir,
        calibration_technique=calibration_technique,
        calibration_target=calibration_target,
    )


# ---------------------------------------------------------------------------
# Relaxed structures
# ---------------------------------------------------------------------------

_SAMPLE_INDEX_RE = re.compile(r"_sample(\d+)\.traj$", re.IGNORECASE)


def _discover_traj_files(traj_dir: str, model_name: str, t_label: str, theta: float) -> List[str]:
    """Sorted successful (non-``_FAIL``) relaxation trajectories of one (model, T, θ)."""
    search_dir = relaxation_output_dir(traj_dir, model_name, t_label, theta)
    files = sorted(glob.glob(os.path.join(search_dir, "*_sample*.traj")))
    return [f for f in files if "_FAIL" not in os.path.basename(f)]


def _sample_index_from_traj(path: str) -> int:
    """Parse ``NNNN`` from ``…_sampleNNNN.traj`` (relaxation ensemble index)."""
    name = os.path.basename(path)
    m = _SAMPLE_INDEX_RE.search(name)
    if m is None:
        raise ValueError(f"cannot parse sample index from traj name: {name}")
    return int(m.group(1))


def _mean_relaxed_structure(traj_files: List[str]):
    """Mean last-frame geometry: MIC average of positions relative to the first sample."""
    if not traj_files:
        raise ValueError("no trajectory files for mean structure")
    atoms0 = ase_read(traj_files[0], index=-1)
    cell = np.asarray(atoms0.get_cell(), dtype=float)
    pos0 = np.asarray(atoms0.get_positions(), dtype=float)
    acc = np.zeros_like(pos0)
    n = 0
    for path in traj_files:
        pos = np.asarray(ase_read(path, index=-1).get_positions(), dtype=float)
        if pos.shape != pos0.shape:
            print(
                f"  warning: skip {os.path.basename(path)} in mean structure "
                f"(natoms {pos.shape[0]} != {pos0.shape[0]})",
                file=sys.stderr,
                flush=True,
            )
            continue
        mic, _ = find_mic(pos - pos0, cell, pbc=True)
        acc += pos0 + np.asarray(mic, dtype=float)
        n += 1
    if n == 0:
        raise ValueError("no compatible trajectories for mean structure")
    out = atoms0.copy()
    out.calc = None
    out.set_positions(acc / float(n))
    return out


# ---------------------------------------------------------------------------
# k-points
# ---------------------------------------------------------------------------


def graphene_K_Kprime_cart(a: float = DEFAULT_ARPES_A_GRAPHENE) -> Tuple[np.ndarray, np.ndarray]:
    """Cartesian graphene K=[1/3,2/3,0] and K′=[2/3,1/3,0] in Å⁻¹."""
    cell = np.array(
        [[a, 0.0, 0.0], [a / 2.0, a * np.sqrt(3.0) / 2.0, 0.0], [0.0, 0.0, 20.0]],
        dtype=float,
    )
    recip = get_recip_cell(cell.T)
    return np.asarray(_K_NODE, dtype=float) @ recip, np.asarray(_KPRIME_NODE, dtype=float) @ recip


def _ky_line_path_cart(
    ky_min: float,
    ky_max: float,
    n_pts: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    ARPES "cut V": line segment along *k_y* at ``k_x = k_z = 0`` (Cartesian Å⁻¹).

    This is the cut used by Li et al., Nat. Mater. 23, 1070 (2024) to resolve
    the p1 / p2 remote bands: it runs along the bisector of the two layers'
    Dirac points Kt and Kb, where the cones are degenerate and interlayer
    hybridisation splits them.  Returns ``(kvec_cart, k_dist, k_node)``.
    """
    ky = np.linspace(float(ky_min), float(ky_max), int(n_pts), dtype=float)
    kvec_cart = np.zeros((int(n_pts), 3), dtype=float)
    kvec_cart[:, 1] = ky
    k_dist = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(ky)))])
    k_node = np.array([0.0, float(k_dist[-1])], dtype=float)
    return kvec_cart, k_dist, k_node


class _KPoints:
    """k-points of one run: reduced (path / mesh) or Cartesian (ARPES cut)."""

    def __init__(self, args) -> None:
        self.kvec_red: Optional[np.ndarray] = None
        self.kvec_cart: Optional[np.ndarray] = None
        self.arpes_probe: Optional[np.ndarray] = None
        self.sym_labels: List[str] = []
        if args.arpes_ky_path:
            self.kvec_cart, self.k_dist, self.k_node = _ky_line_path_cart(
                DEFAULT_ARPES_KY_MIN, DEFAULT_ARPES_KY_MAX, DEFAULT_ARPES_KY_NPTS,
            )
            # Gap probe: midpoint of the cut, i.e. ky = 1.6 Å⁻¹ at kx = 0.
            self.arpes_probe = self.kvec_cart[len(self.kvec_cart) // 2].copy()
            self.sym_labels = [
                rf"$k_y$={DEFAULT_ARPES_KY_MIN:g}",
                rf"$k_y$={DEFAULT_ARPES_KY_MAX:g}",
            ]
            print(
                f"\nARPES cut V: kx=0, ky={DEFAULT_ARPES_KY_MIN:g}→"
                f"{DEFAULT_ARPES_KY_MAX:g} Å⁻¹, n={DEFAULT_ARPES_KY_NPTS} "
                "(bisector of Kt and Kb)\n"
                f"  gap probe = ({self.arpes_probe[0]:.6f}, "
                f"{self.arpes_probe[1]:.6f}, {self.arpes_probe[2]:.6f}) Å⁻¹\n"
                f"  energy window: |E − E_F| ≤ {args.energy_window_ev:g} eV; "
                f"saving W^λ(p_z) at p_z={float(args.arpes_pz):g} Å⁻¹"
                + (" (+ evecs)" if args.save_eigenvectors else " (no evecs)"),
                flush=True,
            )
        elif args.k_mesh is not None:
            self.kvec_red = k_uniform_mesh(args.k_mesh)
            self.k_dist = np.zeros(len(self.kvec_red), dtype=float)
            self.k_node = np.zeros(0, dtype=float)
            nx, ny, nz = args.k_mesh
            print(
                f"\nk-mesh: {nx}×{ny}×{nz} Gamma-centered  ({len(self.kvec_red)} k-points)",
                flush=True,
            )
        else:
            self.kvec_red, self.k_dist, self.k_node = k_path(_SYM_PTS, args.n_kpts)
            self.sym_labels = list(_SYM_LABELS)
            print(
                f"\nk-path: K → Γ → M → K  "
                f"({args.n_kpts} pts/segment → {len(self.kvec_red)} total k-points)",
                flush=True,
            )

    @property
    def is_cartesian(self) -> bool:
        return self.kvec_cart is not None

    def __len__(self) -> int:
        return len(self.kvec_cart if self.is_cartesian else self.kvec_red)

    def cartesian_for(self, atoms) -> np.ndarray:
        """Cartesian k-points (Å⁻¹) for the cell of ``atoms``."""
        if self.is_cartesian:
            return self.kvec_cart
        recip = get_recip_cell(np.array(atoms.get_cell(), dtype=float).T)
        return self.kvec_red @ recip


# ---------------------------------------------------------------------------
# Band structure
# ---------------------------------------------------------------------------


def _pad_band_results(
    evals_list: List[np.ndarray],
    evecs_list: Optional[List[np.ndarray]],
    band_indices_list: List[np.ndarray],
    weights_list: Optional[List[np.ndarray]] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Pad per-k-point band selections to a common width (NaN / -1 fill)."""
    n_kpts = len(evals_list)
    n_per_k = np.array([len(e) for e in evals_list], dtype=np.int64)
    max_nb = int(np.max(n_per_k)) if n_kpts else 0
    evals = np.full((n_kpts, max_nb), np.nan, dtype=float)
    band_indices = np.full((n_kpts, max_nb), -1, dtype=np.int64)
    evecs = None
    if evecs_list is not None:
        n_atoms = evecs_list[0].shape[0] if evecs_list else 0
        evecs = np.full((n_kpts, n_atoms, max_nb), np.nan, dtype=np.complex128)
    arpes_weights = None
    if weights_list is not None:
        arpes_weights = np.full((n_kpts, max_nb), np.nan, dtype=np.float64)
    for ik, (e_row, idx_row) in enumerate(zip(evals_list, band_indices_list)):
        n = len(e_row)
        if n == 0:
            continue
        evals[ik, :n] = e_row
        band_indices[ik, :n] = idx_row
        if evecs is not None:
            evecs[ik, :, :n] = evecs_list[ik]
        if arpes_weights is not None:
            arpes_weights[ik, :n] = weights_list[ik]
    return evals, evecs, band_indices, n_per_k, arpes_weights


def _build_bands(
    atoms,
    params: np.ndarray,
    kvec_cart: np.ndarray,
    M: int,
    W: int,
    r_cut: float,
    *,
    extra_hp: Optional[dict] = None,
    return_evecs: bool = False,
    return_arpes_weights: bool = False,
    arpes_pz: float = DEFAULT_ARPES_PZ,
    n_keep: int = DEFAULT_N_BANDS_EACH_SIDE,
    energy_window_ev: Optional[float] = None,
    tb_model: Optional[str] = None,
) -> Tuple:
    """Band structure of a tight-binding hopping model on ``atoms``.

    For ``ACSF_hoppings_sk`` the Hamiltonian is built from a half neighbour list
    (each bond stored once), so the Bloch matrix is symmetrized as ``H_k + H_k†``
    (no factor ½) before diagonalization.  The ``MK`` / ``LETB*`` models
    (``tb_model`` given and not ACSF) list every bond in both directions and use
    ``(H_k + H_k†) / 2``.

    By default the ``n_keep`` bands on each side of the Fermi level are kept.
    With ``energy_window_ev`` all bands within ``|E − E_F| ≤ energy_window_ev``
    are kept instead (padded to a common width) and eigenvectors are returned
    unless ARPES weights are requested.  With ``return_arpes_weights`` the
    eigenvectors are only used to form ``W^λ(p_z) = |∑_i c_i^λ exp(−i p_z z_i)|²``.

    Parameters
    ----------
    atoms : ase.Atoms
        Relaxed TBLG structure.
    params : np.ndarray, shape (n_features,)
        Hopping-model weights of one ensemble sample.
    kvec_cart : np.ndarray, shape (n_kpts, 3)
        k-points in Cartesian coordinates (Å⁻¹, including the 2π factor).
    M, W : int or None
        ACSF basis hyperparameters (must match the ensemble); unused for ``MK`` / ``LETB*``.
    r_cut : float
        Real-space hopping cutoff in Å.
    tb_model : str, optional
        Canonical name of an ``MK`` / ``LETB*`` model (see :func:`_parse_tb_model_name`);
        ``None`` (default) selects ``ACSF_hoppings_sk`` with ``M`` / ``W``.
    extra_hp : dict, optional
        Only ``use_envelope`` is used (forwarded to the descriptors).

    Returns
    -------
    evals : np.ndarray, shape (n_kpts, n_bands)
        Eigenvalues in eV relative to the Fermi level (midpoint between bands
        ``nocc-1`` and ``nocc`` at the first k-point, ``nocc = N // 2``).
    fermi_level : float
        Fermi energy (eV) that was subtracted.
    evecs : np.ndarray or None
        Eigenvectors of the saved bands, if requested.
    band_lo, band_hi : int
        Band index window used when not in energy-window mode.
    band_indices, n_bands_per_k : np.ndarray or None
        Per-k band indices / counts in energy-window mode.
    arpes_weights : np.ndarray or None
        ``W^λ(p_z)`` aligned with ``evals`` when ``return_arpes_weights``.
    """
    directed = False
    if tb_model is not None and not str(tb_model).startswith("ACSF_hoppings_sk"):
        _ensure_mol_id_from_z(atoms)  # LETB needs the layer index
        tb = create_tb_model(tb_model)
        hoppings, pair_i, pair_j, pair_v = tb.hopping_pairs(atoms, params, r_cut=r_cut)
        hoppings = np.asarray(hoppings.get() if hasattr(hoppings, "get") else hoppings, dtype=float)
        directed = bool(tb.directed_pairs)
    else:
        desc_kw = {}
        if extra_hp and "use_envelope" in extra_hp:
            desc_kw["use_envelope"] = extra_hp["use_envelope"]

        descriptors, (pair_i, pair_j, pair_v) = get_acsf_sk_hopping_descriptors(
            atoms, M=M, W=W, r_cut=r_cut, **desc_kw,
        )
        hoppings = get_acsf_hoppings_sk(descriptors, params)

    N = len(atoms)
    nocc = N // 2
    band_lo = max(nocc - int(n_keep), 0)
    band_hi = min(nocc + int(n_keep), N)
    use_energy_window = energy_window_ev is not None and float(energy_window_ev) > 0.0
    if use_energy_window and not return_arpes_weights:
        return_evecs = True
    need_evecs = bool(return_evecs or return_arpes_weights)

    z_phase = None
    if return_arpes_weights:
        z = np.asarray(atoms.get_positions(), dtype=np.float64)[:, 2]
        z_phase = np.exp(-1j * float(arpes_pz) * z)

    pair_v_xp = xp.asarray(pair_v, dtype=xp.float64)
    hoppings_xp = xp.asarray(hoppings, dtype=xp.float64)
    # Flat index into H.ravel() for the N×N scatter (works for numpy.add.at and cupyx).
    lin_idx = xp.asarray(pair_i) * N + xp.asarray(pair_j)

    evals_list: List[np.ndarray] = []
    evecs_list: List[np.ndarray] = []
    weights_list: List[np.ndarray] = []
    band_indices_list: List[np.ndarray] = []
    fermi_level = 0.0
    for ik, k_cart in enumerate(xp.asarray(kvec_cart, dtype=xp.float64)):
        hop_vals = (hoppings_xp * xp.exp(1j * (pair_v_xp @ k_cart))).astype(xp.complex128)
        H = xp.zeros(N * N, dtype=np.complex128)
        _scatter_add(H, lin_idx, hop_vals)
        H = H.reshape(N, N)
        H = H + H.conj().T
        if directed:
            H = 0.5 * H

        if need_evecs:
            w, v = xp.linalg.eigh(H)
        else:
            w, v = xp.linalg.eigh(H)[0], None
        w_cpu = _to_cpu(w)
        if ik == 0:
            fermi_level = float((w_cpu[nocc] + w_cpu[nocc - 1]) / 2.0)

        if use_energy_window:
            idx = np.where(np.abs(w_cpu - fermi_level) <= float(energy_window_ev))[0]
            band_indices_list.append(np.asarray(idx, dtype=np.int64))
        else:
            idx = slice(band_lo, band_hi)
        evals_list.append(w_cpu[idx] - fermi_level)
        if need_evecs:
            v_sel = _to_cpu_complex(v[:, idx])
            if return_evecs:
                evecs_list.append(v_sel)
            if return_arpes_weights:
                amp = z_phase @ v_sel
                weights_list.append(np.maximum(np.real(amp * np.conjugate(amp)), 0.0))
            del v_sel, v

    if use_energy_window:
        evals, evecs, band_indices, n_bands_per_k, arpes_weights = _pad_band_results(
            evals_list,
            evecs_list if return_evecs else None,
            band_indices_list,
            weights_list if return_arpes_weights else None,
        )
        return (
            evals, fermi_level, evecs, band_lo, band_hi,
            band_indices, n_bands_per_k, arpes_weights,
        )

    evals = np.array(evals_list)
    evecs = np.stack(evecs_list, axis=0) if return_evecs else None
    arpes_weights = np.stack(weights_list, axis=0) if return_arpes_weights else None
    return evals, fermi_level, evecs, band_lo, band_hi, None, None, arpes_weights


# ---------------------------------------------------------------------------
# Output files
# ---------------------------------------------------------------------------


def _bands_output_path(output_dir: str, sample_index: int) -> str:
    # The directory already encodes model / T / TB model / θ.
    return os.path.join(output_dir, f"sample{sample_index:04d}.npz")


def _existing_bands_npz(output_dir: str, sample_index: int) -> Optional[str]:
    """Existing output for ``sample_index`` (``sampleNNNN.npz`` or ``*_sampleNNNN.npz``), else None."""
    short = _bands_output_path(output_dir, sample_index)
    if os.path.isfile(short):
        return short
    long_names = sorted(glob.glob(os.path.join(output_dir, f"*_sample{sample_index:04d}.npz")))
    return long_names[0] if long_names else None


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "TBLG band-structure UQ propagation: pair pre-relaxed structures "
            "with ACSF_hoppings_sk MCMC ensemble samples and diagonalize the "
            "tight-binding Hamiltonian."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # --- Relaxation ensemble (as in run_uq_propagation_relaxation.py) ---
    add_energy_models_arg(p)
    p.add_argument("--ensemble-dir", default="ensembles")
    p.add_argument(
        "--temperature",
        type=float,
        default=None,
        help=(
            "POD ensemble temperature weight T (nearest match) used when the "
            "relaxation trajectories were produced.  Default: auto-select "
            "(minimises miscalibration_area)."
        ),
    )
    p.add_argument(
        "--calibration-metrics-dir",
        default=DEFAULT_CALIBRATION_METRICS_DIR,
        help="Directory with calibration_*.npz from plot_calibration_metrics.py --calculate.",
    )
    p.add_argument(
        "--calibration-target",
        default="energy",
        help="Calibration target key for the POD ensemble (default: energy).",
    )
    p.add_argument(
        "--calibration-technique",
        default="mcmc",
        help="Calibration technique key (default: mcmc).",
    )

    # --- TB model ---
    add_tb_model_arg(p, default=DEFAULT_TB_MODEL)
    p.add_argument(
        "--tb-temperature",
        type=float,
        default=None,
        help=(
            "Hopping ensemble temperature weight T (nearest match).  "
            "Default: auto-select (minimises miscalibration_area for the TB "
            "model); falls back to lowest T on disk if no calibration metrics "
            "are available."
        ),
    )
    p.add_argument(
        "--tb-calibration-target",
        default="hopping",
        help="Calibration target key for the hopping ensemble (default: hopping).",
    )
    p.add_argument(
        "--tb-rcut",
        type=float,
        default=DEFAULT_TB_RCUT,
        help=f"ACSF real-space hopping cutoff in Å (default: {DEFAULT_TB_RCUT}).",
    )

    # --- Geometry and I/O ---
    p.add_argument(
        "--twist-angle",
        type=float,
        default=DEFAULT_TWIST_ANGLE,
        help=f"Twist angle in degrees (default: {DEFAULT_TWIST_ANGLE}).",
    )
    p.add_argument(
        "--trajectory-dir",
        default=DEFAULT_TRAJECTORY_DIR,
        help=(
            f"Root directory of relaxed trajectories (default: {DEFAULT_TRAJECTORY_DIR!r}).  "
            "Must match --output-dir used in run_uq_propagation_relaxation.py."
        ),
    )
    p.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for band-structure .npz output (default: {DEFAULT_OUTPUT_DIR!r}).",
    )

    # --- Band-structure settings ---
    p.add_argument(
        "--n-kpts",
        type=int,
        default=DEFAULT_NK,
        help=f"k-points per high-symmetry segment (default: {DEFAULT_NK}).",
    )
    p.add_argument(
        "--k-mesh",
        type=int,
        nargs=3,
        metavar=("NX", "NY", "NZ"),
        default=None,
        help="Gamma-centered k-mesh (replaces the K–Γ–M–K path). Example: 10 10 1.",
    )
    p.add_argument(
        "--arpes-ky-path",
        action="store_true",
        help=(
            "ARPES comparison cut ('cut V'): kx=0, ky="
            f"{DEFAULT_ARPES_KY_MIN:g}→{DEFAULT_ARPES_KY_MAX:g} Å⁻¹ with "
            f"{DEFAULT_ARPES_KY_NPTS} points, i.e. along the bisector of the "
            "two layers' Dirac points. Saves eigenvalues and ARPES weights "
            "W^λ(p_z)=|∑_i c_i^λ exp(−i p_z z_i)|² within --energy-window-ev "
            "of E_F (full eigenvectors are not saved)."
        ),
    )
    p.add_argument(
        "--arpes-pz",
        type=float,
        default=DEFAULT_ARPES_PZ,
        help=(
            "Out-of-plane photoelectron momentum k⊥ (Å⁻¹) used to form "
            f"ARPES weights when --arpes-ky-path is set (default "
            f"{DEFAULT_ARPES_PZ:g}; hν≈95 eV)."
        ),
    )
    p.add_argument(
        "--energy-window-ev",
        type=float,
        default=None,
        help=(
            "When set, save all bands with |E − E_F| ≤ this value (eV). "
            f"Default {DEFAULT_ARPES_ENERGY_WINDOW_EV} for --arpes-ky-path "
            "(with ARPES weights W^λ; eigenvectors only if --save-eigenvectors)."
        ),
    )
    p.add_argument(
        "--mean-structure",
        action="store_true",
        help=(
            "Use the MIC-average of last frames over all discovered .traj files "
            "instead of pairing each sample to its own structure."
        ),
    )
    p.add_argument(
        "--mean-tb",
        action="store_true",
        help="Use the mean hopping-parameter vector of the TB ensemble for every sample.",
    )
    p.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help=(
            "Process at most this many traj↔TB pairs (sorted by sample index). "
            "Only samples with an existing relaxation .traj are eligible."
        ),
    )
    p.add_argument(
        "--save-eigenvectors",
        action="store_true",
        help=(
            "Save eigenvectors for the same Fermi-window bands as eigenvalues "
            "(n_keep on each side of E_F)."
        ),
    )
    p.add_argument(
        "--compressed",
        action="store_true",
        help="Write np.savez_compressed instead of np.savez.",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_ENSEMBLE_SHUFFLE_SEED,
        help=(
            "RNG seed for hopping ensemble shuffle "
            f"(default: {DEFAULT_ENSEMBLE_SHUFFLE_SEED})."
        ),
    )
    add_hyperparam_args(p)
    return p


def _work_items(args, traj_files: List[str], n_tb: int):
    """``(work_items, mean_atoms)``: ``(sample_index, traj_path or None)`` pairs to compute."""
    max_note = f" (--max-samples={args.max_samples})" if args.max_samples is not None else ""
    if args.mean_structure:
        print("  Building mean relaxed structure over all traj files …", flush=True)
        mean_atoms = _mean_relaxed_structure(traj_files)
        # The sample index is the hopping draw; every draw uses the mean structure.
        work_items = [(i, None) for i in range(n_tb)]
        if args.max_samples is not None:
            work_items = work_items[: max(0, int(args.max_samples))]
        print(
            f"  mean structure: {len(mean_atoms)} atoms; "
            f"{len(work_items)} TB ensemble band calculations{max_note}",
            flush=True,
        )
        return work_items, mean_atoms

    work_items = []
    for traj_path in traj_files:
        try:
            sidx = _sample_index_from_traj(traj_path)
        except ValueError as exc:
            print(f"  Warning: {exc}  Skipping.", file=sys.stderr)
            continue
        if sidx >= n_tb and not args.mean_tb:
            print(
                f"  Warning: traj sample {sidx:04d} has no matching TB "
                f"draw (n_tb={n_tb}); skipping {os.path.basename(traj_path)}.",
                file=sys.stderr,
            )
            continue
        work_items.append((sidx, traj_path))
    work_items.sort(key=lambda it: it[0])
    if args.max_samples is not None:
        work_items = work_items[: max(0, int(args.max_samples))]
    print(
        f"  Pairing {len(work_items)} traj(s) to matching TB sample indices{max_note}.",
        flush=True,
    )
    return work_items, None


def _sample_payload(
    args,
    relaxed,
    tb_params: np.ndarray,
    kpts: _KPoints,
    tb_M: Optional[int],
    tb_W: Optional[int],
    cli_hyperparams: dict,
    sample_idx: int,
    tb_model: Optional[str] = None,
) -> dict:
    """Compute the bands of one (structure, hopping draw) pair; return the ``.npz`` payload."""
    kvec_cart = kpts.cartesian_for(relaxed)
    (
        evals, fermi_level, evecs, band_lo, band_hi,
        band_indices, n_bands_per_k, arpes_weights,
    ) = _build_bands(
        relaxed,
        tb_params,
        kvec_cart,
        tb_M,
        tb_W,
        args.tb_rcut,
        extra_hp=cli_hyperparams or None,
        return_evecs=bool(args.save_eigenvectors),
        return_arpes_weights=bool(args.arpes_ky_path),
        arpes_pz=float(args.arpes_pz),
        n_keep=DEFAULT_N_BANDS_EACH_SIDE,
        energy_window_ev=args.energy_window_ev,
        tb_model=tb_model,
    )
    payload = dict(
        evals=evals,
        kvec=kvec_cart if kpts.is_cartesian else kpts.kvec_red,
        kvec_units="1/Angstrom" if kpts.is_cartesian else "crystal",
        k_dist=kpts.k_dist,
        k_node=kpts.k_node,
        fermi_level=fermi_level,
        tb_params=tb_params,
        n_atoms=np.int64(len(relaxed)),
        twist_angle=np.float64(args.twist_angle),
        band_lo=np.int64(band_lo),
        band_hi=np.int64(band_hi),
        mean_structure=np.bool_(bool(args.mean_structure)),
        mean_tb=np.bool_(bool(args.mean_tb)),
        arpes_ky_path=np.bool_(bool(args.arpes_ky_path)),
        positions=np.asarray(relaxed.get_positions(), dtype=np.float64),
        cell=np.asarray(relaxed.get_cell(), dtype=np.float64),
        sample_index=np.int64(sample_idx),
    )
    if kpts.sym_labels:
        payload["sym_labels"] = np.array(kpts.sym_labels)
    if not kpts.is_cartesian:
        payload["sym_pts"] = np.array(_SYM_PTS)
    if args.k_mesh is not None:
        payload["k_mesh"] = np.array(args.k_mesh, dtype=np.int64)
    if args.energy_window_ev is not None:
        payload["energy_window_ev"] = np.float64(args.energy_window_ev)
    if band_indices is not None:
        payload["band_indices"] = band_indices
    if n_bands_per_k is not None:
        payload["n_bands_per_k"] = n_bands_per_k
    if evecs is not None:
        payload["evecs"] = evecs
    if arpes_weights is not None:
        payload["arpes_weights"] = np.asarray(arpes_weights, dtype=np.float64)
        payload["arpes_pz"] = np.float64(args.arpes_pz)
    if kpts.arpes_probe is not None:
        payload["arpes_probe_k"] = np.asarray(kpts.arpes_probe, dtype=np.float64)
        payload["arpes_path"] = np.array("cut_V_kx0", dtype=object)
    return payload


def main() -> None:
    p = _build_parser()
    args, unknown = p.parse_known_args()
    if args.arpes_ky_path and args.k_mesh is not None:
        p.error("--arpes-ky-path and --k-mesh are mutually exclusive.")
    if args.arpes_ky_path:
        if args.energy_window_ev is None:
            args.energy_window_ev = DEFAULT_ARPES_ENERGY_WINDOW_EV
        if args.output_dir == DEFAULT_OUTPUT_DIR:
            args.output_dir = DEFAULT_ARPES_OUTPUT_DIR
    cli_hyperparams = collect_workflow_hyperparams(args, unknown)
    if cli_hyperparams:
        print(f"TB CLI hyperparameters: {cli_hyperparams}", flush=True)
    print("Diagonalizing on " + ("GPU (CuPy)" if _GPU else "CPU (NumPy)"), flush=True)

    try:
        tb_M, tb_W, tb_canonical = _parse_tb_model_name(args.tb_model)
        tb_pkl_path, tb_t_used = _resolve_tb_ensemble(
            args.tb_model,
            args.ensemble_dir,
            args.tb_temperature,
            calibration_metrics_dir=args.calibration_metrics_dir,
            calibration_technique=args.calibration_technique,
            calibration_target=args.tb_calibration_target,
        )
    except (ValueError, FileNotFoundError) as exc:
        p.error(str(exc))
    mw_note = f"M={tb_M}, W={tb_W}, " if tb_M is not None else ""
    print(f"\nTB model: {tb_canonical}  ({mw_note}r_cut={args.tb_rcut} Å)", flush=True)
    tb_t_label = f"{tb_t_used:g}"
    print(f"TB ensemble pickle: {tb_pkl_path}  (T={tb_t_label})", flush=True)

    tb_ensemble_raw = np.asarray(load_ensemble_pickle(tb_pkl_path)["ensemble"]["hopping"], dtype=float)
    tb_ensemble = _shuffle_ensemble(tb_ensemble_raw, args.seed)
    tb_params_mean = np.mean(tb_ensemble_raw, axis=0)
    print(
        f"TB ensemble (seed={args.seed}): "
        f"{tb_ensemble_raw.shape[0]} members × {tb_ensemble_raw.shape[1]} features",
        flush=True,
    )
    if args.mean_tb:
        print("  TB parameters: ensemble mean (one vector for all structures)", flush=True)

    models = expand_model_patterns(args.models, args.ensemble_dir)
    if not models:
        p.error("No models matched --models patterns.")
    print(f"\nModels: {models}", flush=True)

    kpts = _KPoints(args)
    saver = np.savez_compressed if (
        args.compressed or args.save_eigenvectors or args.arpes_ky_path
    ) else np.savez

    for model_name in models:
        print(f"\n{'=' * 60}\n Model: {model_name}\n{'=' * 60}", flush=True)

        # The POD ensemble temperature locates the trajectory directory.
        try:
            _, t_used = resolve_ensemble_pickle(
                model_name,
                args.ensemble_dir,
                args.temperature,
                calibration_metrics_dir=args.calibration_metrics_dir,
                calibration_technique=args.calibration_technique,
                calibration_target=args.calibration_target,
            )
        except FileNotFoundError as exc:
            print(
                f"  Warning: cannot resolve ensemble for {model_name!r}: {exc}\n  Skipping.",
                file=sys.stderr,
            )
            continue
        t_label = f"{t_used:g}"
        print(f"  POD ensemble T = {t_label} (trajectory directory key)", flush=True)

        traj_files = _discover_traj_files(args.trajectory_dir, model_name, t_label, args.twist_angle)
        if not traj_files:
            expected = relaxation_output_dir(
                args.trajectory_dir, model_name, t_label, args.twist_angle,
            )
            print(
                f"  Warning: no trajectory files found for {model_name!r} "
                f"T={t_label} θ={args.twist_angle:g}°.\n"
                f"  Expected location: {os.path.join(expected, '*_sample*.traj')}",
                file=sys.stderr,
            )
            continue

        n_tb = tb_ensemble.shape[0]
        print(
            f"  Found {len(traj_files)} trajectory file(s); "
            f"{n_tb} TB ensemble samples available.",
            flush=True,
        )
        work_items, mean_atoms = _work_items(args, traj_files, n_tb)

        # <output-dir>/<model>/T<T>/<tb-model>_tbT<T_tb>/theta<θ>deg
        model_t_dir, theta_dir = os.path.split(
            relaxation_output_dir(args.output_dir, model_name, t_label, args.twist_angle)
        )
        out_dir = os.path.join(model_t_dir, f"{tb_canonical}_tbT{tb_t_label}", theta_dir)
        os.makedirs(out_dir, exist_ok=True)

        n_done = 0
        n_skipped = 0
        for sample_idx, traj_path in work_items:
            existing = _existing_bands_npz(out_dir, sample_idx)
            if existing is not None:
                print(
                    f"  [skip] sample {sample_idx:04d} — {os.path.basename(existing)} exists",
                    flush=True,
                )
                n_skipped += 1
                continue

            if mean_atoms is not None:
                relaxed = mean_atoms
                print(f"  sample {sample_idx:04d}  mean_relax + TB[{sample_idx}] …", end="  ", flush=True)
            else:
                print(
                    f"  sample {sample_idx:04d}  traj={os.path.basename(traj_path)} "
                    f"+ TB[{sample_idx}] …",
                    end="  ",
                    flush=True,
                )
                try:
                    relaxed = ase_read(traj_path, index=-1)
                except Exception as exc:
                    print(f"\n  Warning: failed to read {traj_path}: {exc}  Skipping.", file=sys.stderr)
                    continue

            tb_params = tb_params_mean if args.mean_tb else tb_ensemble[sample_idx]
            try:
                payload = _sample_payload(
                    args, relaxed, tb_params, kpts, tb_M, tb_W, cli_hyperparams, sample_idx,
                    tb_model=tb_canonical,
                )
            except Exception as exc:
                print(
                    f"\n  Warning: band structure failed for sample {sample_idx:04d}: "
                    f"{type(exc).__name__}: {exc}  Skipping.",
                    file=sys.stderr,
                )
                continue

            npz_path = _bands_output_path(out_dir, sample_idx)
            saver(npz_path, **payload)
            n_done += 1
            evals = payload["evals"]
            n_bands = evals.shape[1] if evals.ndim == 2 else 0
            extra = ""
            if "arpes_weights" in payload:
                extra += f"  arpes_weights={payload['arpes_weights'].shape}"
            if "evecs" in payload:
                extra += f"  evecs={payload['evecs'].shape}"
            print(
                f"done  evals=({len(kpts)}, {n_bands}){extra}  "
                f"E_F={payload['fermi_level']:.4f} eV  → {os.path.basename(npz_path)}",
                flush=True,
            )

        print(
            f"\n  {model_name}: {n_done} computed, {n_skipped} skipped "
            f"(already existed), {len(work_items) - n_done - n_skipped} failed.",
            flush=True,
        )

    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
