#!/usr/bin/env python3
"""Determine the Bloch gauge used by the TB Hamiltonian builder.

Lattice gauge  (convention I) : H_ij(k) = sum_R t_ij(R) e^{i k.R}
                                -> H(k+G) == H(k) elementwise
Atomic gauge   (convention II): H_ij(k) = sum_R t_ij(R) e^{i k.(R + r_j - r_i)}
                                -> H(k+G) = U^dag H(k) U,  U = diag(e^{i G.r_i})

The gauge fixes the ARPES plane-wave matrix element:
  lattice gauge : A(p) = sum_i c_i e^{-i p.r_i}
  atomic gauge  : A(p) = sum_i c_i e^{-i G.r_i,par} e^{-i p_z z_i},  G = p_par - k_par
                  (so with k_par = p_par it reduces to sum_i c_i e^{-i p_z z_i})
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from ase.io import read as ase_read

HERE = Path(__file__).resolve().parent
UQ = HERE.parent
os.chdir(UQ)
sys.path.insert(0, str(UQ))

import run_uq_propagation_bands as bands  # noqa: E402
from blg_model_builder.ensemble_io import load_ensemble_pickle  # noqa: E402
from blg_model_builder.tb_descriptors import get_acsf_sk_hopping_descriptors  # noqa: E402
from blg_model_builder.tb_models import create_tb_model  # noqa: E402

CACHE = UQ / "bands/arpes_band_gap/mean_relaxed_theta2.88.xyz"
TB_MODEL = "ACSF_hoppings_sk_M_9_W_6"
RCUT = 6.0


def main() -> None:
    atoms = ase_read(str(CACHE), index=-1)
    N = len(atoms)
    pos = np.asarray(atoms.get_positions(), dtype=float)
    cell = np.asarray(atoms.get_cell(), dtype=float)
    recip = 2.0 * np.pi * np.linalg.inv(cell).T  # rows = b_i

    M, W, tb_canonical = bands._parse_tb_model_name(TB_MODEL)
    pkl, _ = bands._resolve_tb_ensemble(
        TB_MODEL, "ensembles", None, calibration_metrics_dir="calibration_metrics"
    )
    params = np.mean(
        np.asarray(load_ensemble_pickle(pkl)["ensemble"]["hopping"], dtype=float), axis=0
    )
    desc, (pair_i, pair_j, pair_v) = get_acsf_sk_hopping_descriptors(
        atoms, M=M, W=W, r_cut=RCUT
    )
    hop = np.asarray(
        create_tb_model(tb_canonical, {"M": M, "W": W, "r_cut": RCUT})(desc, params),
        dtype=np.float64,
    )
    pair_i = np.asarray(pair_i, np.int64)
    pair_j = np.asarray(pair_j, np.int64)
    pair_v = np.asarray(pair_v, dtype=np.float64)
    lin = pair_i * N + pair_j

    # Is pair_v a pure lattice offset, or a full bond vector?
    dr = pos[pair_j] - pos[pair_i]
    resid = pair_v - dr
    frac_resid = resid @ np.linalg.inv(cell)
    print("pair_v - (r_j - r_i): is it a lattice vector?")
    print(f"  max |frac - round(frac)| = "
          f"{np.abs(frac_resid - np.round(frac_resid)).max():.3e}")
    print(f"  |pair_v| range = {np.linalg.norm(pair_v,axis=1).min():.4f} .. "
          f"{np.linalg.norm(pair_v,axis=1).max():.4f} A  (r_cut={RCUT})")
    print("  => pair_v is the BOND vector r_j + R - r_i  (atomic gauge)"
          if np.abs(frac_resid - np.round(frac_resid)).max() < 1e-6
          else "  => pair_v is NOT r_j-r_i+lattice; inspect further")

    def H_of(k):
        ph = np.exp(1j * (pair_v @ np.asarray(k, dtype=float)))
        Hf = np.zeros(N * N, dtype=np.complex128)
        np.add.at(Hf, lin, (hop * ph).astype(np.complex128))
        H = Hf.reshape(N, N)
        return H + H.conj().T

    k0 = np.array([0.0, 1.61, 0.0])
    G = recip[1]  # a moire reciprocal lattice vector
    H0 = H_of(k0)
    HG = H_of(k0 + G)
    print(f"\nG = {np.round(G,5)}  (|G| = {np.linalg.norm(G):.5f} A^-1)")
    print(f"  ||H(k+G) - H(k)||_max      = {np.abs(HG-H0).max():.3e}   "
          "(0 => LATTICE gauge)")
    U = np.exp(1j * (pos @ G))
    HG_rot = (U.conj()[:, None] * H0) * U[None, :]
    print(f"  ||H(k+G) - U^dag H(k) U||_max = {np.abs(HG-HG_rot).max():.3e}   "
          "(0 => ATOMIC gauge)")


if __name__ == "__main__":
    main()
