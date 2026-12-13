#!/usr/bin/env python3
"""Fold candidate ARPES probe momenta into the moire BZ of the theta=2.88 cell.

Shows which Cartesian k the old/new ARPES paths were really probing:
fractional coords in the supercell reciprocal basis, reduced mod 1.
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

CACHE = UQ / "bands/arpes_band_gap/mean_relaxed_theta2.88.xyz"


def main() -> None:
    atoms = ase_read(str(CACHE), index=-1)
    cell = np.asarray(atoms.get_cell(), dtype=float)
    a_super = float(np.linalg.norm(cell[0]))
    # (m,n) = (11,12) commensurate cell: |L| = a*sqrt(m^2+mn+n^2)
    n_cells = len(atoms) // 4  # atoms/2 layers/2 basis
    a_real = a_super / np.sqrt(n_cells)
    print(f"supercell |a1| = {a_super:.4f} A,  cells/layer = {n_cells}")
    print(f"  => graphene a = {a_real:.5f} A,  |K| = "
          f"{4*np.pi/(3*a_real):.5f} A^-1  (ideal 2.46 -> 1.70276)")

    K_ideal, Kp_ideal = bands.graphene_K_Kprime_cart()
    Kmag = 4 * np.pi / (3 * a_real)

    def kdir(deg):
        r = np.radians(deg)
        return np.array([Kmag * np.cos(r), Kmag * np.sin(r), 0.0])

    cands = {
        "Gamma": np.zeros(3),
        "ideal K  (60 deg)": K_ideal,
        "ideal K' ( 0 deg)": Kp_ideal,
        "mid(K,K') = old path A center": 0.5 * (K_ideal + Kp_ideal),
        "layer-1 K (28.563 deg)": kdir(28.5632),
        "layer-2 K (31.437 deg)": kdir(31.4368),
        "layer-1 K (88.563 deg)": kdir(88.5632),
        "layer-2 K (91.437 deg)": kdir(91.4368),
        "K_avg along +ky (90 deg)": np.array([0.0, Kmag, 0.0]),
        "cut V @ ky=1.61": np.array([0.0, 1.61, 0.0]),
        "cut V @ ky=1.50": np.array([0.0, 1.50, 0.0]),
    }
    print(f"\n{'candidate':32s} {'frac (mod 1)':>26s}   note")
    for name, k in cands.items():
        frac = (cell @ k) / (2.0 * np.pi)
        red = frac[:2] - np.round(frac[:2])
        tag = ""
        if np.allclose(red, 0.0, atol=2e-3):
            tag = "<-- moire GAMMA"
        elif (np.allclose(np.abs(red), [1 / 3, 1 / 3], atol=6e-3)
              or np.allclose(np.abs(red), [1 / 3, 2 / 3], atol=6e-3)
              or np.allclose(np.abs(red), [2 / 3, 1 / 3], atol=6e-3)):
            tag = "<-- moire BZ CORNER (Dirac)"
        print(f"{name:32s} ({red[0]:+.4f}, {red[1]:+.4f})   {tag}")


if __name__ == "__main__":
    main()
