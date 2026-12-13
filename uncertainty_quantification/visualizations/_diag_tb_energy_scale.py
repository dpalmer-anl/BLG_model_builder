#!/usr/bin/env python3
"""Validate the energy scale of ACSF_hoppings_sk_M_9_W_6 (mean params).

Benchmarks against textbook graphene / Bernal-bilayer values:
  monolayer   hbar*vF  ~ 6.1-6.6 eV*A  (DFT/TB),  ~6.6-7.4 eV*A (ARPES)
  AB bilayer  gamma1   ~ 0.38-0.40 eV
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from ase import Atoms
from scipy.linalg import eigh as scipy_eigh

HERE = Path(__file__).resolve().parent
UQ = HERE.parent
os.chdir(UQ)
sys.path.insert(0, str(UQ))

import run_uq_propagation_bands as bands  # noqa: E402
from blg_model_builder.ensemble_io import load_ensemble_pickle  # noqa: E402
from blg_model_builder.tb_descriptors import get_acsf_sk_hopping_descriptors  # noqa: E402
from blg_model_builder.tb_models import create_tb_model  # noqa: E402

TB_MODEL = "ACSF_hoppings_sk_M_9_W_6"
RCUT = 6.0


def build(a: float, c: float | None, nrep: int = 6) -> Atoms:
    """Graphene monolayer (c=None) or AB bilayer, repeated nrep x nrep."""
    cell = np.array([[a, 0, 0], [a / 2, a * np.sqrt(3) / 2, 0], [0, 0, 24.0]])
    delta = (cell[0] + cell[1]) / 3.0
    pos = [np.zeros(3), delta.copy()]
    if c is not None:
        pos += [delta + np.array([0, 0, c]), 2 * delta + np.array([0, 0, c])]
    pos = np.asarray(pos)
    pos[:, 2] += 12.0 - pos[:, 2].mean()
    at = Atoms("C" * len(pos), positions=pos, cell=cell, pbc=[True, True, True])
    return at.repeat((nrep, nrep, 1))


def spectrum_fn(atoms, params, M, W, tb_canonical):
    N = len(atoms)
    desc, (pi, pj, pv) = get_acsf_sk_hopping_descriptors(
        atoms, M=M, W=W, r_cut=RCUT
    )
    hop = np.asarray(
        create_tb_model(tb_canonical, {"M": M, "W": W, "r_cut": RCUT})(desc, params),
        dtype=np.float64,
    )
    lin = np.asarray(pi, np.int64) * N + np.asarray(pj, np.int64)
    pv = np.asarray(pv, dtype=np.float64)

    def spec(k):
        ph = np.exp(1j * (pv @ np.asarray(k, dtype=float)))
        Hf = np.zeros(N * N, dtype=np.complex128)
        np.add.at(Hf, lin, (hop * ph).astype(np.complex128))
        H = Hf.reshape(N, N)
        H = H + H.conj().T
        return scipy_eigh(H, eigvals_only=True, check_finite=False, overwrite_a=True)

    return spec, N


def main() -> None:
    M, W, tb_canonical = bands._parse_tb_model_name(TB_MODEL)
    pkl, tb_t = bands._resolve_tb_ensemble(
        TB_MODEL, "ensembles", None, calibration_metrics_dir="calibration_metrics"
    )
    ens = np.asarray(load_ensemble_pickle(pkl)["ensemble"]["hopping"], dtype=float)
    params = ens.mean(axis=0)
    print(f"TB {tb_canonical} T={tb_t}, mean of {ens.shape[0]} samples\n")

    for a_label, a in (("relaxed-cell a=2.4694", 2.46940), ("ideal a=2.46", 2.46)):
        print(f"--- {a_label} A ---")
        Kmag = 4 * np.pi / (3 * a)
        # K along 0 deg for the a1=(a,0) convention
        Kv = np.array([Kmag, 0.0, 0.0])

        # monolayer: hbar*vF from the slope near K
        at = build(a, None, nrep=6)
        spec, N = spectrum_fn(at, params, M, W, tb_canonical)
        nocc = N // 2
        wK = spec(Kv)
        E_F = float(0.5 * (wK[nocc] + wK[nocc - 1]))
        print(f"  monolayer ({N} atoms): E at K = "
              f"{np.round(wK[nocc-1:nocc+1]-E_F, 5)} eV (Dirac degeneracy)")
        slopes = []
        for dk in (0.02, 0.04, 0.06):
            # step along +ky (perpendicular to Gamma-K) to stay away from
            # trigonal warping along Gamma-K
            w = spec(Kv + np.array([0.0, dk, 0.0])) - E_F
            e = float(-w[w < 0][-1])  # topmost occupied
            slopes.append(e / dk)
            print(f"    |k-K|={dk:.3f}: E_top_occ = {-e:+.4f} eV  "
                  f"-> hbar*vF = {e/dk:.3f} eV*A")
        print(f"  => monolayer hbar*vF ~ {np.mean(slopes):.3f} eV*A "
              f"(graphene DFT 6.1-6.6, ARPES 6.6-7.4)")

        # AB bilayer: gamma1 = split-off band energy at K
        at2 = build(a, 3.35, nrep=6)
        spec2, N2 = spectrum_fn(at2, params, M, W, tb_canonical)
        n2 = N2 // 2
        w2 = spec2(Kv) - 0.0
        EF2 = float(0.5 * (w2[n2] + w2[n2 - 1]))
        w2 = w2 - EF2
        near = w2[np.abs(w2) < 1.0]
        print(f"  AB bilayer ({N2} atoms, c=3.35 A): E near E_F at K = "
              f"{np.round(np.unique(np.round(near, 4)), 4)} eV")
        g1 = float(np.min(np.abs(near[np.abs(near) > 0.1]))) if np.any(
            np.abs(near) > 0.1) else float("nan")
        print(f"  => gamma1 ~ {g1:.4f} eV (accepted 0.38-0.40)\n")


if __name__ == "__main__":
    main()
