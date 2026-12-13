#!/usr/bin/env python3
"""Locate the true Dirac points of the relaxed TBLG structure.

Two independent checks:

1. Layer-resolved 2D structure factor  -> graphene reciprocal lattice of each
   layer -> Cartesian K corners of the top/bottom layer.
2. Tight-binding spectrum (mean ACSF-SK hopping params, mean relaxed
   structure) evaluated at candidate k points.  A true Dirac point has an
   eigenvalue essentially at E_F; a point far from any cone does not.

Also caches the mean relaxed structure to disk for later ARPES runs.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
from ase.io import read as ase_read, write as ase_write
from scipy.linalg import eigh as scipy_eigh

HERE = Path(__file__).resolve().parent
UQ = HERE.parent
os.chdir(UQ)
sys.path.insert(0, str(UQ))

import run_uq_propagation_bands as bands  # noqa: E402
from blg_model_builder.ensemble_io import load_ensemble_pickle  # noqa: E402
from blg_model_builder.tb_descriptors import get_acsf_sk_hopping_descriptors  # noqa: E402
from blg_model_builder.tb_models import create_tb_model  # noqa: E402

MODEL = "POD_energy_POD_index_15_8bb97b2162397248"
TB_MODEL = "ACSF_hoppings_sk_M_9_W_6"
THETA = 2.88
RCUT = 6.0
A_GRAPHENE = 2.46
CACHE = UQ / "bands/arpes_band_gap" / f"mean_relaxed_theta{THETA:g}.xyz"


def mean_structure():
    traj_dir = UQ / "trajectories/relaxation" / MODEL / "T0.1" / f"theta{THETA:g}deg"
    if CACHE.exists():
        print(f"mean structure from cache {CACHE.name}", flush=True)
        return ase_read(str(CACHE), index=-1)
    trajs = sorted(str(p) for p in traj_dir.glob("*_sample*.traj"))
    print(f"averaging {len(trajs)} relaxed trajectories …", flush=True)
    t0 = time.time()
    atoms = bands._mean_relaxed_structure(trajs)
    print(f"  mean structure built in {time.time()-t0:.1f}s", flush=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    ase_write(str(CACHE), atoms)
    return atoms


def layer_K_from_structure_factor(pos_xy: np.ndarray) -> np.ndarray:
    """First-shell graphene reciprocal vectors of a layer, from |S(G)|.

    Scans the magnitude |G| = 4*pi/(sqrt(3)*a) ring in angle and returns the
    six K corners K = (G1 + G2)/3 for adjacent shell vectors.
    """
    Gmag = 4.0 * np.pi / (np.sqrt(3.0) * A_GRAPHENE)
    ang = np.radians(np.linspace(0.0, 60.0, 6001))
    G = np.column_stack([Gmag * np.cos(ang), Gmag * np.sin(ang)])
    S = np.abs(np.exp(-1j * (pos_xy @ G.T)).sum(axis=0)) / len(pos_xy)
    best = int(np.argmax(S))
    g_ang = float(np.degrees(ang[best]))
    print(f"    |S(G)|max = {S[best]:.4f} at G angle {g_ang:.4f} deg "
          f"(|G|={Gmag:.4f})")
    # Adjacent first-shell vectors are 60 deg apart; K = (G1+G2)/3.
    g1 = np.array([Gmag * np.cos(np.radians(g_ang)),
                   Gmag * np.sin(np.radians(g_ang))])
    g2 = np.array([Gmag * np.cos(np.radians(g_ang + 60.0)),
                   Gmag * np.sin(np.radians(g_ang + 60.0))])
    K0 = (g1 + g2) / 3.0
    k_ang = float(np.degrees(np.arctan2(K0[1], K0[0])))
    print(f"    K corner: {np.round(K0,5)}  |K|={np.linalg.norm(K0):.5f}  "
          f"angle={k_ang:.4f} deg")
    return K0


def main() -> None:
    atoms = mean_structure()
    pos = np.asarray(atoms.get_positions(), dtype=float)
    N = len(atoms)
    z = pos[:, 2]
    zmid = 0.5 * (z.min() + z.max())
    print(f"natoms={N}  interlayer c = "
          f"{pos[z>=zmid,2].mean()-pos[z<zmid,2].mean():.4f} A")

    print("\n=== 1. layer-resolved structure factor ===")
    print("  bottom layer:")
    Kb = layer_K_from_structure_factor(pos[z < zmid][:, :2])
    print("  top layer:")
    Kt = layer_K_from_structure_factor(pos[z >= zmid][:, :2])
    Kavg = 0.5 * (Kb + Kt)
    print(f"  K_avg = {np.round(Kavg,5)}  |K_avg|={np.linalg.norm(Kavg):.5f}  "
          f"angle={np.degrees(np.arctan2(Kavg[1],Kavg[0])):.4f} deg")
    print(f"  |Kt - Kb| = {np.linalg.norm(Kt-Kb):.5f} A^-1  "
          f"(2|K|sin(theta/2) = "
          f"{2*1.70276*np.sin(np.radians(THETA)/2):.5f})")

    print("\n=== 2. TB spectrum at candidate k points ===")
    M, W, tb_canonical = bands._parse_tb_model_name(TB_MODEL)
    pkl, tb_t = bands._resolve_tb_ensemble(
        TB_MODEL, "ensembles", None, calibration_metrics_dir="calibration_metrics"
    )
    raw = load_ensemble_pickle(pkl)
    params = np.mean(np.asarray(raw["ensemble"]["hopping"], dtype=float), axis=0)
    print(f"  TB {tb_canonical} T={tb_t}  mean params shape {params.shape}")

    descriptors, (pair_i, pair_j, pair_v) = get_acsf_sk_hopping_descriptors(
        atoms, M=M, W=W, r_cut=RCUT
    )
    tb_model = create_tb_model(tb_canonical, {"M": M, "W": W, "r_cut": RCUT})
    hoppings = np.asarray(tb_model(descriptors, params), dtype=np.float64)
    lin_idx = np.asarray(pair_i, np.int64) * N + np.asarray(pair_j, np.int64)
    pair_v = np.asarray(pair_v, dtype=np.float64)

    def spectrum(k):
        ph = np.exp(1j * (pair_v @ np.asarray(k, dtype=float)))
        Hf = np.zeros(N * N, dtype=np.complex128)
        np.add.at(Hf, lin_idx, (hoppings * ph).astype(np.complex128))
        H = Hf.reshape(N, N)
        H = H + H.conj().T
        return scipy_eigh(H, eigvals_only=True, check_finite=False, overwrite_a=True)

    nocc = N // 2
    w_gamma = spectrum(np.zeros(3))
    E_F = float(0.5 * (w_gamma[nocc] + w_gamma[nocc - 1]))
    print(f"  E_F (from Gamma, half filling) = {E_F:.4f} eV")

    K_ideal, Kp_ideal = bands.graphene_K_Kprime_cart()
    cands = {
        "K_avg (struct. factor, 90 deg)": np.array([Kavg[0], Kavg[1], 0.0]),
        "paper K = (0, 4pi/3a)": np.array([0.0, 4 * np.pi / (3 * A_GRAPHENE), 0.0]),
        "Kt (top layer)": np.array([Kt[0], Kt[1], 0.0]),
        "Kb (bottom layer)": np.array([Kb[0], Kb[1], 0.0]),
        "ideal K=[1/3,2/3] (60 deg)": K_ideal,
        "ideal K'=[2/3,1/3] (0 deg)": Kp_ideal,
        "mid(K,K') [old ARPES probe]": 0.5 * (K_ideal + Kp_ideal),
        "cut V @ ky=1.61": np.array([0.0, 1.61, 0.0]),
        "Gamma": np.zeros(3),
    }
    print(f"\n  {'candidate':34s} {'|k|':>8s} {'ang':>8s} "
          f"{'min|E-E_F|':>11s}  nearest eigenvalues (E-E_F, eV)")
    for name, k in cands.items():
        w = spectrum(k) - E_F
        j = int(np.argmin(np.abs(w)))
        near = np.round(w[max(j - 2, 0): j + 3], 4)
        kn = float(np.linalg.norm(k[:2]))
        ka = float(np.degrees(np.arctan2(k[1], k[0]))) if kn > 1e-9 else 0.0
        print(f"  {name:34s} {kn:8.4f} {ka:8.2f} {abs(w[j]):11.5f}  {near}")


if __name__ == "__main__":
    main()
