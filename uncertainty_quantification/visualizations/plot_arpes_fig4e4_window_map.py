#!/usr/bin/env python3
"""
ARPES intensity map at E−E_F = −0.6 eV on a 20×20 (kx, ky) grid spanning the
Fig4e4 experimental window from Nunn et al. SI Excel (MOESM6).

Uses scipy windowed eigh (bands near the target energy only) and a process
pool so a 20×20 map finishes in minutes, not hours. One traj-matched sample.
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ase.io import read as ase_read
from matplotlib.colors import Normalize
from scipy.linalg import eigh as scipy_eigh

HERE = Path(__file__).resolve().parent
UQ = HERE.parent
REPO = UQ.parent
sys.path.insert(0, str(UQ))
os.chdir(UQ)

# Import after chdir so relative ensemble paths resolve.
import run_uq_propagation_bands as bands  # noqa: E402
from blg_model_builder.ensemble_io import load_ensemble_pickle  # noqa: E402
from blg_model_builder.tb_descriptors import get_acsf_sk_hopping_descriptors  # noqa: E402
from blg_model_builder.tb_models import create_tb_model  # noqa: E402
from visualizations.plot_arpes_tblg_band_gap import gaussian_delta  # noqa: E402

XLSX = REPO / "data" / "41563_2024_1858_MOESM6_ESM.xlsx"
SHEET = "Fig4e4"
MODEL = "POD_energy_POD_index_15_8bb97b2162397248"
TB_MODEL = "ACSF_hoppings_sk_M_9_W_6"
THETA = 2.88
SAMPLE_IDX = 0
N_KX = 20
N_KY = 20
E_TARGET = -0.6
BROADENING = 0.025
# Only eigenvectors in [E_TARGET ± WINDOW] relative to E_F are needed for I(E).
EIG_WINDOW = 0.20
RCUT = 6.0
N_WORKERS = max(1, min(8, (os.cpu_count() or 4) - 1))

# Set by ProcessPoolExecutor initializer (worker processes only).
_W: dict = {}


def load_fig4e4_axes(path: Path) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_excel(path, sheet_name=SHEET, header=None)
    ky = df.iloc[0, 1:].astype(float).to_numpy()  # horizontal = ky (~1.2–2.3)
    kx = df.iloc[1:, 0].astype(float).to_numpy()  # vertical = kx (~−0.28–0.35)
    return kx, ky


def hex_bz_vertices(b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
    verts = []
    for n1, n2 in [(1, 2), (-1, 1), (-2, -1), (-1, -2), (1, -1), (2, 1), (1, 2)]:
        verts.append(((n1 * b1 + n2 * b2) / 3.0)[:2])
    return np.asarray(verts, dtype=float)


def intensity_at_energy(evals, evecs, positions, p_vec, e_target, broadening) -> float:
    ev = np.asarray(evals, dtype=np.float64)
    vec = np.asarray(evecs, dtype=np.complex128)
    if ev.size == 0:
        return 0.0
    finite = np.isfinite(ev) & np.isfinite(vec.real).all(axis=0) & np.isfinite(
        vec.imag
    ).all(axis=0)
    if not np.any(finite):
        return 0.0
    ev = ev[finite]
    vec = vec[:, finite]
    R = np.asarray(positions, dtype=np.float64)
    p = np.asarray(p_vec, dtype=np.float64).reshape(3)
    phases = np.exp(+1j * (R @ p))
    amp = phases @ vec
    w = np.maximum(np.real(amp * np.conjugate(amp)), 0.0)
    G = gaussian_delta(np.array([float(e_target)]), ev, broadening)
    return float(w @ G[:, 0])


def _build_H(k_cart: np.ndarray) -> np.ndarray:
    """Assemble Hermitian TB Hamiltonian at Cartesian k (Å⁻¹)."""
    N = int(_W["N"])
    phases = np.exp(1j * (_W["pair_v"] @ k_cart))
    hop_vals = (_W["hoppings"] * phases).astype(np.complex128)
    Hflat = np.zeros(N * N, dtype=np.complex128)
    np.add.at(Hflat, _W["lin_idx"], hop_vals)
    H = Hflat.reshape(N, N)
    return H + H.conj().T


def _init_worker(
    hoppings: np.ndarray,
    pair_v: np.ndarray,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    positions: np.ndarray,
    N: int,
    fermi_level: float,
) -> None:
    # Limit BLAS threads per worker to avoid oversubscription.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    _W["hoppings"] = np.asarray(hoppings, dtype=np.float64)
    _W["pair_v"] = np.asarray(pair_v, dtype=np.float64)
    _W["lin_idx"] = np.asarray(pair_i, dtype=np.int64) * N + np.asarray(
        pair_j, dtype=np.int64
    )
    _W["positions"] = np.asarray(positions, dtype=np.float64)
    _W["N"] = int(N)
    _W["fermi"] = float(fermi_level)


def _intensity_one(ik: int, k_cart: np.ndarray) -> tuple[int, float]:
    H = _build_H(np.asarray(k_cart, dtype=np.float64))
    lo = _W["fermi"] + E_TARGET - EIG_WINDOW
    hi = _W["fermi"] + E_TARGET + EIG_WINDOW
    try:
        w, v = scipy_eigh(
            H,
            subset_by_value=(lo, hi),
            check_finite=False,
            overwrite_a=True,
        )
    except Exception:
        # Empty window / LAPACK edge case → no intensity at this k.
        return ik, 0.0
    if w.size == 0:
        return ik, 0.0
    evals = np.asarray(w, dtype=np.float64) - _W["fermi"]
    I = intensity_at_energy(
        evals, v, _W["positions"], k_cart, E_TARGET, BROADENING
    )
    return ik, float(I)


def main() -> None:
    kx_exp, ky_exp = load_fig4e4_axes(XLSX)
    kx_grid = np.linspace(float(np.nanmin(kx_exp)), float(np.nanmax(kx_exp)), N_KX)
    ky_grid = np.linspace(float(np.nanmin(ky_exp)), float(np.nanmax(ky_exp)), N_KY)
    print(
        f"Fig4e4 window: kx[{kx_grid[0]:.4f}, {kx_grid[-1]:.4f}]  "
        f"ky[{ky_grid[0]:.4f}, {ky_grid[-1]:.4f}]  grid={N_KX}×{N_KY}",
        flush=True,
    )
    KX, KY = np.meshgrid(kx_grid, ky_grid, indexing="xy")  # (N_KY, N_KX)
    kvec = np.column_stack([KX.ravel(), KY.ravel(), np.zeros(N_KY * N_KX)])
    n_k = len(kvec)
    print(f"n_k = {n_k}", flush=True)

    traj = sorted(
        (
            UQ / "trajectories/relaxation" / MODEL / "T0.1" / f"theta{THETA:g}deg"
        ).glob(f"*_sample{SAMPLE_IDX:04d}.traj")
    )
    if not traj:
        raise FileNotFoundError(f"missing traj sample {SAMPLE_IDX:04d}")
    atoms = ase_read(str(traj[0]), index=-1)
    pos = np.asarray(atoms.get_positions(), dtype=float)
    print(f"structure: {traj[0].name}  natoms={len(atoms)}", flush=True)

    M, W, tb_canonical = bands._parse_tb_model_name(TB_MODEL)
    pkl, tb_t = bands._resolve_tb_ensemble(
        TB_MODEL, "ensembles", None, calibration_metrics_dir="calibration_metrics"
    )
    raw = load_ensemble_pickle(pkl)
    ensemble = bands._shuffle_ensemble(
        np.asarray(raw["ensemble"]["hopping"], dtype=float), seed=0
    )
    params = ensemble[SAMPLE_IDX]
    print(f"TB: {tb_canonical} T={tb_t}  params[{SAMPLE_IDX}]={params.shape}", flush=True)

    print("Building SK ACSF descriptors / hoppings …", flush=True)
    t0 = time.time()
    descriptors, (pair_i, pair_j, pair_v) = get_acsf_sk_hopping_descriptors(
        atoms, M=M, W=W, r_cut=RCUT
    )
    tb_model = create_tb_model(
        tb_canonical, {"M": M, "W": W, "r_cut": RCUT}
    )
    hoppings = np.asarray(tb_model(descriptors, params), dtype=np.float64)
    pair_i = np.asarray(pair_i, dtype=np.int64)
    pair_j = np.asarray(pair_j, dtype=np.int64)
    pair_v = np.asarray(pair_v, dtype=np.float64)
    print(f"  descriptors done in {time.time()-t0:.1f}s  n_pairs={len(pair_i)}", flush=True)

    N = len(atoms)
    nocc = N // 2

    # One full diagonalization at Γ to fix E_F (half-filling).
    print("Full eigh at Γ for E_F …", flush=True)
    _init_worker(hoppings, pair_v, pair_i, pair_j, pos, N, 0.0)
    H0 = _build_H(np.zeros(3, dtype=np.float64))
    w0 = scipy_eigh(H0, eigvals_only=True, check_finite=False, overwrite_a=True)
    fermi_level = float((w0[nocc] + w0[nocc - 1]) / 2.0)
    del H0, w0
    print(
        f"  E_F = {fermi_level:.4f} eV  "
        f"(windowed eigh around E_F{E_TARGET:+g} ± {EIG_WINDOW:g} eV; "
        f"{N_WORKERS} workers)",
        flush=True,
    )

    Imap = np.zeros((N_KY, N_KX), dtype=float)
    t_loop = time.time()
    print(
        f"Computing {n_k} intensities at E−E_F={E_TARGET:g} eV …",
        flush=True,
    )
    done = 0
    with ProcessPoolExecutor(
        max_workers=N_WORKERS,
        initializer=_init_worker,
        initargs=(hoppings, pair_v, pair_i, pair_j, pos, N, fermi_level),
    ) as pool:
        futures = {
            pool.submit(_intensity_one, ik, kvec[ik]): ik for ik in range(n_k)
        }
        for fut in as_completed(futures):
            ik, I = fut.result()
            iy, ix = divmod(ik, N_KX)
            Imap[iy, ix] = I
            done += 1
            if done % 20 == 0 or done == 1 or done == n_k:
                dt = time.time() - t_loop
                rate = done / max(dt, 1e-9)
                eta = (n_k - done) / max(rate, 1e-9)
                print(
                    f"  {done}/{n_k}  I={I:.4g}  "
                    f"{rate:.2f} k/s  ETA {eta/60:.1f} min",
                    flush=True,
                )

    K, Kp = bands.graphene_K_Kprime_cart()
    a = 2.46
    cell = np.array(
        [[a, 0, 0], [a / 2, a * np.sqrt(3) / 2, 0], [0, 0, 20]], dtype=float
    )
    vol = float(np.dot(cell[0], np.cross(cell[1], cell[2])))
    b1 = 2 * np.pi * np.cross(cell[1], cell[2]) / vol
    b2 = 2 * np.pi * np.cross(cell[2], cell[0]) / vol
    bz = hex_bz_vertices(b1, b2)

    out_dir = (
        UQ
        / "bands/arpes_band_gap"
        / MODEL
        / "T0.1"
        / f"{tb_canonical}_tbT{tb_t:g}"
        / f"theta{THETA:g}deg"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "arpes_Imap_fig4e4_window_E-0.6eV_sample0000.npz",
        kx=kx_grid,
        ky=ky_grid,
        Imap=Imap,
        E_target=E_TARGET,
        kvec=kvec,
        K=K,
        Kp=Kp,
        fermi_level=fermi_level,
    )

    fig, ax = plt.subplots(figsize=(7.2, 6.2), constrained_layout=True)
    ax.plot(bz[:, 0], bz[:, 1], "k-", lw=1.4, label="graphene 1st BZ", zorder=3)
    extent = [
        float(kx_grid.min()),
        float(kx_grid.max()),
        float(ky_grid.min()),
        float(ky_grid.max()),
    ]
    vmax = float(np.nanmax(Imap)) if np.isfinite(Imap).any() and np.nanmax(Imap) > 0 else 1.0
    im = ax.imshow(
        Imap,
        origin="lower",
        aspect="equal",
        extent=extent,
        cmap="viridis",
        norm=Normalize(vmin=0.0, vmax=vmax),
        zorder=2,
        interpolation="nearest",
    )
    ax.scatter([K[0]], [K[1]], c="C3", s=70, zorder=5, label=r"$K=[1/3,2/3]$")
    ax.scatter([Kp[0]], [Kp[1]], c="C0", s=70, zorder=5, label=r"$K'=[2/3,1/3]$")
    ax.text(K[0] + 0.03, K[1] + 0.03, "K", color="C3", fontsize=12, fontweight="bold")
    ax.text(Kp[0] + 0.03, Kp[1] + 0.03, "K'", color="C0", fontsize=12, fontweight="bold")
    ax.plot([K[0], Kp[0]], [K[1], Kp[1]], "b--", lw=1.2, alpha=0.8, label=r"$K\to K'$")
    ax.scatter([0.0], [0.0], c="k", s=25, zorder=4)
    ax.text(0.05, 0.05, r"$\Gamma$", fontsize=11)
    ax.set_xlabel(r"$k_x$ (Å$^{-1}$)")
    ax.set_ylabel(r"$k_y$ (Å$^{-1}$)")
    ax.set_title(
        rf"Model ARPES $I(k_x,k_y)$ at $E-E_F={E_TARGET:g}$ eV"
        + rf"  (θ={THETA:g}°, sample {SAMPLE_IDX:04d}, {N_KX}×{N_KY} Fig4e4 window)"
    )
    fig.colorbar(im, ax=ax, label=r"$I$ (arb.)", fraction=0.046, pad=0.04)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax.set_xlim(-0.5, 2.6)
    ax.set_ylim(-0.5, 2.6)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.25)

    out_png = out_dir / "arpes_Imap_fig4e4_window_E-0.6eV_sample0000.png"
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_png}", flush=True)
    print(f"I min/max = {Imap.min():.4g} / {Imap.max():.4g}", flush=True)


if __name__ == "__main__":
    main()
