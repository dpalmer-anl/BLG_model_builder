#!/usr/bin/env python3
"""
plot_arpes_fig4e4_window_map.py
===============================
Model ARPES intensity map ``I(kx, ky)`` at a fixed energy on a regular grid
spanning the Fig. 4e4 experimental window of Nunn et al. (Nat. Mater. 2024,
Supplementary Excel ``data/41563_2024_1858_MOESM6_ESM.xlsx``, sheet ``Fig4e4``).

One relaxed TBLG sample of ``--model`` (trajectory index ``--sample``) is
combined with the matching draw of the ``--tb-model`` hopping ensemble.  The
intensity at each ``k`` uses the layer-interference form of
``plot_arpes_tblg_band_gap.py`` (``|∑_i c_ni exp(+i p·r_i)|²`` with ``p = k``,
Gaussian-broadened in energy), evaluated with a windowed ``scipy`` eigensolver
(only bands within ``--eig-window`` of the target energy) in a process pool.

Outputs go next to the ARPES band-gap results,
``bands/arpes_band_gap/<model>/T<T>/<tb>_tbT<T_tb>/theta<θ>deg/``:

* ``arpes_Imap_fig4e4_window_E<E>eV_sample<NNNN>.npz`` — ``kx, ky, Imap, ...``
  (heat-mapped by ``plot_arpes_fig4e4_heatmap.py``)
* ``arpes_Imap_fig4e4_window_E<E>eV_sample<NNNN>.png``

Example
-------
::

    python plot_arpes_fig4e4_window_map.py \\
        --model POD_energy_POD_index_15_8bb97b2162397248 --theta 2.88
"""
from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ase.io import read as ase_read
from matplotlib.colors import Normalize
from scipy.linalg import eigh as scipy_eigh

from blg_model_builder.analysis.bands import (
    DEFAULT_ARPES_A_GRAPHENE,
    DEFAULT_TB_RCUT,
    graphene_K_Kprime_cart,
)
from blg_model_builder.analysis.model_runtime import (
    DEFAULT_ENSEMBLE_SHUFFLE_SEED,
    shuffle_ensemble,
)
from blg_model_builder.models.tb_descriptors import get_acsf_sk_hopping_descriptors
from blg_model_builder.models.tb_models import create_tb_model
from blg_model_builder.paths import DATA_DIR, enter_results_dir
from plot_arpes_tblg_band_gap import (
    DEFAULT_BANDS_DIR,
    add_arpes_structure_args,
    find_relaxation_theta_dir,
    gaussian_delta,
    load_tb_hopping_ensemble,
)

DEFAULT_XLSX = DATA_DIR / "41563_2024_1858_MOESM6_ESM.xlsx"
XLSX_SHEET = "Fig4e4"
DEFAULT_THETA = 2.88
DEFAULT_N_K = 20
DEFAULT_E_TARGET = -0.6  # eV relative to E_F
DEFAULT_BROADENING = 0.025  # eV, Gaussian sigma
# Only eigenvectors within E_target ± window (relative to E_F) enter I(E).
DEFAULT_EIG_WINDOW = 0.20  # eV

# Set by the ProcessPoolExecutor initializer (worker processes only).
_W: dict = {}


def imap_basename(e_target: float, sample_index: int) -> str:
    """File stem shared by the intensity-map ``.npz`` / ``.png`` and the heat-map script."""
    return f"arpes_Imap_fig4e4_window_E{e_target:g}eV_sample{sample_index:04d}"


def load_fig4e4_axes(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """``(kx, ky)`` axes (Å⁻¹) of the experimental Fig. 4e4 window."""
    df = pd.read_excel(path, sheet_name=XLSX_SHEET, header=None)
    ky = df.iloc[0, 1:].astype(float).to_numpy()  # horizontal axis (~1.2–2.3)
    kx = df.iloc[1:, 0].astype(float).to_numpy()  # vertical axis (~−0.28–0.35)
    return kx, ky


def hex_bz_vertices(b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
    """In-plane vertices of the hexagonal first Brillouin zone for reciprocal vectors b1, b2."""
    verts = []
    for n1, n2 in [(1, 2), (-1, 1), (-2, -1), (-1, -2), (1, -1), (2, 1), (1, 2)]:
        verts.append(((n1 * b1 + n2 * b2) / 3.0)[:2])
    return np.asarray(verts, dtype=float)


def intensity_at_energy(evals, evecs, positions, p_vec, e_target, broadening) -> float:
    """Gaussian-broadened ARPES intensity at *e_target* for in-plane momentum *p_vec*."""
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
    """Assemble the Hermitian TB Hamiltonian at Cartesian k (Å⁻¹)."""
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
    e_target: float,
    broadening: float,
    eig_window: float,
) -> None:
    """Store the shared TB data (and energy-window settings) in the worker globals."""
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
    _W["e_target"] = float(e_target)
    _W["broadening"] = float(broadening)
    _W["eig_window"] = float(eig_window)


def _intensity_one(ik: int, k_cart: np.ndarray) -> tuple[int, float]:
    """Intensity at one k-point (worker task); returns ``(ik, I)``."""
    H = _build_H(np.asarray(k_cart, dtype=np.float64))
    centre = _W["fermi"] + _W["e_target"]
    try:
        w, v = scipy_eigh(
            H,
            subset_by_value=(centre - _W["eig_window"], centre + _W["eig_window"]),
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
        evals, v, _W["positions"], k_cart, _W["e_target"], _W["broadening"]
    )
    return ik, float(I)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_arpes_structure_args(ap, default_theta=DEFAULT_THETA)
    ap.add_argument("--sample", type=int, default=0,
                    help="Relaxation sample index (and matching shuffled TB draw; default: 0).")
    ap.add_argument("--xlsx", type=Path, default=DEFAULT_XLSX,
                    help=f"Experimental source data (default: {DEFAULT_XLSX.name} in data/).")
    ap.add_argument("--n-kx", type=int, default=DEFAULT_N_K)
    ap.add_argument("--n-ky", type=int, default=DEFAULT_N_K)
    ap.add_argument("--e-target", type=float, default=DEFAULT_E_TARGET,
                    help=f"Energy relative to E_F in eV (default: {DEFAULT_E_TARGET:g}).")
    ap.add_argument("--broadening", type=float, default=DEFAULT_BROADENING,
                    help=f"Gaussian energy broadening sigma in eV (default: {DEFAULT_BROADENING:g}).")
    ap.add_argument("--eig-window", type=float, default=DEFAULT_EIG_WINDOW,
                    help="Half-width (eV) of the eigenvalue window around the target energy "
                         f"(default: {DEFAULT_EIG_WINDOW:g}).")
    ap.add_argument("--workers", type=int,
                    default=max(1, min(8, (os.cpu_count() or 4) - 1)))
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    enter_results_dir()
    theta = float(args.theta)
    e_target = float(args.e_target)

    kx_exp, ky_exp = load_fig4e4_axes(args.xlsx)
    kx_grid = np.linspace(float(np.nanmin(kx_exp)), float(np.nanmax(kx_exp)), args.n_kx)
    ky_grid = np.linspace(float(np.nanmin(ky_exp)), float(np.nanmax(ky_exp)), args.n_ky)
    print(
        f"Fig4e4 window: kx[{kx_grid[0]:.4f}, {kx_grid[-1]:.4f}]  "
        f"ky[{ky_grid[0]:.4f}, {ky_grid[-1]:.4f}]  grid={args.n_kx}×{args.n_ky}",
        flush=True,
    )
    KX, KY = np.meshgrid(kx_grid, ky_grid, indexing="xy")  # (n_ky, n_kx)
    kvec = np.column_stack([KX.ravel(), KY.ravel(), np.zeros(args.n_ky * args.n_kx)])
    n_k = len(kvec)

    traj_dir = find_relaxation_theta_dir(args.model, theta, args.temperature)
    t_label = traj_dir.parent.name
    traj = sorted(traj_dir.glob(f"*_sample{args.sample:04d}.traj"))
    if not traj:
        raise FileNotFoundError(f"missing trajectory for sample {args.sample:04d} in {traj_dir}")
    atoms = ase_read(str(traj[0]), index=-1)
    pos = np.asarray(atoms.get_positions(), dtype=float)
    print(f"structure: {traj[0].name}  natoms={len(atoms)}", flush=True)

    M, W, tb_canonical, tb_t, ens = load_tb_hopping_ensemble(args.tb_model, args.tb_temperature)
    params = shuffle_ensemble(ens, DEFAULT_ENSEMBLE_SHUFFLE_SEED)[args.sample]
    print(f"TB: {tb_canonical} T={tb_t:g}  params[{args.sample}]={params.shape}", flush=True)

    print("Building SK ACSF descriptors / hoppings …", flush=True)
    t0 = time.time()
    descriptors, (pair_i, pair_j, pair_v) = get_acsf_sk_hopping_descriptors(
        atoms, M=M, W=W, r_cut=DEFAULT_TB_RCUT
    )
    tb_model = create_tb_model(tb_canonical, {"M": M, "W": W, "r_cut": DEFAULT_TB_RCUT})
    hoppings = np.asarray(tb_model(descriptors, params), dtype=np.float64)
    pair_i = np.asarray(pair_i, dtype=np.int64)
    pair_j = np.asarray(pair_j, dtype=np.int64)
    pair_v = np.asarray(pair_v, dtype=np.float64)
    print(f"  descriptors done in {time.time()-t0:.1f}s  n_pairs={len(pair_i)}", flush=True)

    N = len(atoms)
    nocc = N // 2

    # One full diagonalization at Γ to fix E_F (half-filling).
    print("Full eigh at Γ for E_F …", flush=True)
    _init_worker(
        hoppings, pair_v, pair_i, pair_j, pos, N, 0.0,
        e_target, args.broadening, args.eig_window,
    )
    H0 = _build_H(np.zeros(3, dtype=np.float64))
    w0 = scipy_eigh(H0, eigvals_only=True, check_finite=False, overwrite_a=True)
    fermi_level = float((w0[nocc] + w0[nocc - 1]) / 2.0)
    del H0, w0
    print(
        f"  E_F = {fermi_level:.4f} eV  "
        f"(windowed eigh around E_F{e_target:+g} ± {args.eig_window:g} eV; "
        f"{args.workers} workers)",
        flush=True,
    )

    Imap = np.zeros((args.n_ky, args.n_kx), dtype=float)
    t_loop = time.time()
    print(f"Computing {n_k} intensities at E−E_F={e_target:g} eV …", flush=True)
    done = 0
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(
            hoppings, pair_v, pair_i, pair_j, pos, N, fermi_level,
            e_target, args.broadening, args.eig_window,
        ),
    ) as pool:
        futures = {pool.submit(_intensity_one, ik, kvec[ik]): ik for ik in range(n_k)}
        for fut in as_completed(futures):
            ik, I = fut.result()
            iy, ix = divmod(ik, args.n_kx)
            Imap[iy, ix] = I
            done += 1
            if done % 20 == 0 or done == 1 or done == n_k:
                rate = done / max(time.time() - t_loop, 1e-9)
                eta = (n_k - done) / max(rate, 1e-9)
                print(
                    f"  {done}/{n_k}  I={I:.4g}  {rate:.2f} k/s  ETA {eta/60:.1f} min",
                    flush=True,
                )

    K, Kp = graphene_K_Kprime_cart()
    a = DEFAULT_ARPES_A_GRAPHENE
    cell = np.array(
        [[a, 0, 0], [a / 2, a * np.sqrt(3) / 2, 0], [0, 0, 20]], dtype=float
    )
    vol = float(np.dot(cell[0], np.cross(cell[1], cell[2])))
    b1 = 2 * np.pi * np.cross(cell[1], cell[2]) / vol
    b2 = 2 * np.pi * np.cross(cell[2], cell[0]) / vol
    bz = hex_bz_vertices(b1, b2)

    out_dir = (
        DEFAULT_BANDS_DIR / args.model / t_label
        / f"{tb_canonical}_tbT{tb_t:g}" / f"theta{theta:g}deg"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = imap_basename(e_target, args.sample)
    np.savez_compressed(
        out_dir / f"{stem}.npz",
        kx=kx_grid,
        ky=ky_grid,
        Imap=Imap,
        E_target=e_target,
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
        rf"Model ARPES $I(k_x,k_y)$ at $E-E_F={e_target:g}$ eV"
        + rf"  (θ={theta:g}°, sample {args.sample:04d}, "
        + rf"{args.n_kx}×{args.n_ky} Fig4e4 window)"
    )
    fig.colorbar(im, ax=ax, label=r"$I$ (arb.)", fraction=0.046, pad=0.04)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax.set_xlim(-0.5, 2.6)
    ax.set_ylim(-0.5, 2.6)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.25)

    out_png = out_dir / f"{stem}.png"
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_png}", flush=True)
    print(f"I min/max = {Imap.min():.4g} / {Imap.max():.4g}", flush=True)


if __name__ == "__main__":
    main()
