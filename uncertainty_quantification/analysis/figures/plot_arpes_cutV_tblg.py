#!/usr/bin/env python3
r"""
ARPES dispersion image along the paper's "cut V" (kx = 0, ky = 1.5 -> 1.7 A^-1)
for relaxed TBLG, compared with the experimental p1/p2 remote-band dispersion
of Li et al., Nat. Mater. 23, 1070 (2024) (theta = 2.60 deg).

Why this path
-------------
The relaxed moire supercell has its supercell vector a1 along +x.  For the
(m, n) = (11, 12) commensurate cell the two graphene layers are therefore
rotated to -31.437 deg and -28.563 deg, which puts their Dirac points at

    layer 1 K : 28.563 deg, 88.563 deg, ...
    layer 2 K : 31.437 deg, 91.437 deg, ...

so Kt and Kb are bisected by the +ky axis (90 deg).  The line kx = 0 is then
exactly the paper's "cut V" through the midpoint of Kt and Kb, where the two
Dirac cones are degenerate and interlayer hybridisation splits the remote
bands into p1 (inner/deeper) and p2 (outer/shallower).

ARPES matrix element
--------------------
The TB Hamiltonian is built in the *atomic* gauge,
    H_ij(k) = sum_R t_ij(R) exp(i k . (R + r_j - r_i)),
which means the Bloch basis already carries exp(i k . r_i).  The plane-wave
final-state overlap for in-plane momentum p_par = k_par + G is then

    A_lambda(p) = sum_i c_i^lambda exp(-i G . r_i,par) exp(-i p_z z_i)

so when the Hamiltonian is diagonalised *at* k_par = p_par (G = 0) the whole
in-plane phase drops out and only the out-of-plane photon momentum survives:

    A_lambda(p) = sum_i c_i^lambda exp(-i p_z z_i).

This reproduces the layer-interference factor B_l = exp(i k_perp l c) of Eq. (1)
of the paper, which is the dominant factor setting the p1/p2 spectral weight.
The experiment used h*nu = 95-100 eV  ->  k_perp = 5.0-5.1 A^-1.

For reference the script also evaluates the previously used expression
    A = sum_i c_i exp(+i p_par . r_i,par)      (p_z = 0),
which is gauge-inconsistent (it selects G = -k_par, not a reciprocal lattice
vector) and produces speckle rather than bands.

Inputs (paths relative to the results directory)
------------------------------------------------
* Relaxed trajectories ``trajectories/relaxation/<model>/T<t>/theta<θ>deg``;
  their MIC-averaged structure is cached as ``mean_relaxed_theta<θ>deg.xyz``
  next to the outputs.
* The TB hopping ensemble ``--tb-model`` (mean parameters).
* Digitised experimental p1/p2 dispersions (``--experiment-csv``, default
  ``data/arpes_band_intensity_theta_2_60.csv``).

Outputs go to ``bands/arpes_band_gap/<model>/T<t>/<tb>_tbT<t>/theta<θ>deg/``:
``arpes_cutV_kx0_ky<min>-<max>[_tag].npz`` (read by
``plot_arpes_cutV_vs_experiment.py``) and two PNGs.

Example
-------
::

    python plot_arpes_cutV_tblg.py --model POD_energy_POD_index_15_8bb97b2162397248 \
        --tb-model ACSF_hoppings_sk_M_9_W_6 --theta 2.88
"""
from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ase.io import read as ase_read, write as ase_write
from scipy.linalg import eigh as scipy_eigh

from blg_model_builder.analysis.bands import DEFAULT_TB_RCUT, _mean_relaxed_structure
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

DEFAULT_THETA = 2.88
DEFAULT_EXPERIMENT_CSV = DATA_DIR / "arpes_band_intensity_theta_2_60.csv"
EXP_THETA = 2.60  # twist angle of the digitised experiment (Li et al. 2024)

_W: dict = {}


# --------------------------------------------------------------------------- #
# inputs
# --------------------------------------------------------------------------- #
def mean_structure(traj_dir: Path, cache_path: Path):
    """MIC-averaged relaxed structure of *traj_dir*, cached as extended XYZ."""
    if cache_path.exists():
        return ase_read(str(cache_path), index=-1)
    trajs = sorted(
        str(p) for p in traj_dir.glob("*_sample*.traj") if "_FAIL" not in p.name
    )
    print(f"averaging {len(trajs)} relaxed trajectories …", flush=True)
    atoms = _mean_relaxed_structure(trajs)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    ase_write(str(cache_path), atoms)
    return atoms


def load_experiment(path: Path) -> dict:
    """p1/p2 dispersions from the digitised figure (ky in A^-1, E-EF in eV).

    Returns ``{"p1": (ky, E), "p2": (ky, E)}`` sorted by ``ky``.
    """
    df = pd.read_csv(path)
    ky_cols = [c for c in df.columns if c.startswith("ky")]  # pandas dedups 'ky'
    out = {}
    for band, kcol, ecol in (("p2", ky_cols[0], "band p2"),
                             ("p1", ky_cols[1], "band p1")):
        k = pd.to_numeric(df[kcol], errors="coerce").to_numpy()
        e = pd.to_numeric(df[ecol], errors="coerce").to_numpy()
        m = np.isfinite(k) & np.isfinite(e)
        o = np.argsort(k[m])
        out[band] = (k[m][o], e[m][o])
    return out


# --------------------------------------------------------------------------- #
# worker
# --------------------------------------------------------------------------- #
def _init_worker(hop, pair_v, lin, pos, N, fermi, e_lo, e_hi, kz_list):
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    _W.update(
        hop=hop, pair_v=pair_v, lin=lin, pos=pos, N=int(N),
        fermi=float(fermi), e_lo=float(e_lo), e_hi=float(e_hi),
        kz_list=np.asarray(kz_list, dtype=float),
    )


def _bands_and_weights(ik: int, k_par: np.ndarray):
    """Windowed eigh at k_par; return evals and per-band ARPES weights."""
    N = _W["N"]
    ph = np.exp(1j * (_W["pair_v"] @ np.asarray(k_par, dtype=float)))
    Hf = np.zeros(N * N, dtype=np.complex128)
    np.add.at(Hf, _W["lin"], (_W["hop"] * ph).astype(np.complex128))
    H = Hf.reshape(N, N)
    H = H + H.conj().T
    lo = _W["fermi"] + _W["e_lo"]
    hi = _W["fermi"] + _W["e_hi"]
    w, v = scipy_eigh(H, subset_by_value=(lo, hi), check_finite=False, overwrite_a=True)
    if w.size == 0:
        nkz = len(_W["kz_list"])
        return ik, np.zeros(0), np.zeros((nkz, 0)), np.zeros(0), np.zeros((2, 0))

    evals = np.asarray(w, dtype=np.float64) - _W["fermi"]
    v = np.asarray(v, dtype=np.complex128)
    pos = _W["pos"]
    z = pos[:, 2]

    # Correct atomic-gauge amplitudes: A = sum_i c_i exp(-i kz z_i)
    w_kz = np.empty((len(_W["kz_list"]), v.shape[1]), dtype=np.float64)
    for j, kz in enumerate(_W["kz_list"]):
        amp = np.exp(-1j * kz * z) @ v
        w_kz[j] = np.maximum(np.real(amp * np.conj(amp)), 0.0)

    # Legacy (gauge-inconsistent) expression: A = sum_i c_i exp(+i p_par . r_i)
    amp_old = np.exp(1j * (pos @ np.asarray(k_par, dtype=float))) @ v
    w_old = np.maximum(np.real(amp_old * np.conj(amp_old)), 0.0)

    # Layer-resolved |sum c_i|^2 for diagnostics
    zmid = 0.5 * (z.min() + z.max())
    mb = z < zmid
    a_b = v[mb, :].sum(axis=0)
    a_t = v[~mb, :].sum(axis=0)
    w_layer = np.vstack([np.abs(a_b) ** 2, np.abs(a_t) ** 2])
    return ik, evals, w_kz, w_old, w_layer


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_arpes_structure_args(ap, default_theta=DEFAULT_THETA)
    ap.add_argument("--experiment-csv", type=Path, default=DEFAULT_EXPERIMENT_CSV,
                    help="digitised p1/p2 dispersions "
                         f"(default: {DEFAULT_EXPERIMENT_CSV.name} in data/)")
    ap.add_argument("--ky-min", type=float, default=1.50)
    ap.add_argument("--ky-max", type=float, default=1.70)
    ap.add_argument("--n-ky", type=int, default=41)
    ap.add_argument("--kz", type=float, default=5.0,
                    help="out-of-plane photon momentum k_perp (A^-1); 95 eV -> 5.0")
    ap.add_argument("--kz-scan", type=float, nargs="*",
                    default=[0.0, 2.5, 5.0, 7.5],
                    help="additional k_perp values for the sensitivity panel")
    ap.add_argument("--broadening", type=float, default=0.05,
                    help="Gaussian energy broadening (eV); experiment 50 meV")
    ap.add_argument("--e-lo", type=float, default=-1.70)
    ap.add_argument("--e-hi", type=float, default=0.40)
    ap.add_argument("--ky-edc", type=float, default=1.61,
                    help="ky at which dE(p1,p2) is extracted (paper uses 1.61)")
    ap.add_argument("--workers", type=int,
                    default=max(1, min(8, (os.cpu_count() or 4) - 1)))
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()

    enter_results_dir()
    theta = float(args.theta)
    kz_list = sorted(set([float(args.kz)] + [float(x) for x in args.kz_scan]))
    i_kz = kz_list.index(float(args.kz))

    traj_dir = find_relaxation_theta_dir(args.model, theta, args.temperature)
    t_label = traj_dir.parent.name
    M, W, tb_canonical, tb_t, ens = load_tb_hopping_ensemble(
        args.tb_model, args.tb_temperature,
    )
    out_dir = (DEFAULT_BANDS_DIR / args.model / t_label
               / f"{tb_canonical}_tbT{tb_t:g}" / f"theta{theta:g}deg")

    atoms = mean_structure(traj_dir, out_dir / f"mean_relaxed_theta{theta:g}deg.xyz")
    N = len(atoms)
    pos = np.asarray(atoms.get_positions(), dtype=float)
    z = pos[:, 2]
    zmid = 0.5 * (z.min() + z.max())
    c_inter = float(pos[z >= zmid, 2].mean() - pos[z < zmid, 2].mean())
    a_real = float(np.linalg.norm(np.asarray(atoms.get_cell())[0])) / np.sqrt(N // 4)
    K_mag = 4.0 * np.pi / (3.0 * a_real)
    dk_theta = 2.0 * K_mag * np.sin(np.radians(theta) / 2.0)
    print(f"mean relaxed structure: natoms={N}  a={a_real:.5f} A  "
          f"|K|={K_mag:.5f} A^-1  c={c_inter:.4f} A")
    print(f"  Kt/Kb at 90 deg -/+ {np.degrees(np.arcsin(dk_theta/2/K_mag)):.4f} deg, "
          f"|Kt-Kb| = {dk_theta:.5f} A^-1")
    print(f"  layer interference phase kz*c = {args.kz*c_inter:.3f} rad "
          f"= {np.degrees(args.kz*c_inter) % 360:.1f} deg (mod 360)")

    params = ens.mean(axis=0)
    print(f"TB {tb_canonical} T={tb_t:g}: mean of {ens.shape[0]} ensemble samples")

    t0 = time.time()
    desc, (pair_i, pair_j, pair_v) = get_acsf_sk_hopping_descriptors(
        atoms, M=M, W=W, r_cut=DEFAULT_TB_RCUT
    )
    hop = np.asarray(
        create_tb_model(tb_canonical, {"M": M, "W": W, "r_cut": DEFAULT_TB_RCUT})(
            desc, params,
        ),
        dtype=np.float64,
    )
    pair_v = np.asarray(pair_v, dtype=np.float64)
    lin = np.asarray(pair_i, np.int64) * N + np.asarray(pair_j, np.int64)
    print(f"  descriptors/hoppings in {time.time()-t0:.1f}s  n_pairs={len(lin)}")

    # Fermi level from half filling at Gamma (k-independent particle number)
    _init_worker(hop, pair_v, lin, pos, N, 0.0, -1e6, 1e6, kz_list)
    ph = np.exp(1j * (pair_v @ np.zeros(3)))
    Hf = np.zeros(N * N, dtype=np.complex128)
    np.add.at(Hf, lin, (hop * ph).astype(np.complex128))
    Hg = Hf.reshape(N, N)
    Hg = Hg + Hg.conj().T
    wg = scipy_eigh(Hg, eigvals_only=True, check_finite=False, overwrite_a=True)
    nocc = N // 2
    E_F = float(0.5 * (wg[nocc] + wg[nocc - 1]))
    del Hg, Hf
    print(f"  E_F (half filling) = {E_F:.4f} eV")

    ky = np.linspace(args.ky_min, args.ky_max, args.n_ky)
    kvec = np.column_stack([np.zeros_like(ky), ky, np.zeros_like(ky)])
    print(f"cut V: kx=0, ky {ky[0]:.3f} -> {ky[-1]:.3f} A^-1, "
          f"{len(ky)} points, {args.workers} workers", flush=True)

    evals_l, wkz_l, wold_l, wlay_l = [None] * len(ky), [None] * len(ky), \
        [None] * len(ky), [None] * len(ky)
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(hop, pair_v, lin, pos, N, E_F, args.e_lo, args.e_hi, kz_list),
    ) as pool:
        for ik, ev, wkz, wold, wlay in pool.map(
            _bands_and_weights, range(len(ky)), list(kvec)
        ):
            evals_l[ik], wkz_l[ik], wold_l[ik], wlay_l[ik] = ev, wkz, wold, wlay
            done += 1
            if done % 10 == 0 or done == len(ky):
                r = done / max(time.time() - t0, 1e-9)
                print(f"  {done}/{len(ky)}  nb={ev.size}  {r:.2f} k/s  "
                      f"ETA {(len(ky)-done)/max(r,1e-9)/60:.1f} min", flush=True)

    # ---------------- assemble I(ky, E) images ----------------
    e_grid = np.linspace(args.e_lo, args.e_hi, 420)
    n_kz = len(kz_list)
    I_kz = np.zeros((n_kz, len(ky), len(e_grid)))
    I_old = np.zeros((len(ky), len(e_grid)))
    I_lay = np.zeros((2, len(ky), len(e_grid)))
    dos = np.zeros((len(ky), len(e_grid)))
    for ik in range(len(ky)):
        ev = evals_l[ik]
        if ev.size == 0:
            continue
        G = gaussian_delta(e_grid, ev, args.broadening)  # (nb, nE)
        dos[ik] = G.sum(axis=0)
        I_old[ik] = wold_l[ik] @ G
        for j in range(n_kz):
            I_kz[j, ik] = wkz_l[ik][j] @ G
        for j in range(2):
            I_lay[j, ik] = wlay_l[ik][j] @ G

    exp = load_experiment(args.experiment_csv)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    stem = f"arpes_cutV_kx0_ky{args.ky_min:g}-{args.ky_max:g}{tag}"

    np.savez_compressed(
        out_dir / f"{stem}.npz",
        ky=ky, e_grid=e_grid, I_kz=I_kz, kz_list=np.asarray(kz_list),
        I_old=I_old, I_layer=I_lay, dos=dos, fermi_level=E_F,
        broadening=args.broadening, c_interlayer=c_inter,
        a_graphene=a_real, K_mag=K_mag, dk_theta=dk_theta,
        evals=np.array(
            [np.pad(e, (0, max(len(x) for x in evals_l) - len(e)),
                    constant_values=np.nan) for e in evals_l]
        ),
    )

    # ---------------- figure 1: main comparison ----------------
    def show(ax, img, title, cmap="magma"):
        v = img / max(img.max(), 1e-30)
        im = ax.imshow(v.T, origin="lower", aspect="auto", cmap=cmap,
                       extent=[ky[0], ky[-1], e_grid[0], e_grid[-1]],
                       vmin=0.0, vmax=1.0, interpolation="bilinear")
        ax.axhline(0.0, color="w", lw=0.7, ls=":", alpha=0.7)
        ax.set_xlabel(r"$k_y$ (Å$^{-1}$)  ($k_x=0$)")
        ax.set_title(title, fontsize=9)
        return im

    def overlay_exp(ax, legend=False):
        for band, col, mk in (("p1", "#00e5ff", "o"), ("p2", "#7CFC00", "s")):
            k, e = exp[band]
            ax.plot(k, e, mk, ms=4.5, mfc="none", mec=col, mew=1.6,
                    label=f"exp. {band} (θ={EXP_THETA:.2f}°)" if legend else None)
        if legend:
            ax.legend(loc="lower left", fontsize=7, framealpha=0.85)

    fig, axs = plt.subplots(1, 3, figsize=(14.0, 4.8), constrained_layout=True,
                            sharey=True)
    show(axs[0], I_old, "(a) previous matrix element\n"
                        r"$|\sum_i c_i e^{+i\,\mathbf{p}_\parallel\cdot\mathbf{r}_i}|^2$,"
                        r" $p_z=0$  (gauge-inconsistent)")
    show(axs[1], I_kz[kz_list.index(0.0)] if 0.0 in kz_list else I_kz[0],
         "(b) corrected matrix element, $p_z=0$\n"
         r"$|\sum_i c_i|^2$  (no layer interference)")
    im = show(axs[2], I_kz[i_kz],
              f"(c) corrected, $p_z={args.kz:g}$ Å$^{{-1}}$ (hν≈95 eV)\n"
              r"$|\sum_i c_i e^{-i p_z z_i}|^2$  (paper's $B_l$)")
    for a in axs:
        overlay_exp(a, legend=(a is axs[2]))
        a.set_xlim(ky[0], ky[-1])
        a.set_ylim(e_grid[0], e_grid[-1])
    axs[0].set_ylabel(r"$E-E_F$ (eV)")
    fig.colorbar(im, ax=axs[-1], label="norm. intensity", fraction=0.046)
    fig.suptitle(
        f"TBLG ARPES along cut V ($k_x=0$): mean relaxed θ={theta:g}° structure "
        f"+ mean {tb_canonical} params   |   circles/squares = experiment "
        f"(θ={EXP_THETA:.2f}°)",
        fontsize=10,
    )
    p1 = out_dir / f"{stem}_matrix_element_comparison.png"
    fig.savefig(p1, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {p1}")

    # ---------------- figure 2: kz sensitivity + EDC ----------------
    fig = plt.figure(figsize=(4.2 * n_kz + 4.6, 4.9), constrained_layout=True)
    gs = fig.add_gridspec(1, n_kz + 1)
    for j, kzv in enumerate(kz_list):
        ax = fig.add_subplot(gs[0, j])
        show(ax, I_kz[j], rf"$p_z={kzv:g}$ Å$^{{-1}}$   "
                          rf"($p_z c={kzv*c_inter:.2f}$ rad)")
        overlay_exp(ax, legend=(j == 0))
        if j:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel(r"$E-E_F$ (eV)")
        ax.axvline(args.ky_edc, color="w", ls="--", lw=0.8, alpha=0.8)

    ax = fig.add_subplot(gs[0, n_kz])
    j_edc = int(np.argmin(np.abs(ky - args.ky_edc)))
    peaks_report = []
    for j, kzv in enumerate(kz_list):
        edc = I_kz[j, j_edc]
        edc = edc / max(edc.max(), 1e-30)
        ax.plot(edc, e_grid, lw=1.5, label=rf"$p_z={kzv:g}$")
        pk = find_two_peaks(e_grid, edc)
        peaks_report.append((kzv, pk))
    ax.set_xlabel("norm. EDC intensity")
    ax.set_ylabel(r"$E-E_F$ (eV)")
    ax.set_title(f"EDC at $k_y={ky[j_edc]:.3f}$ Å$^{{-1}}$", fontsize=9)
    ax.grid(alpha=0.3)
    # experimental p1/p2 at this ky (linear interpolation)
    e_exp = {}
    for band in ("p1", "p2"):
        k, e = exp[band]
        o = np.argsort(k)
        e_exp[band] = float(np.interp(ky[j_edc], k[o], e[o]))
        ax.axhline(e_exp[band], color="k", ls=":", lw=1.2)
        ax.text(0.02, e_exp[band] + 0.02, f"exp. {band} = {e_exp[band]:.3f} eV",
                fontsize=7)
    dE_exp = abs(e_exp["p1"] - e_exp["p2"])
    ax.legend(fontsize=7, loc="upper right")
    fig.suptitle(
        rf"Dependence on out-of-plane photon momentum $p_z$;  experiment "
        rf"$\Delta E(p_1,p_2)\approx{1000*dE_exp:.0f}$ meV at "
        rf"$k_y={ky[j_edc]:.2f}$ Å$^{{-1}}$", fontsize=10)
    p2 = out_dir / f"{stem}_kz_scan_and_EDC.png"
    fig.savefig(p2, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {p2}")

    print(f"\nExperiment at ky={ky[j_edc]:.3f}: p2={e_exp['p2']:.3f} eV, "
          f"p1={e_exp['p1']:.3f} eV, dE={1000*dE_exp:.0f} meV")
    print("Model EDC peaks (two strongest below E_F):")
    for kzv, pk in peaks_report:
        if len(pk) == 2:
            print(f"  pz={kzv:4g}: E={pk[0]:+.3f}, {pk[1]:+.3f} eV  "
                  f"dE={1000*abs(pk[1]-pk[0]):.0f} meV")
        else:
            print(f"  pz={kzv:4g}: peaks={np.round(pk,3)}")


def find_two_peaks(e_grid: np.ndarray, edc: np.ndarray) -> np.ndarray:
    """Two strongest local maxima of an EDC at E < -0.1 eV, sorted in energy."""
    from scipy.signal import find_peaks

    m = e_grid < -0.10
    e, y = e_grid[m], edc[m]
    idx, _ = find_peaks(y, height=0.05 * max(y.max(), 1e-30))
    if idx.size < 2:
        return e[idx]
    top = idx[np.argsort(y[idx])[::-1][:2]]
    return np.sort(e[top])


if __name__ == "__main__":
    main()
