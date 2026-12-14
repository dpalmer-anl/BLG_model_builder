#!/usr/bin/env python3
r"""
Quantitative comparison of the TB "cut V" ARPES dispersion with the
experimental p1/p2 remote bands of Li et al., Nat. Mater. 23, 1070 (2024).

Reads the .npz written by ``plot_arpes_cutV_tblg.py``.

The model is theta = 2.88 deg while the experiment is theta = 2.60 deg, and the
relaxed supercell has a = 2.4694 A (|K| = 1.6963 A^-1) against a = 2.46 A
(|K| = 1.7028 A^-1) for the experiment.  Comparing at equal ky therefore mixes
in two geometric offsets.  The physically meaningful abscissa is the distance
from the Dirac cone along the cut,

    kappa(ky) = sqrt( (k_theta/2)^2 + (ky - |K|)^2 ),   k_theta = 2|K| sin(theta/2)

which is the same for both layers on the kx = 0 bisector.  Panels are produced
both versus ky (raw) and versus kappa (aligned).

The cut-V NPZ is either given with ``--npz`` or located from ``--model`` /
``--tb-model`` / ``--theta`` under
``bands/arpes_band_gap/<model>/T*/<tb>_tbT*/theta<θ>deg/`` in the results
directory.  Outputs (``*_vs_experiment.png``, ``*_dispersion_fit.npz``) are
written next to the NPZ.

Example
-------
::

    python plot_arpes_cutV_vs_experiment.py --model POD_energy_POD_index_15_8bb97b2162397248
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks

from blg_model_builder.paths import enter_results_dir
from plot_arpes_cutV_tblg import (
    DEFAULT_EXPERIMENT_CSV,
    DEFAULT_THETA,
    EXP_THETA,
    load_experiment,
)
from plot_arpes_tblg_band_gap import add_arpes_structure_args, find_arpes_theta_dir

A_EXP = 2.46
DEFAULT_CUT_NPZ_NAME = "arpes_cutV_kx0_ky1.5-1.7.npz"


def kappa(ky: np.ndarray, K_mag: float, dk_theta: float) -> np.ndarray:
    """Distance from either Dirac cone for a point (0, ky) on the bisector."""
    return np.sqrt((0.5 * dk_theta) ** 2 + (np.asarray(ky) - K_mag) ** 2)


def edc_two_peaks(e_grid, edc, e_max=-0.12, rel_height=0.04):
    """Energies and heights of the two strongest EDC maxima below *e_max*.

    Returns ``(energies, heights)`` sorted by ascending energy, so index 0 is
    the deeper band (p1) and index 1 the shallower one (p2).
    """
    m = e_grid < e_max
    e, y = e_grid[m], edc[m]
    if y.max() <= 0:
        return np.array([]), np.array([])
    idx, _ = find_peaks(y, height=rel_height * y.max())
    if idx.size == 0:
        return np.array([]), np.array([])
    top = idx[np.argsort(y[idx])[::-1][:2]]
    o = np.argsort(e[top])
    return e[top][o], y[top][o]


# Benchmarks of the same TB model on ideal structures (monolayer / Bernal bilayer)
TB_VF_MONOLAYER = 5.42    # eV*A  (graphene: 6.1-6.6 DFT, 6.6-7.4 ARPES)
TB_GAMMA1_AB = 0.31       # eV    (Bernal bilayer: 0.38-0.40)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_arpes_structure_args(ap, default_theta=DEFAULT_THETA)
    ap.add_argument("--npz", type=Path, default=None,
                    help="cut-V NPZ from plot_arpes_cutV_tblg.py (default: "
                         f"<theta dir>/{DEFAULT_CUT_NPZ_NAME})")
    ap.add_argument("--experiment-csv", type=Path, default=DEFAULT_EXPERIMENT_CSV)
    ap.add_argument("--kz", type=float, default=5.0)
    ap.add_argument("--ky-edc", type=float, default=1.61)
    args = ap.parse_args()

    enter_results_dir()
    theta_model = float(args.theta)
    npz = args.npz or find_arpes_theta_dir(
        args.model, args.tb_model, theta_model, args.temperature, args.tb_temperature,
    ) / DEFAULT_CUT_NPZ_NAME
    d = np.load(npz)
    ky = d["ky"]
    e_grid = d["e_grid"]
    kz_list = list(d["kz_list"])
    j = int(np.argmin(np.abs(np.asarray(kz_list) - args.kz)))
    I = d["I_kz"][j]
    K_m = float(d["K_mag"])
    dk_m = float(d["dk_theta"])
    c_int = float(d["c_interlayer"])
    print(f"model : theta={theta_model:g}°  |K|={K_m:.5f}  k_theta={dk_m:.5f}  "
          f"c={c_int:.4f} A   (p_z={kz_list[j]:g} A^-1)")

    K_e = 4.0 * np.pi / (3.0 * A_EXP)
    dk_e = 2.0 * K_e * np.sin(np.radians(EXP_THETA) / 2.0)
    print(f"exp.  : theta={EXP_THETA:g}°  |K|={K_e:.5f}  k_theta={dk_e:.5f}")

    # ---- model p1/p2 dispersion from EDC peaks ----
    mp1, mp2, mky, h1, h2 = [], [], [], [], []
    for i in range(len(ky)):
        pk, ht = edc_two_peaks(e_grid, I[i] / max(I[i].max(), 1e-30))
        if pk.size == 2:
            mky.append(ky[i]); mp1.append(pk[0]); mp2.append(pk[1])
            h1.append(ht[0]); h2.append(ht[1])
    mky = np.asarray(mky); mp1 = np.asarray(mp1); mp2 = np.asarray(mp2)
    h1 = np.asarray(h1); h2 = np.asarray(h2)
    print(f"model p1/p2 resolved at {len(mky)}/{len(ky)} k-points")
    ratio = h2 / np.maximum(h1, 1e-30)
    print(f"model I(p2)/I(p1) = {ratio.min():.2f} .. {ratio.max():.2f} "
          f"(median {np.median(ratio):.2f})  -> p2 "
          f"{'stronger' if np.median(ratio) > 1 else 'weaker'}; experiment has "
          f"p2 stronger at θ={EXP_THETA:.2f}°")

    exp = load_experiment(args.experiment_csv)
    kap_m = kappa(mky, K_m, dk_m)
    kap_e = {b: kappa(exp[b][0], K_e, dk_e) for b in ("p1", "p2")}

    # ---- effective Fermi velocity from the p1/p2 midpoint ----
    def hbar_vf(kap, emid):
        A = np.vstack([kap]).T
        return float(np.linalg.lstsq(A, -np.asarray(emid), rcond=None)[0][0])

    mid_m = 0.5 * (mp1 + mp2)
    vf_m = hbar_vf(kap_m, mid_m)
    # experiment: interpolate p1 onto the p2 grid where they overlap
    k_lo = max(exp["p1"][0].min(), exp["p2"][0].min())
    k_hi = min(exp["p1"][0].max(), exp["p2"][0].max())
    ke = np.linspace(k_lo, k_hi, 25)
    e1 = np.interp(ke, *exp["p1"])
    e2 = np.interp(ke, *exp["p2"])
    vf_e = hbar_vf(kappa(ke, K_e, dk_e), 0.5 * (e1 + e2))
    print(f"\nhbar*vF from p1/p2 midpoint:  model {vf_m:.3f} eV*A   "
          f"exp {vf_e:.3f} eV*A   ratio {vf_m/vf_e:.3f}")

    # ---- dE(p1,p2) ----
    dE_m = mp2 - mp1
    dE_e = e2 - e1
    i_edc = int(np.argmin(np.abs(mky - args.ky_edc)))
    print("\ndE(p1,p2):")
    print(f"  model @ ky={mky[i_edc]:.3f} (kappa={kap_m[i_edc]:.4f}) : "
          f"{1000*dE_m[i_edc]:.0f} meV   (p2={mp2[i_edc]:+.3f}, "
          f"p1={mp1[i_edc]:+.3f} eV)")
    je = int(np.argmin(np.abs(ke - args.ky_edc)))
    print(f"  exp.  @ ky={ke[je]:.3f} (kappa={kappa(ke,K_e,dk_e)[je]:.4f}) : "
          f"{1000*dE_e[je]:.0f} meV   (p2={e2[je]:+.3f}, p1={e1[je]:+.3f} eV)")
    # same kappa instead of same ky
    kap_target = kappa(np.array([args.ky_edc]), K_e, dk_e)[0]
    i_kap = int(np.argmin(np.abs(kap_m - kap_target)))
    print(f"  model @ matched kappa={kap_m[i_kap]:.4f} (ky={mky[i_kap]:.3f}) : "
          f"{1000*dE_m[i_kap]:.0f} meV")
    print(f"  => interlayer-splitting ratio model/exp = "
          f"{dE_m[i_kap]/dE_e[je]:.3f}")

    out_dir = npz.parent
    stem = npz.stem

    # ------------------------------------------------------------------ #
    fig, axs = plt.subplots(2, 2, figsize=(12.4, 9.2), constrained_layout=True)

    # (a) raw ky overlay
    ax = axs[0, 0]
    v = I / max(I.max(), 1e-30)
    ax.imshow(v.T, origin="lower", aspect="auto", cmap="magma",
              extent=[ky[0], ky[-1], e_grid[0], e_grid[-1]],
              vmin=0, vmax=1, interpolation="bilinear")
    ax.plot(mky, mp2, "w-", lw=1.2, alpha=0.9)
    ax.plot(mky, mp1, "w--", lw=1.2, alpha=0.9)
    for b, col, mk in (("p1", "#00e5ff", "o"), ("p2", "#7CFC00", "s")):
        ax.plot(*exp[b], mk, ms=5, mfc="none", mec=col, mew=1.7,
                label=f"exp. {b} (θ={EXP_THETA:g}°)")
    ax.set_xlim(ky[0], ky[-1]); ax.set_ylim(e_grid[0], 0.35)
    ax.set_xlabel(r"$k_y$ (Å$^{-1}$)  ($k_x=0$)")
    ax.set_ylabel(r"$E-E_F$ (eV)")
    ax.set_title("(a) raw comparison at equal $k_y$\n"
                 rf"model θ={theta_model:g}° ($p_z$={kz_list[j]:g} Å$^{{-1}}$), "
                 rf"exp. θ={EXP_THETA:g}°", fontsize=9)
    ax.legend(loc="lower left", fontsize=7.5, framealpha=0.85)

    # (b) aligned on the Dirac cone: E vs kappa
    ax = axs[0, 1]
    ax.plot(kap_m, mp2, "-", color="C3", lw=2, label=r"model $p_2$")
    ax.plot(kap_m, mp1, "--", color="C3", lw=2, label=r"model $p_1$")
    ax.plot(kap_e["p2"], exp["p2"][1], "s", color="C0", ms=5, mfc="none",
            mew=1.7, label=r"exp. $p_2$")
    ax.plot(kap_e["p1"], exp["p1"][1], "o", color="C0", ms=5, mfc="none",
            mew=1.7, label=r"exp. $p_1$")
    kk = np.linspace(0, max(kap_m.max(), kap_e["p2"].max()), 50)
    ax.plot(kk, -vf_m * kk, ":", color="C3", lw=1.2,
            label=rf"model $\hbar v_F$={vf_m:.2f} eV·Å")
    ax.plot(kk, -vf_e * kk, ":", color="C0", lw=1.2,
            label=rf"exp. $\hbar v_F$={vf_e:.2f} eV·Å")
    ax.set_xlabel(r"$\kappa = |\mathbf{k}-\mathbf{K}_{t,b}|$ (Å$^{-1}$)")
    ax.set_ylabel(r"$E-E_F$ (eV)")
    ax.set_title("(b) aligned on the Dirac cone\n"
                 "(removes the |K| and twist-angle offsets)", fontsize=9)
    ax.grid(alpha=0.3); ax.legend(fontsize=7.5)

    # (c) dE(p1,p2)
    ax = axs[1, 0]
    ax.plot(kap_m, 1000 * dE_m, "-o", color="C3", ms=3, label=f"model (θ={theta_model:g}°)")
    ax.plot(kappa(ke, K_e, dk_e), 1000 * dE_e, "-s", color="C0", ms=3,
            label=f"exp. (θ={EXP_THETA:.2f}°)")
    ax.axvline(kap_target, color="k", ls="--", lw=0.9)
    ax.text(kap_target, ax.get_ylim()[1], r"  exp. $k_y$=1.61", fontsize=7,
            va="top")
    ax.set_xlabel(r"$\kappa$ (Å$^{-1}$)")
    ax.set_ylabel(r"$\Delta E(p_1,p_2)$ (meV)")
    ax.set_title(r"(c) interlayer hybridisation splitting", fontsize=9)
    ax.grid(alpha=0.3); ax.legend(fontsize=8)

    # (d) energy-rescaled model
    ax = axs[1, 1]
    s = vf_e / vf_m
    ax.plot(kap_m, s * mp2, "-", color="C3", lw=2,
            label=rf"model $p_2 \times {s:.2f}$")
    ax.plot(kap_m, s * mp1, "--", color="C3", lw=2,
            label=rf"model $p_1 \times {s:.2f}$")
    ax.plot(kap_e["p2"], exp["p2"][1], "s", color="C0", ms=5, mfc="none",
            mew=1.7, label=r"exp. $p_2$")
    ax.plot(kap_e["p1"], exp["p1"][1], "o", color="C0", ms=5, mfc="none",
            mew=1.7, label=r"exp. $p_1$")
    ax.set_xlabel(r"$\kappa$ (Å$^{-1}$)")
    ax.set_ylabel(r"$E-E_F$ (eV)")
    ax.set_title(rf"(d) model energies scaled by a single factor "
                 rf"{s:.2f}" "\n(shape agrees; residual is an overall "
                 "hopping-amplitude scale)", fontsize=9)
    ax.grid(alpha=0.3); ax.legend(fontsize=7.5)
    ax.text(
        0.98, 0.04,
        "TB model on ideal structures:\n"
        rf"  $\hbar v_F$ = {TB_VF_MONOLAYER:.2f} eV·Å  "
        "(graphene 6.1–6.6 DFT)" "\n"
        rf"  $\gamma_1$ = {TB_GAMMA1_AB:.2f} eV  (Bernal 0.38–0.40)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7,
        bbox=dict(fc="w", ec="0.6", alpha=0.9, boxstyle="round,pad=0.35"),
    )

    fig.suptitle(
        "TBLG cut V ($k_x=0$): corrected ARPES matrix element vs experiment — "
        "mean relaxed structure + mean TB parameters", fontsize=11)
    p = out_dir / f"{stem}_vs_experiment.png"
    fig.savefig(p, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"\nWrote {p}")

    np.savez_compressed(
        out_dir / f"{stem}_dispersion_fit.npz",
        ky_model=mky, p1_model=mp1, p2_model=mp2, kappa_model=kap_m,
        dE_model=dE_m, ky_exp=ke, p1_exp=e1, p2_exp=e2,
        kappa_exp=kappa(ke, K_e, dk_e), dE_exp=dE_e,
        hbar_vf_model=vf_m, hbar_vf_exp=vf_e, scale=s,
        I_p1_model=h1, I_p2_model=h2,
        tb_vf_monolayer=TB_VF_MONOLAYER, tb_gamma1_ab=TB_GAMMA1_AB,
    )


if __name__ == "__main__":
    main()
