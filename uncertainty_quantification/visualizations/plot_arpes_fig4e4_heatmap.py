#!/usr/bin/env python3
"""Plot saved Fig4e4-window ARPES I(kx, ky) as a 2D heat map."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

HERE = Path(__file__).resolve().parent
UQ = HERE.parent
os.chdir(UQ)
sys.path.insert(0, str(UQ))

import run_uq_propagation_bands as bands  # noqa: E402

NPZ = (
    UQ
    / "bands/arpes_band_gap"
    / "POD_energy_POD_index_15_8bb97b2162397248"
    / "T0.1"
    / "ACSF_hoppings_sk_M_9_W_6_tbT0.25"
    / "theta2.88deg"
    / "arpes_Imap_fig4e4_window_E-0.6eV_sample0000.npz"
)


def main() -> None:
    d = np.load(NPZ)
    kx = np.asarray(d["kx"], dtype=float)
    ky = np.asarray(d["ky"], dtype=float)
    Imap = np.asarray(d["Imap"], dtype=float)
    E_target = float(d["E_target"]) if "E_target" in d.files else -0.6
    K, Kp = bands.graphene_K_Kprime_cart()
    # Paper-style graphene K along +ky (matches Fig4e4 window).
    a = 2.46
    K_paper = np.array([0.0, 4.0 * np.pi / (3.0 * a)])

    dkx = 0.5 * (kx[1] - kx[0]) if len(kx) > 1 else 0.01
    dky = 0.5 * (ky[1] - ky[0]) if len(ky) > 1 else 0.01
    extent = [
        float(kx.min() - dkx),
        float(kx.max() + dkx),
        float(ky.min() - dky),
        float(ky.max() + dky),
    ]
    vmax = float(np.nanmax(Imap)) if np.isfinite(Imap).any() else 1.0

    fig, ax = plt.subplots(figsize=(6.2, 7.0), constrained_layout=True)
    im = ax.imshow(
        Imap,
        origin="lower",
        aspect="equal",
        extent=extent,
        cmap="inferno",
        norm=Normalize(vmin=0.0, vmax=vmax),
        interpolation="nearest",
    )
    ax.scatter(
        [K_paper[0]],
        [K_paper[1]],
        c="cyan",
        s=80,
        zorder=5,
        marker="x",
        linewidths=2.0,
        label=r"$K_{\mathrm{paper}}=(0,4\pi/3a)$",
    )
    ax.scatter(
        [K[0]],
        [K[1]],
        c="lime",
        s=50,
        zorder=5,
        marker="+",
        linewidths=1.5,
        label=r"$K_{\mathrm{model}}=[1/3,2/3]$",
    )
    ax.scatter(
        [Kp[0]],
        [Kp[1]],
        c="deepskyblue",
        s=50,
        zorder=5,
        marker="+",
        linewidths=1.5,
        label=r"$K'_{\mathrm{model}}=[2/3,1/3]$",
    )
    ax.set_xlabel(r"$k_x$ (Å$^{-1}$)")
    ax.set_ylabel(r"$k_y$ (Å$^{-1}$)")
    ax.set_title(
        rf"ARPES intensity heat map  $E-E_F={E_target:g}$ eV"
        "\n"
        r"Fig4e4 window, $\theta=2.88^\circ$, sample 0000, $20\times20$"
    )
    fig.colorbar(im, ax=ax, label=r"$I(k_x,k_y)$ (arb.)", fraction=0.046, pad=0.04)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.grid(True, alpha=0.25, color="w", lw=0.4)

    out = NPZ.with_name(NPZ.stem + "_heatmap.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")
    print(f"I min/max = {Imap.min():.4g} / {Imap.max():.4g}")


if __name__ == "__main__":
    main()
