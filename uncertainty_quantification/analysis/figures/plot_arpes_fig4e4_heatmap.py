#!/usr/bin/env python3
"""
plot_arpes_fig4e4_heatmap.py
============================
Re-plot the ARPES intensity map ``I(kx, ky)`` saved by
``plot_arpes_fig4e4_window_map.py`` as a 2D heat map with the graphene K
points marked (model ``K = [1/3, 2/3]``, ``K' = [2/3, 1/3]`` and the
paper-convention K along +ky).

Reads ``arpes_Imap_fig4e4_window_E<E>eV_sample<NNNN>.npz`` from
``bands/arpes_band_gap/<model>/T<T>/<tb>_tbT<T_tb>/theta<θ>deg/`` and writes
``<same name>_heatmap.png`` beside it.

Example
-------
::

    python plot_arpes_fig4e4_heatmap.py \\
        --model POD_energy_POD_index_15_8bb97b2162397248 --theta 2.88
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

from blg_model_builder.analysis.bands import DEFAULT_ARPES_A_GRAPHENE, graphene_K_Kprime_cart
from blg_model_builder.paths import enter_results_dir
from plot_arpes_fig4e4_window_map import (
    DEFAULT_E_TARGET,
    DEFAULT_THETA,
    imap_basename,
)
from plot_arpes_tblg_band_gap import add_arpes_structure_args, find_arpes_theta_dir


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_arpes_structure_args(ap, default_theta=DEFAULT_THETA)
    ap.add_argument("--sample", type=int, default=0, help="Sample index of the saved map (default: 0).")
    ap.add_argument("--e-target", type=float, default=DEFAULT_E_TARGET,
                    help=f"Energy (eV) of the saved map (default: {DEFAULT_E_TARGET:g}).")
    ap.add_argument("--dpi", type=int, default=200)
    args = ap.parse_args()
    enter_results_dir()

    theta_dir = find_arpes_theta_dir(
        args.model, args.tb_model, args.theta, args.temperature, args.tb_temperature,
    )
    npz = theta_dir / f"{imap_basename(args.e_target, args.sample)}.npz"
    d = np.load(npz)
    kx = np.asarray(d["kx"], dtype=float)
    ky = np.asarray(d["ky"], dtype=float)
    Imap = np.asarray(d["Imap"], dtype=float)
    e_target = float(d["E_target"])
    K, Kp = graphene_K_Kprime_cart()
    # Paper-style graphene K along +ky (matches the Fig. 4e4 window).
    K_paper = np.array([0.0, 4.0 * np.pi / (3.0 * DEFAULT_ARPES_A_GRAPHENE)])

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
        rf"ARPES intensity heat map  $E-E_F={e_target:g}$ eV"
        "\n"
        rf"Fig4e4 window, $\theta={args.theta:g}^\circ$, sample {args.sample:04d}, "
        rf"${Imap.shape[1]}\times{Imap.shape[0]}$"
    )
    fig.colorbar(im, ax=ax, label=r"$I(k_x,k_y)$ (arb.)", fraction=0.046, pad=0.04)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.grid(True, alpha=0.25, color="w", lw=0.4)

    out = npz.with_name(npz.stem + "_heatmap.png")
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")
    print(f"I min/max = {Imap.min():.4g} / {Imap.max():.4g}")


if __name__ == "__main__":
    main()
