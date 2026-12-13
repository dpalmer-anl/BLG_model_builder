"""
Four PIT diagnostic figures for one ACSF (or other MCMC) hopping ensemble.

1. PDF + CDF of ensemble predictions for one observation.
2. Same CDF with 0.1–0.9 quantile lines.
3. Same as (2) plus a green line at the DFT observation.
4. Predicted vs empirical PIT quantiles, shaded vs the identity.

Run from ``uncertainty_quantification/``::

    python visualizations/plot_pit_quantile_diagnostics.py \\
        --models ACSF_hoppings_sk_M_12_W_5
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import plot_bayes_factor as pbf

MODEL_DEFAULT = "ACSF_hoppings_sk_M_12_W_5"
QUANTILE_LEVELS = np.arange(0.1, 1.0, 0.1)
CDF_TICK_LEVELS = np.array([0.1, 0.5, 0.9])
DFT_COLOR = "#2ca02c"


def _select_observation(
    y_ref: np.ndarray,
    forecasts: np.ndarray,
) -> int:
    """Pick a well-spread test point whose PIT sits near 0.5."""
    y_ref = np.asarray(y_ref, dtype=float).ravel()
    F = np.asarray(forecasts, dtype=float)
    pits = pbf.pit_values(y_ref, F)
    stds = np.std(F, axis=1, ddof=0)
    finite = np.isfinite(y_ref) & np.isfinite(pits) & np.isfinite(stds) & (stds > 0.0)
    if not np.any(finite):
        raise RuntimeError("No finite ensemble predictions to plot.")
    spread_cut = float(np.nanpercentile(stds[finite], 60.0))
    candidates = finite & (pits >= 0.3) & (pits <= 0.7) & (stds >= spread_cut)
    if not np.any(candidates):
        candidates = finite & (pits >= 0.2) & (pits <= 0.8)
    if not np.any(candidates):
        candidates = finite
    idx_pool = np.flatnonzero(candidates)
    return int(idx_pool[np.argmin(np.abs(pits[idx_pool] - 0.5))])


def _pdf_cdf_axes(
    samples: np.ndarray,
    *,
    xlabel: str,
) -> Tuple[plt.Figure, plt.Axes, plt.Axes, np.ndarray, np.ndarray]:
    samples = np.asarray(samples, dtype=float).ravel()
    samples = samples[np.isfinite(samples)]
    y_sorted = np.sort(samples)
    cdf = np.arange(1, y_sorted.size + 1, dtype=float) / float(y_sorted.size)
    pad = 0.08 * (float(y_sorted[-1]) - float(y_sorted[0]) or 1.0)
    x_lo, x_hi = float(y_sorted[0]) - pad, float(y_sorted[-1]) + pad

    fig, (ax_pdf, ax_cdf) = plt.subplots(1, 2, figsize=(12.0, 5.2), sharex=True)
    ax_pdf.hist(
        samples,
        bins="auto",
        density=True,
        color="C0",
        alpha=0.55,
        edgecolor="none",
    )
    ax_cdf.step(y_sorted, cdf, where="post", color="C0", lw=2.0)
    ax_pdf.set_xlim(x_lo, x_hi)
    ax_cdf.set_xlim(x_lo, x_hi)
    ax_cdf.set_ylim(0.0, 1.0)
    ax_pdf.set_xlabel(xlabel, fontdict=pbf.CSFONT)
    ax_cdf.set_xlabel(xlabel, fontdict=pbf.CSFONT)
    ax_pdf.set_ylabel("density", fontdict=pbf.CSFONT)
    ax_cdf.set_ylabel("CDF", fontdict=pbf.CSFONT)
    return fig, ax_pdf, ax_cdf, y_sorted, cdf


def _draw_quantile_lines(ax_pdf: plt.Axes, ax_cdf: plt.Axes, samples: np.ndarray) -> np.ndarray:
    qy = np.quantile(samples, QUANTILE_LEVELS)
    for xq in qy:
        ax_cdf.axvline(float(xq), color="k", ls="-", lw=1.15, zorder=3)
        ax_pdf.axvline(float(xq), color="k", ls="-", lw=1.15, zorder=3)
    return qy


def _add_cdf_top_axis(ax_cdf: plt.Axes, samples: np.ndarray) -> None:
    r"""Top x-axis labeled \(\alpha\%\), with 10, 50, 90 ticks."""
    samples = np.asarray(samples, dtype=float).ravel()
    samples = samples[np.isfinite(samples)]
    qy = np.quantile(samples, CDF_TICK_LEVELS)
    ax_top = ax_cdf.twiny()
    ax_top.set_xlim(ax_cdf.get_xlim())
    ax_top.set_xticks(qy)
    ax_top.set_xticklabels([f"{int(round(100.0 * q))}" for q in CDF_TICK_LEVELS])
    ax_top.set_xlabel(r"$\alpha\%$", fontdict=pbf.CSFONT, labelpad=10)
    ax_top.tick_params(axis="x", which="both", labelsize=pbf.CSFONT["size"])
    ax_top.xaxis.set_label_coords(0.5, 1.18)


def _draw_dft_line(
    ax_pdf: plt.Axes,
    ax_cdf: plt.Axes,
    y_dft: float,
    pit: float,
) -> None:
    ax_cdf.axvline(
        float(y_dft), color=DFT_COLOR, ls="-", lw=2.2, zorder=4, label="DFT",
    )
    ax_pdf.axvline(float(y_dft), color=DFT_COLOR, ls="-", lw=2.2, zorder=4)
    ax_cdf.plot([float(y_dft)], [float(pit)], "o", color=DFT_COLOR, ms=7, zorder=5)
    ax_cdf.legend(frameon=False, loc="lower right")


def plot_pit_quantile_diagnostics(
    model_name: str,
    *,
    figures_dir: str = "figures/calibration",
    metrics_dir: str = pbf.DEFAULT_CALIBRATION_METRICS_DIR,
    ensemble_root: str = "ensembles",
    technique: str = "mcmc",
    dpi: int = 150,
    observation_index: Optional[int] = None,
) -> Sequence[str]:
    target = pbf.resolve_target_for_model(
        model_name,
        target_arg=None,
        ensemble_root=ensemble_root,
        metrics_dir=metrics_dir,
        technique=technique,
    )
    metrics_path = pbf.metrics_npz_path(metrics_dir, model_name, technique, target)
    if not os.path.isfile(metrics_path):
        raise FileNotFoundError(f"Missing calibration metrics: {metrics_path}")
    cv, miscal, _, _ = pbf.metric_at_min_miscalibration(metrics_path, "nll")
    if not np.isfinite(cv):
        raise RuntimeError(f"No finite min-miscalibration T for {model_name}")
    pkl = pbf.mcmc_pickle_nearest_temperature(
        model_name, float(cv), ensemble_root, require_ypred=True,
    )
    if pkl is None or not os.path.isfile(pkl):
        raise FileNotFoundError(
            f"No MCMC pickle near T={cv:g} for {model_name} under {ensemble_root}"
        )
    T0_ref = pbf.resolve_T0_ref(model_name, target, ensemble_root)
    m = pbf.compute_metrics_one_file(pkl, target, technique, float(cv), T0_ref)
    y_ref = np.asarray(m["y_ref"], dtype=float).ravel()
    F = np.asarray(m["forecasts"], dtype=float)
    if F.ndim != 2 or F.shape[0] != y_ref.size:
        raise RuntimeError(
            f"Unexpected forecast shape {F.shape} vs n_obs={y_ref.size}"
        )

    idx = (
        int(observation_index)
        if observation_index is not None
        else _select_observation(y_ref, F)
    )
    if idx < 0 or idx >= y_ref.size:
        raise IndexError(f"observation index {idx} out of range 0..{y_ref.size - 1}")
    samples = F[idx]
    y_dft = float(y_ref[idx])
    pit = float(np.mean(samples <= y_dft))
    xlabel = "Hopping (eV)" if target == "hopping" else "Energy / atom (eV)"

    out_dir = os.path.join(figures_dir, model_name)
    os.makedirs(out_dir, exist_ok=True)
    t_tag = f"{float(cv):g}".replace(".", "p")
    stem = f"{model_name}_{technique}_T{t_tag}_obs{idx}"
    written: list[str] = []

    print(
        f"[pit-diagnostics] {model_name}  T={float(cv):g}  "
        f"miscalibration_area={float(miscal):.4g}  obs={idx}  "
        f"y_DFT={y_dft:.6g}  PIT={pit:.4f}  n_ens={samples.size}",
        flush=True,
    )

    fig, ax_pdf, ax_cdf, _, _ = _pdf_cdf_axes(samples, xlabel=xlabel)
    fig.tight_layout()
    p1 = os.path.join(out_dir, f"{stem}_1_pdf_cdf.png")
    pbf._savefig_png(fig, p1, dpi=dpi)
    plt.close(fig)
    written.append(p1)

    fig, ax_pdf, ax_cdf, _, _ = _pdf_cdf_axes(samples, xlabel=xlabel)
    _draw_quantile_lines(ax_pdf, ax_cdf, samples)
    _add_cdf_top_axis(ax_cdf, samples)
    fig.tight_layout()
    p2 = os.path.join(out_dir, f"{stem}_2_cdf_quantiles.png")
    pbf._savefig_png(fig, p2, dpi=dpi)
    plt.close(fig)
    written.append(p2)

    fig, ax_pdf, ax_cdf, _, _ = _pdf_cdf_axes(samples, xlabel=xlabel)
    _draw_quantile_lines(ax_pdf, ax_cdf, samples)
    _add_cdf_top_axis(ax_cdf, samples)
    _draw_dft_line(ax_pdf, ax_cdf, y_dft, pit)
    fig.tight_layout()
    p3 = os.path.join(out_dir, f"{stem}_3_cdf_quantiles_dft.png")
    pbf._savefig_png(fig, p3, dpi=dpi)
    plt.close(fig)
    written.append(p3)

    pred_q, emp_q = pbf.pit_qq_curve(y_ref, F)
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    ax.plot(emp_q, pred_q, color="C0", lw=2.0, zorder=3)
    ax.plot([0.0, 1.0], [0.0, 1.0], "k--", lw=1.2, zorder=2)
    ax.fill_between(emp_q, emp_q, pred_q, color="C0", alpha=0.28, linewidth=0, zorder=1)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("empirical quantiles", fontdict=pbf.CSFONT)
    ax.set_ylabel("predictive quantiles", fontdict=pbf.CSFONT)
    fig.tight_layout()
    p4 = os.path.join(out_dir, f"{stem}_4_pit_qq.png")
    pbf._savefig_png(fig, p4, dpi=dpi)
    plt.close(fig)
    written.append(p4)

    for path in written:
        print(f"  Wrote {path}", flush=True)
    return written


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", default=[MODEL_DEFAULT])
    p.add_argument("--figures-dir", default="figures/calibration")
    p.add_argument("--metrics-dir", default=pbf.DEFAULT_CALIBRATION_METRICS_DIR)
    p.add_argument("--ensemble-dir", default="ensembles")
    p.add_argument("--observation-index", type=int, default=None)
    args = p.parse_args()
    os.chdir(pbf.UQ_DIR)
    for name in args.models:
        plot_pit_quantile_diagnostics(
            name,
            figures_dir=args.figures_dir,
            metrics_dir=args.metrics_dir,
            ensemble_root=args.ensemble_dir,
            observation_index=args.observation_index,
        )


if __name__ == "__main__":
    main()
