#!/usr/bin/env python3
"""Compute and plot calibration metrics of MCMC and SubSamp ensembles.

``--calculate`` scores every ensemble pickle of each model with
:mod:`blg_model_builder.analysis.calibration` (CRPS, NLL, likelihood and
miscalibration area versus temperature *T* for MCMC or subsample fraction *p*
for SubSamp) and writes
``calibration_metrics/calibration_<model>_<technique>_<target>.npz``.
The plot options read those files (and compute them first if missing):

``--plot-metrics``
    each metric vs *T* or *p*; ``--compare`` overlays all models in one figure.
    Miscalibration points are colored by the control value.
``--diagnostics``
    PIT QQ plot at one grid point plus PIT QQ curves at the lowest, highest
    and min-miscalibration control value.
``--plot-mcmc-vs-subsamp``
    miscalibration area of MCMC (bottom axis ``log(T/T0)``) and SubSamp
    (top axis *p*) in one figure.
``--plot-min-miscal-histogram``
    histogram over models of the minimum miscalibration area, MCMC vs SubSamp.

Relative paths (``ensembles/``, ``calibration_metrics/``, ``figures/``) are
resolved inside the results directory (``blg_model_builder.paths.results_dir()``).

Examples
--------
::

    python plot_calibration_metrics.py --calculate --auto-discover \\
        --models 'ACSF_hoppings_sk_M_*_W_*'
    python plot_calibration_metrics.py --calculate --auto-discover --technique subsamp \\
        --models ACSF_hoppings_sk_M_10_W_0
    python plot_calibration_metrics.py --plot-metrics --compare \\
        --models 'POD_energy_POD_index*' --metric nll --metric miscalibration_area
    python plot_calibration_metrics.py --diagnostics --auto-discover \\
        --models ACSF_hoppings_sk_M_10_W_0 --temperatures 1.0
    python plot_calibration_metrics.py --plot-mcmc-vs-subsamp --plot-min-miscal-histogram \\
        --auto-discover
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm, Normalize

from blg_model_builder.analysis.calibration import (
    CALIBRATION_METRICS,
    calculate_metrics_for_model,
    compute_metrics_one_file,
    discover_control_grid,
    ensure_metrics_npz,
    load_calibration_metrics,
    load_forecasts,
    metric_std_key,
    pit_qq_curve,
    resolve_target_for_model,
)
from blg_model_builder.analysis.ensemble_io import (
    expand_model_patterns,
    metrics_npz_path,
    optimal_calibration_index,
)
from blg_model_builder.paths import enter_results_dir

CSFONT = {"fontname": "sans-serif", "size": 20}
plt.rcParams.update(
    {
        "font.family": CSFONT["fontname"],
        "font.size": CSFONT["size"],
        "axes.labelsize": CSFONT["size"],
        "axes.titlesize": CSFONT["size"],
        "legend.fontsize": CSFONT["size"],
        "xtick.labelsize": CSFONT["size"],
        "ytick.labelsize": CSFONT["size"],
    }
)
TEMPERATURE_CMAP = "viridis"
METRIC_LABELS = {"miscalibration_area": r"$\mathcal{M}$"}


def temperature_color_norm(values: np.ndarray) -> Tuple[Normalize, object]:
    """Color normalization shared by the QQ overlay and miscalibration curves.

    Logarithmic when all values are positive and span more than a factor 3.
    """
    cmap = plt.get_cmap(TEMPERATURE_CMAP)
    t = np.asarray(values, dtype=float).ravel()
    t = t[np.isfinite(t)]
    if t.size == 0:
        return Normalize(vmin=0.0, vmax=1.0), cmap
    t_min, t_max = float(np.min(t)), float(np.max(t))
    if t_min <= 0.0:
        return Normalize(vmin=t_min, vmax=max(t_max, t_min + 1e-30)), cmap
    if t_max > 3.0 * t_min:
        return LogNorm(vmin=t_min, vmax=t_max), cmap
    if t_max <= t_min:
        t_max = t_min * 1.001
    return Normalize(vmin=t_min, vmax=t_max), cmap


def _add_control_colorbar(fig, ax, norm, cmap, control_name: str) -> None:
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax)
    label = "temperature $T$" if control_name == "temperature" else control_name
    cbar.set_label(label, fontdict=CSFONT)


def common_model_label(model_names: Sequence[str]) -> str:
    """Shared underscore-delimited prefix of model names, e.g.
    ``ACSF_hoppings_sk`` for ``ACSF_hoppings_sk_M_12_W_0`` and ``ACSF_hoppings_sk_M_10_W_6``."""
    names = [str(n) for n in model_names if str(n)]
    if len(names) <= 1:
        return names[0] if names else ""
    common: List[str] = []
    for parts in zip(*(n.split("_") for n in names)):
        if len(set(parts)) != 1:
            break
        common.append(parts[0])
    return "_".join(common) if common else names[0]


def _slug(s: str) -> str:
    return re.sub(r"[^\w.\-]+", "_", str(s)).strip("_")


def plot_metric_curves(
    entries: Sequence[Tuple[str, str]],
    metric: str,
    figures_dir: str,
    x_scale: str,
    *,
    family_label: Optional[str] = None,
) -> str:
    """Plot ``metric`` vs control value for each ``(model_name, npz_path)`` entry."""
    data = [load_calibration_metrics(path) for _, path in entries]
    color_by_control = metric == "miscalibration_area"
    norm = cmap = None
    if color_by_control:
        norm, cmap = temperature_color_norm(np.concatenate([d["control_values"] for d in data]))

    fig, ax = plt.subplots(figsize=(8, 5))
    for d in data:
        x = d["control_values"]
        y = d[metric]
        yerr = d[metric_std_key(metric)]
        control_name = d["meta"].get("control_name", "control")
        if x_scale == "log":
            xplot = np.log10(np.maximum(x, 1e-300))
            xlab = r"$log(T/T_{0})$" if control_name == "temperature" else r"$\log_{10}(p)$"
        else:
            xplot, xlab = x, control_name

        if not color_by_control:
            ax.errorbar(xplot, y, yerr=yerr, marker="o", ms=4, capsize=3)
            continue
        finite = np.isfinite(xplot) & np.isfinite(y)
        ax.plot(xplot[finite], y[finite], "-", color="0.75", lw=1.0, zorder=1)
        for xp_i, y_i, ye_i, t_i in zip(xplot[finite], y[finite], yerr[finite], x[finite]):
            col = cmap(norm(float(t_i)))
            ax.errorbar(
                xp_i,
                y_i,
                yerr=ye_i if np.isfinite(ye_i) else None,
                fmt="o",
                ms=7,
                color=col,
                ecolor=col,
                elinewidth=1.2,
                capsize=3,
                zorder=3,
                markeredgecolor=col,
                markerfacecolor=col,
            )

    ax.set_xlabel(xlab)
    ax.set_ylabel(METRIC_LABELS.get(metric, metric))
    if color_by_control:
        ax.set_ylim(0.0, 1.0)
        _add_control_colorbar(fig, ax, norm, cmap, data[0]["meta"].get("control_name", "temperature"))
    fig.tight_layout()

    technique = _slug(data[0]["meta"].get("technique", "mcmc"))
    prefix = f"{_slug(family_label)}_compare" if family_label else "compare"
    os.makedirs(figures_dir, exist_ok=True)
    out = os.path.join(figures_dir, f"{prefix}_{metric}_{x_scale}_{technique}.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")
    return out


def _min_miscalibration_index(
    control_values: np.ndarray,
    paths: Sequence[str],
    target: str,
    metrics_path: str,
) -> Optional[int]:
    """Grid index of minimum miscalibration area, from the saved metrics when their
    grid matches ``control_values``, otherwise recomputed from the pickles."""
    miscal = np.full(control_values.size, np.nan)
    saved = load_calibration_metrics(metrics_path) if os.path.isfile(metrics_path) else None
    if saved is not None:
        for i, c in enumerate(control_values):
            hits = np.flatnonzero(np.isclose(saved["control_values"], c, rtol=0.0, atol=1e-6))
            if hits.size != 1:
                miscal[:] = np.nan
                break
            miscal[i] = saved["miscalibration_area"][hits[0]]
    if not np.any(np.isfinite(miscal)):
        for i, path in enumerate(paths):
            if os.path.isfile(path):
                miscal[i] = compute_metrics_one_file(path, target)["miscalibration_area"]
    return optimal_calibration_index({"control_values": control_values, "miscalibration_area": miscal})


def plot_pit_qq(y_ref: np.ndarray, Y: np.ndarray, out: str) -> None:
    """PIT QQ plot of one ensemble (empirical on x, predictive on y)."""
    predictive_q, empirical_q = pit_qq_curve(y_ref, Y.T)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(empirical_q, predictive_q, "o", ms=3, alpha=0.7)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.fill_between(empirical_q, empirical_q, predictive_q, alpha=0.25, color="C0", linewidth=0)
    ax.set_xlabel("empirical quantiles", fontdict=CSFONT)
    ax.set_ylabel("predictive quantiles", fontdict=CSFONT)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_multi_temperature_pit_qq(
    control_values: np.ndarray,
    paths: Sequence[str],
    indices: Sequence[int],
    target: str,
    control_name: str,
    out: str,
) -> None:
    """PIT QQ curves at the grid points ``indices``, colored by control value."""
    norm, cmap = temperature_color_norm(control_values)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot([0, 1], [0, 1], color="k", lw=2.0, zorder=1)
    for idx in indices:
        if not os.path.isfile(paths[idx]):
            print(f"  multi-T QQ: missing {paths[idx]}", file=sys.stderr)
            continue
        Y, y_ref = load_forecasts(paths[idx], target)
        if Y.shape[1] == 0:
            continue
        pred_q, emp_q = pit_qq_curve(y_ref, Y.T)
        ax.plot(emp_q, pred_q, "-", lw=2.0, color=cmap(norm(float(control_values[idx]))), zorder=2)
    ax.set_xlabel("empirical quantiles", fontdict=CSFONT)
    ax.set_ylabel("predictive quantiles", fontdict=CSFONT)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    _add_control_colorbar(fig, ax, norm, cmap, control_name)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def run_diagnostics(model_name: str, technique: str, target: str, args: argparse.Namespace) -> None:
    """PIT QQ plot at the selected grid point and the multi-temperature QQ overlay.

    The grid point is the one nearest the first ``--temperatures`` (MCMC) /
    ``--p-values`` (SubSamp) value, else ``--diagnostic-index``, else the
    minimum-miscalibration point, else the middle of the grid.
    """
    control_values, paths, control_name = discover_control_grid(
        model_name,
        technique,
        args.ensemble_dir,
        auto_discover=args.auto_discover,
        temperatures=args.temperatures,
        p_values=args.p_values,
        target=target,
    )
    if control_values.size == 0:
        print(f"Diagnostics: no {technique} ensembles for {model_name}", file=sys.stderr)
        return
    metrics_path = metrics_npz_path(args.metrics_dir, model_name, technique, target)
    i_opt = _min_miscalibration_index(control_values, paths, target, metrics_path)
    requested = args.temperatures if technique == "mcmc" else args.p_values
    if requested:
        idx = int(np.argmin(np.abs(control_values - float(requested[0]))))
    elif args.diagnostic_index is not None:
        idx = int(np.clip(args.diagnostic_index, 0, control_values.size - 1))
    else:
        idx = i_opt if i_opt is not None else control_values.size // 2
    cv = float(control_values[idx])
    print(f"[diagnostics] {model_name}: {control_name}={cv:g} (index {idx})", flush=True)

    sub = os.path.join(args.figures_dir, model_name)
    os.makedirs(sub, exist_ok=True)
    if not os.path.isfile(paths[idx]):
        print(f"Diagnostics: file missing {paths[idx]}", file=sys.stderr)
        return
    Y, y_ref = load_forecasts(paths[idx], target)
    if Y.shape[1] == 0:
        print("Diagnostics: insufficient data for plots", file=sys.stderr)
        return
    ctrl_tag = f"{technique}_{control_name}_{cv:g}".replace(".", "p")
    out_qq = os.path.join(sub, f"{model_name}_{ctrl_tag}_pit_qq.png")
    plot_pit_qq(y_ref, Y, out_qq)

    order = np.argsort(control_values)
    selected: List[int] = []
    for i in (i_opt if i_opt is not None else int(order[0]), int(order[0]), int(order[-1])):
        if i not in selected:
            selected.append(i)
    out_multi = os.path.join(sub, f"{model_name}_{technique}_{control_name}_pit_qq_vs_temperature.png")
    plot_multi_temperature_pit_qq(control_values, paths, selected, target, control_name, out_multi)
    print(f"Diagnostics:\n  {out_qq}\n  {out_multi}")


def plot_miscalibration_mcmc_vs_subsamp(
    model_name: str,
    mcmc_metrics_path: str,
    subsamp_metrics_path: str,
    figures_dir: str,
    *,
    dpi: int = 150,
) -> str:
    """MCMC miscalibration vs ``log(T/T0)`` (bottom axis) and SubSamp vs *p* (top axis).

    The two series keep independent x-scales (``twiny``); no T <-> p mapping is implied.
    """
    metric = "miscalibration_area"
    d_mcmc = load_calibration_metrics(mcmc_metrics_path)
    d_sub = load_calibration_metrics(subsamp_metrics_path)
    log_t = np.log10(np.maximum(d_mcmc["control_values"], 1e-300))
    p_vals = d_sub["control_values"]

    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    ax2 = ax.twiny()
    mcmc_color, subsamp_color = "tab:blue", "tab:orange"
    for axis, x, d, fmt, color, label in (
        (ax, log_t, d_mcmc, "o-", mcmc_color, "MCMC"),
        (ax2, p_vals, d_sub, "s--", subsamp_color, "SubSamp"),
    ):
        y, yerr = d[metric], d[metric_std_key(metric)]
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.any():
            axis.errorbar(
                x[ok], y[ok], yerr=yerr[ok], fmt=fmt, color=color,
                ms=6, lw=1.8, capsize=3, label=label, zorder=3,
            )

    ax.set_xlabel(r"$\log(T/T_{0})$")
    ax2.set_xlabel(r"$p$ (sampling fraction)")
    ax.set_ylabel(METRIC_LABELS[metric])
    ax.set_ylim(0.0, 1.0)
    handles, labels = [], []
    for a in (ax, ax2):
        h, lab = a.get_legend_handles_labels()
        handles.extend(h)
        labels.extend(lab)
    if handles:
        ax.legend(handles, labels, loc="best", prop={"family": CSFONT["fontname"], "size": 14})
    ax.tick_params(axis="x", colors=mcmc_color)
    ax.xaxis.label.set_color(mcmc_color)
    ax2.tick_params(axis="x", colors=subsamp_color)
    ax2.xaxis.label.set_color(subsamp_color)
    fig.tight_layout()

    os.makedirs(figures_dir, exist_ok=True)
    out = os.path.join(figures_dir, f"{_slug(model_name)}_miscalibration_mcmc_vs_subsamp_{metric}.png")
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")
    return out


def plot_min_miscalibration_histogram(
    model_names: Sequence[str],
    figures_dir: str,
    *,
    metrics_dir: str,
    target: str,
    bins: int = 40,
    dpi: int = 150,
) -> Optional[str]:
    """Histogram of each model's minimum miscalibration area for MCMC and SubSamp."""
    values: Dict[str, List[float]] = {"mcmc": [], "subsamp": []}
    for model_name in model_names:
        for technique, vals in values.items():
            path = metrics_npz_path(metrics_dir, model_name, technique, target)
            if not os.path.isfile(path):
                continue
            d = load_calibration_metrics(path)
            idx = optimal_calibration_index(d)
            if idx is not None and np.isfinite(d["miscalibration_area"][idx]):
                vals.append(float(d["miscalibration_area"][idx]))
    mcmc = np.asarray(values["mcmc"], dtype=float)
    sub = np.asarray(values["subsamp"], dtype=float)
    if mcmc.size == 0 and sub.size == 0:
        print(f"No minimum-miscalibration values under {metrics_dir!r} for {target}", file=sys.stderr)
        return None

    all_vals = np.concatenate([mcmc, sub])
    lo, hi = float(np.min(all_vals)), float(np.max(all_vals))
    if hi <= lo:
        edges = np.linspace(0.0, 1.0, int(bins) + 1)
    else:
        pad = 0.02 * (hi - lo)
        edges = np.linspace(max(0.0, lo - pad), min(1.0, hi + pad), int(bins) + 1)

    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    for vals, color, label in ((mcmc, "tab:blue", "MCMC"), (sub, "tab:orange", "SubSamp")):
        if vals.size:
            ax.hist(vals, bins=edges, alpha=0.65, color=color, edgecolor="black", linewidth=0.6, label=label)
    ax.set_xlabel(r"$\mathcal{M}_{\mathrm{min}}$")
    ax.set_ylabel("count")
    ax.set_xlim(float(edges[0]), float(edges[-1]))
    ax.legend(prop={"family": CSFONT["fontname"], "size": 14})
    fig.tight_layout()

    os.makedirs(figures_dir, exist_ok=True)
    family = _slug(common_model_label(model_names))
    out = os.path.join(figures_dir, f"{family}_min_miscalibration_histogram_{target}.png")
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(
        f"Wrote {out}  (n_MCMC={mcmc.size}, n_SubSamp={sub.size}; "
        f"mean M_MCMC={np.mean(mcmc) if mcmc.size else np.nan:.4g}, "
        f"mean M_SubSamp={np.mean(sub) if sub.size else np.nan:.4g})",
        flush=True,
    )
    return out


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--models",
        nargs="+",
        default=["ACSF_hoppings_sk_M_*_W_*"],
        help="Ensemble folder names under --ensemble-dir; glob patterns (*, ?, []) are "
        "expanded (default: all ACSF_hoppings_sk_M_*_W_*).",
    )
    p.add_argument("--technique", choices=("mcmc", "subsamp"), default="mcmc")
    p.add_argument(
        "--target",
        choices=("hopping", "energy"),
        default=None,
        help="Predicted quantity (default: inferred from the model name).",
    )
    p.add_argument("--calculate", action="store_true", help="Compute and save the metrics .npz files.")
    p.add_argument("--plot-metrics", action="store_true", help="Plot metrics vs T or p.")
    p.add_argument("--compare", action="store_true", help="With --plot-metrics: overlay all models.")
    p.add_argument(
        "--metric",
        action="append",
        choices=CALIBRATION_METRICS,
        default=None,
        help="Metric to plot (repeatable; default: all).",
    )
    p.add_argument("--x-scale", choices=("linear", "log"), default="log")
    p.add_argument("--diagnostics", action="store_true", help="PIT QQ plots for one grid point.")
    p.add_argument(
        "--diagnostic-index",
        type=int,
        default=None,
        help="Grid index for --diagnostics when --temperatures / --p-values are unset "
        "(default: minimum miscalibration).",
    )
    p.add_argument(
        "--plot-mcmc-vs-subsamp",
        action="store_true",
        help="Miscalibration area of MCMC (log T/T0) and SubSamp (p) in one figure per model.",
    )
    p.add_argument(
        "--plot-min-miscal-histogram",
        action="store_true",
        help="Histogram of per-model minimum miscalibration area, MCMC vs SubSamp.",
    )
    p.add_argument("--hist-bins", type=int, default=40)
    p.add_argument(
        "--auto-discover",
        action="store_true",
        help="Use every existing ensemble pickle as the control grid.",
    )
    p.add_argument(
        "--temperatures",
        nargs="+",
        type=float,
        default=None,
        help="MCMC temperature grid without --auto-discover; the first value also "
        "selects the --diagnostics grid point.",
    )
    p.add_argument(
        "--p-values",
        nargs="+",
        type=float,
        default=None,
        help="SubSamp fraction grid without --auto-discover; the first value also "
        "selects the --diagnostics grid point.",
    )
    p.add_argument("--metrics-dir", default="calibration_metrics")
    p.add_argument("--figures-dir", default="figures/calibration")
    p.add_argument("--ensemble-dir", default="ensembles")
    args = p.parse_args()
    if not (
        args.calculate
        or args.plot_metrics
        or args.diagnostics
        or args.plot_mcmc_vs_subsamp
        or args.plot_min_miscal_histogram
    ):
        p.error(
            "select at least one of --calculate, --plot-metrics, --diagnostics, "
            "--plot-mcmc-vs-subsamp, --plot-min-miscal-histogram"
        )

    enter_results_dir()
    models = expand_model_patterns(args.models, args.ensemble_dir)
    if not models:
        p.error("no models to process (check --models patterns and --ensemble-dir)")
    technique = args.technique
    grid_kwargs = dict(
        ensemble_dir=args.ensemble_dir,
        metrics_dir=args.metrics_dir,
        auto_discover=args.auto_discover,
        temperatures=args.temperatures,
        p_values=args.p_values,
    )

    def target_of(model_name: str) -> str:
        return resolve_target_for_model(
            model_name, target_arg=args.target, metrics_dir=args.metrics_dir, technique=technique,
        )

    for model_name in models:
        if args.calculate:
            calculate_metrics_for_model(model_name, technique, target_of(model_name), **grid_kwargs)
        if args.diagnostics:
            run_diagnostics(model_name, technique, target_of(model_name), args)

    if args.plot_metrics:
        metrics = args.metric or list(CALIBRATION_METRICS)
        entries = []
        for model_name in models:
            path = ensure_metrics_npz(model_name, technique, target_of(model_name), **grid_kwargs)
            if path is not None:
                entries.append((model_name, path))
        if not entries:
            print("No metric files to plot.", file=sys.stderr)
        elif args.compare:
            label = common_model_label([name for name, _ in entries])
            for metric in metrics:
                plot_metric_curves(entries, metric, args.figures_dir, args.x_scale, family_label=label)
        else:
            for entry in entries:
                for metric in metrics:
                    plot_metric_curves([entry], metric, os.path.join(args.figures_dir, entry[0]), args.x_scale)

    if args.plot_mcmc_vs_subsamp:
        for model_name in models:
            target = target_of(model_name)
            paths = {
                tech: ensure_metrics_npz(model_name, tech, target, **grid_kwargs)
                for tech in ("mcmc", "subsamp")
            }
            if None in paths.values():
                print(f"  skip {model_name}: need both MCMC and SubSamp metrics {paths}", file=sys.stderr)
                continue
            plot_miscalibration_mcmc_vs_subsamp(
                model_name, paths["mcmc"], paths["subsamp"], os.path.join(args.figures_dir, model_name),
            )

    if args.plot_min_miscal_histogram:
        plot_min_miscalibration_histogram(
            models,
            args.figures_dir,
            metrics_dir=args.metrics_dir,
            target=target_of(models[0]),
            bins=args.hist_bins,
        )


if __name__ == "__main__":
    main()
