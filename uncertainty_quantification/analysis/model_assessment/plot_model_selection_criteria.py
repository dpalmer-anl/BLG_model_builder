#!/usr/bin/env python3
"""Plot BIC, AIC and RMSE versus the number of model parameters.

One point per model, one figure per criterion and model family: ``POD``
(``POD_energy*`` ensembles), ``BDTB`` (``ACSF_hoppings_sk*`` ensembles) and ``Classical``
(Tersoff / Kolmogorov_Crespi / DRIP / REBO ensembles, ``+LJ_continuum`` variants share the base ensemble)
and ``TB`` (the Moon-Koshino ``MK`` and local-environment ``LETB`` / ``LETB_interlayer`` /
``LETB_intralayer_NN_val_<n>`` tight-binding ensembles; note that the interlayer / intralayer
models are fitted to subsets of the hopping data, so compare BIC / AIC only among models
that share the same data, e.g. ``MK`` vs ``LETB``).
A dotted line traces the lower convex hull and the model with the smallest
value is circled.  The criteria are computed by
:mod:`blg_model_builder.analysis.model_selection` from the MCMC ensemble at the
temperature that minimises the miscalibration area.  That temperature is read
from the MCMC calibration file
``calibration_metrics/calibration_<model>_mcmc_<target>.npz``, so run
``plot_calibration_metrics.py --calculate`` for the models first; models
without that file are skipped.

Relative paths are resolved inside the results directory
(``blg_model_builder.paths.results_dir()``).  Figures are written to
``<figures-dir>/<POD|BDTB>_<criterion>_vs_n_params_<target>_mcmc.png``.

Examples
--------
::

    python plot_model_selection_criteria.py
    python plot_model_selection_criteria.py --family acsf --models 'ACSF_hoppings_sk_M_*_W_*'
    python plot_model_selection_criteria.py --family pod --criteria bic rmse
    python plot_model_selection_criteria.py --family tb --models MK LETB
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

from blg_model_builder.analysis.calibration import resolve_target_for_model
from blg_model_builder.analysis.ensemble_io import expand_model_patterns, metrics_npz_path
from blg_model_builder.analysis.model_selection import CRITERIA, criteria_at_min_miscalibration
from blg_model_builder.models.baseline_models import is_classical_model
from blg_model_builder.models.registry import is_hopping_model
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

# (family flag, figure label, ensemble-name prefix)
FAMILIES = (
    ("pod", "POD", "POD_energy"),
    ("acsf", "BDTB", "ACSF_hoppings_sk"),
    ("classical", "Classical", None),  # Tersoff / KC / DRIP / REBO baselines
    ("tb", "TB", None),  # MK / LETB* tight-binding baselines
)
CRITERION_LABELS = {"bic": "BIC", "aic": "AIC", "rmse": "RMSE"}


def lower_convex_hull(x: np.ndarray, y: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Lower convex hull from the smallest to the largest ``x`` (Andrew's monotone chain).

    For repeated ``x`` only the lowest ``y`` is kept.  Returns ``None`` for
    fewer than two distinct ``x``.
    """
    pts = np.column_stack([x, y])
    pts = pts[np.isfinite(pts).all(axis=1)]
    pts = np.unique(pts, axis=0)
    _, first = np.unique(pts[:, 0], return_index=True)
    pts = pts[first]
    if pts.shape[0] < 2:
        return None
    chain: List[np.ndarray] = []
    for p in pts:
        while len(chain) >= 2:
            o, a = chain[-2], chain[-1]
            if (a[0] - o[0]) * (p[1] - o[1]) - (a[1] - o[1]) * (p[0] - o[0]) > 0.0:
                break
            chain.pop()
        chain.append(p)
    hull = np.asarray(chain)
    return hull[:, 0], hull[:, 1]


def plot_criterion_vs_n_params(
    records: Sequence[Dict[str, Any]],
    criterion: str,
    figures_dir: str,
    *,
    family_label: str,
    target: str,
    dpi: int = 150,
) -> Optional[str]:
    """Scatter ``criterion`` vs ``k``, overlay the lower hull and circle the minimum."""
    recs = [r for r in records if np.isfinite(r["k"]) and np.isfinite(r[criterion])]
    if not recs:
        print(f"No finite (k, {criterion}) points for {family_label}.", flush=True)
        return None
    k = np.array([r["k"] for r in recs], dtype=float)
    y = np.array([r[criterion] for r in recs], dtype=float)

    fig, ax = plt.subplots(figsize=(14.0, 8.5))
    ax.scatter(k, y, s=46, c="#1f77b4", edgecolors="none", zorder=3, label=family_label)
    hull = lower_convex_hull(k, y)
    if hull is not None:
        ax.plot(*hull, color="0.2", linestyle=":", linewidth=1.6, zorder=2)
    i_best = int(np.argmin(y))
    ax.scatter(
        [k[i_best]],
        [y[i_best]],
        s=320,
        facecolors="none",
        edgecolors="crimson",
        linewidths=2.4,
        marker="o",
        zorder=6,
        label=f"selected model (n={int(round(k[i_best]))})",
    )
    ax.set_xlabel(r"Number of parameters $k$")
    ax.set_ylabel(CRITERION_LABELS[criterion])
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", frameon=False)
    fig.tight_layout()

    os.makedirs(figures_dir, exist_ok=True)
    out = os.path.join(figures_dir, f"{family_label}_{criterion}_vs_n_params_{target}_mcmc.png")
    fig.savefig(out, dpi=dpi, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"Wrote {out}  ({len(recs)} models; minimum at {recs[i_best]['model_name']})", flush=True)
    return out


def collect_records(
    models: Sequence[str],
    *,
    metrics_dir: str,
    ensemble_dir: str,
) -> List[Dict[str, Any]]:
    """BIC / AIC / RMSE / ``k`` at minimum miscalibration for every model with MCMC metrics."""
    records = []
    for model_name in models:
        target = resolve_target_for_model(model_name, metrics_dir=metrics_dir)
        path = metrics_npz_path(metrics_dir, model_name, "mcmc", target)
        if not os.path.isfile(path):
            print(f"  skip {model_name}: no calibration metrics at {path}", file=sys.stderr)
            continue
        stats = criteria_at_min_miscalibration(path, model_name, target=target, ensemble_dir=ensemble_dir)
        print(
            f"  {model_name}: T_weight={stats['control_value']:g}  k={stats['k']:g}  "
            f"n={stats['n']:g}  BIC={stats['bic']:.4f}  AIC={stats['aic']:.4f}  "
            f"RMSE={stats['rmse']:.4g}",
            flush=True,
        )
        records.append({"model_name": model_name, "target": target, **stats})
    return records


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--models",
        nargs="+",
        default=[
            "POD_energy_POD_index*", "ACSF_hoppings_sk_M_*_W_*",
            "Tersoff*", "Kolmogorov_Crespi*", "DRIP*", "REBO*",
            "MK", "LETB*",
        ],
        help="Ensemble folder names under --ensemble-dir; glob patterns are expanded.",
    )
    p.add_argument("--family", choices=("pod", "acsf", "classical", "tb", "both"), default="both",
                   help="both = all families (default).")
    p.add_argument("--criteria", nargs="+", choices=CRITERIA, default=list(CRITERIA))
    p.add_argument("--metrics-dir", default="calibration_metrics")
    p.add_argument("--ensemble-dir", default="ensembles")
    p.add_argument("--figures-dir", default="figures/model_selection")
    p.add_argument("--dpi", type=int, default=150)
    args = p.parse_args()

    enter_results_dir()
    models = expand_model_patterns(args.models, args.ensemble_dir)
    for flag, label, prefix in FAMILIES:
        if args.family not in (flag, "both"):
            continue
        if flag == "tb":
            family_models = [
                m for m in models
                if not m.startswith(("ACSF_hoppings", "POD_energy"))
                and not is_classical_model(m) and is_hopping_model(m)
            ]
        elif prefix is None:
            family_models = [m for m in models if is_classical_model(m)]
        else:
            family_models = [m for m in models if m.startswith(prefix)]
        if not family_models:
            continue
        records = collect_records(family_models, metrics_dir=args.metrics_dir, ensemble_dir=args.ensemble_dir)
        if not records:
            continue
        for criterion in args.criteria:
            plot_criterion_vs_n_params(
                records,
                criterion,
                args.figures_dir,
                family_label=label,
                target=records[0]["target"],
                dpi=args.dpi,
            )


if __name__ == "__main__":
    main()
