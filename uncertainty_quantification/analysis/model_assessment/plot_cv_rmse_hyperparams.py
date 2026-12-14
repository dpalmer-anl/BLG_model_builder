#!/usr/bin/env python3
"""Plot cross-validation mean RMSE versus hyperparameters and number of parameters.

Reads the CV summaries ``POD_energy_cv_summary.csv`` and
``ACSF_hoppings_sk_cv_summary.csv`` (and the per-model ``<model>_cv.pkl``
fold scores) written by ``blg_model_builder.sampling.cross_validation`` and
plots

* POD_energy: mean CV RMSE vs the 2-body radial basis count, one curve per
  3-body basis size ``N_3b = n3r * n3a``;
* ACSF_hoppings_sk: mean CV RMSE vs ``M``, one curve per ``W``;
* both: mean CV RMSE vs number of parameters.

Error bars span the per-fold RMSE minimum to maximum around the mean.  The
model with the lowest mean RMSE is circled.  Relative paths are resolved
inside the results directory (``blg_model_builder.paths.results_dir()``).

Examples
--------
::

    python plot_cv_rmse_hyperparams.py
    python plot_cv_rmse_hyperparams.py --family acsf --cv-dir ensembles/cv --figures-dir figures/cv
"""
from __future__ import annotations

import argparse
import csv
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

from blg_model_builder.paths import enter_results_dir

FONT_SIZE = 25
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "axes.titlesize": FONT_SIZE,
        "legend.fontsize": FONT_SIZE,
        "xtick.labelsize": FONT_SIZE,
        "ytick.labelsize": FONT_SIZE,
    }
)

DEFAULT_CV_DIR = Path("ensembles") / "cv"
POD_TWO_BODY_RADIAL_GRID = list(range(6, 14))

HYPERPARAM_FIGSIZE = (14.0, 8.5)
HYPERPARAM_ERRORBAR_KW = dict(fmt="o-", lw=1.8, markersize=6, capsize=3)
N_PARAMS_ERRORBAR_KW = dict(
    fmt="o",
    lw=1.0,
    markersize=6,
    capsize=3,
    color="#1f77b4",
    ecolor="#1f77b4",
    elinewidth=1.0,
    linestyle="none",
)
# Fixed canvas and axes box shared by the POD and ACSF vs-n_params figures so
# they have identical axes heights when placed side by side.
N_PARAMS_FIGSIZE = (12.0, 8.0)
N_PARAMS_AXES_POS = (0.14, 0.12, 0.80, 0.82)

_RE_POD_CV = re.compile(
    r"^POD_energy"
    r"_r2(?P<r2>\d+)"
    r"_r3(?P<r3>\d+)_a3(?P<a3>\d+)"
    r"_r4(?P<r4>\d+)_a4(?P<a4>\d+)"
    r"_r5(?P<r5>\d+)_a5(?P<a5>\d+)"
    r"(?:_rcut[\dp]+)?(?:_[0-9a-fA-F]+)?$",
    re.I,
)
_RE_ACSF_CV = re.compile(r"^ACSF_hoppings_sk_M_(?P<M>\d+)_W_(?P<W>\d+)$", re.I)


# -----------------------------------------------------------------------------
# CV records
# -----------------------------------------------------------------------------


def _fold_rmse_spread(rmse_se: float, n_splits: int) -> float:
    """Sample std of fold RMSE from the reported standard error ``std / sqrt(n)``."""
    if not np.isfinite(rmse_se) or n_splits < 1:
        return 0.0
    return float(rmse_se) * float(np.sqrt(n_splits))


def _load_fold_rmse(cv_dir: Path, model_name: str) -> Optional[List[float]]:
    path = cv_dir / f"{model_name}_cv.pkl"
    if not path.is_file():
        return None
    try:
        with open(path, "rb") as fh:
            data = pickle.load(fh)
    except Exception:
        return None
    folds = data.get("fold_rmse") if isinstance(data, dict) else None
    if not isinstance(folds, (list, tuple, np.ndarray)):
        return None
    out = [float(v) for v in folds if np.isfinite(float(v))]
    return out or None


def attach_fold_rmse_minmax(rows: Sequence[Dict[str, Any]], cv_dir: Path) -> List[Dict[str, Any]]:
    """Add fold RMSEs and asymmetric error bars (mean - min, max - mean).

    Falls back to the symmetric fold std when the CV pickle is missing.
    """
    out: List[Dict[str, Any]] = []
    for row in rows:
        rec = dict(row)
        folds = _load_fold_rmse(cv_dir, str(rec["model_name"]))
        mean = float(rec["rmse_mean"])
        if folds is not None:
            rec["fold_rmse"] = folds
            rec["rmse_err_lo"] = max(0.0, mean - float(np.min(folds)))
            rec["rmse_err_hi"] = max(0.0, float(np.max(folds)) - mean)
        else:
            rec["rmse_err_lo"] = rec["rmse_err_hi"] = float(rec.get("rmse_spread", 0.0) or 0.0)
        out.append(rec)
    return out


def load_cv_summary(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, newline="") as fh:
        for raw in csv.DictReader(fh):
            try:
                mean = float(raw["rmse_mean"])
                se = float(raw["rmse_se"])
            except (KeyError, TypeError, ValueError):
                continue
            if not np.isfinite(mean):
                continue
            se = se if np.isfinite(se) else 0.0
            n_splits = int(float(raw.get("n_splits", 0) or 0))
            rows.append(
                {
                    "family": str(raw.get("family", "")),
                    "model_name": str(raw["model_name"]),
                    "n_params": int(float(raw.get("n_params", 0) or 0)),
                    "n_splits": n_splits,
                    "rmse_mean": mean,
                    "rmse_se": se,
                    "rmse_spread": _fold_rmse_spread(se, n_splits),
                    "rmse_units": str(raw.get("rmse_units", "")),
                }
            )
    return rows


def parse_pod_cv_records(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for row in rows:
        m = _RE_POD_CV.match(row["model_name"])
        if m is None:
            continue
        rec = dict(row)
        rec["two_body_radial"] = int(m.group("r2"))
        rec["three_body_radial"] = int(m.group("r3"))
        rec["three_body_angular"] = int(m.group("a3"))
        rec["four_body_radial"] = int(m.group("r4"))
        rec["four_body_angular"] = int(m.group("a4"))
        rec["five_body_radial"] = int(m.group("r5"))
        rec["five_body_angular"] = int(m.group("a5"))
        out.append(rec)
    return out


def parse_acsf_cv_records(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for row in rows:
        m = _RE_ACSF_CV.match(row["model_name"])
        if m is None:
            continue
        rec = dict(row)
        rec["M"] = int(m.group("M"))
        rec["W"] = int(m.group("W"))
        out.append(rec)
    return out


# -----------------------------------------------------------------------------
# Plots
# -----------------------------------------------------------------------------


def pod_selected_label(rec: Dict[str, Any]) -> str:
    """Legend label with the POD radial / angular basis counts."""
    return (
        rf"POD$(n^{{(2b)}}_{{r}} = {int(rec['two_body_radial'])},$" + "\n"
        + rf"$n^{{(3b)}}_{{r}} = {int(rec['three_body_radial'])},\ "
        + rf"n^{{(3b)}}_{{a}} = {int(rec['three_body_angular'])},$" + "\n"
        + rf"$n^{{(4b)}}_{{r}} = {int(rec['four_body_radial'])},\ "
        + rf"n^{{(4b)}}_{{a}} = {int(rec['four_body_angular'])})$"
    )


def acsf_selected_label(rec: Dict[str, Any]) -> str:
    """Legend label of an ACSF Slater-Koster (BDTB) hopping model."""
    return f"BDTB(M = {int(rec['M'])}, W = {int(rec['W'])})"


def _mark_selected(ax, x: float, y: float, label: str) -> None:
    """Circle the selected model; the label appears only in the legend."""
    ax.scatter(
        [x], [y], s=320, facecolors="none", edgecolors="crimson",
        linewidths=2.4, marker="o", zorder=6, label=label,
    )


def _errorbars(records: Sequence[Dict[str, Any]]) -> np.ndarray:
    return np.vstack(
        [
            [float(r.get("rmse_err_lo", r.get("rmse_spread", 0.0))) for r in records],
            [float(r.get("rmse_err_hi", r.get("rmse_spread", 0.0))) for r in records],
        ]
    )


def _report_minimum(sel: Dict[str, Any], suffix: str = "") -> None:
    folds = sel.get("fold_rmse")
    spread = f" (fold min-max {np.min(folds):.6g}-{np.max(folds):.6g})" if folds else ""
    print(f"  minimum CV RMSE {sel['rmse_mean']:.6g}{spread} at {sel['model_name']}{suffix}", flush=True)


def plot_cv_rmse_vs_hyperparameter(
    records: Sequence[Dict[str, Any]],
    out: Path,
    *,
    x_key: str,
    group_key,
    group_label,
    selected_label,
    xlabel: str,
    ylabel: str,
    xticks: Sequence[int],
    figsize: Tuple[float, float] = HYPERPARAM_FIGSIZE,
    dpi: int = 150,
) -> Optional[Path]:
    """Mean CV RMSE vs ``rec[x_key]``, one curve per ``group_key(rec)``; legend outside."""
    if not records:
        print(f"No CV records for {out.name}.", flush=True)
        return None
    groups: Dict[Any, List[Dict[str, Any]]] = {}
    for rec in records:
        groups.setdefault(group_key(rec), []).append(rec)

    fig, ax = plt.subplots(figsize=figsize)
    for key in sorted(groups):
        pts = sorted(groups[key], key=lambda r: int(r[x_key]))
        ax.errorbar(
            [int(r[x_key]) for r in pts],
            [float(r["rmse_mean"]) for r in pts],
            yerr=_errorbars(pts),
            label=group_label(key),
            **HYPERPARAM_ERRORBAR_KW,
        )
    sel = min(records, key=lambda r: float(r["rmse_mean"]))
    _mark_selected(ax, float(sel[x_key]), float(sel["rmse_mean"]), selected_label(sel))

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xticks(list(xticks))
    ax.set_xlim(min(xticks) - 0.5, max(xticks) + 0.5)
    ax.grid(True, alpha=0.3)
    ax.legend(bbox_to_anchor=(1.02, 0.5), loc="center left", frameon=False)
    fig.tight_layout(rect=(0.0, 0.0, 0.84, 1.0))

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"Wrote {out}  ({len(records)} models, {len(groups)} grid group(s))", flush=True)
    _report_minimum(sel)
    return out


def plot_cv_rmse_vs_n_params(
    records: Sequence[Dict[str, Any]],
    out: Path,
    *,
    ylabel: str,
    selected_label,
    legend_loc: str,
    xlim: Optional[Tuple[float, float]] = None,
    dpi: int = 150,
) -> Optional[Path]:
    """Mean CV RMSE vs number of parameters on a fixed canvas; the minimum is circled."""
    if not records:
        print(f"No CV records for {out.name}.", flush=True)
        return None
    sel = min(records, key=lambda r: float(r["rmse_mean"]))
    fig, ax = plt.subplots(figsize=N_PARAMS_FIGSIZE)
    ax.errorbar(
        [float(r["n_params"]) for r in records],
        [float(r["rmse_mean"]) for r in records],
        yerr=_errorbars(records),
        zorder=3,
        **N_PARAMS_ERRORBAR_KW,
    )
    _mark_selected(ax, float(sel["n_params"]), float(sel["rmse_mean"]), selected_label(sel))
    ax.set_xlabel("Number of parameters")
    ax.set_ylabel(ylabel)
    if xlim is not None:
        ax.set_xlim(*xlim)
    ax.grid(True, alpha=0.3)
    ax.set_position(N_PARAMS_AXES_POS)
    ax.legend(loc=legend_loc, frameon=False)

    out.parent.mkdir(parents=True, exist_ok=True)
    # No tight bounding box: both families keep the same pixel size and axes box.
    fig.savefig(out, dpi=dpi, bbox_inches=None, pad_inches=0.0)
    plt.close(fig)
    print(f"Wrote {out}  ({len(records)} models)", flush=True)
    _report_minimum(sel, f" (n_params={int(sel['n_params'])})")
    return out


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--cv-dir",
        type=Path,
        default=DEFAULT_CV_DIR,
        help="Directory with *_cv_summary.csv and *_cv.pkl (default: ensembles/cv).",
    )
    p.add_argument("--figures-dir", type=Path, default=None, help="Output directory (default: --cv-dir).")
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument("--family", choices=("pod", "acsf", "both"), default="both")
    args = p.parse_args()

    enter_results_dir()
    cv_dir = args.cv_dir
    figures_dir = args.figures_dir or cv_dir

    if args.family in ("pod", "both"):
        pod_csv = cv_dir / "POD_energy_cv_summary.csv"
        if not pod_csv.is_file():
            print(f"Missing {pod_csv}", flush=True)
        else:
            pod_recs = attach_fold_rmse_minmax(parse_pod_cv_records(load_cv_summary(pod_csv)), cv_dir)
            print(f"POD CV records: {len(pod_recs)}", flush=True)
            plot_cv_rmse_vs_hyperparameter(
                pod_recs,
                figures_dir / "POD_energy_cv_rmse_vs_two_body_radial.png",
                x_key="two_body_radial",
                group_key=lambda r: (int(r["three_body_radial"]), int(r["three_body_angular"])),
                group_label=lambda n3: rf"$N_{{\mathrm{{3b}}}}={n3[0] * n3[1]}$",
                selected_label=pod_selected_label,
                xlabel=r"$n_{\mathrm{rad}}$ (2-body radial basis functions)",
                ylabel=r"CV RMSE (eV/atom)",
                xticks=POD_TWO_BODY_RADIAL_GRID,
                figsize=(HYPERPARAM_FIGSIZE[0] + 1.5, HYPERPARAM_FIGSIZE[1]),
                dpi=args.dpi,
            )
            plot_cv_rmse_vs_n_params(
                pod_recs,
                figures_dir / "POD_energy_cv_rmse_vs_complexity.png",
                ylabel=r"CV RMSE (eV/atom)",
                selected_label=pod_selected_label,
                legend_loc="upper left",
                dpi=args.dpi,
            )

    if args.family in ("acsf", "both"):
        acsf_csv = cv_dir / "ACSF_hoppings_sk_cv_summary.csv"
        if not acsf_csv.is_file():
            print(f"Missing {acsf_csv}", flush=True)
        else:
            acsf_recs = attach_fold_rmse_minmax(parse_acsf_cv_records(load_cv_summary(acsf_csv)), cv_dir)
            print(f"ACSF CV records: {len(acsf_recs)}", flush=True)
            m_grid = sorted({int(r["M"]) for r in acsf_recs})
            plot_cv_rmse_vs_hyperparameter(
                acsf_recs,
                figures_dir / "ACSF_hoppings_sk_cv_rmse_vs_M.png",
                x_key="M",
                group_key=lambda r: int(r["W"]),
                group_label=lambda w: rf"$W={w}$",
                selected_label=acsf_selected_label,
                xlabel=r"$M$ (radial basis functions)",
                ylabel=r"CV hopping RMSE",
                xticks=m_grid,
                dpi=args.dpi,
            )
            n_params = [int(r["n_params"]) for r in acsf_recs]
            plot_cv_rmse_vs_n_params(
                acsf_recs,
                figures_dir / "ACSF_hoppings_sk_cv_rmse_vs_complexity.png",
                ylabel=r"CV RMSE (eV)",
                selected_label=acsf_selected_label,
                legend_loc="upper right",
                xlim=(float(min(n_params)), float(max(n_params)) * 1.05) if n_params else None,
                dpi=args.dpi,
            )


if __name__ == "__main__":
    main()
