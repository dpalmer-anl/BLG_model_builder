#!/usr/bin/env python3
"""CV mean RMSE vs hyperparameters / n_params (POD / ACSF), Bayes-factor style.

POD: mean CV RMSE vs 2-body radial basis count, one curve per
``(n3r, n3a)`` / ``N_3b = n3r·n3a`` group; also scatter vs ``n_params``.

ACSF_hoppings_sk: mean CV RMSE vs ``M``, one curve per ``W``; also
scatter vs ``n_params``.

Error bars span the per-fold RMSE min–max around the mean
(asymmetric: ``mean−min`` / ``max−mean``).
Selected-model legends use ``POD(n_2br=…)`` / ``BDTB(M=…, W=…)``.
Titles are omitted.

Examples
--------
::

    python visualizations/plot_cv_rmse_hyperparams.py
    python visualizations/plot_cv_rmse_hyperparams.py --cv-dir ensembles/cv
"""
from __future__ import annotations

import argparse
import csv
import os
import pickle
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
UQ_DIR = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(UQ_DIR) not in sys.path:
    sys.path.insert(0, str(UQ_DIR))

from plot_bayes_factor import (  # noqa: E402
    CSFONT,
    _HYPERPARAM_ERRORBAR_KW,
    _HYPERPARAM_FIGSIZE,
    _POD_TWO_BODY_RADIAL_GRID,
    _acsf_hyperparam_selected_label,
    _mark_selected_model_on_ax,
    _pod_hyperparam_selected_label,
    _save_hyperparam_figure,
    _style_hyperparam_axes,
)

# CV RMSE figures use Bayes-factor fonts + 5 pt.
_CV_FONTSIZE = int(CSFONT["size"]) + 5
plt.rcParams.update(
    {
        "font.family": CSFONT["fontname"],
        "font.size": _CV_FONTSIZE,
        "axes.labelsize": _CV_FONTSIZE,
        "axes.titlesize": _CV_FONTSIZE,
        "legend.fontsize": _CV_FONTSIZE,
        "xtick.labelsize": _CV_FONTSIZE,
        "ytick.labelsize": _CV_FONTSIZE,
    }
)

DEFAULT_CV_DIR = UQ_DIR / "ensembles" / "cv"
DEFAULT_FIGURES_DIR = DEFAULT_CV_DIR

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


def _fold_rmse_spread(rmse_se: float, n_splits: int) -> float:
    """Sample std of fold RMSE from reported SE = std/√n."""
    if not np.isfinite(rmse_se) or n_splits < 1:
        return 0.0
    return float(rmse_se) * float(np.sqrt(n_splits))


def _fold_rmse_minmax_errors(
    mean: float,
    fold_rmse: Sequence[float],
) -> Tuple[float, float]:
    """Asymmetric errorbar lengths: mean−min and max−mean over folds."""
    vals = np.asarray(fold_rmse, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0 or not np.isfinite(mean):
        return 0.0, 0.0
    lo = float(np.min(vals))
    hi = float(np.max(vals))
    return max(0.0, float(mean) - lo), max(0.0, hi - float(mean))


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


def attach_fold_rmse_minmax(
    rows: Sequence[Dict[str, Any]],
    cv_dir: Path,
) -> List[Dict[str, Any]]:
    """Add fold RMSE list and min/max errorbar lengths from CV pickles."""
    out: List[Dict[str, Any]] = []
    for row in rows:
        rec = dict(row)
        folds = _load_fold_rmse(cv_dir, str(rec["model_name"]))
        mean = float(rec["rmse_mean"])
        if folds is not None:
            rec["fold_rmse"] = folds
            err_lo, err_hi = _fold_rmse_minmax_errors(mean, folds)
        else:
            # Fallback: symmetric fold-std if pickle is missing.
            spread = float(rec.get("rmse_spread", 0.0) or 0.0)
            err_lo = err_hi = spread
        rec["rmse_err_lo"] = err_lo
        rec["rmse_err_hi"] = err_hi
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
            n_splits = int(float(raw.get("n_splits", 0) or 0))
            rows.append(
                {
                    "family": str(raw.get("family", "")),
                    "model_name": str(raw["model_name"]),
                    "n_params": int(float(raw.get("n_params", 0) or 0)),
                    "n_splits": n_splits,
                    "rmse_mean": mean,
                    "rmse_se": se if np.isfinite(se) else 0.0,
                    "rmse_spread": _fold_rmse_spread(
                        se if np.isfinite(se) else 0.0, n_splits,
                    ),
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


def plot_pod_cv_rmse_vs_two_body(
    pod_records: Sequence[Dict[str, Any]],
    figures_dir: Path,
    *,
    dpi: int = 150,
) -> Optional[Path]:
    if not pod_records:
        print("No POD CV records to plot.", flush=True)
        return None

    groups: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
    for rec in pod_records:
        key = (int(rec["three_body_radial"]), int(rec["three_body_angular"]))
        groups.setdefault(key, []).append(rec)

    # Slightly wider for the multi-line POD selected-model legend.
    fig_w, fig_h = _HYPERPARAM_FIGSIZE
    fig, ax = plt.subplots(figsize=(fig_w + 1.5, fig_h))
    for (n3r, n3a) in sorted(groups):
        pts = sorted(groups[(n3r, n3a)], key=lambda r: int(r["two_body_radial"]))
        x = np.array([int(p["two_body_radial"]) for p in pts], dtype=float)
        y = np.array([float(p["rmse_mean"]) for p in pts], dtype=float)
        err_lo = np.array(
            [float(p.get("rmse_err_lo", p.get("rmse_spread", 0.0))) for p in pts],
            dtype=float,
        )
        err_hi = np.array(
            [float(p.get("rmse_err_hi", p.get("rmse_spread", 0.0))) for p in pts],
            dtype=float,
        )
        ax.errorbar(
            x,
            y,
            yerr=np.vstack([err_lo, err_hi]),
            label=rf"$N_{{\mathrm{{3b}}}}={int(n3r) * int(n3a)}$",
            **_HYPERPARAM_ERRORBAR_KW,
        )

    sel = min(pod_records, key=lambda r: float(r["rmse_mean"]))
    _mark_selected_model_on_ax(
        ax,
        float(sel["two_body_radial"]),
        float(sel["rmse_mean"]),
        label=_pod_hyperparam_selected_label(sel),
    )

    _style_hyperparam_axes(
        ax,
        fig,
        xlabel=r"$n_{\mathrm{rad}}$ (2-body radial basis functions)",
        ylabel=r"CV RMSE (eV/atom)",
        log_y=False,
        show_title=False,
        legend_outside=True,
        title="",
        xticks=_POD_TWO_BODY_RADIAL_GRID,
        xlim=(
            min(_POD_TWO_BODY_RADIAL_GRID) - 0.5,
            max(_POD_TWO_BODY_RADIAL_GRID) + 0.5,
        ),
    )

    figures_dir.mkdir(parents=True, exist_ok=True)
    out = figures_dir / "POD_energy_cv_rmse_vs_two_body_radial.png"
    _save_hyperparam_figure(
        fig,
        str(out),
        dpi=dpi,
        n_records=len(pod_records),
        n_groups=len(groups),
    )
    folds = sel.get("fold_rmse")
    if isinstance(folds, (list, tuple)) and folds:
        fmin, fmax = float(np.min(folds)), float(np.max(folds))
        print(
            f"  minimum CV RMSE {sel['rmse_mean']:.6g} "
            f"(fold min–max {fmin:.6g}–{fmax:.6g}) at {sel['model_name']}",
            flush=True,
        )
    else:
        print(
            f"  minimum CV RMSE {sel['rmse_mean']:.6g} at {sel['model_name']}",
            flush=True,
        )
    return out


def plot_acsf_cv_rmse_vs_M(
    acsf_records: Sequence[Dict[str, Any]],
    figures_dir: Path,
    *,
    dpi: int = 150,
) -> Optional[Path]:
    if not acsf_records:
        print("No ACSF CV records to plot.", flush=True)
        return None

    groups: Dict[int, List[Dict[str, Any]]] = {}
    for rec in acsf_records:
        groups.setdefault(int(rec["W"]), []).append(rec)

    fig_w, fig_h = _HYPERPARAM_FIGSIZE
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    for w_val in sorted(groups):
        pts = sorted(groups[w_val], key=lambda r: int(r["M"]))
        x = np.array([int(p["M"]) for p in pts], dtype=float)
        y = np.array([float(p["rmse_mean"]) for p in pts], dtype=float)
        err_lo = np.array(
            [float(p.get("rmse_err_lo", p.get("rmse_spread", 0.0))) for p in pts],
            dtype=float,
        )
        err_hi = np.array(
            [float(p.get("rmse_err_hi", p.get("rmse_spread", 0.0))) for p in pts],
            dtype=float,
        )
        ax.errorbar(
            x,
            y,
            yerr=np.vstack([err_lo, err_hi]),
            label=rf"$W={w_val}$",
            **_HYPERPARAM_ERRORBAR_KW,
        )

    sel = min(acsf_records, key=lambda r: float(r["rmse_mean"]))
    _mark_selected_model_on_ax(
        ax,
        float(sel["M"]),
        float(sel["rmse_mean"]),
        label=_acsf_hyperparam_selected_label(sel),
    )

    m_grid = sorted({int(r["M"]) for r in acsf_records})
    m_xlim = (min(m_grid) - 0.5, max(m_grid) + 0.5) if m_grid else None
    _style_hyperparam_axes(
        ax,
        fig,
        xlabel=r"$M$ (radial basis functions)",
        ylabel=r"CV hopping RMSE",
        log_y=False,
        show_title=False,
        legend_outside=True,
        title="",
        xticks=m_grid or None,
        xlim=m_xlim,
    )

    figures_dir.mkdir(parents=True, exist_ok=True)
    out = figures_dir / "ACSF_hoppings_sk_cv_rmse_vs_M.png"
    _save_hyperparam_figure(
        fig,
        str(out),
        dpi=dpi,
        n_records=len(acsf_records),
        n_groups=len(groups),
    )
    folds = sel.get("fold_rmse")
    if isinstance(folds, (list, tuple)) and folds:
        fmin, fmax = float(np.min(folds)), float(np.max(folds))
        print(
            f"  minimum CV RMSE {sel['rmse_mean']:.6g} "
            f"(fold min–max {fmin:.6g}–{fmax:.6g}) at {sel['model_name']}",
            flush=True,
        )
    else:
        print(
            f"  minimum CV RMSE {sel['rmse_mean']:.6g} at {sel['model_name']}",
            flush=True,
        )
    return out


_CV_N_PARAMS_ERRORBAR_KW = dict(
    fmt="o",
    lw=1.0,
    markersize=6,
    capsize=3,
    color="#1f77b4",
    ecolor="#1f77b4",
    elinewidth=1.0,
    linestyle="none",
)

# Shared canvas / axes box for POD and ACSF vs-n_params figures so LaTeX
# side-by-side placement keeps equal black-box (axes) heights.
_CV_N_PARAMS_FIGSIZE = (12.0, 8.0)
# [left, bottom, width, height] in figure fraction (legend sits inside axes).
_CV_N_PARAMS_AXES_POS = (0.14, 0.12, 0.80, 0.82)


def plot_cv_rmse_vs_n_params(
    records: Sequence[Dict[str, Any]],
    figures_dir: Path,
    *,
    family: str,
    ylabel: str,
    selected_label_fn,
    out_name: str,
    dpi: int = 150,
    xlim: Optional[Tuple[float, float]] = None,
) -> Optional[Path]:
    """Scatter CV mean RMSE vs number of parameters; mark the minimum."""
    if not records:
        print(f"No {family} CV records for n_params plot.", flush=True)
        return None

    k = np.asarray([float(r["n_params"]) for r in records], dtype=float)
    mu = np.asarray([float(r["rmse_mean"]) for r in records], dtype=float)
    err_lo = np.asarray(
        [float(r.get("rmse_err_lo", r.get("rmse_spread", 0.0))) for r in records],
        dtype=float,
    )
    err_hi = np.asarray(
        [float(r.get("rmse_err_hi", r.get("rmse_spread", 0.0))) for r in records],
        dtype=float,
    )
    yerr = np.vstack([err_lo, err_hi])
    sel = min(records, key=lambda r: float(r["rmse_mean"]))

    fig, ax = plt.subplots(figsize=_CV_N_PARAMS_FIGSIZE)
    ax.errorbar(
        k,
        mu,
        yerr=yerr,
        zorder=3,
        **_CV_N_PARAMS_ERRORBAR_KW,
    )
    _mark_selected_model_on_ax(
        ax,
        float(sel["n_params"]),
        float(sel["rmse_mean"]),
        label=selected_label_fn(sel),
    )
    ax.set_xlabel("Number of parameters")
    ax.set_ylabel(ylabel)
    if xlim is not None:
        ax.set_xlim(float(xlim[0]), float(xlim[1]))
    ax.grid(True, alpha=0.3)
    # Fixed axes position (same for POD and ACSF); legend inside the axes box.
    ax.set_position(_CV_N_PARAMS_AXES_POS)
    legend_loc = "upper left" if family == "POD_energy" else "upper right"
    ax.legend(loc=legend_loc, frameon=False)

    figures_dir.mkdir(parents=True, exist_ok=True)
    out = figures_dir / out_name
    # Fixed canvas (no tight crop) so both PNGs share identical pixel size /
    # axes-box height under the same LaTeX ``includegraphics`` width.
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        suffix=out.suffix or ".png",
        prefix=f".{out.stem}_",
        dir=str(out.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        fig.savefig(tmp_path, dpi=dpi, bbox_inches=None, pad_inches=0.0)
        os.replace(tmp_path, out)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        fig.savefig(out, dpi=dpi, bbox_inches=None, pad_inches=0.0)
    plt.close(fig)
    ax_h_in = _CV_N_PARAMS_FIGSIZE[1] * _CV_N_PARAMS_AXES_POS[3]
    print(
        f"Wrote {out}  ({len(records)} models; axes height {ax_h_in:.3f} in, "
        f"canvas {_CV_N_PARAMS_FIGSIZE[0]:.1f}x{_CV_N_PARAMS_FIGSIZE[1]:.1f} in)",
        flush=True,
    )
    folds = sel.get("fold_rmse")
    if isinstance(folds, (list, tuple)) and folds:
        fmin, fmax = float(np.min(folds)), float(np.max(folds))
        print(
            f"  minimum CV RMSE {sel['rmse_mean']:.6g} "
            f"(fold min–max {fmin:.6g}–{fmax:.6g}) at {sel['model_name']} "
            f"(n_params={int(sel['n_params'])})",
            flush=True,
        )
    else:
        print(
            f"  minimum CV RMSE {sel['rmse_mean']:.6g} at {sel['model_name']} "
            f"(n_params={int(sel['n_params'])})",
            flush=True,
        )
    return out


def main() -> None:
    p = argparse.ArgumentParser(
        description="Plot CV mean RMSE vs hyperparameters / n_params (POD / ACSF).",
    )
    p.add_argument(
        "--cv-dir",
        type=Path,
        default=DEFAULT_CV_DIR,
        help="Directory with *_cv_summary.csv (default: ensembles/cv).",
    )
    p.add_argument(
        "--figures-dir",
        type=Path,
        default=None,
        help="Output directory for PNGs (default: --cv-dir).",
    )
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument(
        "--family",
        choices=("pod", "acsf", "both"),
        default="both",
    )
    args = p.parse_args()

    os.chdir(UQ_DIR)
    cv_dir = Path(args.cv_dir)
    figures_dir = Path(args.figures_dir) if args.figures_dir else cv_dir

    if args.family in ("pod", "both"):
        pod_csv = cv_dir / "POD_energy_cv_summary.csv"
        if not pod_csv.is_file():
            print(f"Missing {pod_csv}", flush=True)
        else:
            pod_recs = attach_fold_rmse_minmax(
                parse_pod_cv_records(load_cv_summary(pod_csv)),
                cv_dir,
            )
            print(f"POD CV records: {len(pod_recs)}", flush=True)
            plot_pod_cv_rmse_vs_two_body(pod_recs, figures_dir, dpi=int(args.dpi))
            plot_cv_rmse_vs_n_params(
                pod_recs,
                figures_dir,
                family="POD_energy",
                ylabel=r"CV RMSE (eV/atom)",
                selected_label_fn=_pod_hyperparam_selected_label,
                out_name="POD_energy_cv_rmse_vs_complexity.png",
                dpi=int(args.dpi),
            )

    if args.family in ("acsf", "both"):
        acsf_csv = cv_dir / "ACSF_hoppings_sk_cv_summary.csv"
        if not acsf_csv.is_file():
            print(f"Missing {acsf_csv}", flush=True)
        else:
            acsf_recs = attach_fold_rmse_minmax(
                parse_acsf_cv_records(load_cv_summary(acsf_csv)),
                cv_dir,
            )
            print(f"ACSF CV records: {len(acsf_recs)}", flush=True)
            plot_acsf_cv_rmse_vs_M(acsf_recs, figures_dir, dpi=int(args.dpi))
            acsf_n = [int(r["n_params"]) for r in acsf_recs]
            acsf_xlim = (
                (float(min(acsf_n)), float(max(acsf_n)) * 1.05) if acsf_n else None
            )
            plot_cv_rmse_vs_n_params(
                acsf_recs,
                figures_dir,
                family="ACSF_hoppings_sk",
                ylabel=r"CV RMSE (eV)",
                selected_label_fn=_acsf_hyperparam_selected_label,
                out_name="ACSF_hoppings_sk_cv_rmse_vs_complexity.png",
                dpi=int(args.dpi),
                xlim=acsf_xlim,
            )


if __name__ == "__main__":
    main()
