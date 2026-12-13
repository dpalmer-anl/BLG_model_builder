#!/usr/bin/env python3
"""Train/val split-seed variance of miscalibration area for ACSF_hoppings_sk.

Runs MCMC (default settings from ``EMCEE_generate_ensemble.MCMC_DEFAULTS``) for
several data-split seeds at five temperatures centered on the temperature that
minimizes miscalibration area on the existing calibration grid, then plots
mean ± std of miscalibration area vs ``log(T/T0)`` with the same styling as
``plot_bayes_factor.plot_metric_curves``.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from visualizations.plot_bayes_factor import (  # noqa: E402
    CSFONT,
    compute_metrics_one_file,
    temperature_color_norm,
)

MODEL_NAME = "ACSF_hoppings_sk_M_9_W_6"
DEFAULT_SEEDS = (42, 1, 2, 3, 4)
DEFAULT_METRICS = (
    HERE / "calibration_metrics" / f"calibration_{MODEL_NAME}_mcmc_hopping.npz"
)
DEFAULT_ENSEMBLE_ROOT = HERE / "ensembles"
DEFAULT_FIG_DIR = HERE / "figures" / "calibration" / MODEL_NAME
DEFAULT_RESULTS = (
    HERE
    / "calibration_metrics"
    / f"miscal_split_seed_study_{MODEL_NAME}.npz"
)


def pick_temperatures_around_min_miscal(
    metrics_npz: Path,
    n_below: int = 2,
    n_above: int = 2,
) -> List[float]:
    """Return T_min_miscal and neighbors on the saved calibration grid."""
    d = np.load(metrics_npz, allow_pickle=True)
    cv = np.asarray(d["control_values"], dtype=float)
    mis = np.asarray(d["miscalibration_area"], dtype=float)
    finite = np.isfinite(cv) & np.isfinite(mis)
    if not np.any(finite):
        raise RuntimeError(f"No finite miscalibration values in {metrics_npz}")
    order = np.argsort(cv)
    cv_s = cv[order]
    mis_s = mis[order]
    finite_s = finite[order]
    idx = int(np.nanargmin(np.where(finite_s, mis_s, np.inf)))
    lo = max(0, idx - n_below)
    hi = min(len(cv_s), idx + n_above + 1)
    picked = [float(t) for t in cv_s[lo:hi]]
    while len(picked) < (n_below + n_above + 1) and (lo > 0 or hi < len(cv_s)):
        if lo > 0:
            lo -= 1
        elif hi < len(cv_s):
            hi += 1
        picked = [float(t) for t in cv_s[lo:hi]]
    print(
        f"Min miscalibration at T={float(cv_s[idx]):g} "
        f"(M={float(mis_s[idx]):.6g}); study temperatures: {picked}",
        flush=True,
    )
    return picked


def ensemble_path(ensemble_root: Path, seed: int, temperature: float) -> Path:
    if int(seed) != 42:
        d = ensemble_root / MODEL_NAME / f"split_seed_{int(seed)}"
    else:
        d = ensemble_root / MODEL_NAME
    return d / f"{MODEL_NAME}_ensemble_T_{temperature}.pkl"


def ensemble_ready(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with open(path, "rb") as f:
            d = pickle.load(f)
        yp = d.get("ypred_samples_test")
        yd = d.get("ydata_test")
        return yp is not None and yd is not None and "hopping" in yp and "hopping" in yd
    except Exception as exc:
        print(f"  Warning: could not read {path}: {exc}", flush=True)
        return False


def run_mcmc(seed: int, temperature: float, *, n_steps: Optional[int] = None) -> None:
    cmd = [
        sys.executable,
        str(HERE / "run_MCMC.py"),
        "-m",
        "ACSF_hoppings_sk",
        "-M",
        "9",
        "-W",
        "6",
        "-B",
        str(temperature),
        "--data-split-seed",
        str(int(seed)),
    ]
    if n_steps is not None:
        cmd.extend(["--n-steps", str(int(n_steps))])
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=str(HERE))


def score_miscalibration(path: Path) -> float:
    m = compute_metrics_one_file(str(path), "hopping", "mcmc", float("nan"), 1.0)
    return float(m["miscalibration_area"])


def plot_mean_miscal_vs_log_t(
    temperatures: Sequence[float],
    mean_miscal: np.ndarray,
    std_miscal: np.ndarray,
    out_path: Path,
) -> None:
    """Match ``plot_metric_curves`` miscalibration styling, with error bars."""
    temperatures = np.asarray(temperatures, dtype=float)
    mean_miscal = np.asarray(mean_miscal, dtype=float)
    std_miscal = np.asarray(std_miscal, dtype=float)

    fig, ax = plt.subplots(figsize=(8, 5))
    xplot = np.log10(np.maximum(temperatures, 1e-300))
    norm, cmap = temperature_color_norm(temperatures)

    finite = np.isfinite(xplot) & np.isfinite(mean_miscal)
    ax.plot(
        xplot[finite],
        mean_miscal[finite],
        "-",
        color="0.75",
        lw=1.0,
        zorder=1,
    )
    point_colors = np.asarray([cmap(norm(float(tv))) for tv in temperatures[finite]])
    for xp_i, y_i, ye_i, col in zip(
        xplot[finite],
        mean_miscal[finite],
        std_miscal[finite],
        point_colors,
    ):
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

    ax.set_xlabel(r"$log(T/T_{0})$")
    ax.set_ylabel(r"$\mathcal{M}$")
    ax.set_ylim(0.0, 1.0)
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax)
    cbar.set_label("temperature $T$", fontdict=CSFONT)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}", flush=True)


def ensure_runs(
    seeds: Sequence[int],
    temperatures: Sequence[float],
    ensemble_root: Path,
    *,
    n_steps: Optional[int],
    skip_existing: bool,
) -> None:
    jobs: List[Tuple[int, float]] = []
    for seed in seeds:
        for t in temperatures:
            path = ensemble_path(ensemble_root, seed, t)
            if skip_existing and ensemble_ready(path):
                print(f"Skip existing {path}", flush=True)
                continue
            jobs.append((int(seed), float(t)))
    print(f"{len(jobs)} MCMC job(s) to run", flush=True)
    for seed, t in jobs:
        run_mcmc(seed, t, n_steps=n_steps)


def aggregate(
    seeds: Sequence[int],
    temperatures: Sequence[float],
    ensemble_root: Path,
    *,
    require_complete: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_t = len(temperatures)
    n_s = len(seeds)
    table = np.full((n_s, n_t), np.nan, dtype=float)
    for i, seed in enumerate(seeds):
        for j, t in enumerate(temperatures):
            path = ensemble_path(ensemble_root, seed, t)
            if not ensemble_ready(path):
                msg = f"Missing complete ensemble for seed={seed}, T={t}: {path}"
                if require_complete:
                    raise FileNotFoundError(msg)
                print(f"  Warning: {msg}", flush=True)
                continue
            table[i, j] = score_miscalibration(path)
            print(
                f"  seed={seed}  T={t:g}  miscalibration_area={table[i, j]:.8g}",
                flush=True,
            )
    mean = np.nanmean(table, axis=0)
    # Sample std across seeds when n>=2 finite values; else 0.
    std = np.full(n_t, np.nan, dtype=float)
    var = np.full(n_t, np.nan, dtype=float)
    for j in range(n_t):
        col = table[:, j]
        finite = col[np.isfinite(col)]
        if finite.size == 0:
            continue
        if finite.size == 1:
            mean[j] = float(finite[0])
            std[j] = 0.0
            var[j] = 0.0
        else:
            mean[j] = float(np.mean(finite))
            # ddof=1: sample std across split seeds
            std[j] = float(np.std(finite, ddof=1))
            var[j] = float(std[j] ** 2)
    return table, mean, var, std


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
        help=f"Train/val split seeds (default: {list(DEFAULT_SEEDS)})",
    )
    p.add_argument(
        "--temperatures",
        type=float,
        nargs="+",
        default=None,
        help="Override T grid. Default: min-miscal ± 2 neighbors from metrics npz.",
    )
    p.add_argument(
        "--metrics-npz",
        type=Path,
        default=DEFAULT_METRICS,
        help="Calibration metrics used to choose the five temperatures.",
    )
    p.add_argument(
        "--ensemble-root",
        type=Path,
        default=DEFAULT_ENSEMBLE_ROOT,
    )
    p.add_argument(
        "--figures-dir",
        type=Path,
        default=DEFAULT_FIG_DIR,
    )
    p.add_argument(
        "--results-npz",
        type=Path,
        default=DEFAULT_RESULTS,
    )
    p.add_argument(
        "--n-steps",
        type=int,
        default=None,
        help="Override MCMC steps (default: MCMC_DEFAULTS / run_MCMC.py).",
    )
    p.add_argument(
        "--skip-existing",
        action="store_true",
        default=True,
        help="Skip MCMC when a complete ensemble pickle already exists (default).",
    )
    p.add_argument(
        "--no-skip-existing",
        action="store_false",
        dest="skip_existing",
    )
    p.add_argument(
        "--plot-only",
        action="store_true",
        help="Do not run MCMC; only score existing ensembles and plot.",
    )
    args = p.parse_args()

    if args.temperatures is None:
        temperatures = pick_temperatures_around_min_miscal(args.metrics_npz)
    else:
        temperatures = [float(t) for t in args.temperatures]
        print(f"Using temperatures: {temperatures}", flush=True)

    seeds = [int(s) for s in args.seeds]
    if not args.plot_only:
        ensure_runs(
            seeds,
            temperatures,
            args.ensemble_root,
            n_steps=args.n_steps,
            skip_existing=bool(args.skip_existing),
        )

    table, mean, var, std = aggregate(
        seeds, temperatures, args.ensemble_root, require_complete=not args.plot_only
    )

    print("\nMiscalibration area vs temperature (across split seeds)", flush=True)
    print(
        f"{'T':>10}  {'mean(M)':>12}  {'var(M)':>12}  {'std(M)':>12}",
        flush=True,
    )
    for t, m, v, s in zip(temperatures, mean, var, std):
        print(f"{t:10g}  {m:12.8g}  {v:12.8g}  {s:12.8g}", flush=True)

    args.results_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.results_npz,
        temperatures=np.asarray(temperatures, dtype=float),
        seeds=np.asarray(seeds, dtype=int),
        miscalibration_area=table,
        mean_miscalibration_area=mean,
        var_miscalibration_area=var,
        std_miscalibration_area=std,
        meta_json=json.dumps(
            {
                "model_name": MODEL_NAME,
                "metric": "miscalibration_area",
                "n_seeds": len(seeds),
            }
        ),
    )
    print(f"Wrote {args.results_npz}", flush=True)

    out_fig = (
        args.figures_dir
        / f"{MODEL_NAME}_miscalibration_area_vs_log_T_split_seed_errorbars.png"
    )
    plot_mean_miscal_vs_log_t(temperatures, mean, std, out_fig)


if __name__ == "__main__":
    main()
