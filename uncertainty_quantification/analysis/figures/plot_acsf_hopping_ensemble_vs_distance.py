"""
Ensemble mean hopping +/- per-bond standard deviation vs bond distance for an
``ACSF_hoppings_sk`` MCMC ensemble.

The ensemble pickle ``ensembles/<model>/<model>_ensemble_T_<T>.pkl`` holds the
ensemble predictions ``ypred_samples[_test]["hopping"]`` and the matching bond
distances ``xdata[_test]["hopping_dist"]`` (same flattened bond order); test-set
predictions are used when present.  Without ``--temperature`` the
minimum-miscalibration temperature from ``calibration_metrics/`` is used.

Output (default): ``figures/<model>_hopping_ensemble_vs_distance.png`` under the
results directory.

Examples
--------
::

    python plot_acsf_hopping_ensemble_vs_distance.py --model ACSF_hoppings_sk_M_12_W_1
    python plot_acsf_hopping_ensemble_vs_distance.py --model ACSF_hoppings_sk_M_12_W_1 \\
        --temperature 0.25 -o figures/hopping_vs_distance.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from blg_model_builder.analysis.ensemble_io import (
    DEFAULT_CALIBRATION_METRICS_DIR,
    load_ensemble_pickle,
    resolve_ensemble_pickle,
)
from blg_model_builder.paths import enter_results_dir


def _ensemble_predictions_to_matrix(yp) -> np.ndarray:
    """``(n_samples, n_bonds)`` from per-sample predictions (lists of blocks or an array)."""
    if isinstance(yp, list) or np.asarray(yp).dtype == object:
        rows = []
        for r in yp:
            if isinstance(r, list):
                rows.append(np.concatenate([np.asarray(a, dtype=float).ravel() for a in r]))
            else:
                rows.append(np.asarray(r, dtype=float).ravel())
        n = min(row.size for row in rows)
        return np.vstack([row[:n] for row in rows])
    yp = np.asarray(yp, dtype=float)
    return yp[:, np.newaxis] if yp.ndim == 1 else yp


def _pick_ypred_xdata(ensemble_dict: dict) -> tuple[dict, dict]:
    """Prefer test-set predictions and distances; fall back to the full data set."""
    yp_test = ensemble_dict.get("ypred_samples_test")
    if isinstance(yp_test, dict) and yp_test:
        xd_test = ensemble_dict.get("xdata_test") or ensemble_dict.get("xdata")
        if isinstance(xd_test, dict) and xd_test:
            return yp_test, xd_test
    yp = ensemble_dict.get("ypred_samples")
    xd = ensemble_dict.get("xdata")
    if isinstance(yp, dict) and yp and isinstance(xd, dict) and xd:
        return yp, xd
    raise KeyError(
        "ensemble dict needs ypred_samples_test+xdata_test "
        "or ypred_samples+xdata with hopping predictions."
    )


def plot_acsf_hopping_ensemble_vs_distance(
    ensemble_dict: dict,
    *,
    outfile: Path,
    show: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Plot and return ``(distance, mean_hopping, std_hopping)`` per bond."""
    ypred_samples, xdata = _pick_ypred_xdata(ensemble_dict)
    Y = _ensemble_predictions_to_matrix(ypred_samples["hopping"])
    dist = np.concatenate([np.asarray(d, dtype=float).ravel() for d in xdata["hopping_dist"]])
    n = int(min(dist.size, Y.shape[1]))
    if n == 0:
        raise ValueError("No overlapping bonds between distances and predictions.")
    dist, Y = dist[:n], Y[:, :n]

    mean_h = np.mean(Y, axis=0)
    std_h = np.std(Y, axis=0, ddof=0)
    ok = np.isfinite(dist) & np.isfinite(mean_h) & np.isfinite(std_h)
    dist, mean_h, std_h = dist[ok], mean_h[ok], std_h[ok]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(
        dist,
        mean_h,
        yerr=std_h,
        fmt="o",
        markersize=4,
        alpha=0.65,
        capsize=2,
        elinewidth=0.8,
        markeredgecolor="navy",
        markerfacecolor="steelblue",
        ecolor="gray",
        ls="none",
    )
    ax.set_xlabel(r"Distance ($\AA$)")
    ax.set_ylabel(r"Hopping (eV)")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    outfile.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outfile, dpi=150)
    print(f"Wrote {outfile}", flush=True)
    if show:
        plt.show()
    plt.close(fig)
    return dist, mean_h, std_h


def main() -> None:
    p = argparse.ArgumentParser(
        description="Scatter ensemble mean hopping +/- std vs bond distance.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--model",
        required=True,
        help="ACSF_hoppings_sk_M_<M>_W_<W> ensemble folder under --ensemble-dir.",
    )
    p.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="MCMC temperature of the ensemble pickle (default: minimum miscalibration).",
    )
    p.add_argument("--ensemble-dir", default="ensembles")
    p.add_argument("--calibration-metrics-dir", default=DEFAULT_CALIBRATION_METRICS_DIR)
    p.add_argument("--output", "-o", type=Path, default=None, help="Figure path (png/pdf).")
    p.add_argument("--show", action="store_true", help="Also open an interactive window.")
    args = p.parse_args()

    enter_results_dir()
    pkl_path, t_used = resolve_ensemble_pickle(
        args.model,
        args.ensemble_dir,
        args.temperature,
        calibration_metrics_dir=args.calibration_metrics_dir,
        calibration_target="hopping",
    )
    print(f"Ensemble: {pkl_path}  (T={t_used:g})", flush=True)
    outfile = args.output or Path("figures") / f"{args.model}_hopping_ensemble_vs_distance.png"
    plot_acsf_hopping_ensemble_vs_distance(
        load_ensemble_pickle(pkl_path), outfile=outfile, show=args.show,
    )


if __name__ == "__main__":
    main()
