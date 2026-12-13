#!/usr/bin/env python3
"""
UQ convergence vs number of ensemble samples for one POD model.

For ``POD_energy_POD_index_15_8bb97b2162397248`` (default), plots running mean
and running standard deviation vs sample count for:

1. Bilayer elastic ``C_11`` (AB stacking, GPa) from the MCMC energy ensemble
2. AA stacking-site layer separation (Å) at ``θ = 1.16°`` from
   ``trajectories/relaxation/.../theta1.16deg/*.traj``
3. Occupied flat-band width (eV) at ``θ = 1.16°`` from
   ``bands/propagation/.../ACSF_hoppings_sk_M_9_W_6_tbT0.25/theta1.16deg/*.npz``

Layout: 3 rows × 2 columns (mean | std) for the three observables.

Run from ``uncertainty_quantification``::

    conda run -n blg_uq python visualizations/plot_uq_convergence_vs_nsamples.py
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ase.io import read

HERE = Path(__file__).resolve().parent
UQ_DIR = HERE.parent
REPO_ROOT = UQ_DIR.parent
if str(UQ_DIR) not in sys.path:
    sys.path.insert(0, str(UQ_DIR))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from blg_model_builder.ensemble_io import (  # noqa: E402
    DEFAULT_CALIBRATION_METRICS_DIR,
    load_ensemble_pickle,
    resolve_ensemble_pickle,
)

from uq_model_runtime import (  # noqa: E402
    apply_uq_parameters,
    build_uq_calculator,
    is_uq_energy_model,
)
from plot_tblg_cross_section_ensemble import (  # noqa: E402
    DEFAULT_FMAX_MAX,
    _passes_fmax_gate,
)
import plot_elastic_moduli as pem  # noqa: E402
from plot_tblg_bands import compute_sample_band_metrics, load_npz_safe  # noqa: E402
from plot_tblg_structure_v_twist_angle import relaxed_layer_metrics  # noqa: E402

DEFAULT_MODEL = "POD_energy_POD_index_15_8bb97b2162397248"
DEFAULT_THETA = 1.16
DEFAULT_TB_MODEL = "ACSF_hoppings_sk_M_9_W_6"
DEFAULT_TB_T = 0.25
DEFAULT_ENSEMBLE_DIR = "ensembles"
DEFAULT_TRAJ_ROOT = UQ_DIR / "trajectories" / "relaxation"
DEFAULT_BANDS_ROOT = UQ_DIR / "bands" / "propagation"
DEFAULT_FIGURES_DIR = UQ_DIR / "figures"
DEFAULT_CACHE_DIR = UQ_DIR / "figures" / "uq_convergence_cache"

CSFONT = {"fontname": "sans-serif", "size": 20}
YLABEL_FONT = {"fontname": "sans-serif", "size": 13}
plt.rcParams.update(
    {
        "font.family": CSFONT["fontname"],
        "font.size": CSFONT["size"],
        "axes.labelsize": CSFONT["size"],
        "axes.titlesize": CSFONT["size"],
        "legend.fontsize": 15,
        "xtick.labelsize": CSFONT["size"],
        "ytick.labelsize": CSFONT["size"],
    }
)

_RE_TRAJ_SAMPLE = re.compile(r"_sample(\d+)\.traj$", re.I)
_RE_NPZ_SAMPLE = re.compile(r"^sample(\d+)\.npz$", re.I)


def running_mean_std(values: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Running mean / std over the first ``n`` finite samples in order.

    Returns ``(n_grid, mean[:], std[:])`` with ``std[0] = 0``.
    """
    vals = np.asarray(values, dtype=float).ravel()
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return (
            np.asarray([], dtype=float),
            np.asarray([], dtype=float),
            np.asarray([], dtype=float),
        )
    n = np.arange(1, vals.size + 1, dtype=float)
    mean = np.cumsum(vals) / n
    # Population second moment → sample std (ddof=1) for n>1
    mean_sq = np.cumsum(vals * vals) / n
    var = np.maximum(mean_sq - mean * mean, 0.0)
    std = np.zeros_like(mean)
    mask = n > 1
    std[mask] = np.sqrt(var[mask] * n[mask] / (n[mask] - 1.0))
    return n, mean, std


def _resolve_temperature_label(
    model_name: str,
    ensemble_dir: str,
    temperature: Optional[float],
    calibration_metrics_dir: str,
) -> Tuple[str, float]:
    """Return ``(T0.1-style label, numeric T)`` from ensemble resolution."""
    _pkl, t_used = resolve_ensemble_pickle(
        model_name,
        ensemble_dir,
        temperature,
        calibration_metrics_dir=calibration_metrics_dir,
        calibration_target="energy",
    )
    return f"T{float(t_used):g}", float(t_used)


def collect_aa_sep_samples(
    traj_dir: Path,
    *,
    fmax_max: float = DEFAULT_FMAX_MAX,
) -> np.ndarray:
    """AA layer separations in sample-index order (NaN if missing/failed)."""
    if not traj_dir.is_dir():
        raise FileNotFoundError(f"Trajectory directory not found: {traj_dir}")
    indexed: Dict[int, Path] = {}
    for p in traj_dir.glob("*.traj"):
        m = _RE_TRAJ_SAMPLE.search(p.name)
        if m:
            indexed[int(m.group(1))] = p
    if not indexed:
        raise FileNotFoundError(f"No sample*.traj files in {traj_dir}")
    n_max = max(indexed) + 1
    out = np.full(n_max, np.nan, dtype=float)
    n_ok = 0
    for i in range(n_max):
        path = indexed.get(i)
        if path is None:
            continue
        try:
            atoms = read(str(path), index=-1)
        except Exception as exc:
            print(f"  skip traj {path.name}: {exc}", file=sys.stderr)
            continue
        if not _passes_fmax_gate(atoms, path, fmax_max=fmax_max):
            continue
        try:
            out[i] = float(relaxed_layer_metrics(atoms)["aa_sep"])
            n_ok += 1
        except Exception as exc:
            print(f"  skip AA sep {path.name}: {exc}", file=sys.stderr)
    print(f"  AA sep: {n_ok}/{n_max} finite samples from {traj_dir}", flush=True)
    return out


def collect_bandwidth_samples(bands_dir: Path) -> np.ndarray:
    """Occupied flat-band widths in sample-index order (NaN if missing)."""
    if not bands_dir.is_dir():
        raise FileNotFoundError(f"Bands directory not found: {bands_dir}")
    indexed: Dict[int, Path] = {}
    for p in bands_dir.glob("sample*.npz"):
        m = _RE_NPZ_SAMPLE.match(p.name)
        if m:
            indexed[int(m.group(1))] = p
    if not indexed:
        raise FileNotFoundError(f"No sample*.npz files in {bands_dir}")
    n_max = max(indexed) + 1
    out = np.full(n_max, np.nan, dtype=float)
    n_ok = 0
    for i in range(n_max):
        path = indexed.get(i)
        if path is None:
            continue
        d = load_npz_safe(path)
        if d is None or "evals" not in d:
            continue
        try:
            metrics = compute_sample_band_metrics(
                np.asarray(d["evals"], dtype=float),
                kvec=d.get("kvec"),
                k_dist=d.get("k_dist"),
                k_node=d.get("k_node"),
                theta_deg=float(d["twist_angle"]) if "twist_angle" in d else float("nan"),
            )
            bw = float(metrics["occupied_bandwidth"])
            if np.isfinite(bw):
                out[i] = bw
                n_ok += 1
        except Exception as exc:
            print(f"  skip bands {path.name}: {exc}", file=sys.stderr)
    print(f"  Bandwidth: {n_ok}/{n_max} finite samples from {bands_dir}", flush=True)
    return out


def compute_c11_samples_gpa(
    model_name: str,
    *,
    ensemble_dir: str,
    calibration_metrics_dir: str,
    temperature: Optional[float],
    n_samples: int,
    seed: int,
    stacking: str = "AB",
    cache_path: Optional[Path] = None,
    force_recompute: bool = False,
) -> np.ndarray:
    """
    Per-sample ``C_11`` (GPa) for successful ensemble draws (shuffled order).

    Caches to ``cache_path`` when provided.
    """
    if cache_path is not None and cache_path.is_file() and not force_recompute:
        data = np.load(cache_path)
        c11 = np.asarray(data["C11_GPa"], dtype=float)
        print(f"  C11: loaded {c11.size} cached values from {cache_path}", flush=True)
        return c11

    if not is_uq_energy_model(model_name):
        raise ValueError(f"Unsupported UQ energy model: {model_name}")

    ref_xyz = Path(pem.DEFAULT_REF_XYZ)
    dft_xyz = Path(pem.DEFAULT_DFT_XYZ)
    if not dft_xyz.is_absolute():
        dft_xyz = REPO_ROOT / dft_xyz
    if not ref_xyz.is_file():
        # Fall back to repo-relative path used by some checkouts
        alt = REPO_ROOT / "data" / "bilayer_graphene_elastic_constants_structures.xyz"
        if alt.is_file():
            ref_xyz = alt
    print(f"  C11: loading elastic geometries from {dft_xyz}", flush=True)
    ref_frames, result_frames, records = pem.load_and_match(ref_xyz, dft_xyz)
    stack_geoms = pem.build_stack_geometry(ref_frames, records)
    if stacking not in stack_geoms:
        raise KeyError(
            f"Stacking {stacking!r} not in elastic geometries "
            f"(available: {sorted(stack_geoms)})"
        )

    pkl_path, t_used = resolve_ensemble_pickle(
        model_name,
        ensemble_dir,
        temperature,
        calibration_metrics_dir=calibration_metrics_dir,
        calibration_target="energy",
    )
    print(f"  C11: ensemble {pkl_path} (T={t_used:g})", flush=True)
    ens_dict = load_ensemble_pickle(pkl_path)
    ensemble = np.asarray(ens_dict["ensemble"]["energy"], dtype=float)
    ensemble_shuffled = pem._shuffle_ensemble(ensemble, seed)

    calc_obj, set_params_fn, load_name = build_uq_calculator(model_name)
    print(
        f"  C11: evaluating {n_samples} ensemble members with {load_name} …",
        flush=True,
    )
    energy_ensemble, n_ok = pem.evaluate_ensemble_energies(
        calc_obj,
        ensemble_shuffled,
        n_samples,
        result_frames,
        set_params_fn=set_params_fn,
    )
    if hasattr(calc_obj, "close"):
        calc_obj.close()
    print(f"  C11: {n_ok} successful energy evaluations", flush=True)
    if n_ok == 0:
        raise RuntimeError("No successful ensemble members for C11")

    geom = stack_geoms[stacking]
    per_sample = pem.collect_per_sample_constants(geom, energy_ensemble, n_ok)
    if not per_sample:
        raise RuntimeError(f"Could not extract elastic constants for {stacking}")
    c11 = np.array(
        [float(c["C11"]) * pem.EV_A3_TO_GPA for c in per_sample],
        dtype=float,
    )
    print(
        f"  C11: {c11.size} values, "
        f"mean={np.mean(c11):.3f} GPa, std={np.std(c11, ddof=1):.3f} GPa",
        flush=True,
    )

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            C11_GPa=c11,
            model_name=np.asarray(model_name),
            stacking=np.asarray(stacking),
            temperature=np.asarray(float(t_used)),
            seed=np.asarray(int(seed)),
            n_samples=np.asarray(int(n_samples)),
        )
        print(f"  C11: wrote cache {cache_path}", flush=True)
    return c11


def plot_convergence_figure(
    series: Sequence[Tuple[str, str, np.ndarray]],
    out_path: Path,
    *,
    dpi: int = 150,
) -> None:
    """
    ``series`` entries are ``(row_title, ylabel_unit, values)``.

    Left column: running mean; right column: running std.
    """
    n_rows = len(series)
    fig, axes = plt.subplots(
        n_rows,
        2,
        figsize=(12.0, 3.6 * n_rows),
        squeeze=False,
        sharex="col",
    )
    for row, (title, unit, values) in enumerate(series):
        # Use samples in index order, dropping NaNs while preserving order
        ordered = np.asarray(values, dtype=float).ravel()
        ordered = ordered[np.isfinite(ordered)]
        n_grid, mean, std = running_mean_std(ordered)

        ax_m = axes[row, 0]
        ax_s = axes[row, 1]
        if n_grid.size:
            ax_m.plot(n_grid, mean, "-", color="C0", lw=2.0)
            ax_s.plot(n_grid, std, "-", color="C1", lw=2.0)
            final_mean = float(mean[-1])
            final_std = float(std[-1])
            ax_m.axhline(final_mean, color="0.5", lw=0.8, ls="--", alpha=0.7)
            ax_s.axhline(final_std, color="0.5", lw=0.8, ls="--", alpha=0.7)

        ax_m.set_ylabel(f"{title} mean ({unit})", fontdict=YLABEL_FONT)
        ax_s.set_ylabel(f"{title} std ({unit})", fontdict=YLABEL_FONT)
        ax_m.grid(True, alpha=0.25)
        ax_s.grid(True, alpha=0.25)
        if n_grid.size:
            ax_m.set_xlim(1, float(n_grid[-1]))
            ax_s.set_xlim(1, float(n_grid[-1]))

    axes[-1, 0].set_xlabel("Number of samples", fontdict=CSFONT)
    axes[-1, 1].set_xlabel("Number of samples", fontdict=CSFONT)
    fig.tight_layout(h_pad=1.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--theta", type=float, default=DEFAULT_THETA)
    p.add_argument("--tb-model", default=DEFAULT_TB_MODEL)
    p.add_argument("--tb-temperature", type=float, default=DEFAULT_TB_T)
    p.add_argument("--ensemble-dir", default=DEFAULT_ENSEMBLE_DIR)
    p.add_argument(
        "--calibration-metrics-dir",
        default=DEFAULT_CALIBRATION_METRICS_DIR,
    )
    p.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Energy ensemble T (default: min-miscalibration / resolve_ensemble_pickle).",
    )
    p.add_argument("--traj-root", type=Path, default=DEFAULT_TRAJ_ROOT)
    p.add_argument("--bands-root", type=Path, default=DEFAULT_BANDS_ROOT)
    p.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--n-samples", type=int, default=pem.DEFAULT_N_SAMPLES)
    p.add_argument("--seed", type=int, default=pem.DEFAULT_ENSEMBLE_SHUFFLE_SEED)
    p.add_argument(
        "--elastic-stacking",
        default="AB",
        help="Bilayer stacking for C11 (default: AB).",
    )
    p.add_argument("--fmax-max", type=float, default=DEFAULT_FMAX_MAX)
    p.add_argument("--force-recompute-c11", action="store_true")
    p.add_argument("--skip-c11", action="store_true", help="Skip elastic C11 (traj/bands only).")
    p.add_argument("--dpi", type=int, default=150)
    args = p.parse_args(argv)

    os.chdir(UQ_DIR)

    model = str(args.model)
    theta = float(args.theta)
    t_label, t_used = _resolve_temperature_label(
        model,
        args.ensemble_dir,
        args.temperature,
        args.calibration_metrics_dir,
    )
    print(f"Model: {model}", flush=True)
    print(f"Energy ensemble temperature: {t_used:g} ({t_label})", flush=True)
    print(f"Twist angle: {theta:g}°", flush=True)

    traj_dir = (
        Path(args.traj_root) / model / t_label / f"theta{theta:g}deg"
    )
    bands_dir = (
        Path(args.bands_root)
        / model
        / t_label
        / f"{args.tb_model}_tbT{float(args.tb_temperature):g}"
        / f"theta{theta:g}deg"
    )
    print(f"Trajectories: {traj_dir}", flush=True)
    print(f"Bands:        {bands_dir}", flush=True)

    aa_sep = collect_aa_sep_samples(traj_dir, fmax_max=float(args.fmax_max))
    bandwidth = collect_bandwidth_samples(bands_dir)

    series: List[Tuple[str, str, np.ndarray]] = []
    if not args.skip_c11:
        cache_path = (
            Path(args.cache_dir)
            / f"{model}_{args.elastic_stacking}_C11_nsamp{int(args.n_samples)}_seed{int(args.seed)}.npz"
        )
        c11 = compute_c11_samples_gpa(
            model,
            ensemble_dir=args.ensemble_dir,
            calibration_metrics_dir=args.calibration_metrics_dir,
            temperature=args.temperature,
            n_samples=int(args.n_samples),
            seed=int(args.seed),
            stacking=str(args.elastic_stacking),
            cache_path=cache_path,
            force_recompute=bool(args.force_recompute_c11),
        )
        series.append((rf"$C_{{11}}$ ({args.elastic_stacking})", "GPa", c11))
    else:
        print("  Skipping C11 (--skip-c11)", flush=True)

    series.append((r"AA layer separation", "Å", aa_sep))
    series.append((r"Occupied bandwidth", "eV", bandwidth))

    # Print final mean ± std for each series
    print("\nFinal mean ± std (all finite samples):", flush=True)
    for title, unit, values in series:
        v = np.asarray(values, dtype=float)
        v = v[np.isfinite(v)]
        if v.size == 0:
            print(f"  {title}: no data", flush=True)
            continue
        mu = float(np.mean(v))
        sig = float(np.std(v, ddof=1)) if v.size > 1 else 0.0
        print(f"  {title}: {mu:.6g} ± {sig:.6g} {unit}  (N={v.size})", flush=True)

    out = (
        Path(args.figures_dir)
        / f"{model}_uq_convergence_vs_nsamples_theta{theta:g}deg.png"
    )
    plot_convergence_figure(series, out, dpi=int(args.dpi))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
