#!/usr/bin/env python3
"""Plot DFT + POD ensemble energy vs λ along the TBLG relaxation pathway.

Reads the Quantum ESPRESSO runs ``carbon_config_relaxation_pathway_<i>`` under
``data/validation_data/tblg_relaxation_pathway`` (twist angles 21.78° and
13.17°, ten interpolation steps λ ∈ [0, 2] each).

Energies are ``ΔE(λ) = E(λ) − E(λ=0)`` (meV/atom): DFT uses its own λ=0
reference, and **each** ensemble member is shifted by that member's own
unrelaxed (λ=0) energy.  Ensemble bands are min–max over members.

Supports the within-SE POD CV ensemble
(:mod:`blg_model_builder.analysis.cv_ensemble`) and/or an MCMC POD ensemble
(``--model``; default: passing POD ensemble with the lowest calibration NLL),
as separate figures and an overlay.  Ensemble energies are cached as ``.npz``
under ``figures/`` in the results directory.

Example
-------
::

    python plot_relaxation_pathway_energy.py --model POD_energy_POD_index_96_<hash>
    python plot_relaxation_pathway_energy.py --skip-mcmc
    python plot_relaxation_pathway_energy.py --model POD_energy_POD_index_96_<hash> \\
        --n-samples 1000 --force-recompute-pod
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from ase import Atoms
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from blg_model_builder.analysis.cv_ensemble import (
    CV_COLOR,
    DEFAULT_CV_DIR,
    DEFAULT_CV_SUMMARY,
    POD_COLOR,
    evaluate_cv_ensemble_total_energies,
)
from blg_model_builder.analysis.ensemble_io import (
    DEFAULT_CALIBRATION_METRICS_DIR,
    load_ensemble_pickle,
    resolve_ensemble_pickle,
)
from blg_model_builder.analysis.model_runtime import (
    apply_uq_parameters,
    build_uq_calculator,
    shuffle_ensemble,
)
from blg_model_builder.analysis.relaxation import select_pod_model_lowest_nll
from blg_model_builder.paths import DATA_DIR, enter_results_dir

# Quantum ESPRESSO parsing helpers shared with the corrugated-TBLG script.
from plot_corrugated_tblg_energy import parse_energy_ev_per_atom, read_qe_atoms

DEFAULT_DATA_DIR = DATA_DIR / "validation_data" / "tblg_relaxation_pathway"
DEFAULT_FIG_DIR = Path("figures")
DEFAULT_CV_CACHE = DEFAULT_FIG_DIR / "pod_cv_pathway_ensemble_energies.npz"
DEFAULT_ENSEMBLE_DIR = "ensembles"
DEFAULT_N_SAMPLES = 1000
DEFAULT_SEED = 0

THETA = np.array([21.78, 13.17], dtype=float)
LAMBDAS = np.linspace(0.0, 2.0, 10)
N_CONFIGS = len(THETA) * len(LAMBDAS)

CSFONT = {"fontname": "sans-serif", "size": 20}
LEGEND_FONTSIZE = 12
DFT_COLOR = "C2"

plt.rcParams.update(
    {
        "font.family": CSFONT["fontname"],
        "font.size": CSFONT["size"],
        "axes.labelsize": CSFONT["size"],
        "axes.titlesize": CSFONT["size"],
        "legend.fontsize": LEGEND_FONTSIZE,
        "xtick.labelsize": CSFONT["size"],
        "ytick.labelsize": CSFONT["size"],
    }
)

# Ensemble series for plotting: ``(label, color, energy_eV_per_atom[n_members, N_CONFIGS])``.
EnsembleCurve = Tuple[str, str, np.ndarray]


def config_theta_lambda(index: int) -> Tuple[float, float]:
    """Map flat config index → ``(theta, lambda)``."""
    i_theta = int(index) // len(LAMBDAS)
    i_lam = int(index) % len(LAMBDAS)
    return float(THETA[i_theta]), float(LAMBDAS[i_lam])


def load_dft_records(data_dir: Path) -> List[Dict[str, float]]:
    records: List[Dict[str, float]] = []
    missing = 0
    for idx in range(N_CONFIGS):
        name = f"carbon_config_relaxation_pathway_{idx}"
        d = data_dir / name
        e = parse_energy_ev_per_atom(d / f"{name}.scf.out", d / f"{name}.scf.in")
        theta, lam = config_theta_lambda(idx)
        if e is None:
            missing += 1
            continue
        records.append(
            {
                "index": float(idx),
                "theta": theta,
                "lambda": lam,
                "energy_eV_per_atom": e,
            }
        )
    if missing:
        print(
            f"Warning: missing/failed SCF energy for {missing}/{N_CONFIGS} configs",
            flush=True,
        )
    return records


def load_config_atoms(data_dir: Path) -> Tuple[List[int], List[Atoms]]:
    """Return ``(config_indices, atoms)`` for every readable pathway structure."""
    indices: List[int] = []
    atoms_list: List[Atoms] = []
    for idx in range(N_CONFIGS):
        name = f"carbon_config_relaxation_pathway_{idx}"
        in_path = data_dir / name / f"{name}.scf.in"
        if not in_path.is_file():
            continue
        try:
            atoms = read_qe_atoms(in_path)
        except Exception as exc:
            print(f"  skip atoms {name}: {type(exc).__name__}: {exc}", flush=True)
            continue
        indices.append(idx)
        atoms_list.append(atoms)
    if not atoms_list:
        raise RuntimeError(f"No pathway structures found under {data_dir}")
    return indices, atoms_list


def _per_atom_rows(
    energies: np.ndarray,
    indices: Sequence[int],
    atoms_list: Sequence[Atoms],
) -> np.ndarray:
    """Scatter total energies ``(n_members, n_valid)`` into ``(n_members, N_CONFIGS)`` eV/atom."""
    n_atoms = np.array([len(a) for a in atoms_list], dtype=float)
    out = np.full((energies.shape[0], N_CONFIGS), np.nan, dtype=float)
    out[:, list(indices)] = energies / n_atoms[None, :]
    return out


def compute_cv_energies(data_dir: Path, *, cv_dir: Path, cv_summary: Path) -> np.ndarray:
    """Return ``E[n_members, N_CONFIGS]`` in eV/atom for the within-SE CV ensemble."""
    indices, atoms_list = load_config_atoms(data_dir)
    energy, _used = evaluate_cv_ensemble_total_energies(
        atoms_list, cv_dir=cv_dir, cv_summary=cv_summary,
    )
    return _per_atom_rows(energy.T, indices, atoms_list)


def compute_mcmc_energies(
    data_dir: Path,
    *,
    model_name: str,
    ensemble_dir: str,
    calibration_metrics_dir: str,
    temperature: Optional[float],
    n_samples: int,
    seed: int,
) -> np.ndarray:
    """Return ``E[n_success, N_CONFIGS]`` in eV/atom for an MCMC POD ensemble."""
    indices, atoms_list = load_config_atoms(data_dir)
    pkl_path, t_used = resolve_ensemble_pickle(
        model_name,
        ensemble_dir,
        temperature,
        calibration_metrics_dir=calibration_metrics_dir,
        calibration_target="energy",
    )
    print(f"  MCMC ensemble: {pkl_path}  (T={t_used:g})", flush=True)
    ens = np.asarray(load_ensemble_pickle(pkl_path)["ensemble"]["energy"], dtype=float)
    ens = shuffle_ensemble(ens, int(seed))

    calc_obj, set_params_fn, _load_name = build_uq_calculator(model_name)
    print(f"  target {int(n_samples)} samples from {ens.shape[0]} MCMC draws", flush=True)
    rows: List[np.ndarray] = []
    try:
        calc_obj.prepare_batch(atoms_list)
        for k, theta in enumerate(ens):
            if len(rows) >= int(n_samples):
                break
            try:
                apply_uq_parameters(calc_obj, theta, set_params_fn)
                energies, _ = calc_obj.evaluate_batch()
                energies = np.asarray(energies, dtype=float).ravel()
                if energies.size != len(atoms_list) or not np.all(np.isfinite(energies)):
                    continue
                rows.append(energies)
                if (len(rows) % 100) == 0 or len(rows) == 1:
                    print(f"    MCMC sample {len(rows)}/{n_samples}", flush=True)
            except Exception as exc:
                print(f"    skip MCMC draw {k}: {exc}", flush=True)
                continue
    finally:
        calc_obj.close()

    if not rows:
        raise RuntimeError(f"No successful MCMC evaluations for {model_name}")
    return _per_atom_rows(np.vstack(rows), indices, atoms_list)


def _write_energy_cache(cache_path: Path, E: np.ndarray, **extra: Any) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    meta = [(idx, *config_theta_lambda(idx)) for idx in range(N_CONFIGS)]
    np.savez_compressed(
        cache_path,
        energy_eV_per_atom=E,
        config_meta=np.asarray(meta, dtype=float),
        lambdas=LAMBDAS,
        theta=THETA,
        **extra,
    )
    print(f"Wrote POD ensemble cache {cache_path}  shape={E.shape}", flush=True)


def load_or_compute_cv_energies(
    data_dir: Path,
    cache_path: Path,
    *,
    force: bool,
    cv_dir: Path,
    cv_summary: Path,
) -> np.ndarray:
    if cache_path.is_file() and not force:
        E = np.asarray(np.load(cache_path)["energy_eV_per_atom"], dtype=float)
        print(f"Loaded POD CV cache {cache_path}  shape={E.shape}", flush=True)
        return E
    E = compute_cv_energies(data_dir, cv_dir=cv_dir, cv_summary=cv_summary)
    _write_energy_cache(cache_path, E)
    return E


def load_or_compute_mcmc_energies(
    data_dir: Path,
    cache_path: Path,
    *,
    model_name: str,
    force: bool,
    ensemble_dir: str,
    calibration_metrics_dir: str,
    temperature: Optional[float],
    n_samples: int,
    seed: int,
) -> np.ndarray:
    if cache_path.is_file() and not force:
        z = np.load(cache_path)
        E = np.asarray(z["energy_eV_per_atom"], dtype=float)
        cached_model = str(z["model_name"]) if "model_name" in z.files else ""
        if E.shape[0] >= int(n_samples) and cached_model == model_name:
            print(
                f"Loaded POD MCMC cache {cache_path}  shape={E.shape} "
                f"(using first {n_samples})",
                flush=True,
            )
            return E[: int(n_samples)]
        print(
            f"Cache {cache_path} unsuitable "
            f"(n={E.shape[0]}, model={cached_model!r}); recomputing …",
            flush=True,
        )

    E = compute_mcmc_energies(
        data_dir,
        model_name=model_name,
        ensemble_dir=ensemble_dir,
        calibration_metrics_dir=calibration_metrics_dir,
        temperature=temperature,
        n_samples=n_samples,
        seed=seed,
    )
    _write_energy_cache(
        cache_path, E, n_samples=np.asarray(E.shape[0]), model_name=np.asarray(model_name),
    )
    return E


def plot_energy_vs_lambda(
    records: List[Dict[str, float]],
    theta: float,
    out_path: Path,
    *,
    ensembles: Sequence[EnsembleCurve] = (),
    dpi: int = 150,
) -> None:
    """Plot DFT + optional POD ensemble ΔE(λ)=E(λ)−E(λ=0) curves."""
    subset = [r for r in records if np.isclose(r["theta"], theta, atol=1e-6)]
    if not subset:
        raise RuntimeError(f"No DFT records for theta={theta}")

    subset = sorted(subset, key=lambda r: float(r["lambda"]))
    lam = np.array([r["lambda"] for r in subset], dtype=float)
    E = np.array([r["energy_eV_per_atom"] for r in subset], dtype=float)
    indices = np.array([int(r["index"]) for r in subset], dtype=int)

    ref_mask = np.isclose(lam, 0.0)
    if not np.any(ref_mask):
        raise RuntimeError(f"Missing λ=0 reference for theta={theta}")
    ref_i = int(np.where(ref_mask)[0][0])
    # DFT: shift by its own unrelaxed (λ=0) energy.
    dE = 1.0e3 * (E - float(E[ref_i]))

    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    legend_handles: List[Any] = []

    for label, color, energy in ensembles:
        Y = np.asarray(energy, dtype=float)[:, indices]
        # Each ensemble member shifted by that member's own λ=0 energy.
        dY = 1.0e3 * (Y - Y[:, ref_i : ref_i + 1])
        ax.fill_between(
            lam,
            np.nanmin(dY, axis=0),
            np.nanmax(dY, axis=0),
            color=color,
            alpha=0.25,
            linewidth=0.0,
            zorder=1,
        )
        ax.plot(lam, np.nanmean(dY, axis=0), "-", color=color, lw=2.0, zorder=2)
        legend_handles.extend(
            [
                Line2D([0], [0], color=color, lw=2.0, label=f"{label} mean"),
                Patch(facecolor=color, edgecolor="none", alpha=0.25, label=f"{label} range"),
            ]
        )

    ax.plot(lam, dE, "o-", color=DFT_COLOR, lw=1.8, markersize=7, zorder=3)
    legend_handles.insert(
        0,
        Line2D(
            [0], [0],
            marker="o",
            color=DFT_COLOR,
            markerfacecolor=DFT_COLOR,
            markersize=7,
            linestyle="-",
            lw=1.8,
            label="DFT",
        ),
    )

    ax.set_xlabel(r"$\lambda$", fontdict=CSFONT)
    ax.set_ylabel(r"$\Delta E$ (meV/atom)", fontdict=CSFONT)
    ax.set_title(rf"$\theta = {theta:.2f}^\circ$", fontdict=CSFONT)
    ax.grid(True, alpha=0.3)
    ax.legend(
        handles=legend_handles,
        prop={"family": CSFONT["fontname"], "size": LEGEND_FONTSIZE},
        loc="best",
        frameon=False,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}", flush=True)


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(
        description=(
            "Plot DFT + POD CV and/or MCMC ensemble ΔE(λ)=E(λ)−E(λ=0) "
            "for the TBLG relaxation pathway."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--model",
        default=None,
        help=(
            "MCMC POD ensemble folder (POD_energy_POD_index_<i>_<hash>); default: "
            "passing POD ensemble with the lowest calibration NLL."
        ),
    )
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    p.add_argument("--cv-cache", type=Path, default=DEFAULT_CV_CACHE)
    p.add_argument(
        "--mcmc-cache",
        type=Path,
        default=None,
        help="MCMC energy cache (default: <fig-dir>/pod_mcmc_pathway_ensemble_energies_<model>.npz).",
    )
    p.add_argument("--cv-dir", type=Path, default=DEFAULT_CV_DIR)
    p.add_argument("--cv-summary", type=Path, default=DEFAULT_CV_SUMMARY)
    p.add_argument("--ensemble-dir", default=DEFAULT_ENSEMBLE_DIR)
    p.add_argument("--calibration-metrics-dir", default=DEFAULT_CALIBRATION_METRICS_DIR)
    p.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="MCMC temperature T of the ensemble pickle (default: minimum miscalibration).",
    )
    p.add_argument("--n-samples", type=int, default=DEFAULT_N_SAMPLES)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument(
        "--force-recompute-pod",
        action="store_true",
        help="Ignore POD energy caches and re-evaluate ensembles.",
    )
    p.add_argument("--skip-cv", action="store_true", help="Skip the within-SE CV ensemble.")
    p.add_argument("--skip-mcmc", action="store_true", help="Skip the MCMC POD ensemble.")
    p.add_argument("--skip-pod", action="store_true", help="Plot DFT only (no POD ensembles).")
    args = p.parse_args(argv)

    data_dir = args.data_dir.resolve()
    enter_results_dir()
    records = load_dft_records(data_dir)
    print(f"DFT records: {len(records)}/{N_CONFIGS}", flush=True)
    if not records:
        print("No DFT energies found.", file=sys.stderr)
        return 1

    do_cv = not args.skip_pod and not args.skip_cv
    do_mcmc = not args.skip_pod and not args.skip_mcmc
    force = bool(args.force_recompute_pod)

    cv_curve: Optional[EnsembleCurve] = None
    mcmc_curve: Optional[EnsembleCurve] = None
    mcmc_tag = "MCMC"

    if do_cv:
        cv_E = load_or_compute_cv_energies(
            data_dir, args.cv_cache, force=force, cv_dir=args.cv_dir, cv_summary=args.cv_summary,
        )
        cv_curve = ("CV", CV_COLOR, cv_E)

    if do_mcmc:
        model_name = args.model or select_pod_model_lowest_nll(
            args.ensemble_dir, args.calibration_metrics_dir,
        )
        pod_index = re.search(r"POD_index_(\d+)", model_name)
        mcmc_tag = f"POD_index_{pod_index.group(1)}" if pod_index else model_name
        mcmc_cache = args.mcmc_cache or (
            args.fig_dir / f"pod_mcmc_pathway_ensemble_energies_{model_name}.npz"
        )
        mcmc_E = load_or_compute_mcmc_energies(
            data_dir,
            mcmc_cache,
            model_name=model_name,
            force=force,
            ensemble_dir=args.ensemble_dir,
            calibration_metrics_dir=args.calibration_metrics_dir,
            temperature=args.temperature,
            n_samples=int(args.n_samples),
            seed=int(args.seed),
        )
        mcmc_curve = ("MCMC", POD_COLOR, mcmc_E)

    stem = "tblg_relaxation_pathway_energy_vs_lambda"
    for theta in THETA:
        theta_tag = f"{float(theta):.2f}".replace(".", "p")
        figures = []
        if cv_curve is not None:
            figures.append(("CV", [cv_curve]))
        if mcmc_curve is not None:
            figures.append((mcmc_tag, [mcmc_curve]))
        if cv_curve is not None and mcmc_curve is not None:
            figures.append((f"CV_{mcmc_tag}", [cv_curve, mcmc_curve]))
        if not figures:
            figures.append(("DFT", []))
        for tag, curves in figures:
            plot_energy_vs_lambda(
                records,
                float(theta),
                args.fig_dir / f"{stem}_{tag}_theta{theta_tag}.png",
                ensembles=curves,
                dpi=int(args.dpi),
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
