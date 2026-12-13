#!/usr/bin/env python3
"""Plot DFT + POD ensemble energy vs λ along the TBLG relaxation pathway.

Reads ``carbon_config_relaxation_pathway_*`` under
``BLG_model_builder/data/validation_data/tblg_relaxation_pathway``.

Energies are ``ΔE(λ) = E(λ) − E(λ=0)`` (meV/atom): DFT uses its own λ=0
reference, and **each** ensemble member is shifted by that member's own
unrelaxed (λ=0) energy.  Ensemble bands are min–max over members.

Supports the within-SE POD CV ensemble and/or an MCMC ensemble
(``POD_energy_POD_index_96_*`` by default), as separate figures and an
overlay.

Example
-------
::

    python visualizations/plot_relaxation_pathway_energy.py
    python visualizations/plot_relaxation_pathway_energy.py \\
        --mcmc-model POD_energy_POD_index_96_314377c0b8c0abee --n-samples 1000
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from ase import Atoms
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
UQ_DIR = HERE.parent
BLG_ROOT = UQ_DIR.parent
DEFAULT_DATA_DIR = (
    BLG_ROOT / "data" / "validation_data" / "tblg_relaxation_pathway"
)
DEFAULT_FIG_DIR = UQ_DIR / "figures"
DEFAULT_CV_CACHE = DEFAULT_FIG_DIR / "pod_cv_pathway_ensemble_energies.npz"
DEFAULT_MCMC_CACHE = (
    DEFAULT_FIG_DIR / "pod_mcmc_pathway_ensemble_energies_POD_index_19.npz"
)
DEFAULT_CV_DIR = UQ_DIR / "ensembles" / "cv"
DEFAULT_CV_SUMMARY = DEFAULT_CV_DIR / "POD_energy_cv_summary.csv"
DEFAULT_ENSEMBLE_DIR = "ensembles"
DEFAULT_CALIBRATION_METRICS_DIR = "calibration_metrics"
DEFAULT_MCMC_MODEL = "POD_energy_POD_index_19_b9314f56bf33f5d1"
DEFAULT_N_SAMPLES = 1000
DEFAULT_SEED = 0
DEFAULT_LAMMPS_EXEC = Path(
    "/mnt/c/Users/Daniel/Documents/research/lammps/build/lmp"
)

EV_PER_RY = 13.605693122994
_TOTAL_E_RE = re.compile(r"!\s+total energy\s+=\s+([-\d.Ee+]+)\s+Ry")
_NAT_RE = re.compile(r"number of atoms/cell\s*=\s*(\d+)")
_NAT_IN_RE = re.compile(r"nat\s*=\s*(\d+)", re.I)
_CELL_RE = re.compile(
    r"CELL_PARAMETERS\s+\S+\s*((?:\s*[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s*){3})",
    re.I,
)
_POS_RE = re.compile(
    r"ATOMIC_POSITIONS\s+\S+\s*((?:\s*\S+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s*)+)",
    re.I,
)

THETA = np.array([21.78, 13.17], dtype=float)
LAMBDAS = np.linspace(0.0, 2.0, 10)
N_CONFIGS = len(THETA) * len(LAMBDAS)

# Match visualizations/plot_tblg_structure_v_twist_angle.py
CSFONT = {"fontname": "sans-serif", "size": 20}
LEGEND_FONTSIZE = 12
DFT_COLOR = "C2"
CV_COLOR = "red"
MCMC_COLOR = "tab:blue"


@dataclass(frozen=True)
class EnsembleCurve:
    """POD ensemble energies on the pathway configs, for plotting."""
    label: str
    color: str
    energy_eV_per_atom: np.ndarray  # (n_members, N_CONFIGS)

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


def _ensure_paths() -> None:
    if str(UQ_DIR) not in sys.path:
        sys.path.insert(0, str(UQ_DIR))
    src = BLG_ROOT / "src"
    if src.is_dir() and str(src) not in sys.path:
        sys.path.insert(0, str(src))


def _ensure_lammps_lib(lammps_exec: Path) -> None:
    if not lammps_exec.exists():
        return
    build_dir = str(lammps_exec.resolve().parent)
    cur = os.environ.get("LD_LIBRARY_PATH", "")
    parts = [p for p in cur.split(":") if p]
    if build_dir not in parts:
        os.environ["LD_LIBRARY_PATH"] = (
            ":".join([build_dir, *parts]) if parts else build_dir
        )


def config_theta_lambda(index: int) -> Tuple[float, float]:
    """Map flat config index → ``(theta, lambda)``."""
    i_theta = int(index) // len(LAMBDAS)
    i_lam = int(index) % len(LAMBDAS)
    return float(THETA[i_theta]), float(LAMBDAS[i_lam])


def parse_energy_ev_per_atom(
    out_path: Path,
    in_path: Optional[Path] = None,
) -> Optional[float]:
    if not out_path.is_file():
        return None
    text = out_path.read_text(errors="ignore")
    hits = _TOTAL_E_RE.findall(text)
    if not hits:
        return None
    e_ry = float(hits[-1])
    nat_m = _NAT_RE.search(text)
    if nat_m is not None:
        nat = int(nat_m.group(1))
    elif in_path is not None and in_path.is_file():
        tin = in_path.read_text(errors="ignore")
        nat_in = _NAT_IN_RE.search(tin)
        if nat_in is None:
            return None
        nat = int(nat_in.group(1))
    else:
        return None
    if nat <= 0:
        return None
    return e_ry * EV_PER_RY / float(nat)


def read_qe_atoms(in_path: Path) -> Atoms:
    """Build an ASE ``Atoms`` object from a QE ``.scf.in`` (Å units)."""
    text = in_path.read_text(errors="ignore")
    cell_m = _CELL_RE.search(text)
    pos_m = _POS_RE.search(text)
    if cell_m is None or pos_m is None:
        raise ValueError(f"Could not parse cell/positions in {in_path}")
    cell = np.fromstring(cell_m.group(1), sep=" ").reshape(3, 3)
    symbols: List[str] = []
    positions: List[List[float]] = []
    for line in pos_m.group(1).strip().splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        symbols.append(parts[0])
        positions.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return Atoms(
        symbols=symbols,
        positions=np.asarray(positions, dtype=float),
        cell=cell,
        pbc=True,
    )


def load_dft_records(data_dir: Path) -> List[Dict[str, float]]:
    records: List[Dict[str, float]] = []
    missing = 0
    for idx in range(N_CONFIGS):
        name = f"carbon_config_relaxation_pathway_{idx}"
        d = data_dir / name
        out_path = d / f"{name}.scf.out"
        in_path = d / f"{name}.scf.in"
        e = parse_energy_ev_per_atom(out_path, in_path)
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


def load_config_atoms(
    data_dir: Path,
) -> Tuple[List[Optional[Atoms]], np.ndarray]:
    atoms_list: List[Optional[Atoms]] = [None] * N_CONFIGS
    n_atoms = np.full(N_CONFIGS, np.nan, dtype=float)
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
        atoms_list[idx] = atoms
        n_atoms[idx] = float(len(atoms))
    return atoms_list, n_atoms


def compute_pod_ensemble_energies(
    atoms_list: Sequence[Optional[Atoms]],
    n_atoms: np.ndarray,
    *,
    cv_dir: Path,
    cv_summary: Path,
    lammps_exec: Path,
) -> np.ndarray:
    """Return ``E[n_ensemble, n_configs]`` in eV/atom for the within-SE CV ensemble."""
    _ensure_paths()
    _ensure_lammps_lib(lammps_exec)
    os.chdir(UQ_DIR)

    from run_cv_uq_propagation_relaxation import (  # noqa: WPS433
        build_pod_calculator,
        load_cv_fold_entries,
        select_cv_models_within_se,
    )
    from uq_model_runtime import apply_uq_parameters  # noqa: WPS433

    best, selected, thr = select_cv_models_within_se(cv_summary)
    entries = load_cv_fold_entries(selected, cv_dir)
    print(
        f"POD CV ensemble: best={best['model_name']}  "
        f"threshold≤{thr:.6g}  n_vectors={len(entries)}",
        flush=True,
    )

    valid_idx = [i for i, a in enumerate(atoms_list) if a is not None]
    if not valid_idx:
        raise RuntimeError("No pathway structures available for POD eval")
    valid_atoms = [atoms_list[i] for i in valid_idx]

    E = np.full((len(entries), N_CONFIGS), np.nan, dtype=float)

    by_model: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for e in entries:
        by_model[e["model_name"]].append(e)

    for model_name, model_entries in by_model.items():
        print(
            f"  POD model {model_name}: "
            f"{len(model_entries)} folds, prepare_batch({len(valid_atoms)}) …",
            flush=True,
        )
        calc_obj, set_params_fn, _load_name = build_pod_calculator(
            model_entries[0]["hyperparams"],
            model_entries[0]["rcut"],
        )
        try:
            calc_obj.prepare_batch(list(valid_atoms))
            for e in model_entries:
                apply_uq_parameters(calc_obj, e["coeffs"], set_params_fn)
                energies, _ = calc_obj.evaluate_batch()
                energies = np.asarray(energies, dtype=float).ravel()
                if energies.size != len(valid_idx):
                    raise RuntimeError(
                        f"evaluate_batch size {energies.size} != {len(valid_idx)} "
                        f"for {model_name} fold {e['fold']}"
                    )
                row = int(e["sample_index"])
                for j, cfg_i in enumerate(valid_idx):
                    nat = float(n_atoms[cfg_i])
                    if nat > 0 and np.isfinite(energies[j]):
                        E[row, cfg_i] = energies[j] / nat
                print(
                    f"    fold {e['fold']}: sample {row}  "
                    f"E0={E[row, valid_idx[0]]:.6g} eV/atom",
                    flush=True,
                )
        finally:
            close = getattr(calc_obj, "close", None)
            if callable(close):
                close()
    return E


def _write_energy_cache(cache_path: Path, E: np.ndarray) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    meta = []
    for idx in range(N_CONFIGS):
        theta, lam = config_theta_lambda(idx)
        meta.append((idx, theta, lam))
    np.savez_compressed(
        cache_path,
        energy_eV_per_atom=E,
        config_meta=np.asarray(meta, dtype=float),
        lambdas=LAMBDAS,
        theta=THETA,
    )
    print(f"Wrote POD ensemble cache {cache_path}  shape={E.shape}", flush=True)


def load_or_compute_cv_energies(
    data_dir: Path,
    cache_path: Path,
    *,
    force: bool = False,
    cv_dir: Path = DEFAULT_CV_DIR,
    cv_summary: Path = DEFAULT_CV_SUMMARY,
    lammps_exec: Path = DEFAULT_LAMMPS_EXEC,
) -> np.ndarray:
    if cache_path.is_file() and not force:
        z = np.load(cache_path)
        E = np.asarray(z["energy_eV_per_atom"], dtype=float)
        print(f"Loaded POD CV cache {cache_path}  shape={E.shape}", flush=True)
        return E

    atoms_list, n_atoms = load_config_atoms(data_dir)
    E = compute_pod_ensemble_energies(
        atoms_list,
        n_atoms,
        cv_dir=cv_dir,
        cv_summary=cv_summary,
        lammps_exec=lammps_exec,
    )
    _write_energy_cache(cache_path, E)
    return E


def compute_mcmc_ensemble_energies(
    atoms_list: Sequence[Optional[Atoms]],
    n_atoms: np.ndarray,
    *,
    model_name: str,
    ensemble_dir: str = DEFAULT_ENSEMBLE_DIR,
    calibration_metrics_dir: str = DEFAULT_CALIBRATION_METRICS_DIR,
    temperature: Optional[float] = None,
    n_samples: int = DEFAULT_N_SAMPLES,
    seed: int = DEFAULT_SEED,
    lammps_exec: Path = DEFAULT_LAMMPS_EXEC,
) -> np.ndarray:
    """Return ``E[n_success, n_configs]`` in eV/atom for an MCMC POD ensemble."""
    _ensure_paths()
    _ensure_lammps_lib(lammps_exec)
    os.chdir(UQ_DIR)

    from blg_model_builder.ensemble_io import (  # noqa: WPS433
        load_ensemble_pickle,
        resolve_ensemble_pickle,
    )
    from uq_model_runtime import (  # noqa: WPS433
        apply_uq_parameters,
        build_uq_calculator,
    )

    pkl_path, t_used = resolve_ensemble_pickle(
        model_name,
        ensemble_dir,
        temperature,
        calibration_metrics_dir=calibration_metrics_dir,
        calibration_target="energy",
    )
    print(f"  MCMC ensemble: {pkl_path}  (T={t_used:g})", flush=True)
    ens = np.asarray(load_ensemble_pickle(pkl_path)["ensemble"]["energy"], dtype=float)
    order = np.random.default_rng(int(seed)).permutation(ens.shape[0])
    ens = ens[order]

    valid_idx = [i for i, a in enumerate(atoms_list) if a is not None]
    if not valid_idx:
        raise RuntimeError("No pathway structures available for MCMC eval")
    valid_atoms = [atoms_list[i] for i in valid_idx]

    calc_obj, set_params_fn, load_name = build_uq_calculator(model_name)
    print(
        f"  Calculator: {load_name}; target {int(n_samples)} samples "
        f"from {ens.shape[0]} MCMC draws",
        flush=True,
    )
    rows: List[np.ndarray] = []
    try:
        if hasattr(calc_obj, "prepare_batch"):
            calc_obj.prepare_batch(list(valid_atoms))
        for k, theta in enumerate(ens):
            if len(rows) >= int(n_samples):
                break
            try:
                apply_uq_parameters(calc_obj, theta, set_params_fn)
                if hasattr(calc_obj, "evaluate_batch"):
                    energies, _ = calc_obj.evaluate_batch()
                    energies = np.asarray(energies, dtype=float).ravel()
                else:
                    energies = np.asarray(
                        [float(calc_obj.get_potential_energy(a)) for a in valid_atoms],
                        dtype=float,
                    )
                if energies.size != len(valid_idx) or not np.all(np.isfinite(energies)):
                    continue
                row = np.full(N_CONFIGS, np.nan, dtype=float)
                for j, cfg_i in enumerate(valid_idx):
                    nat = float(n_atoms[cfg_i])
                    if nat > 0:
                        row[cfg_i] = energies[j] / nat
                rows.append(row)
                if (len(rows) % 100) == 0 or len(rows) == 1:
                    print(f"    MCMC sample {len(rows)}/{n_samples}", flush=True)
            except Exception as exc:
                print(f"    skip MCMC draw {k}: {exc}", flush=True)
                continue
    finally:
        close = getattr(calc_obj, "close", None)
        if callable(close):
            close()

    if not rows:
        raise RuntimeError(f"No successful MCMC evaluations for {model_name}")
    return np.vstack(rows)


def load_or_compute_mcmc_energies(
    data_dir: Path,
    cache_path: Path,
    *,
    model_name: str,
    force: bool = False,
    ensemble_dir: str = DEFAULT_ENSEMBLE_DIR,
    calibration_metrics_dir: str = DEFAULT_CALIBRATION_METRICS_DIR,
    temperature: Optional[float] = None,
    n_samples: int = DEFAULT_N_SAMPLES,
    seed: int = DEFAULT_SEED,
    lammps_exec: Path = DEFAULT_LAMMPS_EXEC,
) -> np.ndarray:
    if cache_path.is_file() and not force:
        z = np.load(cache_path)
        E = np.asarray(z["energy_eV_per_atom"], dtype=float)
        cached_n = int(z["n_samples"]) if "n_samples" in z.files else E.shape[0]
        cached_model = str(z["model_name"]) if "model_name" in z.files else ""
        if (
            E.shape[0] >= int(n_samples)
            and (not cached_model or cached_model == model_name)
        ):
            print(
                f"Loaded POD MCMC cache {cache_path}  shape={E.shape} "
                f"(using first {n_samples})",
                flush=True,
            )
            return E[: int(n_samples)]
        print(
            f"Cache {cache_path} unsuitable "
            f"(n={cached_n}, model={cached_model!r}); recomputing …",
            flush=True,
        )

    atoms_list, n_atoms = load_config_atoms(data_dir)
    E = compute_mcmc_ensemble_energies(
        atoms_list,
        n_atoms,
        model_name=model_name,
        ensemble_dir=ensemble_dir,
        calibration_metrics_dir=calibration_metrics_dir,
        temperature=temperature,
        n_samples=n_samples,
        seed=seed,
        lammps_exec=lammps_exec,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    meta = []
    for idx in range(N_CONFIGS):
        theta, lam = config_theta_lambda(idx)
        meta.append((idx, theta, lam))
    np.savez_compressed(
        cache_path,
        energy_eV_per_atom=E,
        config_meta=np.asarray(meta, dtype=float),
        lambdas=LAMBDAS,
        theta=THETA,
        n_samples=np.asarray(E.shape[0]),
        model_name=np.asarray(model_name),
    )
    print(f"Wrote POD MCMC cache {cache_path}  shape={E.shape}", flush=True)
    return E


def _savefig(fig, out_path: Path, *, dpi: int) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        suffix=out_path.suffix or ".png",
        prefix=f".{out_path.stem}_",
        dir=str(out_path.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        fig.savefig(tmp_path, dpi=dpi, bbox_inches="tight")
        os.replace(tmp_path, out_path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")


def plot_energy_vs_lambda(
    records: List[Dict[str, float]],
    theta: float,
    fig_dir: Path,
    *,
    ensembles: Sequence[EnsembleCurve] = (),
    out_name: Optional[str] = None,
    dpi: int = 150,
) -> Path:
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

    for series in ensembles:
        Y = np.asarray(series.energy_eV_per_atom, dtype=float)[:, indices]
        # Each ensemble member shifted by that member's own λ=0 energy.
        dY = 1.0e3 * (Y - Y[:, ref_i : ref_i + 1])
        y_mean = np.nanmean(dY, axis=0)
        y_min = np.nanmin(dY, axis=0)
        y_max = np.nanmax(dY, axis=0)
        ax.fill_between(
            lam,
            y_min,
            y_max,
            color=series.color,
            alpha=0.25,
            linewidth=0.0,
            zorder=1,
            label=f"{series.label} range",
        )
        ax.plot(
            lam,
            y_mean,
            "-",
            color=series.color,
            lw=2.0,
            zorder=2,
            label=f"{series.label} mean",
        )
        legend_handles.extend(
            [
                Line2D(
                    [0], [0],
                    color=series.color,
                    lw=2.0,
                    label=f"{series.label} mean",
                ),
                Patch(
                    facecolor=series.color,
                    edgecolor="none",
                    alpha=0.25,
                    label=f"{series.label} range",
                ),
            ]
        )

    ax.plot(
        lam,
        dE,
        "o-",
        color=DFT_COLOR,
        lw=1.8,
        markersize=7,
        zorder=3,
        label="DFT",
    )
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

    fig_dir.mkdir(parents=True, exist_ok=True)
    theta_tag = f"{theta:.2f}".replace(".", "p")
    if out_name is None:
        out_name = f"tblg_relaxation_pathway_energy_vs_lambda_theta{theta_tag}.png"
    out = fig_dir / out_name
    _savefig(fig, out, dpi=dpi)
    plt.close(fig)
    print(f"Wrote {out}", flush=True)
    return out


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(
        description=(
            "Plot DFT + POD CV and/or MCMC ensemble ΔE(λ)=E(λ)−E(λ=0) "
            "for the TBLG relaxation pathway."
        ),
    )
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    p.add_argument("--cv-cache", type=Path, default=DEFAULT_CV_CACHE)
    p.add_argument("--mcmc-cache", type=Path, default=DEFAULT_MCMC_CACHE)
    p.add_argument("--cv-dir", type=Path, default=DEFAULT_CV_DIR)
    p.add_argument("--cv-summary", type=Path, default=DEFAULT_CV_SUMMARY)
    p.add_argument("--ensemble-dir", default=DEFAULT_ENSEMBLE_DIR)
    p.add_argument(
        "--calibration-metrics-dir",
        default=DEFAULT_CALIBRATION_METRICS_DIR,
    )
    p.add_argument("--mcmc-model", default=DEFAULT_MCMC_MODEL)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--n-samples", type=int, default=DEFAULT_N_SAMPLES)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--lammps-exec", type=Path, default=DEFAULT_LAMMPS_EXEC)
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument(
        "--force-recompute-pod",
        action="store_true",
        help="Ignore POD energy caches and re-evaluate ensembles.",
    )
    p.add_argument(
        "--skip-cv",
        action="store_true",
        help="Skip the within-SE CV ensemble.",
    )
    p.add_argument(
        "--skip-mcmc",
        action="store_true",
        help="Skip the MCMC POD ensemble.",
    )
    p.add_argument(
        "--skip-pod",
        action="store_true",
        help="Plot DFT only (no POD ensembles).",
    )
    args = p.parse_args(argv)

    os.chdir(UQ_DIR)
    records = load_dft_records(Path(args.data_dir))
    print(f"DFT records: {len(records)}/{N_CONFIGS}", flush=True)
    if not records:
        print("No DFT energies found.", file=sys.stderr)
        return 1

    do_cv = not args.skip_pod and not args.skip_cv
    do_mcmc = not args.skip_pod and not args.skip_mcmc

    cv_curve: Optional[EnsembleCurve] = None
    mcmc_curve: Optional[EnsembleCurve] = None

    if do_cv:
        cv_E = load_or_compute_cv_energies(
            Path(args.data_dir),
            Path(args.cv_cache),
            force=bool(args.force_recompute_pod),
            cv_dir=Path(args.cv_dir),
            cv_summary=Path(args.cv_summary),
            lammps_exec=Path(args.lammps_exec),
        )
        cv_curve = EnsembleCurve(
            label="CV",
            color=CV_COLOR,
            energy_eV_per_atom=cv_E,
        )

    if do_mcmc:
        mcmc_E = load_or_compute_mcmc_energies(
            Path(args.data_dir),
            Path(args.mcmc_cache),
            model_name=str(args.mcmc_model),
            force=bool(args.force_recompute_pod),
            ensemble_dir=str(args.ensemble_dir),
            calibration_metrics_dir=str(args.calibration_metrics_dir),
            temperature=args.temperature,
            n_samples=int(args.n_samples),
            seed=int(args.seed),
            lammps_exec=Path(args.lammps_exec),
        )
        mcmc_curve = EnsembleCurve(
            label="MCMC",
            color=MCMC_COLOR,
            energy_eV_per_atom=mcmc_E,
        )

    fig_dir = Path(args.fig_dir)
    mcmc_tag = "MCMC"
    if do_mcmc:
        name = str(args.mcmc_model)
        if "POD_index_" in name:
            mcmc_tag = "POD_index_" + name.split("POD_index_", 1)[1].split("_", 1)[0]
        else:
            mcmc_tag = name.replace("POD_energy_", "")[:32]
    for theta in THETA:
        theta_tag = f"{float(theta):.2f}".replace(".", "p")
        if cv_curve is not None:
            plot_energy_vs_lambda(
                records,
                float(theta),
                fig_dir,
                ensembles=[cv_curve],
                out_name=(
                    f"tblg_relaxation_pathway_energy_vs_lambda_"
                    f"CV_theta{theta_tag}.png"
                ),
                dpi=int(args.dpi),
            )
        if mcmc_curve is not None:
            plot_energy_vs_lambda(
                records,
                float(theta),
                fig_dir,
                ensembles=[mcmc_curve],
                out_name=(
                    f"tblg_relaxation_pathway_energy_vs_lambda_"
                    f"{mcmc_tag}_theta{theta_tag}.png"
                ),
                dpi=int(args.dpi),
            )
        if cv_curve is not None and mcmc_curve is not None:
            plot_energy_vs_lambda(
                records,
                float(theta),
                fig_dir,
                ensembles=[cv_curve, mcmc_curve],
                out_name=(
                    f"tblg_relaxation_pathway_energy_vs_lambda_"
                    f"CV_{mcmc_tag}_theta{theta_tag}.png"
                ),
                dpi=int(args.dpi),
            )
        if cv_curve is None and mcmc_curve is None:
            plot_energy_vs_lambda(
                records,
                float(theta),
                fig_dir,
                ensembles=[],
                out_name=(
                    f"tblg_relaxation_pathway_energy_vs_lambda_"
                    f"DFT_theta{theta_tag}.png"
                ),
                dpi=int(args.dpi),
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
