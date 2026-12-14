#!/usr/bin/env python3
"""
PCA of training vs twisted-bilayer (tBLG) descriptors for POD and ACSF_sk models.

For every model in ``--models`` the descriptors of the training set (the same
data as :func:`blg_model_builder.data.loader.load_data_for_model`) are robust-
scaled, a two-component PCA is fitted on them, and the tBLG descriptors at
``--twist-angle`` are projected into the same plane:

* ``POD_energy_POD_index_<i>_<hash>`` -- per-atom POD descriptors
  (``compute pod/atom`` in LAMMPS);
* ``ACSF_hoppings_sk_M_<M>_W_<W>`` -- per-bond Slater-Koster ACSF descriptors.

The tBLG structure is either ``flat`` (unrelaxed) or ``relaxed``: the
atom-wise mean of the relaxed trajectories of ``--relaxation-model`` under
``trajectories/relaxation/<model>/T<T>/theta<angle>deg/`` (written by
:mod:`blg_model_builder.analysis.relaxation`).

Outputs (under the results directory)::

    figures/descriptor_pca/<POD model>/pca_pod_<flat|relaxed>_theta<angle>.png
    figures/descriptor_pca/<ACSF model>/pca_bdtb_<flat|relax>_theta<angle>.png

Examples
--------
::

    python plot_descriptors_pca.py --structure flat \\
        --models POD_energy_POD_index_15_<hash> ACSF_hoppings_sk_M_10_W_5
    python plot_descriptors_pca.py --structure relaxed --twist-angle 1.05 \\
        --models POD_energy_POD_index_15_<hash> ACSF_hoppings_sk_M_10_W_5
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ase import Atoms
from ase.io import read
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler

from blg_model_builder.analysis.relaxation import (
    DEFAULT_OUTPUT_DIR as RELAXATION_OUTPUT_DIR,
    build_tblg_atoms,
    relaxation_output_dir,
)
from blg_model_builder.data.loader import load_data_for_model
from blg_model_builder.fitting.pod_selection import (
    load_pod_search_results,
    pod_hyperparams_from_row,
)
from blg_model_builder.models.lammps_calculators import PODLammpsCalculator
from blg_model_builder.models.potentials import ncoeff_from_params
from blg_model_builder.models.tb_descriptors import get_acsf_sk_hopping_descriptors
from blg_model_builder.paths import enter_results_dir

CSFONT = {"fontname": "sans-serif", "size": 20}
LEGEND_PROP = {"family": CSFONT["fontname"], "size": CSFONT["size"]}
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

DEFAULT_FIGURES_DIR = Path("figures") / "descriptor_pca"
DEFAULT_TWIST = 1.05
DEFAULT_RELAXATION_T = "0.1"
DEFAULT_R_CUT_TB = 6.0
DEFAULT_MAX_TRAIN = 20000
DEFAULT_MAX_TBLG = 20000
TRAIN_COLOR = "steelblue"
TBLG_COLOR = "darkorange"
RNG = np.random.default_rng(0)

_RE_POD_MODEL = re.compile(r"^POD_energy_POD_index_(\d+)_([0-9a-f]+)$", re.I)
_RE_ACSF_MODEL = re.compile(r"^ACSF_hoppings_sk_M_(\d+)_W_(\d+)$", re.I)


# ---------------------------------------------------------------------------
# tBLG structure
# ---------------------------------------------------------------------------


def _last_relaxed_frame(traj_path: Path) -> Atoms:
    frames = read(str(traj_path), index=":")
    for fr in reversed(frames):
        if str(fr.info.get("frame", "")).lower() == "relaxed":
            return fr
    return frames[-1]


def mean_relaxed_structure(traj_dir: Path) -> Atoms:
    """Atom-wise mean of relaxed frames (in-plane minimum image w.r.t. the first sample)."""
    trajs = sorted(p for p in Path(traj_dir).glob("*.traj") if "_FAIL" not in p.name)
    if not trajs:
        raise FileNotFoundError(f"No .traj files in {traj_dir}")
    print(f"Averaging {len(trajs)} relaxed structures from {traj_dir} …", flush=True)
    ref = _last_relaxed_frame(trajs[0])
    cell = np.asarray(ref.cell, dtype=float)
    inv = np.linalg.inv(cell)
    ref_pos = np.asarray(ref.positions, dtype=float)
    acc = np.zeros_like(ref_pos)
    n = 0
    for f in trajs:
        pos = np.asarray(_last_relaxed_frame(f).positions, dtype=float)
        if pos.shape != ref_pos.shape:
            print(f"  skip {f.name}: shape {pos.shape}", flush=True)
            continue
        frac = (pos - ref_pos) @ inv
        frac[:, :2] -= np.round(frac[:, :2])
        acc += ref_pos + frac @ cell
        n += 1
    out = ref.copy()
    out.set_positions(acc / float(n))
    print(f"  mean structure: N={len(out)} from {n} samples", flush=True)
    return out


def resolve_tblg_atoms(
    *,
    structure: str,
    twist_angle: float,
    relaxation_model: Optional[str] = None,
    relaxation_temperature: str = DEFAULT_RELAXATION_T,
    cache_dir: Path = DEFAULT_FIGURES_DIR,
) -> Atoms:
    """tBLG at ``twist_angle``: flat, or the mean relaxed structure of an ensemble.

    For ``structure="relaxed"`` the mean of the trajectories of
    ``relaxation_model`` at temperature label ``relaxation_temperature`` is
    cached as ``<cache_dir>/<model>/T<T>/theta<angle>_mean_relaxed.xyz``.
    """
    if structure == "flat":
        print(f"Building flat (unrelaxed) tBLG at θ={twist_angle:g}° …", flush=True)
        return build_tblg_atoms(float(twist_angle))
    if structure != "relaxed":
        raise ValueError(f"Unknown structure mode {structure!r}")
    if not relaxation_model:
        raise ValueError("structure='relaxed' needs a relaxation model (--relaxation-model).")

    cache = (
        Path(cache_dir)
        / relaxation_model
        / f"T{relaxation_temperature}"
        / f"theta{float(twist_angle):g}_mean_relaxed.xyz"
    )
    if cache.is_file():
        print(f"Loading cached mean relaxed structure {cache}", flush=True)
        return read(str(cache))

    traj_dir = relaxation_output_dir(
        RELAXATION_OUTPUT_DIR, relaxation_model, relaxation_temperature, float(twist_angle),
    )
    atoms = mean_relaxed_structure(Path(traj_dir))
    cache.parent.mkdir(parents=True, exist_ok=True)
    atoms.write(str(cache))
    print(f"  cached {cache}", flush=True)
    return atoms


# ---------------------------------------------------------------------------
# Descriptors
# ---------------------------------------------------------------------------


def pod_hyperparams_for_model(model_name: str) -> Tuple[dict, float]:
    """``(pod_hyperparams, rcut)`` of ``POD_energy_POD_index_<i>_<hash>`` (looked up by hash)."""
    m = _RE_POD_MODEL.match(model_name)
    if not m:
        raise ValueError(f"Expected POD_energy_POD_index_<i>_<hash>, got {model_name!r}")
    df = load_pod_search_results()
    hits = df.index[df["hash"].astype(str).str.strip().str.lower() == m.group(2).lower()]
    if len(hits) == 0:
        raise ValueError(f"POD hash {m.group(2)!r} not found in the hyperparameter-search CSV")
    pod_hp, rcut, _ = pod_hyperparams_from_row(df.loc[hits[0]])
    return pod_hp, float(rcut)


def pod_descriptors(model_name: str, tblg: Atoms, cache_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Per-atom POD descriptors ``(X_train, X_tblg)``; training rows are cached."""
    pod_hp, rcut = pod_hyperparams_for_model(model_name)
    calc = PODLammpsCalculator(
        pod_hp, np.zeros(ncoeff_from_params(pod_hp)), elements=["C"], cutoff=rcut,
    )
    try:
        cache_path = Path(cache_dir) / model_name / "train_pod_atom_descriptors.npz"
        if cache_path.is_file():
            print(f"Loading cached train POD atom descriptors {cache_path}", flush=True)
            X_train = np.asarray(np.load(cache_path)["descriptors"], dtype=float)
        else:
            print("Computing per-atom POD descriptors on the training set …", flush=True)
            x_train, *_ = load_data_for_model("POD_energy", supercells=1)
            X_train = np.asarray(
                calc.compute_pod_atom_descriptors_batch(list(x_train["energy"]), verbose=True),
                dtype=float,
            )
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache_path, descriptors=X_train)
            print(f"  cached {cache_path}", flush=True)
        print(f"Computing per-atom POD descriptors on tBLG (N={len(tblg)}) …", flush=True)
        X_tblg = np.array(calc.compute_pod_atom_descriptors(tblg), dtype=float, copy=True)
    finally:
        calc.close()
    print(f"  train {X_train.shape}  tBLG {X_tblg.shape}", flush=True)
    return X_train, X_tblg


def _to_numpy(X) -> np.ndarray:
    """NumPy copy of a NumPy or CuPy array (ACSF descriptors live on the GPU when available)."""
    return np.asarray(X.get() if hasattr(X, "get") else X, dtype=float)


def acsf_descriptors(model_name: str, tblg: Atoms, r_cut: float) -> Tuple[np.ndarray, np.ndarray]:
    """Per-bond SK ACSF descriptors ``(X_train, X_tblg)``."""
    m = _RE_ACSF_MODEL.match(model_name)
    if not m:
        raise ValueError(f"Expected ACSF_hoppings_sk_M_<M>_W_<W>, got {model_name!r}")
    M, W = int(m.group(1)), int(m.group(2))
    print(f"Computing ACSF_sk descriptors (M={M}, W={W}) …", flush=True)
    x_train, *_ = load_data_for_model(model_name, M=M, W=W, r_cut=float(r_cut))
    X_train = np.vstack([_to_numpy(b) for b in x_train["hopping"] if np.size(b)])
    X_tblg = _to_numpy(get_acsf_sk_hopping_descriptors(tblg, M=M, W=W, r_cut=float(r_cut))[0])
    print(f"  train {X_train.shape}  tBLG {X_tblg.shape}", flush=True)
    return X_train, X_tblg


# ---------------------------------------------------------------------------
# PCA and plotting
# ---------------------------------------------------------------------------


def subsample_rows(X: np.ndarray, n_max: int) -> np.ndarray:
    if X.shape[0] <= n_max or n_max <= 0:
        return X
    return X[RNG.choice(X.shape[0], size=int(n_max), replace=False)]


def _finite_rows(X: np.ndarray, *, label: str, clip: float = 1e6) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    keep = np.all(np.isfinite(X), axis=1)
    n_drop = int(np.count_nonzero(~keep))
    if n_drop:
        print(f"  {label}: dropped {n_drop}/{X.shape[0]} non-finite descriptor rows", flush=True)
    return np.clip(X[keep], -float(clip), float(clip))


def fit_pca_projection(X_train: np.ndarray, X_tblg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Robust-scale and fit a 2-component PCA on training rows; project both sets."""
    X_train = _finite_rows(X_train, label="train")
    X_tblg = _finite_rows(X_tblg, label="tBLG")
    scaler = RobustScaler()
    Z_train = np.nan_to_num(scaler.fit_transform(X_train), nan=0.0, posinf=0.0, neginf=0.0)
    Z_tblg = np.nan_to_num(scaler.transform(X_tblg), nan=0.0, posinf=0.0, neginf=0.0)
    if Z_train.shape[0] < 2:
        raise RuntimeError("Need at least two training rows for PCA.")
    pca = PCA(n_components=2)
    emb_train = pca.fit_transform(Z_train)
    emb_tblg = pca.transform(Z_tblg)
    print(f"  PCA explained variance: {pca.explained_variance_ratio_.sum():.3f}", flush=True)
    return emb_train, emb_tblg


def plot_pca(emb_train: np.ndarray, emb_tblg: np.ndarray, *, out_path: Path, dpi: int) -> None:
    """Scatter training and tBLG points in the PC-1 / PC-2 plane."""
    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    ax.scatter(
        emb_train[:, 0], emb_train[:, 1],
        s=12, alpha=0.55, c=TRAIN_COLOR, label="training", edgecolors="none", zorder=1,
    )
    if emb_tblg.shape[0]:
        ax.scatter(
            emb_tblg[:, 0], emb_tblg[:, 1],
            s=28, alpha=0.85, color=TBLG_COLOR, label="tBLG", edgecolors="none", zorder=3,
        )
    ax.set_xlabel("PC-1", fontdict=CSFONT)
    ax.set_ylabel("PC-2", fontdict=CSFONT)
    ax.tick_params(axis="both", labelsize=CSFONT["size"])
    ax.legend(frameon=False, loc="best", prop=LEGEND_PROP)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}", flush=True)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="PCA of POD / ACSF_sk training descriptors vs tBLG descriptors.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--models",
        nargs="+",
        required=True,
        help=(
            "Model folder names: POD_energy_POD_index_<i>_<hash> and/or "
            "ACSF_hoppings_sk_M_<M>_W_<W>."
        ),
    )
    p.add_argument(
        "--structure",
        choices=("flat", "relaxed"),
        required=True,
        help="tBLG geometry: unrelaxed flat cell, or mean relaxed ensemble structure.",
    )
    p.add_argument(
        "--twist-angle",
        type=float,
        default=DEFAULT_TWIST,
        help=f"Twist angle in degrees (default: {DEFAULT_TWIST:g}).",
    )
    p.add_argument(
        "--relaxation-model",
        default=None,
        help=(
            "Ensemble whose relaxed trajectories define the relaxed tBLG "
            "(default: the POD model in --models)."
        ),
    )
    p.add_argument(
        "--relaxation-temperature",
        default=DEFAULT_RELAXATION_T,
        help=f"Temperature label of the relaxed trajectories (default: {DEFAULT_RELAXATION_T}).",
    )
    p.add_argument(
        "--tb-rcut",
        type=float,
        default=DEFAULT_R_CUT_TB,
        help=f"ACSF hopping cutoff in Å (default: {DEFAULT_R_CUT_TB:g}).",
    )
    p.add_argument(
        "--max-train",
        type=int,
        default=DEFAULT_MAX_TRAIN,
        help=f"Max training rows in the PCA (default: {DEFAULT_MAX_TRAIN}).",
    )
    p.add_argument(
        "--max-tblg",
        type=int,
        default=DEFAULT_MAX_TBLG,
        help=f"Max tBLG rows plotted (default: {DEFAULT_MAX_TBLG}).",
    )
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    enter_results_dir()
    figures_root = Path(args.figures_dir)

    for name in args.models:
        if not (_RE_POD_MODEL.match(name) or _RE_ACSF_MODEL.match(name)):
            raise SystemExit(
                f"Unsupported model {name!r}: expected POD_energy_POD_index_<i>_<hash> "
                "or ACSF_hoppings_sk_M_<M>_W_<W>."
            )
    relaxation_model = args.relaxation_model or next(
        (n for n in args.models if _RE_POD_MODEL.match(n)), None,
    )
    tblg = resolve_tblg_atoms(
        structure=args.structure,
        twist_angle=float(args.twist_angle),
        relaxation_model=relaxation_model,
        relaxation_temperature=str(args.relaxation_temperature),
        cache_dir=figures_root,
    )
    theta_tag = f"theta{float(args.twist_angle):g}"

    for model_name in args.models:
        print(f"\n--- {model_name} ---", flush=True)
        if _RE_POD_MODEL.match(model_name):
            X_train, X_tblg = pod_descriptors(model_name, tblg, figures_root)
            fname = f"pca_pod_{args.structure}_{theta_tag}.png"
        else:
            X_train, X_tblg = acsf_descriptors(model_name, tblg, float(args.tb_rcut))
            struct_tag = "relax" if args.structure == "relaxed" else args.structure
            fname = f"pca_bdtb_{struct_tag}_{theta_tag}.png"
        emb_train, emb_tblg = fit_pca_projection(
            subsample_rows(X_train, int(args.max_train)),
            subsample_rows(X_tblg, int(args.max_tblg)),
        )
        plot_pca(emb_train, emb_tblg, out_path=figures_root / model_name / fname, dpi=int(args.dpi))


if __name__ == "__main__":
    main()
