#!/usr/bin/env python3
"""
UMAP / PCA / Mahalanobis plots of training vs tBLG descriptors (POD, ACSF_sk).

Training descriptors come from the same datasets as ``get_MCMC_inputs``.
The tBLG structure at ``--twist-angle`` is either ``flat`` (unrelaxed) or
``relaxed`` (mean POD ensemble trajectories).

Reference graphite and diamond structures (100 by default) are overlaid on
UMAP scatter plots only; PCA and Mahalanobis plots use training + tBLG.

Also writes **Mahalanobis distance vs prediction uncertainty** for training
(blue) and tBLG (orange) descriptors: ensemble std of per-atom POD energies
and per-bond ACSF_sk hoppings.

POD descriptors are **per atom**; ACSF_sk remain per bond.

Example
-------
::

    python visualizations/plot_descriptor_umap.py \\
        --pod-index 15 --M 10 --W 5 --structure flat
    python visualizations/plot_descriptor_umap.py \\
        --pod-index 15 --M 10 --W 5 --structure relaxed
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.io import read
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler

HERE = Path(__file__).resolve().parent
UQ_DIR = HERE.parent
sys.path.insert(0, str(UQ_DIR))

# Prefer Allegro helper — avoids importing the heavy / fragile relaxation UQ module.
from fit_allegro_and_relax import build_tblg_atoms  # noqa: E402

from blg_model_builder.DataLoader import load_data_for_model
from blg_model_builder.ensemble_io import (  # noqa: E402
    DEFAULT_CALIBRATION_METRICS_DIR,
    load_ensemble_pickle,
    resolve_ensemble_pickle,
)
from blg_model_builder.pod_model_selection import (
    load_pod_search_results,
    pod_hyperparams_for_index,
    pod_hyperparams_from_row,
)
from blg_model_builder.potentials import ncoeff_from_params
from blg_model_builder.tb_descriptors import get_acsf_sk_hopping_descriptors


def _PODLammpsCalculator():
    """Lazy import to avoid the potentials ↔ lammps_interface cycle."""
    from blg_model_builder.lammps_interface import PODLammpsCalculator

    return PODLammpsCalculator


def _savefig_png(fig, out_path: Path, *, dpi: int = 150) -> None:
    """Write PNG via a temp file then replace (avoids WSL/Windows overwrite locks)."""
    out_path = Path(out_path)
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
        # Fallback: direct write (e.g. if replace fails on some mounts).
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")


CSFONT = {"fontname": "sans-serif", "size": 20}
# Match axis-label size (same as plot_tblg_bands axis labels).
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

DEFAULT_TWIST = 1.05
DEFAULT_POD_T = 0.1
DEFAULT_R_CUT_TB = 6.0
DEFAULT_MAX_TRAIN = 20000
DEFAULT_MAX_TBLG = 20000
DEFAULT_N_REF_FRAMES = 100
DEFAULT_STRAIN_MAX = 0.01
DEFAULT_GRAPHITE_D0 = 3.35
DEFAULT_GRAPHITE_A = 2.4694
DEFAULT_DIAMOND_A0 = 3.567
DEFAULT_MAHALANOBIS_RIDGE = 1e-6
DEFAULT_ENSEMBLE_DIR = "ensembles"
DEFAULT_TRAIN_DENSITY_LIMIT = 0.01
DEFAULT_MAX_UNC_POINTS = 20000
TRAIN_COLOR = "steelblue"
TBLG_COLOR = "darkorange"
GRAPHITE_COLOR = "forestgreen"
DIAMOND_COLOR = "crimson"
POD_UNC_COLOR = "C0"
ACSF_UNC_COLOR = "C1"
RNG = np.random.default_rng(0)


def last_relaxed_frame(traj_path: Path) -> Atoms:
    frames = read(str(traj_path), index=":")
    if not isinstance(frames, list):
        frames = [frames]
    for fr in reversed(frames):
        if str(fr.info.get("frame", "")).lower() == "relaxed":
            return fr
    return frames[-1]


def mean_relaxed_structure(traj_dir: Path) -> Atoms:
    """Atom-wise MIC average of relaxed frames (xy wrapped to a reference)."""
    trajs = sorted(p for p in traj_dir.glob("*.traj") if "_FAIL" not in p.name)
    if not trajs:
        raise FileNotFoundError(f"No .traj files in {traj_dir}")

    print(
        f"Averaging {len(trajs)} relaxed structures from {traj_dir} …",
        flush=True,
    )
    ref = last_relaxed_frame(trajs[0])
    cell = np.asarray(ref.cell, dtype=float)
    inv = np.linalg.inv(cell)
    ref_pos = np.asarray(ref.positions, dtype=float)
    acc = np.zeros_like(ref_pos)
    n = 0
    for f in trajs:
        a = last_relaxed_frame(f)
        pos = np.asarray(a.positions, dtype=float)
        if pos.shape != ref_pos.shape:
            print(f"  skip {f.name}: shape {pos.shape}", flush=True)
            continue
        d = pos - ref_pos
        frac = d @ inv
        frac[:, :2] -= np.round(frac[:, :2])
        acc += ref_pos + frac @ cell
        n += 1
    if n == 0:
        raise RuntimeError("No structures averaged.")
    out = ref.copy()
    out.set_positions(acc / float(n))
    print(f"  mean structure: N={len(out)} from {n} samples", flush=True)
    return out


def resolve_tblg_atoms(
    *,
    structure: str,
    twist_angle: float,
    pod_index: int,
    pod_hash: str,
    pod_temperature: float,
    cache_dir: Path,
) -> Atoms:
    if structure == "flat":
        print(
            f"Building flat (unrelaxed) TBLG at θ={twist_angle:g}° …",
            flush=True,
        )
        return build_tblg_atoms(float(twist_angle))

    if structure != "relaxed":
        raise ValueError(f"Unknown structure mode {structure!r}")

    model_dir = (
        UQ_DIR
        / "trajectories"
        / "relaxation"
        / f"POD_energy_POD_index_{int(pod_index)}_{pod_hash}"
        / f"T{float(pod_temperature):g}"
        / f"theta{float(twist_angle):g}deg"
    )
    cache = (
        cache_dir
        / f"POD_energy_POD_index_{int(pod_index)}_{pod_hash}"
        / f"T{float(pod_temperature):g}"
        / f"theta{float(twist_angle):g}_mean_relaxed.xyz"
    )
    if cache.is_file():
        print(f"Loading cached mean relaxed structure {cache}", flush=True)
        return read(str(cache))

    # Reuse the earlier figures/ cache if present.
    legacy = (
        UQ_DIR
        / "figures"
        / f"POD15_T{float(pod_temperature):g}_theta{float(twist_angle):g}_mean_relaxed.xyz"
    )
    if legacy.is_file() and int(pod_index) == 15:
        print(f"Loading legacy mean relaxed structure {legacy}", flush=True)
        return read(str(legacy))

    atoms = mean_relaxed_structure(model_dir)
    cache.parent.mkdir(parents=True, exist_ok=True)
    atoms.write(str(cache))
    print(f"  cached {cache}", flush=True)
    return atoms


def stack_descriptor_blocks(blocks: Sequence) -> np.ndarray:
    rows = [np.asarray(b, dtype=float) for b in blocks if np.asarray(b).size]
    if not rows:
        return np.empty((0, 0), dtype=float)
    return np.vstack(rows)


def subsample_rows(X: np.ndarray, n_max: int, *, rng=RNG) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"Expected 2-D array, got shape {X.shape}")
    if X.shape[0] <= n_max or n_max <= 0:
        return X
    ix = rng.choice(X.shape[0], size=int(n_max), replace=False)
    return X[ix]


def _finite_rows(X: np.ndarray, *, label: str, clip: float = 1e6) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"Expected 2-D array, got shape {X.shape}")
    keep = np.all(np.isfinite(X), axis=1)
    n_drop = int(np.count_nonzero(~keep))
    if n_drop:
        print(f"  {label}: dropped {n_drop}/{X.shape[0]} non-finite descriptor rows", flush=True)
    X = np.clip(X[keep], -float(clip), float(clip))
    return X


def load_acsf_train_descriptors(M: int, W: int, r_cut: float) -> np.ndarray:
    print(
        f"Loading ACSF_hoppings_sk training descriptors (M={M}, W={W}) …",
        flush=True,
    )
    x_train, _x_test, _x, _y_train, _y_test, _y = load_data_for_model(
        "ACSF_hoppings_sk",
        M=int(M),
        W=int(W),
        r_cut=float(r_cut),
    )
    X = stack_descriptor_blocks(x_train["hopping"])
    print(f"  train hopping descriptors: {X.shape}", flush=True)
    return X


def acsf_tblg_descriptors(
    atoms: Atoms,
    *,
    M: int,
    W: int,
    r_cut: float,
) -> np.ndarray:
    print(
        f"Computing ACSF_sk descriptors on TBLG (N={len(atoms)}, M={M}, W={W}) …",
        flush=True,
    )
    dsc, _ = get_acsf_sk_hopping_descriptors(
        atoms, M=int(M), W=int(W), r_cut=float(r_cut),
    )
    X = np.asarray(dsc, dtype=float)
    print(f"  TBLG hopping descriptors: {X.shape}", flush=True)
    return X


def resolve_pod_selection(
    *,
    pod_index: Optional[int],
    pod_hash: Optional[str],
    csv_path: Optional[Path],
) -> Tuple[int, dict, float, str]:
    """
    Resolve ``(POD_index, hyperparams, rcut, hash)`` from CLI options.

    Prefer ``--pod-hash`` when given (looked up in ``--pod-csv`` or the default
    search CSV).  Otherwise use ``--pod-index``.
    """
    csv_kw = {"csv_path": Path(csv_path)} if csv_path is not None else {}
    if pod_hash is not None and str(pod_hash).strip():
        want = str(pod_hash).strip()
        df = load_pod_search_results(**csv_kw) if csv_kw else load_pod_search_results()
        hits = [int(i) for i in df.index[df["hash"].astype(str) == want].tolist()]
        if not hits:
            where = str(csv_path) if csv_path is not None else "default POD search CSV"
            raise ValueError(f"POD hash {want!r} not found in {where}")
        if len(hits) > 1:
            print(
                f"Warning: hash {want} appears at rows {hits}; using {hits[0]}",
                flush=True,
            )
        idx = hits[0]
        row = df.iloc[idx]
        pod_hp, rcut, h = pod_hyperparams_from_row(row)
        return idx, pod_hp, float(rcut), str(h)

    if pod_index is None:
        raise ValueError("Provide --pod-index and/or --pod-hash")
    idx = int(pod_index)
    pod_hp, rcut, h = pod_hyperparams_for_index(
        idx, require_fit_cache=False, **csv_kw,
    )
    return idx, pod_hp, float(rcut), str(h)


def load_pod_train_and_calc(
    pod_index: int,
    *,
    cache_dir: Optional[Path] = None,
    csv_path: Optional[Path] = None,
    pod_hp: Optional[dict] = None,
    rcut: Optional[float] = None,
    pod_hash: Optional[str] = None,
) -> Tuple[np.ndarray, object, str, float]:
    if pod_hp is None or rcut is None or pod_hash is None:
        csv_kw = {"csv_path": Path(csv_path)} if csv_path is not None else {}
        pod_hp, rcut, pod_hash = pod_hyperparams_for_index(
            int(pod_index), require_fit_cache=False, **csv_kw,
        )
    ncoeff = int(ncoeff_from_params(pod_hp))
    print(
        f"POD_index={pod_index} hash={pod_hash} rcut={float(rcut):g} ncoeff={ncoeff}",
        flush=True,
    )

    calc = _PODLammpsCalculator()(
        pod_hp,
        np.zeros(ncoeff, dtype=float),
        elements=["C"],
        cutoff=float(rcut),
    )

    cache_path = None
    if cache_dir is not None:
        cache_path = (
            Path(cache_dir)
            / f"POD_energy_POD_index_{int(pod_index)}_{pod_hash}"
            / "train_pod_atom_descriptors.npz"
        )
        if cache_path.is_file():
            print(f"Loading cached train POD atom descriptors {cache_path}", flush=True)
            X_train = np.asarray(np.load(cache_path)["descriptors"], dtype=float)
            if X_train.ndim != 2 or X_train.shape[1] < 1:
                print(
                    f"  ignoring cache with shape {X_train.shape}",
                    flush=True,
                )
            else:
                print(f"  train POD atom descriptors: {X_train.shape}", flush=True)
                return X_train, calc, str(pod_hash), float(rcut)

    print("Loading POD_energy training structures …", flush=True)
    x_train, _x_test, _x, _y_train, _y_test, _y = load_data_for_model(
        "POD_energy",
        supercells=1,
    )
    train_atoms = list(x_train["energy"])
    n_train_atoms = int(sum(len(a) for a in train_atoms))
    print(
        f"  train structures: {len(train_atoms)}  "
        f"atoms: {n_train_atoms}",
        flush=True,
    )

    print("Computing per-atom POD descriptors on training set …", flush=True)
    X_train = np.asarray(
        calc.compute_pod_atom_descriptors_batch(train_atoms, verbose=True),
        dtype=float,
    )
    print(f"  train POD atom descriptors: {X_train.shape}", flush=True)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, descriptors=X_train)
        print(f"  cached {cache_path}", flush=True)
    return X_train, calc, str(pod_hash), float(rcut)


def pod_tblg_descriptors(calc, atoms: Atoms) -> np.ndarray:
    print(f"Computing per-atom POD descriptors on TBLG (N={len(atoms)}) …", flush=True)
    X = np.array(calc.compute_pod_atom_descriptors(atoms), dtype=np.float64, copy=True)
    print(f"  TBLG POD atom descriptors: {X.shape}", flush=True)
    return X


def reference_strain_combinations(
    n_frames: int = DEFAULT_N_REF_FRAMES,
    strain_max: float = DEFAULT_STRAIN_MAX,
) -> list[tuple[float, float, float]]:
    """
    ``(e1, e2, e3)`` normal strains along the three cell lattice vectors.

    Builds an ``n1 × n2 × n3`` grid with ``n1 * n2 * n3 == n_frames`` (default
    100 = 10 × 10 × 1: in-plane ``a₁`` / ``a₂`` strains, ``a₃`` unstrained).
    """
    n_frames = int(n_frames)
    if n_frames < 1:
        raise ValueError(f"n_frames must be positive, got {n_frames}")

    # Prefer a 2-D in-plane grid when n is a perfect square (e.g. 100 = 10×10).
    n_side = int(round(np.sqrt(n_frames)))
    if n_side * n_side == n_frames:
        n1 = n2 = n_side
        n3 = 1
    else:
        # General factorization n1 × n2 × n3 ≈ n_frames (e.g. 10×5×2).
        n1 = int(round(n_frames ** (1.0 / 3.0)))
        n1 = max(2, n1)
        n2 = int(round(np.sqrt(n_frames / n1)))
        n2 = max(2, n2)
        n3 = max(1, int(round(n_frames / (n1 * n2))))
        while n1 * n2 * n3 < n_frames:
            n2 += 1
        while n1 * n2 * n3 > n_frames and n3 > 1:
            n3 -= 1

    e1_vals = np.linspace(-float(strain_max), float(strain_max), n1)
    e2_vals = np.linspace(-float(strain_max), float(strain_max), n2)
    if n3 <= 1:
        e3_vals = np.array([0.0])
    else:
        e3_vals = np.linspace(
            -0.5 * float(strain_max), 0.5 * float(strain_max), n3,
        )

    combos: list[tuple[float, float, float]] = []
    for e1 in e1_vals:
        for e2 in e2_vals:
            for e3 in e3_vals:
                combos.append((float(e1), float(e2), float(e3)))
                if len(combos) >= n_frames:
                    return combos[:n_frames]
    return combos[:n_frames]


def apply_cell_vector_strain(
    atoms: Atoms,
    e1: float,
    e2: float,
    e3: float,
) -> Atoms:
    """Apply normal strains ``e1, e2, e3`` along the three cell lattice vectors."""
    out = atoms.copy()
    F = np.diag([1.0 + float(e1), 1.0 + float(e2), 1.0 + float(e3)])
    out.set_cell(out.cell[:] @ F.T, scale_atoms=True)
    return out


def build_graphite_reference_frames(
    *,
    d0: float = DEFAULT_GRAPHITE_D0,
    a: float = DEFAULT_GRAPHITE_A,
    n_frames: int = DEFAULT_N_REF_FRAMES,
    strain_max: float = DEFAULT_STRAIN_MAX,
) -> list[Atoms]:
    """Bernal graphite unit cell with strains along ``a₁``, ``a₂``, ``c``."""
    from blg_model_builder.geom_tools import get_bilayer_atoms

    combos = reference_strain_combinations(n_frames, strain_max)
    frames: list[Atoms] = []
    for e1, e2, e3 in combos:
        atoms = get_bilayer_atoms(float(d0), 0.0, a=float(a), c=2.0 * float(d0), sc=1)
        atoms = apply_cell_vector_strain(atoms, e1, e2, e3)
        atoms.info["reference"] = "graphite"
        atoms.info["strain"] = (float(e1), float(e2), float(e3))
        frames.append(atoms)
    print(
        f"Built {len(frames)} graphite reference frames "
        f"(d0={d0:g} Å, |e|≤{strain_max:g}, grid along cell vectors)",
        flush=True,
    )
    return frames


def build_diamond_reference_frames(
    *,
    a0: float = DEFAULT_DIAMOND_A0,
    n_frames: int = DEFAULT_N_REF_FRAMES,
    strain_max: float = DEFAULT_STRAIN_MAX,
) -> list[Atoms]:
    """Diamond cubic unit cell with strains along ``a₁``, ``a₂``, ``a₃``."""
    combos = reference_strain_combinations(n_frames, strain_max)
    frames: list[Atoms] = []
    for e1, e2, e3 in combos:
        atoms = bulk("C", crystalstructure="diamond", a=float(a0), cubic=True)
        atoms = apply_cell_vector_strain(atoms, e1, e2, e3)
        atoms.info["reference"] = "diamond"
        atoms.info["strain"] = (float(e1), float(e2), float(e3))
        frames.append(atoms)
    print(
        f"Built {len(frames)} diamond reference frames "
        f"(a0={a0:g} Å, |e|≤{strain_max:g}, grid along cell vectors)",
        flush=True,
    )
    return frames


def pod_atoms_list_descriptors(calc, atoms_list: Sequence[Atoms], *, label: str) -> np.ndarray:
    print(f"Computing per-atom POD descriptors on {label} …", flush=True)
    chunks = [
        np.asarray(calc.compute_pod_atom_descriptors(a), dtype=np.float64)
        for a in atoms_list
    ]
    X = np.vstack(chunks)
    print(f"  {label} POD atom descriptors: {X.shape}", flush=True)
    return X


def acsf_atoms_list_descriptors(
    atoms_list: Sequence[Atoms],
    *,
    M: int,
    W: int,
    r_cut: float,
    label: str,
) -> np.ndarray:
    print(f"Computing ACSF_sk descriptors on {label} …", flush=True)
    chunks = []
    for atoms in atoms_list:
        dsc, _ = get_acsf_sk_hopping_descriptors(
            atoms, M=int(M), W=int(W), r_cut=float(r_cut),
        )
        chunks.append(np.asarray(dsc, dtype=float))
    X = np.vstack(chunks)
    print(f"  {label} ACSF_sk descriptors: {X.shape}", flush=True)
    return X


def _scale_blocks(
    X_train: np.ndarray,
    blocks: Mapping[str, np.ndarray],
) -> Tuple[np.ndarray, Dict[str, np.ndarray], RobustScaler]:
    """Robust-scale training and query blocks using training fit statistics."""
    X_train = _finite_rows(X_train, label="train")
    names = list(blocks.keys())
    X_other = [_finite_rows(blocks[k], label=k) for k in names]
    scaler = RobustScaler()
    Z_train = scaler.fit_transform(X_train)
    Z_other = {
        name: scaler.transform(X)
        for name, X in zip(names, X_other)
    }
    Z_train = np.nan_to_num(Z_train, nan=0.0, posinf=0.0, neginf=0.0)
    for name in Z_other:
        Z_other[name] = np.nan_to_num(
            Z_other[name], nan=0.0, posinf=0.0, neginf=0.0,
        )
    return Z_train, Z_other, scaler


def fit_pca_projection(
    X_train: np.ndarray,
    blocks: Mapping[str, np.ndarray],
    *,
    random_state: int = 0,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """PCA fit on training; transform training and overlay blocks."""
    del random_state  # sklearn PCA is deterministic for fixed data.
    Z_train, Z_other, _ = _scale_blocks(X_train, blocks)
    if Z_train.shape[0] < 2:
        raise RuntimeError("Need at least two training rows for PCA.")
    pca = PCA(n_components=2)
    emb_train = pca.fit_transform(Z_train)
    emb_other = {name: pca.transform(Z) for name, Z in Z_other.items()}
    print(
        f"  PCA explained variance: {pca.explained_variance_ratio_.sum():.3f}",
        flush=True,
    )
    return emb_train, emb_other


def fit_umap_projection_blocks(
    X_train: np.ndarray,
    blocks: Mapping[str, np.ndarray],
    *,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    random_state: int = 0,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """UMAP fit on training + overlays jointly (same as legacy train+tBLG)."""
    try:
        from umap import UMAP
    except ImportError as exc:
        raise ImportError(
            "umap-learn is required for UMAP plots; use --skip-umap to "
            "generate PCA / Mahalanobis only."
        ) from exc
    Z_train, Z_other, _ = _scale_blocks(X_train, blocks)
    if Z_train.shape[0] == 0:
        raise RuntimeError("No finite training rows left for UMAP.")
    names = list(Z_other.keys())
    Z_stack = [Z_train] + [Z_other[k] for k in names]
    Z_all = np.vstack(Z_stack)
    n_neighbors = int(min(n_neighbors, max(2, Z_all.shape[0] - 1)))
    reducer = UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=float(min_dist),
        metric="euclidean",
        init="random",
        random_state=int(random_state),
    )
    emb_all = reducer.fit_transform(Z_all)
    n_tr = Z_train.shape[0]
    emb_train = emb_all[:n_tr]
    emb_other: Dict[str, np.ndarray] = {}
    start = n_tr
    for name in names:
        n = Z_other[name].shape[0]
        emb_other[name] = emb_all[start : start + n]
        start += n
    return emb_train, emb_other


def fit_umap_projection(
    X_train: np.ndarray,
    X_tblg: np.ndarray,
    *,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    random_state: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Legacy wrapper: train + single tBLG block."""
    emb_tr, emb_map = fit_umap_projection_blocks(
        X_train,
        {"tBLG": X_tblg},
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=random_state,
    )
    return emb_tr, emb_map["tBLG"]


def fit_mahalanobis_model(
    X_train: np.ndarray,
    *,
    ridge: float = DEFAULT_MAHALANOBIS_RIDGE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(mean, cov_inv)`` from training descriptor rows."""
    X = _finite_rows(X_train, label="train (Mahalanobis fit)")
    if X.shape[0] < 2:
        raise RuntimeError("Need at least two training rows for Mahalanobis.")
    mu = np.mean(X, axis=0)
    cov = np.cov(X, rowvar=False)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]], dtype=float)
    cov = np.asarray(cov, dtype=float)
    cov += float(ridge) * np.eye(cov.shape[0], dtype=float)
    cov_inv = np.linalg.inv(cov)
    return mu, cov_inv


def mahalanobis_distances(
    X: np.ndarray,
    mu: np.ndarray,
    cov_inv: np.ndarray,
    *,
    label: str,
) -> np.ndarray:
    """Per-row Mahalanobis distance to the training distribution."""
    X = _finite_rows(X, label=label)
    if X.shape[0] == 0:
        return np.empty(0, dtype=float)
    d = X - mu
    return np.sqrt(np.clip(np.sum(d @ cov_inv * d, axis=1), 0.0, None))


def linear_ensemble_mean_std(
    descriptors: np.ndarray,
    params: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Linear model ``y = D @ p`` over an MCMC parameter ensemble.

    Mean uses ``⟨p⟩``; uncertainty is the analytic std from the sample
    covariance of parameters (same construction as the ACSF hopping UQ plots).
    """
    D = np.asarray(descriptors, dtype=float)
    P = np.asarray(params, dtype=float)
    if D.ndim != 2 or P.ndim != 2:
        raise ValueError(f"Need 2-D descriptors and params, got {D.shape}, {P.shape}")
    if D.shape[1] != P.shape[1]:
        raise ValueError(
            f"Feature mismatch: descriptors {D.shape[1]} vs params {P.shape[1]}"
        )
    if P.shape[0] < 2:
        raise ValueError("Need at least two ensemble members for uncertainty.")
    mean_p = np.mean(P, axis=0)
    mean_y = D @ mean_p
    cov = np.cov(P, rowvar=False, ddof=1)
    if np.ndim(cov) == 0:
        cov = np.array([[float(cov)]], dtype=float)
    var_y = np.sum((D @ cov) * D, axis=1)
    std_y = np.sqrt(np.maximum(var_y, 0.0))
    return mean_y, std_y


def align_pod_ensemble_to_atom_descriptors(
    params: np.ndarray,
    n_atom_feat: int,
) -> np.ndarray:
    """
    Match MCMC energy coefficients to ``compute pod/atom`` columns.

    FitSNAP/POD coeff vectors often include a leading structure-level
    constant/shift term that is absent from ``compute pod/atom`` (see
    ``tests/test_lammps_py_interface.py``).  Drop that leading column when
    ``n_params == n_atom_feat + 1``.
    """
    P = np.asarray(params, dtype=float)
    if P.ndim != 2:
        raise ValueError(f"Expected 2-D ensemble params, got {P.shape}")
    if int(P.shape[1]) == int(n_atom_feat):
        return P
    if int(P.shape[1]) == int(n_atom_feat) + 1:
        print(
            f"  Aligning POD ensemble params {P.shape[1]} → {n_atom_feat} "
            "(dropping leading constant/shift term absent from pod/atom)",
            flush=True,
        )
        return P[:, 1:]
    raise ValueError(
        f"Cannot align POD ensemble n_feat={P.shape[1]} to atom "
        f"descriptor n_feat={n_atom_feat}"
    )


def load_ensemble_params(
    model_name: str,
    *,
    target: str,
    ensemble_dir: str,
    temperature: Optional[float],
    calibration_metrics_dir: str,
) -> Tuple[np.ndarray, float, Path]:
    """Load MCMC parameter matrix ``(n_samples, n_feat)`` for ``target``."""
    pkl_path, t_used = resolve_ensemble_pickle(
        model_name,
        ensemble_dir,
        temperature,
        calibration_metrics_dir=calibration_metrics_dir,
        calibration_target=target,
    )
    ens = load_ensemble_pickle(pkl_path)
    if target not in ens["ensemble"]:
        raise KeyError(
            f"{pkl_path} ensemble missing target {target!r}; "
            f"keys={list(ens['ensemble'])}"
        )
    params = np.asarray(ens["ensemble"][target], dtype=float)
    if params.ndim != 2:
        raise ValueError(f"Expected 2-D ensemble[{target!r}], got {params.shape}")
    print(
        f"  Loaded {model_name} {target} ensemble "
        f"T={t_used:g}  shape={params.shape}  ({Path(pkl_path).name})",
        flush=True,
    )
    return params, float(t_used), Path(pkl_path)


def resolve_pod_ensemble_model_name(pod_index: int, pod_hash: str, ensemble_dir: str) -> str:
    """Prefer exact ``POD_energy_POD_index_{i}_{hash}``; else first matching folder."""
    exact = f"POD_energy_POD_index_{int(pod_index)}_{pod_hash}"
    exact_dir = Path(ensemble_dir) / exact
    if exact_dir.is_dir():
        return exact
    matches = sorted(
        p.name
        for p in Path(ensemble_dir).glob(f"POD_energy_POD_index_{int(pod_index)}_*")
        if p.is_dir()
    )
    if not matches:
        return exact
    if len(matches) > 1:
        print(
            f"  Warning: multiple POD ensembles for index {pod_index}: {matches}; "
            f"using {matches[0]}",
            flush=True,
        )
    else:
        print(
            f"  Warning: no ensemble folder {exact}; using {matches[0]}",
            flush=True,
        )
    return matches[0]


def training_mahalanobis_density_limit(
    dist_train: np.ndarray,
    *,
    density: float = DEFAULT_TRAIN_DENSITY_LIMIT,
    bins: int = 40,
) -> Optional[float]:
    """
    Largest Mahalanobis distance where the training PDF equals ``density``.

    Uses the same density-normalized histogram construction as
    :func:`plot_mahalanobis_histogram` (``range=[0, p99.5]``, ``density=True``)
    and linearly interpolates the right-hand crossing of ``density``.
    """
    d = np.asarray(dist_train, dtype=float).ravel()
    d = d[np.isfinite(d)]
    if d.size < 2:
        return None
    hi = float(np.percentile(d, 99.5))
    if not np.isfinite(hi) or hi <= 0.0:
        return None
    hist, edges = np.histogram(d, bins=int(bins), range=(0.0, hi), density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    level = float(density)
    above = hist >= level
    if not np.any(above):
        print(
            f"  Warning: training Mahalanobis density never reaches {level:g}; "
            "no training-data limit line.",
            flush=True,
        )
        return None

    # Rightmost bin still above the density threshold.
    idx = int(np.where(above)[0][-1])
    if idx + 1 < hist.size and hist[idx + 1] < level:
        x0, x1 = float(centers[idx]), float(centers[idx + 1])
        y0, y1 = float(hist[idx]), float(hist[idx + 1])
        if y0 != y1:
            return x0 + (level - y0) * (x1 - x0) / (y1 - y0)
    # Fall back to the right edge of the last above-threshold bin.
    return float(edges[idx + 1])


def plot_descriptor_projection(
    emb_train: np.ndarray,
    emb_overlays: Mapping[str, np.ndarray],
    *,
    out_path: Path,
    xlabel: str,
    ylabel: str,
    dpi: int = 150,
) -> None:
    """Scatter training + labelled overlay groups in a 2-D embedding."""
    # Match training markers: filled markers with no edge border.
    overlay_style = {
        "tBLG": dict(color=TBLG_COLOR, s=28, alpha=0.85, edgecolors="none", zorder=3),
        "graphite": dict(color=GRAPHITE_COLOR, s=36, alpha=0.9, edgecolors="none", zorder=4),
        "diamond": dict(color=DIAMOND_COLOR, s=36, alpha=0.9, edgecolors="none", zorder=5),
    }
    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    ax.scatter(
        emb_train[:, 0],
        emb_train[:, 1],
        s=12,
        alpha=0.55,
        c=TRAIN_COLOR,
        label="training",
        edgecolors="none",
        zorder=1,
    )
    for name, emb in emb_overlays.items():
        if emb.shape[0] == 0:
            continue
        style = overlay_style.get(
            name,
            dict(color="gray", s=24, alpha=0.85, edgecolors="none", zorder=2),
        )
        ax.scatter(
            emb[:, 0],
            emb[:, 1],
            label=name,
            **style,
        )
    ax.set_xlabel(xlabel, fontdict=CSFONT)
    ax.set_ylabel(ylabel, fontdict=CSFONT)
    ax.tick_params(axis="both", labelsize=CSFONT["size"])
    ax.legend(frameon=False, loc="best", prop=LEGEND_PROP)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    _savefig_png(fig, out_path, dpi=dpi)
    plt.close(fig)
    print(f"Wrote {out_path}", flush=True)


def plot_umap(
    emb_train: np.ndarray,
    emb_tblg: np.ndarray,
    *,
    out_path: Path,
    dpi: int = 150,
    emb_graphite: Optional[np.ndarray] = None,
    emb_diamond: Optional[np.ndarray] = None,
) -> None:
    overlays: Dict[str, np.ndarray] = {"tBLG": emb_tblg}
    if emb_graphite is not None and emb_graphite.size:
        overlays["graphite"] = emb_graphite
    if emb_diamond is not None and emb_diamond.size:
        overlays["diamond"] = emb_diamond
    plot_descriptor_projection(
        emb_train,
        overlays,
        out_path=out_path,
        xlabel="UMAP-1",
        ylabel="UMAP-2",
        dpi=dpi,
    )


def plot_pca(
    emb_train: np.ndarray,
    emb_overlays: Mapping[str, np.ndarray],
    *,
    out_path: Path,
    dpi: int = 150,
) -> None:
    plot_descriptor_projection(
        emb_train,
        emb_overlays,
        out_path=out_path,
        xlabel="PC-1",
        ylabel="PC-2",
        dpi=dpi,
    )


def _hist_on_axis(
    ax,
    distances: Mapping[str, np.ndarray],
    names: Sequence[str],
    *,
    x_lo: float,
    x_hi: float,
    bins: int,
    colors: Mapping[str, str],
) -> None:
    edges = np.linspace(float(x_lo), float(x_hi), int(bins) + 1)
    for name in names:
        if name not in distances:
            continue
        d = np.asarray(distances[name], dtype=float).ravel()
        d = d[np.isfinite(d)]
        if d.size == 0:
            continue
        ax.hist(
            d,
            bins=edges,
            histtype="stepfilled",
            density=True,
            alpha=0.35,
            color=colors.get(name, "gray"),
            edgecolor=colors.get(name, "gray"),
            linewidth=0.8,
            label=name,
        )


def _mark_broken_xaxis(ax_left, ax_right, *, d: float = 0.012) -> None:
    """Diagonal tick marks indicating a broken x-axis between two panels."""
    kw = dict(color="k", clip_on=False, linewidth=1.0, transform=ax_left.transAxes)
    ax_left.plot((1.0 - d, 1.0 + d), (-d, +d), **kw)
    ax_left.plot((1.0 - d, 1.0 + d), (1.0 - d, 1.0 + d), **kw)
    kw["transform"] = ax_right.transAxes
    ax_right.plot((-d, +d), (-d, +d), **kw)
    ax_right.plot((-d, +d), (1.0 - d, 1.0 + d), **kw)
    ax_left.spines["right"].set_visible(False)
    ax_right.spines["left"].set_visible(False)
    ax_right.tick_params(labelleft=False)


def _mahalanobis_broken_axis_ranges(
    distances: Mapping[str, np.ndarray],
    *,
    main_names: Sequence[str] = ("training", "tBLG", "graphite"),
    main_pct: float = 99.5,
    diamond_pct: float = 99.5,
) -> Optional[tuple[tuple[float, float], tuple[float, float]]]:
    """
    Return ``((x_lo_main, x_hi_main), (x_lo_diamond, x_hi_diamond))`` when a
    broken axis helps; otherwise ``None``.
    """
    d_diamond = np.asarray(distances.get("diamond", []), dtype=float).ravel()
    d_diamond = d_diamond[np.isfinite(d_diamond)]
    if d_diamond.size == 0:
        return None

    main_chunks = []
    for name in main_names:
        if name not in distances:
            continue
        d = np.asarray(distances[name], dtype=float).ravel()
        d = d[np.isfinite(d)]
        if d.size:
            main_chunks.append(d)
    if not main_chunks:
        return None

    main_all = np.concatenate(main_chunks)
    hi_main = float(np.percentile(main_all, main_pct))
    lo_diamond = float(np.min(d_diamond))
    if lo_diamond <= hi_main * 1.02:
        return None

    pad_main = max(0.02 * hi_main, 1e-6)
    pad_diamond = max(0.02 * float(np.ptp(d_diamond)), 1e-6)
    main_range = (0.0, hi_main + pad_main)
    diamond_range = (
        max(0.0, lo_diamond - pad_diamond),
        float(np.percentile(d_diamond, diamond_pct)) + pad_diamond,
    )
    return main_range, diamond_range


def plot_mahalanobis_histogram(
    distances: Mapping[str, np.ndarray],
    *,
    out_path: Path,
    dpi: int = 150,
    bins: int = 40,
    diamond_bins: int = 24,
    training_limit: Optional[float] = None,
    training_limit_density: float = DEFAULT_TRAIN_DENSITY_LIMIT,
) -> None:
    """Overlaid density histograms of Mahalanobis distance (each integrates to 1).

    ``training_limit`` / ``training_limit_density`` are accepted for API
    compatibility but are not drawn (no ρ_train contour line or label).
    """
    del training_limit, training_limit_density
    colors = {
        "training": TRAIN_COLOR,
        "tBLG": TBLG_COLOR,
        "graphite": GRAPHITE_COLOR,
        "diamond": DIAMOND_COLOR,
    }
    main_names = ("training", "tBLG", "graphite")
    broken = _mahalanobis_broken_axis_ranges(distances)

    if broken is None:
        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        all_finite = np.concatenate(
            [np.asarray(d, dtype=float).ravel() for d in distances.values() if np.size(d)],
        )
        all_finite = all_finite[np.isfinite(all_finite)]
        if all_finite.size == 0:
            raise RuntimeError("No finite Mahalanobis distances to plot.")
        hi = float(np.percentile(all_finite, 99.5))
        _hist_on_axis(
            ax,
            distances,
            distances.keys(),
            x_lo=0.0,
            x_hi=hi,
            bins=bins,
            colors=colors,
        )
        ax.set_xlim(0.0, hi)
        ax.set_xlabel("Mahalanobis distance", fontdict=CSFONT)
        ax.set_ylabel("Probability density", fontdict=CSFONT)
        ax.tick_params(axis="both", labelsize=CSFONT["size"])
        ax.legend(frameon=False, loc="best", prop=LEGEND_PROP)
        ax.grid(True, alpha=0.25)
    else:
        (x_lo_main, x_hi_main), (x_lo_diamond, x_hi_diamond) = broken
        fig, (ax_main, ax_diamond) = plt.subplots(
            1,
            2,
            sharey=True,
            figsize=(8.5, 5.5),
            gridspec_kw={"width_ratios": [3.2, 1.0], "wspace": 0.08},
        )
        _hist_on_axis(
            ax_main,
            distances,
            main_names,
            x_lo=x_lo_main,
            x_hi=x_hi_main,
            bins=bins,
            colors=colors,
        )
        _hist_on_axis(
            ax_diamond,
            distances,
            ("diamond",),
            x_lo=x_lo_diamond,
            x_hi=x_hi_diamond,
            bins=diamond_bins,
            colors=colors,
        )
        ax_main.set_xlim(x_lo_main, x_hi_main)
        ax_diamond.set_xlim(x_lo_diamond, x_hi_diamond)
        _mark_broken_xaxis(ax_main, ax_diamond)
        ax_main.set_ylabel("Probability density", fontdict=CSFONT)
        ax_main.tick_params(axis="both", labelsize=CSFONT["size"])
        ax_diamond.tick_params(axis="both", labelsize=CSFONT["size"])
        h_main, l_main = ax_main.get_legend_handles_labels()
        h_dia, l_dia = ax_diamond.get_legend_handles_labels()
        ax_main.legend(
            h_main + h_dia,
            l_main + l_dia,
            frameon=False,
            loc="best",
            prop=LEGEND_PROP,
        )
        ax_main.grid(True, alpha=0.25)
        ax_diamond.grid(True, alpha=0.25)
        fig.supxlabel("Mahalanobis distance", fontsize=CSFONT["size"])
    fig.tight_layout()
    _savefig_png(fig, out_path, dpi=dpi)
    plt.close(fig)
    print(f"Wrote {out_path}", flush=True)


def plot_mahalanobis_vs_uncertainty(
    dist_train: np.ndarray,
    std_train: np.ndarray,
    dist_tblg: np.ndarray,
    std_tblg: np.ndarray,
    *,
    out_path: Path,
    ylabel: str,
    training_limit: Optional[float],
    dpi: int = 150,
    max_points: int = DEFAULT_MAX_UNC_POINTS,
) -> None:
    """
    Uncertainty vs Mahalanobis distance for training (blue) and tBLG (orange).

    No mean panel, no figure title, and no training-limit contour line.
    ``training_limit`` is accepted for API compatibility but is not drawn.
    """
    del training_limit

    def _prep(dist, std):
        d = np.asarray(dist, dtype=float).ravel()
        s = np.asarray(std, dtype=float).ravel()
        ok = np.isfinite(d) & np.isfinite(s)
        d, s = d[ok], s[ok]
        if d.size > int(max_points):
            ix = RNG.choice(d.size, size=int(max_points), replace=False)
            d, s = d[ix], s[ix]
        return d, s

    d_tr, s_tr = _prep(dist_train, std_train)
    d_tb, s_tb = _prep(dist_tblg, std_tblg)
    if d_tr.size == 0 and d_tb.size == 0:
        raise RuntimeError("No finite Mahalanobis / uncertainty pairs to plot.")

    fig, ax = plt.subplots(figsize=(7.5, 5.5), constrained_layout=True)
    if d_tr.size:
        ax.scatter(
            d_tr,
            s_tr,
            s=10,
            alpha=0.45,
            c=TRAIN_COLOR,
            edgecolors="none",
            zorder=2,
            label="training",
        )
    if d_tb.size:
        ax.scatter(
            d_tb,
            s_tb,
            s=10,
            alpha=0.55,
            c=TBLG_COLOR,
            edgecolors="none",
            zorder=3,
            label="tBLG",
        )
    ax.set_xlabel("Mahalanobis distance", fontdict=CSFONT)
    ax.set_ylabel(ylabel, fontdict=CSFONT)
    ax.tick_params(axis="both", labelsize=CSFONT["size"])
    ax.legend(frameon=False, loc="best", prop=LEGEND_PROP)
    ax.grid(True, alpha=0.25)
    _savefig_png(fig, out_path, dpi=dpi)
    plt.close(fig)
    print(f"Wrote {out_path}", flush=True)


def plot_mahalanobis_vs_uncertainty_combined(
    panels: Sequence[Mapping[str, object]],
    *,
    out_path: Path,
    dpi: int = 150,
    max_points: int = DEFAULT_MAX_UNC_POINTS,
) -> None:
    """Side-by-side POD / ACSF uncertainty vs Mahalanobis (train + tBLG)."""
    if not panels:
        return
    n = len(panels)
    fig, axes = plt.subplots(
        1,
        n,
        figsize=(5.8 * n, 5.5),
        constrained_layout=True,
        sharey=False,
    )
    if n == 1:
        axes = [axes]

    def _prep(dist, std):
        d = np.asarray(dist, dtype=float).ravel()
        s = np.asarray(std, dtype=float).ravel()
        ok = np.isfinite(d) & np.isfinite(s)
        d, s = d[ok], s[ok]
        if d.size > int(max_points):
            ix = RNG.choice(d.size, size=int(max_points), replace=False)
            d, s = d[ix], s[ix]
        return d, s

    for ax, panel in zip(axes, panels):
        d_tr, s_tr = _prep(panel.get("dist_train", []), panel.get("std_train", []))
        d_tb, s_tb = _prep(panel.get("dist_tblg", panel.get("dist", [])),
                           panel.get("std_tblg", panel.get("std", [])))
        if d_tr.size:
            ax.scatter(
                d_tr, s_tr, s=10, alpha=0.45, c=TRAIN_COLOR,
                edgecolors="none", zorder=2, label="training",
            )
        if d_tb.size:
            ax.scatter(
                d_tb, s_tb, s=10, alpha=0.55, c=TBLG_COLOR,
                edgecolors="none", zorder=3, label="tBLG",
            )
        ax.set_xlabel("Mahalanobis distance", fontdict=CSFONT)
        ax.set_ylabel(str(panel.get("ylabel", r"prediction std")), fontdict=CSFONT)
        ax.tick_params(axis="both", labelsize=CSFONT["size"])
        ax.legend(frameon=False, loc="best", prop=LEGEND_PROP)
        ax.grid(True, alpha=0.25)

    _savefig_png(fig, out_path, dpi=dpi)
    plt.close(fig)
    print(f"Wrote {out_path}", flush=True)


def _pca_struct_tag_for_filename(file_family: str, struct_tag: str) -> str:
    """Map structure tag to the PCA filename spelling (BDTB uses ``relax``)."""
    if file_family == "bdtb" and struct_tag == "relaxed":
        return "relax"
    return str(struct_tag)


def run_descriptor_plots(
    *,
    family_label: str,
    file_family: str,
    out_dir: Path,
    struct_tag: str,
    theta_tag: str,
    X_train: np.ndarray,
    X_tblg: np.ndarray,
    X_graphite: np.ndarray,
    X_diamond: np.ndarray,
    max_train: int,
    max_tblg: int,
    dpi: int,
    ensemble_params: Optional[np.ndarray] = None,
    ensemble_T: Optional[float] = None,
    pred_kind: str = "energy",
    max_unc_points: int = DEFAULT_MAX_UNC_POINTS,
    train_density_limit: float = DEFAULT_TRAIN_DENSITY_LIMIT,
    unc_color: str = POD_UNC_COLOR,
    skip_umap: bool = False,
    skip_uncertainty: bool = False,
) -> Optional[dict]:
    """UMAP, PCA, Mahalanobis, and optional unc-vs-Mahalanobis plots.

    ``file_family`` is ``\"pod\"`` or ``\"bdtb\"`` and controls output basenames::

        pca_{family}_{struct}_{theta}.png
        mahalanobis_distance_{family}_{struct}_{theta}.png

    Returns a panel dict for the combined POD/ACSF uncertainty figure when
    ``ensemble_params`` is provided; otherwise ``None``.
    """
    del unc_color  # train/tBLG use fixed TRAIN_COLOR / TBLG_COLOR
    file_family = str(file_family).strip().lower()
    if file_family not in ("pod", "bdtb"):
        raise ValueError(f"file_family must be 'pod' or 'bdtb', got {file_family!r}")
    pca_struct = _pca_struct_tag_for_filename(file_family, struct_tag)
    X_train_s = subsample_rows(X_train, int(max_train))
    X_tblg_s = subsample_rows(X_tblg, int(max_tblg))
    overlays_umap = {
        "tBLG": X_tblg_s,
        "graphite": X_graphite,
        "diamond": X_diamond,
    }
    overlays_tblg_only = {"tBLG": X_tblg_s}
    print(
        f"{family_label} subsample: train {X_train_s.shape[0]}, "
        f"tBLG {X_tblg_s.shape[0]}, graphite {X_graphite.shape[0]}, "
        f"diamond {X_diamond.shape[0]}",
        flush=True,
    )

    if not skip_umap:
        emb_tr_umap, emb_ov_umap = fit_umap_projection_blocks(X_train_s, overlays_umap)
        plot_umap(
            emb_tr_umap,
            emb_ov_umap["tBLG"],
            emb_graphite=emb_ov_umap.get("graphite"),
            emb_diamond=emb_ov_umap.get("diamond"),
            out_path=out_dir / f"umap_{file_family}_{struct_tag}_{theta_tag}.png",
            dpi=int(dpi),
        )

    emb_tr_pca, emb_ov_pca = fit_pca_projection(X_train_s, overlays_tblg_only)
    plot_pca(
        emb_tr_pca,
        emb_ov_pca,
        out_path=out_dir / f"pca_{file_family}_{pca_struct}_{theta_tag}.png",
        dpi=int(dpi),
    )

    mu, cov_inv = fit_mahalanobis_model(X_train)
    X_train_m = subsample_rows(X_train, min(int(max_train), X_train.shape[0]))
    dist_train = mahalanobis_distances(
        X_train_m,
        mu,
        cov_inv,
        label="training (Mahalanobis)",
    )
    dist_tblg = mahalanobis_distances(X_tblg, mu, cov_inv, label="tBLG (Mahalanobis)")
    train_limit = training_mahalanobis_density_limit(
        dist_train,
        density=float(train_density_limit),
    )
    if train_limit is not None:
        print(
            f"  training data limit (ρ={float(train_density_limit):g}): "
            f"D_M = {train_limit:.4g}",
            flush=True,
        )

    plot_mahalanobis_histogram(
        {
            "training": dist_train,
            "tBLG": dist_tblg,
        },
        out_path=out_dir / f"mahalanobis_distance_{file_family}_{struct_tag}_{theta_tag}.png",
        dpi=int(dpi),
        training_limit=train_limit,
        training_limit_density=float(train_density_limit),
    )

    if skip_uncertainty or ensemble_params is None:
        return None

    X_tblg_pred = _finite_rows(X_tblg, label="tBLG (prediction)")
    dist_tblg_pred = mahalanobis_distances(
        X_tblg_pred, mu, cov_inv, label="tBLG (prediction Mahalanobis)",
    )
    _mean_tb, std_tblg = linear_ensemble_mean_std(X_tblg_pred, ensemble_params)

    X_train_pred = _finite_rows(X_train_m, label="training (prediction)")
    dist_train_pred = mahalanobis_distances(
        X_train_pred, mu, cov_inv, label="training (prediction Mahalanobis)",
    )
    _mean_tr, std_train = linear_ensemble_mean_std(X_train_pred, ensemble_params)
    print(
        f"  prediction ({pred_kind}): "
        f"train σ median={np.median(std_train):.4g}  "
        f"tBLG σ median={np.median(std_tblg):.4g}  "
        f"tBLG σ q95={np.quantile(std_tblg, 0.95):.4g}",
        flush=True,
    )

    if pred_kind == "hopping":
        ylabel = r"hopping uncertainty $\sigma$ (eV)"
    else:
        ylabel = r"local-energy uncertainty $\sigma$ (eV/atom)"

    plot_mahalanobis_vs_uncertainty(
        dist_train_pred,
        std_train,
        dist_tblg_pred,
        std_tblg,
        out_path=(
            out_dir
            / f"mahalanobis_vs_uncertainty_{file_family}_{struct_tag}_{theta_tag}.png"
        ),
        ylabel=ylabel,
        training_limit=train_limit,
        dpi=int(dpi),
        max_points=int(max_unc_points),
    )
    return {
        "dist_train": dist_train_pred,
        "std_train": std_train,
        "dist_tblg": dist_tblg_pred,
        "std_tblg": std_tblg,
        "training_limit": train_limit,
        "ylabel": ylabel,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "UMAP / PCA / Mahalanobis plots of POD and ACSF_sk training "
            "descriptors vs tBLG, plus Mahalanobis vs ensemble prediction "
            "uncertainty on the tBLG structure."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--pod-index", type=int, default=15, help="POD CSV row index.")
    p.add_argument(
        "--pod-hash",
        type=str,
        default=None,
        help=(
            "POD hyperparameter-search hash (overrides row lookup by hash). "
            "Example: 8bb97b2162397248 for POD_energy_POD_index_15_8bb97b2162397248."
        ),
    )
    p.add_argument(
        "--pod-csv",
        type=Path,
        default=None,
        help=(
            "POD hyperparameter-search CSV. Default: pod_hyperparam_search/"
            "pod_hyperparam_search.csv. Use hyperparam_results/"
            "pod_hyperparam_search.csv for the historical POD_index=15 "
            "(hash 8bb97b2162397248) row ordering."
        ),
    )
    p.add_argument("--M", type=int, default=10, help="ACSF_sk radial basis count.")
    p.add_argument("--W", type=int, default=5, help="ACSF_sk angular exponent count.")
    p.add_argument(
        "--structure",
        choices=("flat", "relaxed"),
        required=True,
        help="tBLG geometry: unrelaxed flat cell, or mean POD relaxed structure.",
    )
    p.add_argument(
        "--twist-angle",
        type=float,
        default=DEFAULT_TWIST,
        help=f"Twist angle in degrees (default: {DEFAULT_TWIST:g}).",
    )
    p.add_argument(
        "--pod-temperature",
        type=float,
        default=DEFAULT_POD_T,
        help=(
            "POD ensemble temperature label for relaxed trajectories "
            f"(default: {DEFAULT_POD_T:g})."
        ),
    )
    p.add_argument(
        "--targets",
        choices=("both", "pod", "acsf"),
        default="both",
        help="Which descriptor families to plot (default: both).",
    )
    p.add_argument(
        "--tb-rcut",
        type=float,
        default=DEFAULT_R_CUT_TB,
        help=f"ACSF hopping cutoff in Å (default: {DEFAULT_R_CUT_TB:g}).",
    )
    p.add_argument(
        "--ensemble-dir",
        default=DEFAULT_ENSEMBLE_DIR,
        help="Directory of MCMC ensemble folders (default: ensembles).",
    )
    p.add_argument(
        "--pod-ensemble-temperature",
        type=float,
        default=None,
        help=(
            "MCMC T for the POD energy ensemble pickle (nearest match). "
            "Default: min-miscalibration T from calibration metrics."
        ),
    )
    p.add_argument(
        "--tb-ensemble-temperature",
        type=float,
        default=None,
        help=(
            "MCMC T for the ACSF_sk hopping ensemble pickle (nearest match). "
            "Default: min-miscalibration T from calibration metrics."
        ),
    )
    p.add_argument(
        "--calibration-metrics-dir",
        default=DEFAULT_CALIBRATION_METRICS_DIR,
        help="Directory with calibration_*.npz (default: calibration_metrics).",
    )
    p.add_argument(
        "--train-density-limit",
        type=float,
        default=DEFAULT_TRAIN_DENSITY_LIMIT,
        help=(
            "Training Mahalanobis PDF level used for the "
            f"'training data limit' line (default: {DEFAULT_TRAIN_DENSITY_LIMIT:g})."
        ),
    )
    p.add_argument(
        "--max-unc-points",
        type=int,
        default=DEFAULT_MAX_UNC_POINTS,
        help=(
            "Max scatter points on Mahalanobis-vs-uncertainty plots "
            f"(default: {DEFAULT_MAX_UNC_POINTS})."
        ),
    )
    p.add_argument(
        "--max-train",
        type=int,
        default=DEFAULT_MAX_TRAIN,
        help=f"Max training descriptor rows for UMAP (default: {DEFAULT_MAX_TRAIN}).",
    )
    p.add_argument(
        "--max-tblg",
        type=int,
        default=DEFAULT_MAX_TBLG,
        help=f"Max tBLG descriptor rows for UMAP (default: {DEFAULT_MAX_TBLG}).",
    )
    p.add_argument(
        "--n-ref-frames",
        type=int,
        default=DEFAULT_N_REF_FRAMES,
        help=(
            "Number of graphite / diamond reference structures "
            f"(default: {DEFAULT_N_REF_FRAMES}). Strains combine along cell "
            "lattice vectors on an n1×n2×n3 grid."
        ),
    )
    p.add_argument(
        "--ref-strain-max",
        type=float,
        default=DEFAULT_STRAIN_MAX,
        help=f"Max normal strain magnitude per lattice vector (default: {DEFAULT_STRAIN_MAX}).",
    )
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument(
        "--figures-dir",
        type=Path,
        default=UQ_DIR / "figures" / "umap",
        help="Root output directory (default: figures/umap).",
    )
    p.add_argument(
        "--skip-umap",
        action="store_true",
        help="Skip UMAP embedding / figure (still write PCA and Mahalanobis).",
    )
    p.add_argument(
        "--skip-uncertainty",
        action="store_true",
        help="Skip Mahalanobis-vs-uncertainty figures.",
    )
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    os.chdir(UQ_DIR)

    figures_root = Path(args.figures_dir)
    if not figures_root.is_absolute():
        figures_root = UQ_DIR / figures_root

    pod_csv = Path(args.pod_csv) if args.pod_csv is not None else None
    if pod_csv is not None and not pod_csv.is_absolute():
        pod_csv = UQ_DIR / pod_csv

    pod_index, pod_hp, pod_rcut, pod_hash = resolve_pod_selection(
        pod_index=int(args.pod_index),
        pod_hash=args.pod_hash,
        csv_path=pod_csv,
    )
    print(
        f"Selected POD_index={pod_index} hash={pod_hash} rcut={pod_rcut:g}",
        flush=True,
    )

    tblg = resolve_tblg_atoms(
        structure=args.structure,
        twist_angle=float(args.twist_angle),
        pod_index=int(pod_index),
        pod_hash=str(pod_hash),
        pod_temperature=float(args.pod_temperature),
        cache_dir=figures_root,
    )
    struct_tag = args.structure
    theta_tag = f"theta{float(args.twist_angle):g}"

    graphite_frames = []
    diamond_frames = []
    if not args.skip_umap:
        graphite_frames = build_graphite_reference_frames(
            n_frames=int(args.n_ref_frames),
            strain_max=float(args.ref_strain_max),
        )
        diamond_frames = build_diamond_reference_frames(
            n_frames=int(args.n_ref_frames),
            strain_max=float(args.ref_strain_max),
        )

    unc_panels: list[dict] = []

    if args.targets in ("both", "pod"):
        X_train, calc, pod_hash_run, _ = load_pod_train_and_calc(
            int(pod_index),
            cache_dir=figures_root,
            csv_path=pod_csv,
            pod_hp=pod_hp,
            rcut=pod_rcut,
            pod_hash=pod_hash,
        )
        if pod_hash_run != pod_hash:
            print(
                f"Warning: POD hash mismatch {pod_hash_run} vs {pod_hash}",
                flush=True,
            )
        X_tblg = pod_tblg_descriptors(calc, tblg)
        if args.skip_umap:
            X_graphite = np.zeros((0, X_tblg.shape[1]), dtype=float)
            X_diamond = np.zeros((0, X_tblg.shape[1]), dtype=float)
        else:
            X_graphite = pod_atoms_list_descriptors(
                calc, graphite_frames, label="graphite references",
            )
            X_diamond = pod_atoms_list_descriptors(
                calc, diamond_frames, label="diamond references",
            )
        try:
            calc.close()
        except Exception:
            pass

        pod_model = resolve_pod_ensemble_model_name(
            int(pod_index), str(pod_hash_run), str(args.ensemble_dir),
        )
        pod_params = None
        pod_T = None
        if not args.skip_uncertainty:
            try:
                pod_params, pod_T, _ = load_ensemble_params(
                    pod_model,
                    target="energy",
                    ensemble_dir=str(args.ensemble_dir),
                    temperature=args.pod_ensemble_temperature,
                    calibration_metrics_dir=str(args.calibration_metrics_dir),
                )
                if int(pod_params.shape[1]) != int(X_tblg.shape[1]):
                    try:
                        pod_params = align_pod_ensemble_to_atom_descriptors(
                            pod_params, int(X_tblg.shape[1]),
                        )
                    except ValueError as exc:
                        print(
                            f"  Warning: {exc}; skipping uncertainty plot.",
                            flush=True,
                        )
                        pod_params = None
            except FileNotFoundError as exc:
                print(f"  Warning: POD ensemble unavailable ({exc})", flush=True)

        # Figures still keyed by the descriptor-calc hash (current CSV row).
        out_dir = (
            figures_root
            / f"POD_energy_POD_index_{int(pod_index)}_{pod_hash_run}"
        )
        panel = run_descriptor_plots(
            family_label=f"POD_index {int(pod_index)} ({pod_hash_run})",
            file_family="pod",
            out_dir=out_dir,
            struct_tag=struct_tag,
            theta_tag=theta_tag,
            X_train=X_train,
            X_tblg=X_tblg,
            X_graphite=X_graphite,
            X_diamond=X_diamond,
            max_train=int(args.max_train),
            max_tblg=int(args.max_tblg),
            dpi=int(args.dpi),
            ensemble_params=pod_params,
            ensemble_T=pod_T,
            pred_kind="energy",
            max_unc_points=int(args.max_unc_points),
            train_density_limit=float(args.train_density_limit),
            unc_color=POD_UNC_COLOR,
            skip_umap=bool(args.skip_umap),
            skip_uncertainty=bool(args.skip_uncertainty),
        )
        if panel is not None:
            unc_panels.append(panel)

    if args.targets in ("both", "acsf"):
        X_train = load_acsf_train_descriptors(
            int(args.M), int(args.W), float(args.tb_rcut),
        )
        X_tblg = acsf_tblg_descriptors(
            tblg, M=int(args.M), W=int(args.W), r_cut=float(args.tb_rcut),
        )
        if args.skip_umap:
            X_graphite = np.zeros((0, X_tblg.shape[1]), dtype=float)
            X_diamond = np.zeros((0, X_tblg.shape[1]), dtype=float)
        else:
            X_graphite = acsf_atoms_list_descriptors(
                graphite_frames,
                M=int(args.M),
                W=int(args.W),
                r_cut=float(args.tb_rcut),
                label="graphite references",
            )
            X_diamond = acsf_atoms_list_descriptors(
                diamond_frames,
                M=int(args.M),
                W=int(args.W),
                r_cut=float(args.tb_rcut),
                label="diamond references",
            )

        acsf_model = f"ACSF_hoppings_sk_M_{int(args.M)}_W_{int(args.W)}"
        acsf_params = None
        acsf_T = None
        if not args.skip_uncertainty:
            try:
                acsf_params, acsf_T, _ = load_ensemble_params(
                    acsf_model,
                    target="hopping",
                    ensemble_dir=str(args.ensemble_dir),
                    temperature=args.tb_ensemble_temperature,
                    calibration_metrics_dir=str(args.calibration_metrics_dir),
                )
                if int(acsf_params.shape[1]) != int(X_tblg.shape[1]):
                    print(
                        f"  Warning: ACSF ensemble n_feat={acsf_params.shape[1]} "
                        f"!= descriptor n_feat={X_tblg.shape[1]}; "
                        "skipping uncertainty plot.",
                        flush=True,
                    )
                    acsf_params = None
            except FileNotFoundError as exc:
                print(f"  Warning: ACSF ensemble unavailable ({exc})", flush=True)

        out_dir = figures_root / acsf_model
        panel = run_descriptor_plots(
            family_label=f"ACSF_hoppings_sk M={int(args.M)}, W={int(args.W)}",
            file_family="bdtb",
            out_dir=out_dir,
            struct_tag=struct_tag,
            theta_tag=theta_tag,
            X_train=X_train,
            X_tblg=X_tblg,
            X_graphite=X_graphite,
            X_diamond=X_diamond,
            max_train=int(args.max_train),
            max_tblg=int(args.max_tblg),
            dpi=int(args.dpi),
            ensemble_params=acsf_params,
            ensemble_T=acsf_T,
            pred_kind="hopping",
            max_unc_points=int(args.max_unc_points),
            train_density_limit=float(args.train_density_limit),
            unc_color=ACSF_UNC_COLOR,
            skip_umap=bool(args.skip_umap),
            skip_uncertainty=bool(args.skip_uncertainty),
        )
        if panel is not None:
            unc_panels.append(panel)

    if len(unc_panels) >= 2:
        plot_mahalanobis_vs_uncertainty_combined(
            unc_panels,
            out_path=(
                figures_root
                / f"mahalanobis_vs_uncertainty_{struct_tag}_{theta_tag}.png"
            ),
            dpi=int(args.dpi),
            max_points=int(args.max_unc_points),
        )

    print("Done.", flush=True)


if __name__ == "__main__":
    main()
