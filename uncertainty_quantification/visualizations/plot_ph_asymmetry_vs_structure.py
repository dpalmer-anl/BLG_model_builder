#!/usr/bin/env python3
"""
Correlate flat-band particle–hole asymmetry with structural metrics.

For each band ``sample*.npz`` paired with its relaxation ``*.traj``:

* Particle–hole asymmetry of the four flat bands
  (nearest E=0 at K; ε₀…ε₃ = sorted eigenvalues at each k)::

      m = (1/n_k) Σ_k [ ||ε₃−E_F| − |ε₀−E_F|| + ||ε₂−E_F| − |ε₁−E_F|| ]
  (units: eV)

* Elastic-plate Fourier group means (``elastic_plate_basis.top_layer_elastic_coeffs``)::

      A₁₂₃ = mean(A₁,A₂,A₃)   in-plane sin
      A₄₅₆ = mean(A₄,A₅,A₆)   in-plane cos
      A₇₈₉ = mean(A₇,A₈,A₉)   out-of-plane sin

* Mean interlayer separation, AA / AB layer separation, and local twist at AA
  (same helpers as ``plot_tblg_structure_v_twist_angle``).
* AA disk diameter, AB area, and AB/AA area ratio from geometric stacking
  regions (``moire_stacking_regions``): AA disks at cell corners with radius
  set by the edge displacement maximum; SP corridors of domain-wall width
  connecting AA sites; remainder = AB.

Outputs (per twist-angle directory)
----------------------------------
Correlations and 3×3 band grids are computed **within a single twist
angle** and saved under that ``theta*deg/`` folder::

* ``ph_asymmetry_vs_{A123,A456,A789,mean_sep,aa_sep,ab_sep,local_twist,
  aa_diameter,ab_area,ab_aa_area_ratio}.png``
* ``bands_3x3_by_*.png``
* ``stacking_region_classification_example.png`` — AA/SP/AB map for one sample
* ``ph_asymmetry_structure_metrics.npz`` — per-θ cache

Examples
--------
::

    python visualizations/plot_ph_asymmetry_vs_structure.py
    python visualizations/plot_ph_asymmetry_vs_structure.py --max-samples 50
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
UQ_DIR = HERE.parent
REPO_ROOT = UQ_DIR.parent

sys.path.insert(0, str(HERE))

from elastic_plate_basis import top_layer_elastic_coeffs  # noqa: E402
from moire_stacking_regions import (  # noqa: E402
    STACK_AB,
    STACK_AA,
    STACK_COLORS,
    STACK_NAMES,
    STACK_SP,
    classification_map,
    stacking_region_metrics,
)
from plot_tblg_bands import identify_flat_band_indices  # noqa: E402
from plot_tblg_structure_v_twist_angle import (  # noqa: E402
    local_twist_at_aa_sites,
    read_both_frames,
    relaxed_layer_metrics,
)

CSFONT = {"fontname": "sans-serif", "size": 16}
LEGEND_FONTSIZE = 10
plt.rcParams.update(
    {
        "font.family": CSFONT["fontname"],
        "font.size": CSFONT["size"],
        "axes.labelsize": CSFONT["size"],
        "axes.titlesize": CSFONT["size"],
        "legend.fontsize": LEGEND_FONTSIZE,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
    }
)

MODEL_COLOR = "tab:blue"
BAND_YLIM = (-0.05, 0.05)
N_GRID = 9
N_FLAT = 4

DEFAULT_PROPAGATION = (
    UQ_DIR
    / "bands"
    / "propagation"
    / "POD_energy_POD_index_15_8bb97b2162397248"
    / "T0.1"
    / "ACSF_hoppings_sk_M_9_W_6_tbT0.25"
)
DEFAULT_MEAN_TB = (
    UQ_DIR
    / "bands"
    / "propagation_mean_tb"
    / "POD_energy_POD_index_15_8bb97b2162397248"
    / "T0.1"
    / "ACSF_hoppings_sk_M_9_W_6_tbT0.25"
    / "theta0.99deg"
)
DEFAULT_TRAJ_ROOT = UQ_DIR / "trajectories" / "relaxation"

_RE_SAMPLE = re.compile(r"sample(\d+)\.npz$", re.I)
_RE_THETA = re.compile(r"^theta(.+)deg$", re.I)


@dataclass
class SampleRecord:
    npz_path: Path
    traj_path: Path
    sample_index: int
    theta_deg: float
    ph_asymmetry: float
    A123: float
    A456: float
    A789: float
    mean_sep: float
    aa_sep: float
    ab_sep: float
    local_twist: float
    aa_diameter: float
    ab_area: float
    ab_aa_area_ratio: float


def parse_sample_index(path: Path) -> Optional[int]:
    m = _RE_SAMPLE.search(path.name)
    return int(m.group(1)) if m else None


def parse_theta_deg(path: Path) -> Optional[float]:
    """θ from ``theta*deg`` directory name or parent."""
    for p in (path if path.is_dir() else path.parent, *path.parents):
        m = _RE_THETA.match(p.name)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                return None
    return None


def find_traj_for_sample(
    traj_root: Path,
    *,
    model_name: str,
    t_label: str,
    theta_deg: float,
    sample_index: int,
) -> Optional[Path]:
    folder = traj_root / model_name / t_label / f"theta{theta_deg:g}deg"
    if not folder.is_dir():
        # try alternate formatting
        cands = list((traj_root / model_name / t_label).glob("theta*deg"))
        folder = None
        for c in cands:
            t = parse_theta_deg(c)
            if t is not None and abs(t - theta_deg) < 1e-6:
                folder = c
                break
        if folder is None:
            return None
    hits = sorted(folder.glob(f"*sample{sample_index:04d}.traj"))
    if not hits:
        hits = sorted(folder.glob(f"*sample{sample_index}.traj"))
    return hits[0] if hits else None


def particle_hole_asymmetry(
    evals: np.ndarray,
    *,
    efermi: float = 0.0,
    k_index: int = 0,
    n_flat: int = N_FLAT,
) -> float:
    """Flat-band particle–hole asymmetry ``m`` (eV).

    With flat bands ε₀ ≤ ε₁ ≤ ε₂ ≤ ε₃ at each k (four nearest E=0 at K)::

        m = (1/n_k) Σ_k [ ||ε₃−E_F| − |ε₀−E_F|| + ||ε₂−E_F| − |ε₁−E_F|| ]
    """
    ev = np.asarray(evals, dtype=float)
    if ev.ndim != 2 or ev.shape[1] < n_flat:
        raise ValueError(f"evals shape {ev.shape} too small for n_flat={n_flat}")
    fb = identify_flat_band_indices(ev, k_index=k_index, n_flat=n_flat)
    e_sorted = np.sort(ev[:, fb], axis=1)
    ef = float(efermi)
    t1 = np.abs(np.abs(e_sorted[:, 3] - ef) - np.abs(e_sorted[:, 0] - ef))
    t2 = np.abs(np.abs(e_sorted[:, 2] - ef) - np.abs(e_sorted[:, 1] - ef))
    return float(np.mean(t1 + t2))


def elastic_group_means(coeffs: np.ndarray) -> Tuple[float, float, float]:
    """``(A₁₂₃, A₄₅₆, A₇₈₉)`` group means from ``A1…A12`` coefficients."""
    c = np.asarray(coeffs, dtype=float).ravel()
    if c.size < 9:
        raise ValueError(f"need ≥9 elastic coeffs, got {c.size}")
    return (
        float(np.mean(c[0:3])),
        float(np.mean(c[3:6])),
        float(np.mean(c[6:9])),
    )


def structure_metrics_from_traj(
    traj_path: Path,
    theta_deg: float,
) -> Tuple[float, float, float, float, float, float, float, float, float, float]:
    """Return structural metrics for one traj.

    ``(A123, A456, A789, mean_sep, aa_sep, ab_sep, local_twist,
      aa_diameter, ab_area, ab_aa_area_ratio)``.
    """
    initial, relaxed = read_both_frames(traj_path)
    a123, a456, a789 = elastic_group_means(
        top_layer_elastic_coeffs(initial, relaxed, num_mode=3)
    )
    layer = relaxed_layer_metrics(relaxed)
    mean_sep = float(layer["mean_sep"])
    aa_sep = float(layer["aa_sep"])
    ab_sep = float(layer["ab_sep"])
    ltw = local_twist_at_aa_sites(
        initial, relaxed, np.array([layer["aa_idx"]], dtype=int), theta_deg,
    )
    local_twist = float(np.mean(ltw)) if len(ltw) else float("nan")
    reg = stacking_region_metrics(initial, relaxed)
    return (
        a123, a456, a789, mean_sep, aa_sep, ab_sep, local_twist,
        float(reg["aa_diameter"]), float(reg["ab_area"]),
        float(reg["ab_aa_area_ratio"]),
    )


def discover_npz_files(bands_root: Path) -> List[Path]:
    root = Path(bands_root)
    if not root.is_dir():
        raise FileNotFoundError(bands_root)
    # Direct sample*.npz or under theta*deg/
    direct = sorted(root.glob("sample*.npz"))
    if direct:
        return direct
    out: List[Path] = []
    for td in sorted(root.glob("theta*deg")):
        out.extend(sorted(td.glob("sample*.npz")))
    return out


def infer_model_t_from_bands_path(bands_root: Path) -> Tuple[str, str]:
    """
    ``.../bands/<kind>/<model>/T<label>/<tb>/[theta]`` → (model, Tlabel).
    """
    parts = Path(bands_root).resolve().parts
    # Find 'bands' then model is +2 (kind, model) or handle both layouts
    try:
        i = parts.index("bands")
    except ValueError:
        # fallback: assume .../model/Tlabel/tb
        return parts[-3], parts[-2]
    # bands / propagation / MODEL / T0.1 / TB [/ theta]
    model = parts[i + 2]
    t_label = parts[i + 3]
    return model, t_label


def _process_one_pair(
    args: Tuple[str, str, int, float],
) -> Optional[Tuple]:
    """Worker: ``(npz, traj, sid, theta)`` → metric tuple or None."""
    npz_s, traj_s, sid, theta = args
    try:
        data = np.load(npz_s)
        evals = np.asarray(data["evals"], dtype=float)
        m = particle_hole_asymmetry(evals, efermi=0.0)
        (
            a123, a456, a789, mean_sep, aa_sep, ab_sep, lt,
            aa_diam, ab_area, ab_aa_ratio,
        ) = structure_metrics_from_traj(Path(traj_s), theta)
    except Exception:
        return None
    vals = (
        m, a123, a456, a789, mean_sep, aa_sep, ab_sep, lt,
        aa_diam, ab_area, ab_aa_ratio,
    )
    if not all(np.isfinite(v) for v in vals):
        return None
    return (
        npz_s, traj_s, int(sid), float(theta), float(m),
        float(a123), float(a456), float(a789),
        float(mean_sep), float(aa_sep), float(ab_sep), float(lt),
        float(aa_diam), float(ab_area), float(ab_aa_ratio),
    )


def _elastic_groups_from_traj(traj_s: str) -> Optional[Tuple[float, float, float]]:
    """Worker helper: ``(A123, A456, A789)`` from one traj, or None."""
    try:
        initial, relaxed = read_both_frames(Path(traj_s))
        return elastic_group_means(
            top_layer_elastic_coeffs(initial, relaxed, num_mode=3)
        )
    except Exception:
        return None


def collect_records(
    bands_root: Path,
    traj_root: Path,
    *,
    max_samples: Optional[int] = None,
    cache_path: Optional[Path] = None,
    refresh_cache: bool = False,
    n_jobs: int = 1,
) -> List[SampleRecord]:
    """Pair NPZs with trajs and compute (or load) metrics."""
    if cache_path is not None and cache_path.is_file() and not refresh_cache:
        return _load_cache(cache_path, n_jobs=n_jobs)

    model_name, t_label = infer_model_t_from_bands_path(bands_root)
    npz_files = discover_npz_files(bands_root)
    if max_samples is not None:
        npz_files = npz_files[: max(0, int(max_samples))]

    jobs: List[Tuple[str, str, int, float]] = []
    n_skip = 0
    for npz_path in npz_files:
        sid = parse_sample_index(npz_path)
        theta = parse_theta_deg(npz_path)
        if sid is None or theta is None:
            n_skip += 1
            continue
        traj = find_traj_for_sample(
            traj_root,
            model_name=model_name,
            t_label=t_label,
            theta_deg=theta,
            sample_index=sid,
        )
        if traj is None or not traj.is_file():
            n_skip += 1
            continue
        jobs.append((str(npz_path), str(traj), int(sid), float(theta)))

    print(
        f"  computing metrics for {len(jobs)} pairs "
        f"(skipped unmatched={n_skip}, n_jobs={n_jobs})",
        flush=True,
    )

    results: List[Optional[Tuple[str, str, int, float, float, float, float, float]]] = []
    if int(n_jobs) <= 1:
        for i, job in enumerate(jobs, start=1):
            results.append(_process_one_pair(job))
            if i % 25 == 0 or i == len(jobs):
                kept = sum(1 for r in results if r is not None)
                print(f"  [{i}/{len(jobs)}] kept={kept}", flush=True)
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        kept = 0
        with ProcessPoolExecutor(max_workers=int(n_jobs)) as ex:
            futs = {ex.submit(_process_one_pair, job): job for job in jobs}
            for i, fut in enumerate(as_completed(futs), start=1):
                results.append(fut.result())
                if results[-1] is not None:
                    kept += 1
                if i % 50 == 0 or i == len(jobs):
                    print(f"  [{i}/{len(jobs)}] kept={kept}", flush=True)

    records: List[SampleRecord] = []
    for row in results:
        if row is None:
            continue
        (
            npz_s, traj_s, sid, theta, m, a123, a456, a789,
            mean_sep, aa_sep, ab_sep, lt,
            aa_diam, ab_area, ab_aa_ratio,
        ) = row
        records.append(
            SampleRecord(
                npz_path=Path(npz_s),
                traj_path=Path(traj_s),
                sample_index=sid,
                theta_deg=theta,
                ph_asymmetry=m,
                A123=a123,
                A456=a456,
                A789=a789,
                mean_sep=mean_sep,
                aa_sep=aa_sep,
                ab_sep=ab_sep,
                local_twist=lt,
                aa_diameter=aa_diam,
                ab_area=ab_area,
                ab_aa_area_ratio=ab_aa_ratio,
            )
        )

    if cache_path is not None and records:
        _save_cache(cache_path, records)
        print(f"  wrote cache {cache_path}", flush=True)
    return records


def _save_cache(path: Path, records: Sequence[SampleRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        npz_path=np.array([str(r.npz_path) for r in records]),
        traj_path=np.array([str(r.traj_path) for r in records]),
        sample_index=np.array([r.sample_index for r in records], dtype=np.int64),
        theta_deg=np.array([r.theta_deg for r in records], dtype=float),
        ph_asymmetry=np.array([r.ph_asymmetry for r in records], dtype=float),
        A123=np.array([r.A123 for r in records], dtype=float),
        A456=np.array([r.A456 for r in records], dtype=float),
        A789=np.array([r.A789 for r in records], dtype=float),
        mean_sep=np.array([r.mean_sep for r in records], dtype=float),
        aa_sep=np.array([r.aa_sep for r in records], dtype=float),
        ab_sep=np.array([r.ab_sep for r in records], dtype=float),
        local_twist=np.array([r.local_twist for r in records], dtype=float),
        aa_diameter=np.array([r.aa_diameter for r in records], dtype=float),
        ab_area=np.array([r.ab_area for r in records], dtype=float),
        ab_aa_area_ratio=np.array([r.ab_aa_area_ratio for r in records], dtype=float),
    )


def _backfill_elastic_groups(
    records: List[SampleRecord],
    *,
    n_jobs: int = 8,
) -> List[SampleRecord]:
    """Fill missing ``A456`` / ``A789`` from trajs (keeps other cached fields)."""
    need = [
        i for i, r in enumerate(records)
        if not (np.isfinite(r.A456) and np.isfinite(r.A789))
    ]
    if not need:
        return records
    print(
        f"  backfilling A456/A789 for {len(need)}/{len(records)} records "
        f"(n_jobs={n_jobs})",
        flush=True,
    )
    trajs = [str(records[i].traj_path) for i in need]
    filled: Dict[int, Tuple[float, float, float]] = {}
    if int(n_jobs) <= 1:
        for k, traj_s in enumerate(trajs):
            g = _elastic_groups_from_traj(traj_s)
            if g is not None:
                filled[need[k]] = g
            if (k + 1) % 50 == 0 or k + 1 == len(trajs):
                print(f"  [{k + 1}/{len(trajs)}] elastic groups", flush=True)
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(max_workers=int(n_jobs)) as ex:
            futs = {
                ex.submit(_elastic_groups_from_traj, traj_s): idx
                for traj_s, idx in zip(trajs, need)
            }
            done = 0
            for fut in as_completed(futs):
                idx = futs[fut]
                g = fut.result()
                if g is not None:
                    filled[idx] = g
                done += 1
                if done % 50 == 0 or done == len(futs):
                    print(f"  [{done}/{len(futs)}] elastic groups", flush=True)

    out: List[SampleRecord] = []
    for i, r in enumerate(records):
        if i in filled:
            a123, a456, a789 = filled[i]
            out.append(
                SampleRecord(
                    npz_path=r.npz_path,
                    traj_path=r.traj_path,
                    sample_index=r.sample_index,
                    theta_deg=r.theta_deg,
                    ph_asymmetry=r.ph_asymmetry,
                    A123=a123,
                    A456=a456,
                    A789=a789,
                    mean_sep=r.mean_sep,
                    aa_sep=r.aa_sep,
                    ab_sep=r.ab_sep,
                    local_twist=r.local_twist,
                    aa_diameter=r.aa_diameter,
                    ab_area=r.ab_area,
                    ab_aa_area_ratio=r.ab_aa_area_ratio,
                )
            )
        elif np.isfinite(r.A456) and np.isfinite(r.A789):
            out.append(r)
        # else drop records that failed backfill
    print(f"  backfill kept {len(out)}/{len(records)} records", flush=True)
    return out


def _load_cache(path: Path, *, n_jobs: int = 8) -> List[SampleRecord]:
    d = np.load(path, allow_pickle=False)
    required = ("aa_sep", "ab_sep", "aa_diameter", "ab_area", "ab_aa_area_ratio", "A123")
    missing = [k for k in required if k not in d.files]
    if missing:
        raise KeyError(
            f"cache {path} missing {missing}; re-run with --refresh-cache"
        )
    has_a456 = "A456" in d.files and "A789" in d.files
    n = len(d["sample_index"])
    out: List[SampleRecord] = []
    for i in range(n):
        out.append(
            SampleRecord(
                npz_path=Path(str(d["npz_path"][i])),
                traj_path=Path(str(d["traj_path"][i])),
                sample_index=int(d["sample_index"][i]),
                theta_deg=float(d["theta_deg"][i]),
                ph_asymmetry=float(d["ph_asymmetry"][i]),
                A123=float(d["A123"][i]),
                A456=float(d["A456"][i]) if has_a456 else float("nan"),
                A789=float(d["A789"][i]) if has_a456 else float("nan"),
                mean_sep=float(d["mean_sep"][i]),
                aa_sep=float(d["aa_sep"][i]),
                ab_sep=float(d["ab_sep"][i]),
                local_twist=float(d["local_twist"][i]),
                aa_diameter=float(d["aa_diameter"][i]),
                ab_area=float(d["ab_area"][i]),
                ab_aa_area_ratio=float(d["ab_aa_area_ratio"][i]),
            )
        )
    print(f"  loaded {len(out)} records from {path}", flush=True)
    if not has_a456:
        out = _backfill_elastic_groups(out, n_jobs=n_jobs)
        _save_cache(path, out)
        print(f"  updated cache with A456/A789 → {path}", flush=True)
    return out


def select_grid_samples(
    records: Sequence[SampleRecord],
    metric_attr: str,
    n: int = N_GRID,
) -> List[SampleRecord]:
    """Pick ``n`` samples nearest to linspace(min, max) of ``metric_attr``."""
    vals = np.array([getattr(r, metric_attr) for r in records], dtype=float)
    finite = np.isfinite(vals)
    if not np.any(finite):
        raise RuntimeError(f"no finite values for {metric_attr}")
    recs = [r for r, ok in zip(records, finite) if ok]
    vals = vals[finite]
    targets = np.linspace(float(np.min(vals)), float(np.max(vals)), int(n))
    chosen_idx: List[int] = []
    used = set()
    for t in targets:
        order = np.argsort(np.abs(vals - t))
        for j in order:
            j = int(j)
            if j not in used:
                used.add(j)
                chosen_idx.append(j)
                break
    chosen = [recs[i] for i in chosen_idx]
    chosen.sort(key=lambda r: getattr(r, metric_attr))
    return chosen


def r_squared(x: np.ndarray, y: np.ndarray) -> float:
    """Coefficient of determination for a linear fit of ``y`` vs ``x``."""
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if x.size < 2:
        return float("nan")
    # Least-squares line: y ≈ a + b x
    b, a = np.polyfit(x, y, 1)
    y_hat = a + b * x
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    if ss_tot <= 0.0:
        return float("nan")
    return 1.0 - ss_res / ss_tot


def plot_scatter(
    records: Sequence[SampleRecord],
    *,
    x_attr: str,
    xlabel: str,
    out_path: Path,
    dpi: int = 150,
) -> None:
    x = np.array([getattr(r, x_attr) for r in records], dtype=float)
    y = np.array([r.ph_asymmetry for r in records], dtype=float)
    thetas = np.array([r.theta_deg for r in records], dtype=float)

    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    n_theta = len(np.unique(np.round(thetas, 6)))
    if n_theta > 1:
        sc = ax.scatter(
            x, y, c=thetas, cmap="viridis", s=22, alpha=0.85, linewidths=0, zorder=2,
        )
        cb = fig.colorbar(sc, ax=ax)
        cb.set_label(r"$\theta$ (°)", fontdict=CSFONT)
    else:
        ax.scatter(x, y, color=MODEL_COLOR, s=28, alpha=0.85, linewidths=0, zorder=2)

    # Linear fit + R²
    mask = np.isfinite(x) & np.isfinite(y)
    r2 = r_squared(x[mask], y[mask])
    if mask.sum() >= 2 and np.isfinite(r2):
        b, a = np.polyfit(x[mask], y[mask], 1)
        x_line = np.linspace(float(np.min(x[mask])), float(np.max(x[mask])), 100)
        ax.plot(x_line, a + b * x_line, color="0.25", lw=1.5, zorder=3)
        ax.text(
            0.05, 0.95, rf"$R^2 = {r2:.3f}$",
            transform=ax.transAxes, va="top", ha="left",
            fontsize=LEGEND_FONTSIZE + 2,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="0.7", alpha=0.9),
        )

    ax.set_xlabel(xlabel, fontdict=CSFONT)
    ax.set_ylabel(r"particle–hole asymmetry $m$ (eV)", fontdict=CSFONT)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    tmp.replace(out_path)
    print(f"  wrote {out_path}  (R²={r2:.4f})", flush=True)


def plot_bands_3x3(
    records: Sequence[SampleRecord],
    *,
    metric_attr: str,
    metric_label: str,
    out_path: Path,
    ylim: Tuple[float, float] = BAND_YLIM,
    dpi: int = 150,
) -> None:
    chosen = select_grid_samples(records, metric_attr, n=N_GRID)
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 9.0), sharex=True, sharey=True)
    emin, emax = ylim

    multi_theta = len({round(r.theta_deg, 6) for r in chosen}) > 1
    for ax, rec in zip(axes.ravel(), chosen):
        d = np.load(rec.npz_path)
        evals = np.asarray(d["evals"], dtype=float)
        k_dist = np.asarray(d["k_dist"], dtype=float)
        k_node = np.asarray(d["k_node"], dtype=float)
        sym_labels = [str(s) for s in np.asarray(d["sym_labels"]).tolist()]

        in_window = np.any((evals >= emin) & (evals <= emax), axis=0)
        for b in np.where(in_window)[0]:
            ax.plot(k_dist, evals[:, b], color=MODEL_COLOR, lw=0.8, alpha=0.9, zorder=2)
        for xv in k_node:
            ax.axvline(xv, color="black", ls="--", lw=0.5, zorder=1)
        ax.set_ylim(emin, emax)
        ax.set_xlim(float(k_dist[0]), float(k_dist[-1]))
        ax.set_xticks(k_node)
        ax.set_xticklabels(sym_labels, fontsize=10)
        ax.tick_params(axis="y", labelsize=10)
        val = getattr(rec, metric_attr)
        label = rf"{metric_label}$={val:.4g}$"
        if multi_theta:
            label += rf", $\theta={rec.theta_deg:g}^\circ$"
        ax.text(
            0.03, 0.95, label,
            transform=ax.transAxes, va="top", ha="left", fontsize=9,
        )

    for ax in axes[:, 0]:
        ax.set_ylabel("Energy (eV)", fontsize=12)
    fig.suptitle(
        rf"Bands ordered by {metric_label}  (min$\rightarrow$max)",
        fontsize=16,
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    tmp.replace(out_path)
    print(f"  wrote {out_path}", flush=True)


METRIC_SPECS: Tuple[Tuple[str, str, str], ...] = (
    ("A123", r"$A_{1,2,3}$", r"$A_{1,2,3}$ (Å)"),
    ("A456", r"$A_{4,5,6}$", r"$A_{4,5,6}$ (Å)"),
    ("A789", r"$A_{7,8,9}$", r"$A_{7,8,9}$ (Å)"),
    ("mean_sep", r"$\langle d\rangle$", r"mean interlayer separation (Å)"),
    ("aa_sep", r"$d_{\mathrm{AA}}$", r"AA layer separation (Å)"),
    ("ab_sep", r"$d_{\mathrm{AB}}$", r"AB layer separation (Å)"),
    ("local_twist", r"$\theta_{\mathrm{AA}}$", r"local twist at AA (°)"),
    ("aa_diameter", r"$D_{\mathrm{AA}}$", r"AA region diameter (Å)"),
    ("ab_area", r"$A_{\mathrm{AB}}$", r"AB region area (Å$^2$)"),
    ("ab_aa_area_ratio", r"$A_{\mathrm{AB}}/A_{\mathrm{AA}}$", r"$A_{\mathrm{AB}}/A_{\mathrm{AA}}$"),
)


def plot_stacking_classification_example(
    traj_path: Path,
    out_path: Path,
    *,
    theta_deg: Optional[float] = None,
    dpi: int = 150,
) -> None:
    """Colour map of AA / SP / AB regions for one relaxed sample."""
    initial, relaxed = read_both_frames(traj_path)
    X, Y, labels, metrics = classification_map(initial, relaxed, n_grid=220)
    cell = np.asarray(relaxed.get_cell(), dtype=float)
    a1 = cell[0, :2]
    a2 = cell[1, :2]
    corners = np.array([[0.0, 0.0], a1, a1 + a2, a2, [0.0, 0.0]])

    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    from matplotlib.colors import ListedColormap

    cmap = ListedColormap(
        [STACK_COLORS[STACK_AA], STACK_COLORS[STACK_SP], STACK_COLORS[STACK_AB]]
    )
    ax.pcolormesh(
        X, Y, labels, cmap=cmap, vmin=-0.5, vmax=2.5, shading="nearest", zorder=1,
    )
    ax.plot(corners[:, 0], corners[:, 1], "k-", lw=1.2, zorder=3)
    for cxy in (np.zeros(2), a1, a2, a1 + a2):
        circ = plt.Circle(
            cxy, metrics["aa_radius"], fill=False, ec="k", ls="--", lw=1.0, zorder=4,
        )
        ax.add_patch(circ)

    from matplotlib.patches import Patch

    ax.legend(
        handles=[
            Patch(facecolor=STACK_COLORS[k], edgecolor="k", label=STACK_NAMES[k])
            for k in (STACK_AA, STACK_SP, STACK_AB)
        ],
        loc="upper right",
        fontsize=LEGEND_FONTSIZE,
    )
    title = r"Stacking regions"
    if theta_deg is not None:
        title += rf"  ($\theta = {theta_deg:g}^\circ$)"
    ax.set_title(title, fontdict=CSFONT)
    ax.set_xlabel(r"$x$ (Å)", fontdict=CSFONT)
    ax.set_ylabel(r"$y$ (Å)", fontdict=CSFONT)
    ax.set_aspect("equal")
    ax.text(
        0.02, 0.02,
        (
            rf"$D_{{\mathrm{{AA}}}}={metrics['aa_diameter']:.2f}$ Å"
            rf",  $w_{{\mathrm{{SP}}}}={metrics['dw_width']:.2f}$ Å"
            rf",  $A_{{\mathrm{{AB}}}}/A_{{\mathrm{{AA}}}}={metrics['ab_aa_area_ratio']:.2f}$"
        ),
        transform=ax.transAxes, va="bottom", ha="left", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.85),
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    tmp.replace(out_path)
    print(f"  wrote {out_path}", flush=True)


def _write_metric_plots(
    records: Sequence[SampleRecord],
    out_dir: Path,
    *,
    dpi: int = 150,
    metric_attrs: Optional[Sequence[str]] = None,
    write_stacking_example: bool = True,
) -> None:
    """Scatter + 3×3 band grids (+ optional stacking classification example)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if len(records) < 2:
        print(f"  skip plots in {out_dir.name}: n={len(records)} < 2", flush=True)
        return
    print(f"  plotting n={len(records)} samples → {out_dir}", flush=True)

    if write_stacking_example:
        try:
            plot_stacking_classification_example(
                records[0].traj_path,
                out_dir / "stacking_region_classification_example.png",
                theta_deg=records[0].theta_deg,
                dpi=dpi,
            )
        except Exception as exc:
            print(f"  stacking classification example failed: {exc}", file=sys.stderr)

    specs = METRIC_SPECS
    if metric_attrs is not None:
        want = set(metric_attrs)
        specs = tuple(s for s in METRIC_SPECS if s[0] in want)
        if not specs:
            print(f"  no matching metrics in {metric_attrs}", flush=True)
            return

    for attr, short, xlabel in specs:
        plot_scatter(
            records,
            x_attr=attr,
            xlabel=xlabel,
            out_path=out_dir / f"ph_asymmetry_vs_{attr}.png",
            dpi=dpi,
        )
        plot_bands_3x3(
            records,
            metric_attr=attr,
            metric_label=short,
            out_path=out_dir / f"bands_3x3_by_{attr}.png",
            ylim=BAND_YLIM,
            dpi=dpi,
        )


def process_dataset(
    bands_root: Path,
    traj_root: Path,
    *,
    out_dir: Optional[Path] = None,
    max_samples: Optional[int] = None,
    refresh_cache: bool = False,
    n_jobs: int = 1,
    dpi: int = 150,
    metric_attrs: Optional[Sequence[str]] = None,
) -> None:
    bands_root = Path(bands_root)
    theta_dirs = sorted(p for p in bands_root.glob("theta*deg") if p.is_dir())
    has_direct = any(bands_root.glob("sample*.npz"))
    only_new = metric_attrs is not None

    # Config root with multiple θ folders → one plot set per θ
    if theta_dirs and not has_direct:
        print("=" * 64, flush=True)
        print(f"Multi-θ root: {bands_root}", flush=True)
        print(f"  angles: {[d.name for d in theta_dirs]}", flush=True)
        print("=" * 64, flush=True)

        parent_cache = bands_root / "ph_asymmetry_structure_metrics.npz"
        records = collect_records(
            bands_root,
            traj_root,
            max_samples=max_samples,
            cache_path=parent_cache,
            refresh_cache=refresh_cache,
            n_jobs=n_jobs,
        )
        if not records:
            print("  no paired samples; skipping", flush=True)
            return

        by_dir: Dict[Path, List[SampleRecord]] = {}
        for r in records:
            by_dir.setdefault(r.npz_path.parent.resolve(), []).append(r)

        for tdir in theta_dirs:
            key = tdir.resolve()
            recs = by_dir.get(key, [])
            if not recs:
                # fall back: match by parsed θ
                tval = parse_theta_deg(tdir)
                recs = [
                    r for r in records
                    if tval is not None and abs(r.theta_deg - tval) < 1e-6
                ]
            print(
                f"\n--- {tdir.name}  (θ={parse_theta_deg(tdir)}°, n={len(recs)}) ---",
                flush=True,
            )
            if recs:
                _save_cache(tdir / "ph_asymmetry_structure_metrics.npz", recs)
            _write_metric_plots(
                recs, tdir, dpi=dpi,
                metric_attrs=metric_attrs,
                write_stacking_example=not only_new,
            )
        return

    # Single θ directory (or flat sample*.npz layout)
    out_dir = Path(out_dir) if out_dir is not None else bands_root
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "ph_asymmetry_structure_metrics.npz"

    print("=" * 64, flush=True)
    print(f"Dataset: {bands_root}", flush=True)
    print("=" * 64, flush=True)

    records = collect_records(
        bands_root,
        traj_root,
        max_samples=max_samples,
        cache_path=cache_path,
        refresh_cache=refresh_cache,
        n_jobs=n_jobs,
    )
    if not records:
        print("  no paired samples; skipping", flush=True)
        return
    print(f"  n={len(records)} paired samples", flush=True)
    _write_metric_plots(
        records, out_dir, dpi=dpi,
        metric_attrs=metric_attrs,
        write_stacking_example=not only_new,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--bands-dirs",
        type=Path,
        nargs="*",
        default=[DEFAULT_PROPAGATION, DEFAULT_MEAN_TB],
        help="Band dataset roots (default: propagation config + mean_tb θ=0.99°).",
    )
    p.add_argument("--traj-root", type=Path, default=DEFAULT_TRAJ_ROOT)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--refresh-cache", action="store_true")
    p.add_argument("--n-jobs", type=int, default=8,
                   help="Parallel workers for structure/band metrics (default: 8).")
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument(
        "--metrics",
        nargs="*",
        default=None,
        help=(
            "Subset of metric attrs to plot (default: all). "
            f"Choices: {', '.join(s[0] for s in METRIC_SPECS)}."
        ),
    )
    args = p.parse_args(argv)

    traj_root = Path(args.traj_root)
    if not traj_root.is_absolute():
        traj_root = UQ_DIR / traj_root

    for bands in args.bands_dirs:
        bands = Path(bands)
        if not bands.is_absolute():
            bands = UQ_DIR / bands
        process_dataset(
            bands,
            traj_root,
            max_samples=args.max_samples,
            refresh_cache=args.refresh_cache,
            n_jobs=args.n_jobs,
            dpi=args.dpi,
            metric_attrs=args.metrics,
        )
    print("Done.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
