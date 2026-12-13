#!/usr/bin/env python3
"""
Compare bilayer DFT (+ vdW corrections) total energies to QMC.

Reads QE SCF results under ``data/dft_vdw_compare/`` and ``data/qmc.csv``,
matches each DFT structure to the QMC configuration by geometry (RMSD after
COM alignment / atom permutation), then plots energy vs interlayer separation.

- One **color** per method (QMC or DFT XC / vdW functional).
- One **marker** per stacking (AB, SP, Mid, AA); same stacking connected vs *d*.
- Two legends: method colors, and stacking symbols (black).
- ``--stackings`` selects which of AA / AB / Mid / SP appear (default: AA AB).

DFT energies (Ry/cell) are converted to eV/atom.  Each method (QMC and every
DFT functional) is referenced to its own lowest available energy
(``E - E_min``).  MAE and RMSE vs QMC use those min-shifted energies on matched
structures.  Axis labels / fonts match ``plot_bilayer_graphene_pes.py``.

Run from ``uncertainty_quantification``::

    conda run -n blg_uq python visualizations/qmc_dft_vdw_compare.py
    conda run -n blg_uq python visualizations/qmc_dft_vdw_compare.py --stackings AA AB Mid SP
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
import tempfile
from itertools import permutations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from blg_model_builder.geom_tools import get_bilayer_atoms
from blg_model_builder.strain_data import LAT_CON

HERE = Path(__file__).resolve().parent
UQ_DIR = HERE.parent
REPO_ROOT = UQ_DIR.parent

EV_PER_RY = 13.605693122994  # CODATA-consistent Ry → eV

DFT_ROOT = REPO_ROOT / "data" / "dft_vdw_compare"
QMC_CSV = REPO_ROOT / "data" / "qmc.csv"
DEFAULT_FIGURES_DIR = UQ_DIR / "figures"

# Match plot_bilayer_graphene_pes.py typography / figure size.
CSFONT = {"fontname": "sans-serif", "size": 20}
plt.rcParams.update(
    {
        "font.family": CSFONT["fontname"],
        "font.size": CSFONT["size"],
        "axes.labelsize": CSFONT["size"],
        "axes.titlesize": CSFONT["size"],
        "legend.fontsize": 11,
        "xtick.labelsize": CSFONT["size"],
        "ytick.labelsize": CSFONT["size"],
    }
)

# Folder-name token → plot label
FUNCTIONAL_LABELS = {
    "BEEF-vdW": "BEEF-vdW",
    "DFT-D3": "DFT-D3",
    "mbd": "MBD",
    "rvv10": "rVV10",
}
# Dropped / incomplete datasets that should never appear on the figure.
EXCLUDED_FUNCTIONALS = frozenset({"rvv10-scan"})

STACKING_ORDER = ("AB", "SP", "Mid", "AA")
STACKING_MARKERS = {
    "AB": "o",
    "SP": "s",
    "Mid": "^",
    "AA": "D",
}
# Default figure / metrics subset (high-symmetry stackings).
DEFAULT_STACKINGS = ("AA", "AB")

# Default layer-separation window for metrics and the figure (Å).
D_MIN_DEFAULT = 3.0
D_MAX_DEFAULT = 4.0

# Prefer a stable method color order (QMC first).
METHOD_COLOR_CYCLE = [
    "#000000",  # QMC
    "#1f77b4",
    "#d62728",
    "#2ca02c",
    "#9467bd",
    "#ff7f0e",
    "#8c564b",
]

_DIR_RE = re.compile(r"^carbon_config_blg_(.+)_(\d+)$")
_TOTAL_E_RE = re.compile(r"!\s+total energy\s+=\s+([-\d.Ee+]+)\s+Ry")


def _parse_qe_input(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(cell_3x3_angstrom, positions_Nx3)`` from a QE ``.scf.in``."""
    text = path.read_text(errors="ignore")
    cell_m = re.search(
        r"CELL_PARAMETERS\s+\S+\s*((?:\s*[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s*){3})",
        text,
    )
    pos_m = re.search(
        r"ATOMIC_POSITIONS\s+\S+\s*((?:\s*\S+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s*)+)",
        text,
    )
    if cell_m is None or pos_m is None:
        raise ValueError(f"Could not parse cell/positions in {path}")
    cell = np.fromstring(cell_m.group(1), sep=" ").reshape(3, 3)
    pos = []
    for line in pos_m.group(1).strip().splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        pos.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return cell, np.asarray(pos, dtype=float)


def _parse_qe_total_energy_ev_per_atom(out_path: Path) -> Optional[float]:
    """Final SCF total energy in eV/atom, or ``None`` if not converged/missing."""
    if not out_path.is_file():
        return None
    text = out_path.read_text(errors="ignore")
    hits = _TOTAL_E_RE.findall(text)
    if not hits:
        return None
    e_ry = float(hits[-1])
    # Primitive bilayer cell has 4 C atoms in this dataset.
    return e_ry * EV_PER_RY / 4.0


def layer_separation_angstrom(positions: np.ndarray) -> float:
    z = np.asarray(positions, dtype=float)[:, 2]
    mean_z = float(np.mean(z))
    top = z[z > mean_z]
    bot = z[z < mean_z]
    if top.size == 0 or bot.size == 0:
        raise ValueError("Could not split layers by z for layer separation")
    return float(np.mean(top) - np.mean(bot))


def rmsd_com_aligned(pos_a: np.ndarray, pos_b: np.ndarray) -> float:
    """Minimum RMSD over atom permutations after COM alignment (N small)."""
    a = np.asarray(pos_a, dtype=float)
    b = np.asarray(pos_b, dtype=float)
    if a.shape != b.shape:
        return float("inf")
    a = a - a.mean(axis=0)
    b = b - b.mean(axis=0)
    n = a.shape[0]
    best = float("inf")
    for perm in permutations(range(n)):
        d = a - b[list(perm)]
        best = min(best, float(np.sqrt(np.mean(np.sum(d * d, axis=1)))))
    return best


def load_qmc(path: Path = QMC_CSV) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.rename(columns={c: str(c).strip() for c in df.columns})
    need = {"stacking", "disregistry", "d", "energy"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns {sorted(missing)}")
    out = df.loc[:, ["stacking", "disregistry", "d", "energy"]].copy()
    out["stacking"] = out["stacking"].astype(str)
    out["disregistry"] = out["disregistry"].astype(float)
    out["d"] = out["d"].astype(float)
    out["energy"] = out["energy"].astype(float)  # eV/atom in qmc.csv
    out["qmc_index"] = np.arange(len(out), dtype=int)
    # Reference geometries for matching (same builder / lattice as DFT inputs).
    positions = []
    for _, row in out.iterrows():
        atoms = get_bilayer_atoms(
            float(row["d"]),
            float(row["disregistry"]),
            a=float(LAT_CON),
            sc=1,
        )
        positions.append(atoms.get_positions())
    out["positions"] = positions
    return out


def discover_functionals(dft_root: Path = DFT_ROOT) -> List[str]:
    found = set()
    for d in dft_root.iterdir():
        if not d.is_dir():
            continue
        m = _DIR_RE.match(d.name)
        if m:
            found.add(m.group(1))
    found -= EXCLUDED_FUNCTIONALS
    # Stable order: known labels first, then any extras alphabetically.
    ordered = [k for k in FUNCTIONAL_LABELS if k in found]
    ordered.extend(sorted(found - set(ordered)))
    return ordered


def load_dft_functional(
    functional: str,
    qmc_df: pd.DataFrame,
    dft_root: Path = DFT_ROOT,
    rmsd_tol: float = 1e-4,
) -> pd.DataFrame:
    """
    Load one XC/vdW functional and match each completed SCF to a QMC row.

    Returns a dataframe with columns:
    ``functional, dft_index, qmc_index, stacking, d, energy_dft, energy_qmc``.
    """
    qmc_pos = list(qmc_df["positions"])
    rows: List[dict] = []
    for d in sorted(dft_root.iterdir(), key=lambda p: p.name):
        if not d.is_dir():
            continue
        m = _DIR_RE.match(d.name)
        if m is None or m.group(1) != functional:
            continue
        dft_index = int(m.group(2))
        scf_in = d / f"{d.name}.scf.in"
        scf_out = d / f"{d.name}.scf.out"
        if not scf_in.is_file():
            continue
        e_dft = _parse_qe_total_energy_ev_per_atom(scf_out)
        if e_dft is None:
            continue
        _cell, pos = _parse_qe_input(scf_in)
        d_sep = layer_separation_angstrom(pos)

        best_j = -1
        best_r = float("inf")
        for j, qp in enumerate(qmc_pos):
            r = rmsd_com_aligned(pos, qp)
            if r < best_r:
                best_r = r
                best_j = j
        if best_j < 0 or best_r > rmsd_tol:
            print(
                f"  Warning: no QMC match for {d.name} "
                f"(best RMSD={best_r:.3e} > tol={rmsd_tol})",
                flush=True,
            )
            continue
        qrow = qmc_df.iloc[best_j]
        rows.append(
            {
                "functional": functional,
                "dft_index": dft_index,
                "qmc_index": int(qrow["qmc_index"]),
                "stacking": str(qrow["stacking"]),
                "d": float(d_sep),
                "d_qmc": float(qrow["d"]),
                "energy_dft": float(e_dft),
                "energy_qmc": float(qrow["energy"]),
                "rmsd": float(best_r),
            }
        )
    return pd.DataFrame(rows)


def filter_by_layer_sep(
    df: pd.DataFrame,
    d_min: float,
    d_max: float,
    *,
    d_col: str = "d",
) -> pd.DataFrame:
    """Keep rows with ``d_min <= d <= d_max`` (inclusive)."""
    d = df[d_col].astype(float)
    return df.loc[(d >= float(d_min)) & (d <= float(d_max))].copy()


def subtract_dataset_min(energies: np.ndarray) -> Tuple[np.ndarray, float]:
    """Return ``(E - min(E), min(E))`` in eV/atom."""
    e = np.asarray(energies, dtype=float).ravel()
    if e.size == 0:
        return e, float("nan")
    e_min = float(np.min(e))
    return e - e_min, e_min


def mae_rmse(e_a: np.ndarray, e_b: np.ndarray) -> Tuple[float, float]:
    """MAE and RMSE between two equal-length energy arrays (eV/atom)."""
    a = np.asarray(e_a, dtype=float).ravel()
    b = np.asarray(e_b, dtype=float).ravel()
    if a.size == 0 or a.size != b.size:
        return float("nan"), float("nan")
    err = a - b
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err * err)))
    return mae, rmse


def _method_colors(method_names: Sequence[str]) -> Dict[str, str]:
    colors = {}
    for i, name in enumerate(method_names):
        colors[name] = METHOD_COLOR_CYCLE[i % len(METHOD_COLOR_CYCLE)]
    return colors


def _normalize_stackings(stackings: Sequence[str]) -> Tuple[str, ...]:
    """Return selected stackings in ``STACKING_ORDER``, validating names."""
    allowed = set(STACKING_ORDER)
    requested = [str(s) for s in stackings]
    bad = [s for s in requested if s not in allowed]
    if bad:
        raise ValueError(
            f"Unknown stacking(s) {bad}; choose from {list(STACKING_ORDER)}"
        )
    if not requested:
        raise ValueError("At least one stacking is required")
    selected = set(requested)
    return tuple(s for s in STACKING_ORDER if s in selected)


def plot_qmc_dft_compare(
    qmc_df: pd.DataFrame,
    matched_by_func: Dict[str, pd.DataFrame],
    e_min_by_method: Dict[str, float],
    out_path: Path,
    *,
    d_min: float = D_MIN_DEFAULT,
    d_max: float = D_MAX_DEFAULT,
    dpi: int = 180,
    stackings: Sequence[str] = DEFAULT_STACKINGS,
) -> None:
    """Plot min-shifted energies; ``e_min_by_method`` maps display label → E_min."""
    stacking_order = _normalize_stackings(stackings)
    method_names = ["QMC"] + [
        FUNCTIONAL_LABELS.get(k, k) for k in matched_by_func.keys()
    ]
    token_to_label = {k: FUNCTIONAL_LABELS.get(k, k) for k in matched_by_func}
    colors = _method_colors(method_names)

    fig, ax = plt.subplots(figsize=(7.0, 4.5))

    e_qmc_min = float(e_min_by_method["QMC"])
    for stacking in stacking_order:
        sub = qmc_df[qmc_df["stacking"] == stacking].sort_values("d")
        if sub.empty:
            continue
        y = sub["energy"].to_numpy(dtype=float) - e_qmc_min
        ax.plot(
            sub["d"].to_numpy(),
            y,
            color=colors["QMC"],
            marker=STACKING_MARKERS[stacking],
            ms=6,
            lw=2.0,
            linestyle="-",
            markerfacecolor=colors["QMC"],
            markeredgecolor=colors["QMC"],
            zorder=3,
        )

    for token, df in matched_by_func.items():
        label = token_to_label[token]
        color = colors[label]
        e_min = float(e_min_by_method[label])
        for stacking in stacking_order:
            sub = df[df["stacking"] == stacking].sort_values("d")
            if sub.empty:
                continue
            y = sub["energy_dft"].to_numpy(dtype=float) - e_min
            ax.plot(
                sub["d"].to_numpy(),
                y,
                color=color,
                marker=STACKING_MARKERS[stacking],
                ms=6,
                lw=2.0,
                linestyle="-",
                markerfacecolor=color,
                markeredgecolor=color,
                zorder=2,
            )

    ax.set_xlim(float(d_min), float(d_max))
    ax.set_xlabel("Interlayer separation (Å)", fontdict=CSFONT)
    ax.set_ylabel(r"$E - E_{\min}$ (eV/atom)", fontdict=CSFONT)
    ax.axhline(0.0, color="k", lw=0.8, alpha=0.4)
    ax.grid(True, alpha=0.25)

    method_handles = [
        Line2D([0], [0], color=colors[name], lw=2.0, label=name)
        for name in method_names
    ]
    stack_handles = [
        Line2D(
            [0],
            [0],
            color="black",
            marker=STACKING_MARKERS[s],
            linestyle="None",
            markersize=8,
            label=s,
        )
        for s in stacking_order
    ]
    # Stacking at top, immediately left of the method legend.
    leg_stack = ax.legend(
        handles=stack_handles,
        loc="upper right",
        bbox_to_anchor=(0.72, 1.0),
        frameon=True,
        title="stacking",
        prop={"family": CSFONT["fontname"], "size": 11},
        title_fontsize=11,
    )
    ax.add_artist(leg_stack)
    ax.legend(
        handles=method_handles,
        loc="upper right",
        frameon=True,
        title="method",
        prop={"family": CSFONT["fontname"], "size": 11},
        title_fontsize=11,
    )

    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        fig.savefig(tmp_path, dpi=dpi, bbox_inches="tight")
        try:
            out_path.unlink(missing_ok=True)
        except OSError:
            pass
        try:
            shutil.copyfile(tmp_path, out_path)
        except OSError:
            # Fallback when the destination is locked on a Windows mount.
            alt = out_path.with_name(out_path.stem + "_new" + out_path.suffix)
            shutil.copyfile(tmp_path, alt)
            out_path = alt
    finally:
        tmp_path.unlink(missing_ok=True)
        plt.close(fig)
    print(f"Wrote {out_path}", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dft-root",
        type=Path,
        default=DFT_ROOT,
        help="Directory of carbon_config_blg_<functional>_<idx> folders",
    )
    p.add_argument("--qmc-csv", type=Path, default=QMC_CSV)
    p.add_argument(
        "--figures-dir",
        type=Path,
        default=DEFAULT_FIGURES_DIR,
    )
    p.add_argument("--dpi", type=int, default=180)
    p.add_argument(
        "--rmsd-tol",
        type=float,
        default=1e-4,
        help="Max COM-aligned RMSD (Å) to accept a QMC↔DFT match",
    )
    p.add_argument(
        "--functionals",
        nargs="+",
        default=None,
        help="Subset of folder tokens (default: all discovered)",
    )
    p.add_argument(
        "--d-min",
        type=float,
        default=D_MIN_DEFAULT,
        help=f"Minimum layer separation on the plot / in metrics (Å, default {D_MIN_DEFAULT})",
    )
    p.add_argument(
        "--d-max",
        type=float,
        default=D_MAX_DEFAULT,
        help=f"Maximum layer separation on the plot / in metrics (Å, default {D_MAX_DEFAULT})",
    )
    p.add_argument(
        "--stackings",
        nargs="+",
        choices=list(STACKING_ORDER),
        default=list(DEFAULT_STACKINGS),
        metavar="STACK",
        help=(
            "Stackings to include in the plot and metrics "
            f"(choices: {', '.join(STACKING_ORDER)}; "
            f"default: {' '.join(DEFAULT_STACKINGS)})"
        ),
    )
    args = p.parse_args(argv)

    if str(UQ_DIR) not in sys.path:
        sys.path.insert(0, str(UQ_DIR))

    d_min = float(args.d_min)
    d_max = float(args.d_max)
    if d_max <= d_min:
        raise SystemExit(f"--d-max ({d_max}) must exceed --d-min ({d_min})")
    try:
        stackings = _normalize_stackings(args.stackings)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    qmc_df_all = load_qmc(args.qmc_csv)
    print(f"Loaded {len(qmc_df_all)} QMC configurations from {args.qmc_csv}", flush=True)
    # Reference each method to its lowest available energy (full dataset).
    _, e_qmc_min_all = subtract_dataset_min(qmc_df_all["energy"].to_numpy())
    qmc_df = filter_by_layer_sep(qmc_df_all, d_min, d_max)
    qmc_df = qmc_df[qmc_df["stacking"].isin(stackings)].copy()
    print(
        f"Restricted to d ∈ [{d_min:g}, {d_max:g}] Å, stackings={list(stackings)} "
        f"→ {len(qmc_df)} QMC points",
        flush=True,
    )
    print(f"QMC E_min = {e_qmc_min_all:.8f} eV/atom", flush=True)

    functionals = args.functionals or discover_functionals(args.dft_root)
    functionals = [f for f in functionals if f not in EXCLUDED_FUNCTIONALS]
    print(f"DFT functionals: {functionals}", flush=True)

    matched_by_func: Dict[str, pd.DataFrame] = {}
    e_min_by_method: Dict[str, float] = {"QMC": e_qmc_min_all}
    metrics_rows: List[dict] = []

    print(
        f"\nMAE / RMSE vs QMC after E - E_min shift "
        f"(matched structures with d ∈ [{d_min:g}, {d_max:g}] Å only):",
        flush=True,
    )
    print(
        f"{'functional':>14}  {'N':>4}  {'E_min (eV/at)':>14}  "
        f"{'MAE (eV/at)':>14}  {'RMSE (eV/at)':>14}  "
        f"{'MAE (meV/at)':>14}  {'RMSE (meV/at)':>14}",
        flush=True,
    )
    for token in functionals:
        df_all = load_dft_functional(
            token,
            qmc_df_all,
            dft_root=args.dft_root,
            rmsd_tol=float(args.rmsd_tol),
        )
        if df_all.empty:
            print(f"{FUNCTIONAL_LABELS.get(token, token):>14}  (no converged SCF)", flush=True)
            continue
        _, e_dft_min = subtract_dataset_min(df_all["energy_dft"].to_numpy())
        # Restrict errors to the same interlayer-separation window as the figure,
        # using the QMC reference d so the cut matches qmc.csv exactly.
        d_col = "d_qmc" if "d_qmc" in df_all.columns else "d"
        df = filter_by_layer_sep(df_all, d_min, d_max, d_col=d_col)
        df = df[df["stacking"].isin(stackings)].copy()
        if df.empty:
            print(
                f"{FUNCTIONAL_LABELS.get(token, token):>14}  "
                f"(no points in d/stacking window)",
                flush=True,
            )
            continue
        e_dft_rel = df["energy_dft"].to_numpy(dtype=float) - e_dft_min
        e_qmc_rel = df["energy_qmc"].to_numpy(dtype=float) - e_qmc_min_all
        mae, rmse = mae_rmse(e_dft_rel, e_qmc_rel)
        label = FUNCTIONAL_LABELS.get(token, token)
        matched_by_func[token] = df
        e_min_by_method[label] = e_dft_min
        metrics_rows.append(
            {
                "functional": label,
                "N": int(len(df)),
                "E_min_eV_per_atom": float(e_dft_min),
                "MAE_eV_per_atom": float(mae),
                "RMSE_eV_per_atom": float(rmse),
            }
        )
        print(
            f"{label:>14}  {len(df):4d}  {e_dft_min:14.6f}  "
            f"{mae:14.6e}  {rmse:14.6e}  "
            f"{1e3 * mae:14.4f}  {1e3 * rmse:14.4f}",
            flush=True,
        )

    if metrics_rows:
        print(
            "\nSummary "
            f"(eV/atom, d ∈ [{d_min:g}, {d_max:g}] Å, "
            f"stackings={list(stackings)}, after E_min shift):",
            flush=True,
        )
        for row in metrics_rows:
            print(
                f"  {row['functional']}:  MAE = {row['MAE_eV_per_atom']:.6e} eV/atom"
                f"  ({1e3 * row['MAE_eV_per_atom']:.4f} meV/atom),  "
                f"RMSE = {row['RMSE_eV_per_atom']:.6e} eV/atom"
                f"  ({1e3 * row['RMSE_eV_per_atom']:.4f} meV/atom)  "
                f"[N = {row['N']}]",
                flush=True,
            )

    if not matched_by_func:
        print("No DFT results to plot.", file=sys.stderr)
        return 1

    out = args.figures_dir / "qmc_dft_vdw_compare_energy_vs_layer_sep.png"
    plot_qmc_dft_compare(
        qmc_df,
        matched_by_func,
        e_min_by_method,
        out,
        d_min=d_min,
        d_max=d_max,
        dpi=int(args.dpi),
        stackings=stackings,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
