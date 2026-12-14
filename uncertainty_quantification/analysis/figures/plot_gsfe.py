"""
Generalized stacking-fault energy (GSFE) of bilayer graphene at zero in-plane
strain and fixed interlayer separation: DFT (rVV10) vs best-fit POD models.

DFT frames come from :func:`blg_model_builder.data.loader.load_energy_data`
(rVV10).  A frame counts as zero-strain when its in-plane strains relative to
``--lat-con`` are within ``--strain-range`` and both layers are flat
(:func:`layers_have_uniform_z`).  One AB / SP / AA frame
(:func:`identify_stacking`) within ``--sep-tol`` of ``--layer-sep`` is kept and
drawn as scatter points.

Each ``--models`` entry is a POD ensemble folder name; its best-fit calculator
(:func:`blg_model_builder.analysis.model_runtime.build_uq_calculator`) is
evaluated on a dense disregistry path (:func:`get_bilayer_atoms`).  Without
``--models`` only the DFT points are plotted.

Output: ``figures/<tag>_gsfe_zero_strain_d<layer_sep>.png`` under the results
directory.

Examples
--------
::

    python plot_gsfe.py
    python plot_gsfe.py --models POD_energy --POD-index 27
    python plot_gsfe.py --models 'POD_energy_POD_index_27_*' --layer-sep 3.43
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np

from blg_model_builder.analysis.model_runtime import build_uq_calculator
from blg_model_builder.analysis.relaxation import expand_models_for_relaxation
from blg_model_builder.cli.hyperparams import add_hyperparam_args
from blg_model_builder.cli.model_names import (
    add_energy_models_arg,
    collect_workflow_hyperparams,
    expand_ensemble_model_name,
)
from blg_model_builder.data.geom_tools import get_bilayer_atoms
from blg_model_builder.data.loader import load_energy_data
from blg_model_builder.data.strain_data import (
    LAT_CON,
    STRAIN_RANGE,
    identify_stacking,
    interlayer_sep,
    layers_have_uniform_z,
)
from blg_model_builder.paths import enter_results_dir

CSFONT = {"fontname": "sans-serif", "size": 15}
DEFAULT_FIGURES_DIR = Path("figures")
DEFAULT_ENSEMBLE_DIR = "ensembles"
DEFAULT_LAYER_SEP = 3.43
DEFAULT_SEP_TOL = 0.02
DEFAULT_N_DISREG = 101
DEFAULT_LAT_CON = float(LAT_CON)
STACKINGS_GSFE = ("AB", "SP", "AA")
# Disregistry milestones along the GSFE path AB -> SP -> BA -> AA -> AB.
_DISREG_AB = 0.0
_DISREG_SP = 1.0 / 6.0
_DISREG_BA = 1.0 / 3.0
_DISREG_AA = 2.0 / 3.0
_DISREG_AB2 = 1.0

_COLOR_DFT = "black"
_COLOR_MODEL_CYCLE = (
    "#2ca02c",
    "#d62728",
    "#1f77b4",
    "#9467bd",
    "#8c564b",
    "#e377c2",
)


def _safe_filename(name: str) -> str:
    return re.sub(r"[^\w.\-]+", "_", name.strip())


def resolve_pod_models(patterns: list[str], pod_index: int | None, ensemble_dir: str) -> list[str]:
    """Expand ``--models`` (globs, or bare ``POD_energy`` + ``--POD-index``) to POD folder names."""
    out: list[str] = []
    for name in expand_models_for_relaxation(patterns, ensemble_dir):
        if name == "POD_energy" and pod_index is not None:
            name = expand_ensemble_model_name(name, argparse.Namespace(pod_index=pod_index))
        if not name.startswith("POD_energy_POD_index_"):
            raise SystemExit(
                f"Unsupported model {name!r}: expected POD_energy_POD_index_<i>_<hash> "
                "(or POD_energy together with --POD-index)."
            )
        if name not in out:
            out.append(name)
    return out


def evaluate_gsfe_along_disregistry(
    calc,
    *,
    layer_sep: float,
    a: float,
    s_array: np.ndarray,
) -> np.ndarray:
    """Energy per atom (eV) along disregistry ``s_array``, shifted so ``E(s=0) = 0``.

    ``s`` follows :func:`get_bilayer_atoms`: ``0`` = AB, ``1/6`` = SP,
    ``2/3`` = AA, ``1`` = AB.
    """
    atoms_list = [
        get_bilayer_atoms(float(layer_sep), float(s), a=float(a), c=40.0, sc=1)
        for s in np.asarray(s_array, dtype=float).ravel()
    ]
    calc.prepare_batch(atoms_list)
    e_tot, _ = calc.evaluate_batch()
    e_per = np.asarray(e_tot, dtype=float).ravel() / np.array([len(a) for a in atoms_list])
    return e_per - float(e_per[0])


def is_zero_strain(atoms, *, lat_con: float, strain_range: float) -> bool:
    """True when in-plane strains vs ``lat_con`` are within ``strain_range``."""
    cell = atoms.get_cell()
    dx = (float(cell[0, 0]) - float(lat_con)) / float(lat_con)
    dy = (float(np.linalg.norm(cell[1, :2])) - float(lat_con)) / float(lat_con)
    return abs(dx) <= float(strain_range) and abs(dy) <= float(strain_range)


def select_unstrained_gsfe_frames(
    atoms_list: list,
    energies: np.ndarray,
    *,
    layer_sep: float,
    sep_tol: float,
    lat_con: float,
    strain_range: float,
) -> dict[str, tuple[object, float]]:
    """
    Pick one zero-strain, flat-layer frame per stacking (AB, SP, AA).

    Filters: flat layers, ``|strain| <= strain_range`` vs ``lat_con`` and
    ``|d - layer_sep| <= sep_tol``.  Among the candidates prefer the closest
    interlayer separation, then the closest lattice constant, then the lowest
    DFT energy.
    """
    candidates: dict[str, list[tuple[object, float, float, float]]] = {
        s: [] for s in STACKINGS_GSFE
    }
    for atoms, e_tot in zip(atoms_list, energies):
        if not layers_have_uniform_z(atoms):
            continue
        if not is_zero_strain(atoms, lat_con=lat_con, strain_range=strain_range):
            continue
        d = float(interlayer_sep(atoms))
        if abs(d - float(layer_sep)) > float(sep_tol):
            continue
        stack = identify_stacking(atoms)
        if stack not in candidates:
            continue
        a_cell = float(atoms.get_cell()[0, 0])
        candidates[stack].append((atoms, float(e_tot), d, a_cell))

    out: dict[str, tuple[object, float]] = {}
    for stack, frames in candidates.items():
        if not frames:
            continue
        atoms, e_tot, _d, _a = min(
            frames,
            key=lambda t: (abs(t[2] - float(layer_sep)), abs(t[3] - float(lat_con)), t[1]),
        )
        out[stack] = (atoms, e_tot)
    return out


def _parse_args():
    p = argparse.ArgumentParser(
        description=(
            "Plot bilayer graphene GSFE at zero strain and fixed layer separation "
            "(DFT rVV10 + optional POD models)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    add_energy_models_arg(p, required=False)
    p.add_argument("--ensemble-dir", default=DEFAULT_ENSEMBLE_DIR)
    p.add_argument(
        "--POD-index",
        type=int,
        default=None,
        dest="pod_index",
        help="POD hyperparameter-search index used to expand a bare POD_energy.",
    )
    p.add_argument(
        "--layer-sep",
        type=float,
        default=DEFAULT_LAYER_SEP,
        help=f"Target interlayer separation in Å (default: {DEFAULT_LAYER_SEP}).",
    )
    p.add_argument(
        "--sep-tol",
        type=float,
        default=DEFAULT_SEP_TOL,
        help=f"Allowed |d - layer-sep| in Å (default: {DEFAULT_SEP_TOL}).",
    )
    p.add_argument(
        "--lat-con",
        type=float,
        default=DEFAULT_LAT_CON,
        help=(
            "In-plane lattice constant a (Å) for zero-strain selection and "
            f"model evaluation (default: {DEFAULT_LAT_CON:g})."
        ),
    )
    p.add_argument(
        "--strain-range",
        type=float,
        default=STRAIN_RANGE,
        help=f"Max |strain| vs --lat-con for zero-strain DFT frames (default: {STRAIN_RANGE:g}).",
    )
    p.add_argument(
        "--n-disreg",
        type=int,
        default=DEFAULT_N_DISREG,
        help=f"Disregistry samples along [0, 1] for model curves (default: {DEFAULT_N_DISREG}).",
    )
    p.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    p.add_argument("--dpi", type=int, default=180)
    add_hyperparam_args(p)
    return p.parse_known_args()


def main() -> None:
    args, unknown = _parse_args()
    cli_hyperparams = collect_workflow_hyperparams(args, unknown)
    if cli_hyperparams:
        print(f"CLI hyperparameters: {cli_hyperparams}", flush=True)

    enter_results_dir()
    models = (
        resolve_pod_models(args.models, args.pod_index, args.ensemble_dir)
        if args.models
        else []
    )
    if models:
        print(f"Models: {models}", flush=True)
    else:
        print("No --models specified: plotting DFT rVV10 only.", flush=True)

    print("\nLoading rVV10 …", flush=True)
    atoms_list, energies, _ = load_energy_data(
        "interlayer", supercells=1, level_of_theory="rVV10",
    )
    energies = np.asarray(energies, dtype=float)
    a_ref = float(args.lat_con)

    frames = select_unstrained_gsfe_frames(
        atoms_list,
        energies,
        layer_sep=args.layer_sep,
        sep_tol=args.sep_tol,
        lat_con=a_ref,
        strain_range=args.strain_range,
    )
    missing = [s for s in STACKINGS_GSFE if s not in frames]
    if missing:
        raise RuntimeError(
            f"Missing zero-strain flat GSFE frames at d≈{args.layer_sep:g} Å "
            f"(lat_con={a_ref:g}, |ε|≤{args.strain_range:g}) "
            f"for stacking(s): {missing}. Found: {sorted(frames)}. "
            f"Try --layer-sep 3.43 (AB/SP/AA available) or a larger --sep-tol."
        )

    dft_e = {s: frames[s][1] / len(frames[s][0]) for s in STACKINGS_GSFE}
    dft_gsfe = {s: dft_e[s] - dft_e["AB"] for s in STACKINGS_GSFE}
    print(
        f"  DFT GSFE (eV/atom, AB=0): "
        f"SP={dft_gsfe['SP']:.6g}  AA={dft_gsfe['AA']:.6g}",
        flush=True,
    )

    s_array = np.linspace(0.0, 1.0, max(int(args.n_disreg), 5))
    milestone_s = np.array([_DISREG_AB, _DISREG_SP, _DISREG_AA, _DISREG_AB2])
    scatter_dft = np.array([dft_gsfe["AB"], dft_gsfe["SP"], dft_gsfe["AA"], dft_gsfe["AB"]])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(milestone_s, scatter_dft, marker="x", color=_COLOR_DFT, s=70, zorder=3)
    legend_handles = [
        mlines.Line2D(
            [], [], color=_COLOR_DFT, marker="x", linestyle="None",
            markersize=8, label="rVV10",
        ),
    ]

    for i_model, model_name in enumerate(models):
        color = _COLOR_MODEL_CYCLE[i_model % len(_COLOR_MODEL_CYCLE)]
        print(f"\n--- Model: {model_name} ---", flush=True)
        calc, _set_params_fn, _load_name = build_uq_calculator(
            model_name, extra_kw=cli_hyperparams or None,
        )
        try:
            gamma = evaluate_gsfe_along_disregistry(
                calc, layer_sep=args.layer_sep, a=a_ref, s_array=s_array,
            )
        finally:
            calc.close()
        # Mark the grid points nearest to the AB / SP / AA milestones.
        milestone_e = np.array(
            [gamma[int(np.argmin(np.abs(s_array - s)))] for s in milestone_s]
        )
        print(
            f"  GSFE (eV/atom, AB=0): SP={milestone_e[1]:.6g}  AA={milestone_e[2]:.6g}",
            flush=True,
        )
        ax.plot(s_array, gamma, color=color, linewidth=2.0, zorder=1)
        ax.scatter(milestone_s, milestone_e, marker="o", color=color, s=50, zorder=2)
        legend_handles.append(
            mlines.Line2D(
                [], [], color=color, marker="o", linestyle="-",
                markersize=8, label="POD_energy",
            )
        )

    ax.set_xlabel("Disregistry", **CSFONT)
    ax.set_ylabel("GSFE (eV/atom)", **CSFONT)
    ax.set_title(
        rf"Zero strain ($a={a_ref:g}$ Å), $d = {args.layer_sep:g}$ Å",
        fontdict=CSFONT,
    )
    milestones_all = [_DISREG_AB, _DISREG_SP, _DISREG_BA, _DISREG_AA, _DISREG_AB2]
    for x in milestones_all:
        ax.axvline(x=x, color="black", linestyle="dotted", linewidth=1, alpha=0.5)
    ax.set_xticks(milestones_all, ["AB", "SP", "BA", "AA", "AB"])
    ax.axhline(0.0, color="k", linewidth=0.8, alpha=0.35)
    ax.legend(handles=legend_handles, fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    figures_dir = Path(args.figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    tag = "dft"
    if models:
        tag = _safe_filename(models[0]) if len(models) == 1 else "multi_model"
    out_path = figures_dir / f"{tag}_gsfe_zero_strain_d{args.layer_sep:g}.png"
    fig.savefig(out_path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
