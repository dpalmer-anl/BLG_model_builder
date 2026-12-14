"""
Parity plot of best-fit POD energies vs DFT (rVV10) on the train / test split.

The interlayer rVV10 data set and its train/test split are the ones used for
fitting and MCMC (:func:`blg_model_builder.data.loader.load_data_for_model`,
``TEST_SIZE = 0.2``, default split seed).  The best-fit coefficients come from
``best_fit_params/`` (or the POD hyperparameter-search cache) via
:func:`blg_model_builder.analysis.model_runtime.build_uq_calculator`.

Energies are total energy per atom (eV/atom); train and test points are
coloured differently and the legend reports the MAE of each split.

Output: ``figures/<model>_parity_train_test.png`` under the results directory.

Examples
--------
::

    python plot_parity.py --models POD_energy --POD-index 27
    python plot_parity.py --models 'POD_energy_POD_index_27_*'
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
from blg_model_builder.data.loader import TEST_SIZE, load_data_for_model
from blg_model_builder.models.baseline_models import (
    canonical_model_name,
    default_supercells,
    ensemble_model_name,
    is_classical_model,
)
from blg_model_builder.paths import enter_results_dir

CSFONT = {"fontname": "sans-serif", "size": 15}
DEFAULT_FIGURES_DIR = Path("figures")
DEFAULT_ENSEMBLE_DIR = "ensembles"

_COLOR_TRAIN = "#1f77b4"
_COLOR_TEST = "#d62728"


def _safe_filename(name: str) -> str:
    return re.sub(r"[^\w.\-]+", "_", name.strip())


def resolve_pod_models(patterns: list[str], pod_index: int | None, ensemble_dir: str) -> list[str]:
    """Expand ``--models`` (globs, bare ``POD_energy`` + ``--POD-index``, or classical names)."""
    out: list[str] = []
    for name in expand_models_for_relaxation(patterns, ensemble_dir):
        if name == "POD_energy" and pod_index is not None:
            name = expand_ensemble_model_name(name, argparse.Namespace(pod_index=pod_index))
        if is_classical_model(name):
            # +LJ_continuum variants share the fit (and parity) of their base model
            name = canonical_model_name(ensemble_model_name(name))
        elif not name.startswith("POD_energy_POD_index_"):
            raise SystemExit(
                f"Unsupported model {name!r}: expected POD_energy_POD_index_<i>_<hash> "
                "(or POD_energy together with --POD-index), or a classical potential "
                "(Tersoff, Kolmogorov_Crespi, DRIP, Tersoff+..., REBO+...)."
            )
        if name not in out:
            out.append(name)
    return out


def energies_per_atom(calc, atoms_list: list) -> np.ndarray:
    """Best-fit model energy per atom (eV/atom) for each structure."""
    calc.prepare_batch(atoms_list)
    e_tot, _ = calc.evaluate_batch()
    n_atoms = np.array([len(a) for a in atoms_list], dtype=float)
    return np.asarray(e_tot, dtype=float).ravel() / n_atoms


def plot_pod_energy_parity(
    *,
    e_dft_train: np.ndarray,
    e_pred_train: np.ndarray,
    e_dft_test: np.ndarray,
    e_pred_test: np.ndarray,
    model_label: str,
    out_path: Path,
    dpi: int = 180,
) -> None:
    """Scatter ``E_pred`` vs ``E_dft`` (eV/atom) for train and test."""
    mae_train = float(np.mean(np.abs(e_pred_train - e_dft_train)))
    mae_test = float(np.mean(np.abs(e_pred_test - e_dft_test)))
    label_train = f"train (MAE={1e3 * mae_train:.2f} meV/atom)"
    label_test = f"test (MAE={1e3 * mae_test:.2f} meV/atom)"

    fig, ax = plt.subplots(figsize=(6.5, 6.0))
    ax.scatter(
        e_dft_train, e_pred_train,
        s=28, alpha=0.75, color=_COLOR_TRAIN, edgecolors="none", zorder=2,
    )
    ax.scatter(
        e_dft_test, e_pred_test,
        s=28, alpha=0.75, color=_COLOR_TEST, edgecolors="none", zorder=3,
    )

    all_e = np.concatenate([e_dft_train, e_pred_train, e_dft_test, e_pred_test])
    lo = float(np.nanmin(all_e))
    hi = float(np.nanmax(all_e))
    pad = 0.02 * (hi - lo) if hi > lo else 0.01
    lims = np.array([lo - pad, hi + pad])
    ax.plot(lims, lims, "k-", linewidth=1.0, zorder=1)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect("equal", adjustable="box")

    ax.set_xlabel(r"$E_{\mathrm{dft}}$ (eV/atom)", **CSFONT)
    ax.set_ylabel(r"$E_{\mathrm{pred}}$ (eV/atom)", **CSFONT)
    ax.set_title(model_label, fontdict=CSFONT)
    ax.legend(
        handles=[
            mlines.Line2D(
                [], [], color=_COLOR_TRAIN, marker="o", linestyle="None",
                markersize=8, label=label_train,
            ),
            mlines.Line2D(
                [], [], color=_COLOR_TEST, marker="o", linestyle="None",
                markersize=8, label=label_test,
            ),
        ],
        fontsize=11,
    )
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _parse_args():
    p = argparse.ArgumentParser(
        description=(
            "Parity plot of best-fit POD / classical-potential energies vs DFT on the fitting "
            "train/test split (eV/atom)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    add_energy_models_arg(p, required=True)
    p.add_argument("--ensemble-dir", default=DEFAULT_ENSEMBLE_DIR)
    p.add_argument(
        "--POD-index",
        type=int,
        default=None,
        dest="pod_index",
        help="POD hyperparameter-search index used to expand a bare POD_energy.",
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
    models = resolve_pod_models(args.models, args.pod_index, args.ensemble_dir)
    if not models:
        raise SystemExit("No models resolved from --models.")
    print(f"Models: {models}", flush=True)

    data_cache: dict = {}

    def split_data(model_name: str):
        """Train/test structures and DFT energies per atom for ``model_name``."""
        key = (
            (model_name, default_supercells(model_name)) if is_classical_model(model_name)
            else ("POD_energy", 1)
        )
        if key not in data_cache:
            print(f"Loading rVV10 data + train/test split (TEST_SIZE={TEST_SIZE}) for "
                  f"{key[0]} …", flush=True)
            xtr, xte, _x, ytr, yte, _y = load_data_for_model(
                key[0], supercells=key[1], level_of_theory="rVV10",
            )
            a_tr, a_te = list(xtr["energy"]), list(xte["energy"])
            n_tr = np.array([len(a) for a in a_tr], dtype=float)
            n_te = np.array([len(a) for a in a_te], dtype=float)
            data_cache[key] = (
                a_tr, a_te,
                np.asarray(ytr["energy"], dtype=float).ravel() / n_tr,
                np.asarray(yte["energy"], dtype=float).ravel() / n_te,
            )
            print(f"  n_train={len(a_tr)}  n_test={len(a_te)}", flush=True)
        return data_cache[key]

    for model_name in models:
        print(f"\n--- Model: {model_name} ---", flush=True)
        atoms_train, atoms_test, e_dft_train, e_dft_test = split_data(model_name)
        calc, _set_params_fn, _load_name = build_uq_calculator(
            model_name, extra_kw=cli_hyperparams or None,
        )
        try:
            e_pred_train = energies_per_atom(calc, atoms_train)
            e_pred_test = energies_per_atom(calc, atoms_test)
        finally:
            calc.close()

        mae_train = float(np.mean(np.abs(e_pred_train - e_dft_train)))
        mae_test = float(np.mean(np.abs(e_pred_test - e_dft_test)))
        print(f"  MAE (eV/atom): train={mae_train:.6g}  test={mae_test:.6g}", flush=True)

        out_path = Path(args.figures_dir) / f"{_safe_filename(model_name)}_parity_train_test.png"
        plot_pod_energy_parity(
            e_dft_train=e_dft_train,
            e_pred_train=e_pred_train,
            e_dft_test=e_dft_test,
            e_pred_test=e_pred_test,
            model_label=model_name if is_classical_model(model_name) else "POD_energy",
            out_path=out_path,
            dpi=args.dpi,
        )
        print(f"  Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
