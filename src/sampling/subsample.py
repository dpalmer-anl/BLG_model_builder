"""
Subsample ("SubSamp") ensembles: refit the model on random subsets of the training set.

Data and calculators are loaded once via
:func:`blg_model_builder.fitting.model_inputs.get_model_inputs` (same model names as
MCMC).  For every requested sampling fraction ``p`` each ensemble member is
refit on a random fraction ``p`` of the training configurations:

* ``ACSF_hoppings_sk``: ridge least squares
  (:func:`blg_model_builder.fitting.model_fit.fit_acsf_linear_hopping`);
* ``MK``, ``LETB``, ``LETB_interlayer``, ``LETB_intralayer_NN_val_<n>``: bounded
  least squares (:func:`blg_model_builder.fitting.model_fit.fit_hopping_model`),
  warm-started from the best fit;
* ``POD_energy``: LAMMPS ``fitpod`` (:func:`blg_model_builder.fitting.model_fit.fit_pod`)
  with the same POD descriptor as the best fit;
* classical potentials (Tersoff, KC, DRIP, REBO and hybrids): L-BFGS-B refit
  (:func:`blg_model_builder.fitting.model_fit.fit_lammps_potential`) on the subset,
  warm-started from the best fit (``--fit-maxiter`` iterations, default 30).

Each fraction is saved as
``ensembles/<model_name>/<model_name>_SubSamp_ensemble_p_<p>.pkl`` (relative to
the current directory) with the same payload as
:mod:`blg_model_builder.sampling.mcmc`, including test-set
predictions.  Fractions whose pickle already exists are skipped unless
``--force`` is given.

Examples
--------
    python run_subsample.py -m ACSF_hoppings_sk -M 10 -W 6 -p 0.5
    python run_subsample.py -m ACSF_hoppings_sk_M_10_W_6 --p-values 0.1 0.3 0.5 0.7 0.9
    python run_subsample.py -m MK --p-values 0.3 0.6
    python run_subsample.py -m LETB_intralayer --nn-val 2 -p 0.5
    python run_subsample.py -m POD_energy --POD-index 9 --p-values 0.2 0.5 0.8
    python run_subsample.py -m REBO+Kolmogorov_Crespi --p-values 0.5 --fit-maxiter 30
"""

from __future__ import annotations

import argparse
import os
import pickle
from typing import Any, Dict, List, Optional

import numpy as np
from tqdm import tqdm

from blg_model_builder.cli.hyperparams import add_hyperparam_args
from blg_model_builder.cli.model_names import (
    add_model_name_arg,
    collect_workflow_hyperparams,
    expand_ensemble_model_name,
)
from blg_model_builder.sampling.mcmc import evaluate_ensemble, slice_ypred_test_from_full
from blg_model_builder.fitting.model_inputs import (
    _resolve_pod_descriptor_hyperparams,
    get_model_inputs,
    make_batch_evaluator,
)
from blg_model_builder.fitting.model_fit import (
    fit_acsf_linear_hopping,
    fit_hopping_model,
    fit_lammps_potential,
    fit_pod,
)
from blg_model_builder.models.baseline_models import build_calculator, is_classical_model
from blg_model_builder.models.registry import is_hopping_model
from blg_model_builder.models.potentials import default_lammps_exec, pod_hyperparams_to_str

# Keys of the POD fit settings forwarded to ``fit_pod`` when refitting.
_POD_FIT_KEYS = ("regularization", "weight_energy", "weight_force")


def _train_n_configs(ytrain: Dict[str, Any], calc: Dict[str, Any]) -> int:
    """Number of training structures (prefer ``energy`` list length if present)."""
    if "energy" in calc and "energy" in ytrain:
        ye = ytrain["energy"]
        if isinstance(ye, list):
            return len(ye)
        return int(np.asarray(ye).shape[0])
    key = next(iter(calc))
    yk = ytrain[key]
    if isinstance(yk, list):
        return len(yk)
    return int(np.asarray(yk).shape[0])


def _subset_indices(n: int, p_subset: float, rng: np.random.Generator) -> np.ndarray:
    n_select = int(round(n * float(p_subset)))
    n_select = max(1, min(n, n_select))
    return rng.choice(np.arange(n, dtype=int), size=n_select, replace=False)


def _resolve_fit_kind(model_name: str) -> str:
    if model_name.startswith("POD_energy"):
        return "pod_energy"
    if model_name.startswith("ACSF_hoppings_sk"):
        return "acsf_hoppings"
    if is_classical_model(model_name):
        return "classical_energy"
    if is_hopping_model(model_name):
        return "tb_hoppings"  # MK / LETB*
    raise ValueError(
        "SubSamp supports POD_energy, ACSF_hoppings_sk, MK, LETB*, and the classical "
        f"potentials, got {model_name!r}"
    )


def get_subsamp_ensemble(
    *,
    fit_kind: str,
    xtrain: Dict[str, Any],
    ytrain: Dict[str, Any],
    calc: Dict[str, Any],
    p_subset: float,
    nsamples: int,
    rng: np.random.Generator,
    pod_hyperparams_str: Optional[str] = None,
    pod_fit_kw: Optional[Dict[str, float]] = None,
    lammps_exec: Optional[str] = None,
    ridge_acsf: float = 0.1,
    base_model: Optional[str] = None,
    params0: Optional[np.ndarray] = None,
    bounds0: Optional[np.ndarray] = None,
    fit_maxiter: int = 30,
) -> Dict[str, np.ndarray]:
    """Return dict of stacked parameter samples (one row per subsample refit).

    Parameters
    ----------
    fit_kind : {"acsf_hoppings", "tb_hoppings", "pod_energy", "classical_energy"}
        Refit procedure (see :func:`_resolve_fit_kind`).
    xtrain, ytrain, calc
        Training data and calculators from ``get_model_inputs``.
    p_subset : float
        Fraction of training configurations used for each refit.
    nsamples : int
        Number of ensemble members.
    rng : numpy.random.Generator
        Source of the random subsets.
    pod_hyperparams_str : str, optional
        POD descriptor parameter file contents (required for ``pod_energy``).
    pod_fit_kw : dict, optional
        Extra ``fit_pod`` keyword arguments (regularization / weights).
    lammps_exec : str, optional
        LAMMPS executable for ``fit_pod`` (default: :func:`default_lammps_exec`).
    ridge_acsf : float
        Ridge parameter for ``fit_acsf_linear_hopping``.
    base_model, params0, bounds0, fit_maxiter
        Model name, best-fit flat parameters / bounds (warm start) and L-BFGS-B
        iterations per refit.  Classical potentials use ``params0["energy"]``; the
        ``tb_hoppings`` models (``MK`` / ``LETB*``) use ``params0["hopping"]``.
    """
    n_cfg = _train_n_configs(ytrain, calc)
    blocks: Dict[str, List[np.ndarray]] = {k: [] for k in calc}
    if fit_kind == "pod_energy" and pod_hyperparams_str is None:
        raise ValueError("pod_hyperparams_str is required for POD_energy")
    lmp = lammps_exec or default_lammps_exec()

    for _ in tqdm(range(nsamples), desc=f"SubSamp refits (p={p_subset:g})"):
        idx = _subset_indices(n_cfg, p_subset, rng)

        if fit_kind == "pod_energy":
            atoms_sub = [xtrain["energy"][int(i)] for i in idx]
            pod_p = fit_pod(pod_hyperparams_str, atoms_sub, lammps_exec=lmp, **(pod_fit_kw or {}))
            blocks["energy"].append(np.asarray(pod_p, dtype=np.float64).reshape(-1))

        elif fit_kind == "classical_energy":
            atoms_sub = [xtrain["energy"][int(i)] for i in idx]
            y_sub = np.asarray(ytrain["energy"], dtype=float)[idx]
            sub_calc = build_calculator(base_model, params0)
            evaluator = make_batch_evaluator(sub_calc, atoms_sub)
            p_fit, _, _, _ = fit_lammps_potential(
                evaluator, atoms_sub, y_sub, params0, bounds0, per_atom_shift=True,
                maxiter=fit_maxiter, label=f"{base_model} subsample",
            )
            sub_calc.close()
            blocks["energy"].append(np.asarray(p_fit, dtype=np.float64).reshape(-1))

        elif fit_kind == "acsf_hoppings":
            x_sub = [xtrain["hopping"][int(i)] for i in idx]
            y_sub = [ytrain["hopping"][int(i)] for i in idx]
            w, _ = fit_acsf_linear_hopping(x_sub, y_sub, ridge=ridge_acsf)
            blocks["hopping"].append(np.asarray(w, dtype=np.float64).reshape(-1))

        elif fit_kind == "tb_hoppings":
            x_sub = [xtrain["hopping"][int(i)] for i in idx]
            y_sub = [ytrain["hopping"][int(i)] for i in idx]
            p_fit, _ = fit_hopping_model(
                calc["hopping"], x_sub, y_sub, params0, bounds0,
                maxiter=fit_maxiter, label=f"{base_model} subsample",
            )
            blocks["hopping"].append(np.asarray(p_fit, dtype=np.float64).reshape(-1))

        else:
            raise ValueError(f"Unknown SubSamp fit_kind {fit_kind!r}")

    return {k: np.vstack(blocks[k]) for k in calc}


def subsamp_path(model_name: str, p_subset: float) -> str:
    """Output pickle path for one sampling fraction."""
    return os.path.join(
        "ensembles", model_name, f"{model_name}_SubSamp_ensemble_p_{float(p_subset)}.pkl",
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Subsample-training ensembles (SubSamp tag).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    add_model_name_arg(parser)
    p_group = parser.add_mutually_exclusive_group()
    p_group.add_argument(
        "-p", "--p_subset", type=float, default=None,
        help="Single sampling fraction (default: 0.5 when --p-values is not given).",
    )
    p_group.add_argument(
        "--p-values", type=float, nargs="+", default=None, dest="p_values",
        help="One or more sampling fractions; model inputs are loaded once for all of them.",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Overwrite SubSamp pickles that already exist (default: skip them).",
    )
    parser.add_argument("-n", "--nsamples", type=int, default=30)
    parser.add_argument("-M", "--M", type=int, default=10)
    parser.add_argument("-W", "--W", type=int, default=6)
    parser.add_argument(
        "--POD-index", type=int, default=None, dest="pod_index",
        help=(
            "Select a POD potential by 0-based row index in pod_hyperparam_search.csv "
            "(same as for MCMC). Refits use that row's descriptor and fit settings."
        ),
    )
    parser.add_argument(
        "--seed", type=int, default=135726,
        help="Base RNG seed; fraction p uses seed + round(1000 * p).",
    )
    parser.add_argument(
        "--lammps-exec",
        type=str,
        default=None,
        help="LAMMPS executable for POD refits (default: $LAMMPS_EXEC or `lmp` on PATH).",
    )
    parser.add_argument(
        "--fit-maxiter", type=int, default=30, dest="fit_maxiter",
        help="Classical and MK / LETB models: L-BFGS-B iterations per subsample refit (default: 30).",
    )
    parser.add_argument(
        "--ridge-acsf",
        type=float,
        default=0.1,
        help="Ridge λ for fit_acsf_linear_hopping.",
    )
    add_hyperparam_args(parser)
    return parser


def main() -> None:
    parser = _build_arg_parser()
    args, unknown = parser.parse_known_args()
    cli_hyperparams = collect_workflow_hyperparams(args, unknown)
    if cli_hyperparams:
        print(f"[SubSamp] CLI hyperparameters: {cli_hyperparams}", flush=True)

    if args.p_values is not None:
        p_values = [float(p) for p in args.p_values]
    else:
        p_values = [float(args.p_subset) if args.p_subset is not None else 0.5]

    gkw: Dict[str, Any] = {"M": args.M, "W": args.W}
    pod_fit_kw: Dict[str, float] = {}
    if args.pod_index is not None:
        from blg_model_builder.fitting.pod_selection import (
            pod_hyperparams_from_row,
            pod_row_for_index,
        )

        row = pod_row_for_index(int(args.pod_index))
        gkw["pod_hyperparams"], gkw["pod_cutoff"], gkw["pod_hash"] = pod_hyperparams_from_row(row)
        pod_fit_kw = {k: float(row[k]) for k in _POD_FIT_KEYS if k in row.index}
    gkw.update(cli_hyperparams)
    pod_fit_kw.update({k: float(cli_hyperparams[k]) for k in _POD_FIT_KEYS if k in cli_hyperparams})

    model_name = expand_ensemble_model_name(args.model_name, args, gkw)
    fit_kind = _resolve_fit_kind(model_name)

    pending = [p for p in p_values if args.force or not os.path.isfile(subsamp_path(model_name, p))]
    for p in p_values:
        if p not in pending:
            print(f"[SubSamp] skip p={p:g}: {subsamp_path(model_name, p)} exists "
                  "(use --force to overwrite)", flush=True)
    if not pending:
        return

    print("[SubSamp] loading:", model_name, "| kwargs:", gkw, flush=True)
    calc, xdata_train, xdata_test, xdata, ydata_train, ydata_test, ydata, ypred_bestfit, \
        params_best, bounds_best = get_model_inputs(model_name, **gkw)

    pod_hyperparams_str = None
    if fit_kind == "pod_energy":
        pod_hp, pod_rcut = _resolve_pod_descriptor_hyperparams(gkw)
        pod_hyperparams_str = pod_hyperparams_to_str(pod_hp, pod_rcut, ["C"])

    os.makedirs(os.path.join("ensembles", model_name), exist_ok=True)
    for p in pending:
        rng = np.random.default_rng(int(args.seed) + int(round(1000 * p)))
        ensemble_samples = get_subsamp_ensemble(
            fit_kind=fit_kind,
            xtrain=xdata_train,
            ytrain=ydata_train,
            calc=calc,
            p_subset=p,
            nsamples=args.nsamples,
            rng=rng,
            pod_hyperparams_str=pod_hyperparams_str,
            pod_fit_kw=pod_fit_kw,
            lammps_exec=args.lammps_exec,
            ridge_acsf=float(args.ridge_acsf),
            base_model=model_name,
            params0=params_best.get("hopping" if fit_kind == "tb_hoppings" else "energy"),
            bounds0=bounds_best.get("hopping" if fit_kind == "tb_hoppings" else "energy"),
            fit_maxiter=int(args.fit_maxiter),
        )

        print(f"[SubSamp] p={p:g}: evaluating ensemble on full / test splits …", flush=True)
        ypred_samples, _ = evaluate_ensemble(ensemble_samples, xdata, ydata, calc)
        ypred_samples_test = slice_ypred_test_from_full(
            ypred_samples, xdata, xdata_test, list(ensemble_samples.keys()),
        )
        if ypred_samples_test is None:
            ypred_samples_test, _ = evaluate_ensemble(
                ensemble_samples, xdata_test, ydata_test, calc,
            )

        filename = subsamp_path(model_name, p)
        ensemble_dict = {
            "ensemble": ensemble_samples,
            "ypred_samples": ypred_samples,
            "ypred_samples_test": ypred_samples_test,
            "ydata": ydata,
            "ydata_test": ydata_test,
            "xdata": xdata,
            "xdata_test": xdata_test,
            "model_name": model_name,
            "p_subset": float(p),
            "nsamples": int(args.nsamples),
            "fit_kind": fit_kind,
            "ypred_bestfit": ypred_bestfit,
        }
        print("[SubSamp] saving:", filename, flush=True)
        if os.path.exists(filename):
            os.remove(filename)
        with open(filename, "wb") as f:
            pickle.dump(ensemble_dict, f)


if __name__ == "__main__":
    main()
