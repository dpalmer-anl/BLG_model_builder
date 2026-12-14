"""
``fit_model`` CLI: fit one or more models and cache their best-fit parameters.

This runs only the *fitting* stage of the workflow — it calls
:func:`blg_model_builder.fitting.model_inputs.get_model_inputs`, which fits each model
to the training data and writes the best-fit cache under ``best_fit_params/``
(the same cache later reused by MCMC / SubSamp ensembles).  No sampling is done.

Any model-specific hyperparameter can be supplied on the command line via a
dedicated flag or the generic ``--set KEY=VALUE`` / bare ``--KEY VALUE`` syntax
(see :mod:`blg_model_builder.cli.hyperparams`).

Examples
--------
    python fit_model.py --models POD_energy --two_body_radial 2 --three_body_angular 4
    python fit_model.py --models POD_energy --POD-index 9
    python fit_model.py --models ACSF_hoppings_sk -M 10 -W 6 --acsf_r_cut 7.0
    python fit_model.py --models MK LETB LETB_interlayer LETB_intralayer_NN_val_2
    python fit_model.py --models LETB_intralayer --nn-val 3       # = LETB_intralayer_NN_val_3
    python fit_model.py --models REBO+Kolmogorov_Crespi REBO+DRIP Tersoff+DRIP --fit-maxiter 100
    python fit_model.py --models REBO+DRIP --continue-fit      # resume an interrupted fit

The tight-binding hopping models ``MK`` (3 parameters), ``LETB_interlayer`` (10),
``LETB_intralayer_NN_val_<1|2|3>`` (2 / 4 / 4) and ``LETB`` (20, combined) are fitted by
bounded L-BFGS-B to the DFT hoppings, starting from ``data/initial_params/``.

Classical models (``Tersoff``, ``Kolmogorov_Crespi``, ``DRIP``,
``Tersoff+Kolmogorov_Crespi``, ``Tersoff+DRIP``, ``REBO+Kolmogorov_Crespi``,
``REBO+DRIP``) are fitted by L-BFGS-B to the energies; ``+LJ_continuum`` names fit
their base model (the substrate has no parameters).
"""
from __future__ import annotations

import argparse
import traceback
from typing import Any, Dict, List

import numpy as np

from blg_model_builder.cli.hyperparams import add_hyperparam_args
from blg_model_builder.cli.model_names import (
    collect_workflow_hyperparams,
    expand_ensemble_model_name,
)
from blg_model_builder.fitting.model_inputs import get_model_inputs


def _ravel(y: Any) -> np.ndarray:
    if isinstance(y, list):
        parts = [np.asarray(b, dtype=float).ravel() for b in y]
        return np.concatenate(parts) if parts else np.array([], dtype=float)
    arr = np.asarray(y)
    if arr.dtype == object:
        parts = [np.asarray(b, dtype=float).ravel() for b in arr.ravel()]
        return np.concatenate(parts) if parts else np.array([], dtype=float)
    return arr.ravel().astype(float)


def _mae(y_true: Any, y_pred: Any) -> float:
    a = _ravel(y_true)
    b = _ravel(y_pred)
    if a.size != b.size:
        raise ValueError(
            f"MAE length mismatch: y_true has {a.size} values, y_pred has {b.size}."
        )
    if a.size == 0:
        return float("nan")
    return float(np.mean(np.abs(a - b)))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit model(s) and cache best-fit parameters (no sampling).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "-m", "--models", "--model", "--model_name",
        nargs="+",
        required=True,
        dest="models",
        help=(
            "One or more model names — exact ``ensembles/<name>/`` folder names "
            "or bare base names with ``-M`` / ``-W`` (or ``--POD-index``)."
        ),
    )
    parser.add_argument("-M", "--M", type=int, default=10)
    parser.add_argument("-W", "--W", type=int, default=6)
    parser.add_argument("--supercells", type=int, default=None,
                        help="Supercell multiplier for the training structures "
                             "(default: 1; 2 for Tersoff+Kolmogorov_Crespi / Tersoff+DRIP).")
    parser.add_argument("--refit", action="store_true",
                        help="Classical models: ignore cached / shipped parameters and refit.")
    parser.add_argument("--continue-fit", action="store_true", dest="continue_fit",
                        help="Classical models: continue the fit from the cached parameters "
                             "or the last checkpoint.")
    parser.add_argument("--fit-maxiter", type=int, default=None, dest="fit_maxiter",
                        help="Classical models: maximum L-BFGS-B iterations (default: 100).")
    parser.add_argument("--level-of-theory", type=str, default="rVV10",
                        dest="level_of_theory")
    parser.add_argument("--POD-index", type=int, default=None, dest="pod_index",
                        help="Select a POD descriptor by row index in pod_hyperparam_search.csv.")
    add_hyperparam_args(parser)
    args, unknown = parser.parse_known_args()
    cli_hyperparams = collect_workflow_hyperparams(args, unknown)
    if cli_hyperparams:
        print(f"[fit] CLI hyperparameters: {cli_hyperparams}", flush=True)

    failures: List[str] = []
    for raw_name in args.models:
        kw: Dict[str, Any] = {"M": args.M, "W": args.W}
        if args.pod_index is not None:
            from blg_model_builder.fitting.pod_selection import pod_hyperparams_for_index

            pod_hp, pod_cutoff, pod_hash = pod_hyperparams_for_index(int(args.pod_index))
            kw["pod_hyperparams"] = pod_hp
            kw["pod_cutoff"] = pod_cutoff
            kw["pod_hash"] = pod_hash
        kw["level_of_theory"] = args.level_of_theory
        if args.refit:
            kw["refit"] = True
        if args.continue_fit:
            kw["continue_fit"] = True
        if args.fit_maxiter is not None:
            kw["fit_maxiter"] = args.fit_maxiter
        kw.update(cli_hyperparams)

        model_name = expand_ensemble_model_name(raw_name, args, kw)
        print(f"\n=== Fitting {model_name} (supercells={args.supercells or 'default'}) ===", flush=True)
        try:
            out = get_model_inputs(model_name, supercells=args.supercells, **kw)
            calc, _xtr, _xte, _x, ytrain, _yte, _y, ypred_bestfit, params, _bounds = out
            n_params = sum(len(params[k]) for k in calc)
            print(f"  fitted: n_params={n_params}", flush=True)
            for key in calc:
                if key in ypred_bestfit and key in ytrain:
                    print(f"  {key} best-fit MAE = {_mae(ytrain[key], ypred_bestfit[key]):.6g}",
                          flush=True)
        except Exception as exc:  # noqa: BLE001 — report per-model and continue
            failures.append(raw_name)
            print(f"  FAILED: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()

    if failures:
        raise SystemExit(f"Fitting failed for: {failures}")
    print("\nAll requested models fitted.", flush=True)


if __name__ == "__main__":
    main()
