#!/usr/bin/env python3
"""
Generate SubSamp ensembles for every ACSF_hoppings_sk* model that already has
MCMC pickles under ``ensembles/``.

Loads ``get_MCMC_inputs`` once per model, then refits at each sampling fraction
``p`` (default 0.1 … 0.9).  Skips ``*_SubSamp_ensemble_p_*.pkl`` that already
exist unless ``--force``.

Run from ``uncertainty_quantification/``::

    python batch_subsamp_acsf_sk.py
    python batch_subsamp_acsf_sk.py --nsamples 30 --p-values 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9
"""
from __future__ import annotations

import argparse
import glob
import os
import pickle
import re
import sys
import time
from typing import List, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
os.chdir(HERE)

from blg_model_builder.EMCEE_generate_ensemble import (  # noqa: E402
    evaluate_ensemble,
    slice_ypred_test_from_full,
)
from blg_model_builder.get_MCMC_inputs import get_MCMC_inputs  # noqa: E402
from blg_model_builder.SubSamp_generate_ensemble import (  # noqa: E402
    _resolve_fit_kind,
    get_subsamp_ensemble,
)

_RE_ACSF_SK = re.compile(r"^ACSF_hoppings_sk_M_\d+_W_\d+$")
_RE_MCMC_T = re.compile(r"_ensemble_T_[\d.]+(?:e[+-]?\d+)?\.pkl$", re.I)
DEFAULT_P = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def discover_acsf_sk_models(ensemble_dir: str) -> List[str]:
    """Folder names under *ensemble_dir* that have at least one MCMC T pickle."""
    out: List[str] = []
    for path in sorted(glob.glob(os.path.join(ensemble_dir, "ACSF_hoppings_sk*"))):
        if not os.path.isdir(path):
            continue
        name = os.path.basename(path)
        if not _RE_ACSF_SK.match(name):
            continue
        mcmc = [
            f for f in os.listdir(path)
            if _RE_MCMC_T.search(f) and f.startswith(name)
        ]
        if mcmc:
            out.append(name)
    return out


def _mw_from_name(model_name: str) -> Tuple[int, int]:
    m = re.search(r"M_(\d+)_W_(\d+)", model_name)
    if not m:
        raise ValueError(f"cannot parse M/W from {model_name!r}")
    return int(m.group(1)), int(m.group(2))


def _subsamp_path(ensemble_dir: str, model_name: str, p: float) -> str:
    return os.path.join(
        ensemble_dir,
        model_name,
        f"{model_name}_SubSamp_ensemble_p_{p}.pkl",
    )


def generate_for_model(
    model_name: str,
    p_values: List[float],
    *,
    nsamples: int,
    seed: int,
    ridge_acsf: float,
    ensemble_dir: str,
    force: bool,
) -> None:
    pending = [
        float(p) for p in p_values
        if force or not os.path.isfile(_subsamp_path(ensemble_dir, model_name, float(p)))
    ]
    if not pending:
        print(f"[skip] {model_name}: all SubSamp pickles present", flush=True)
        return

    M, W = _mw_from_name(model_name)
    print(
        f"[load] {model_name} (M={M}, W={W}); pending p={pending}",
        flush=True,
    )
    t0 = time.perf_counter()
    calc, xdata_train, xdata_test, xdata, ydata_train, ydata_test, ydata, ypred_bestfit, params, bounds = get_MCMC_inputs(
        model_name,
        supercells=1,
        M=M,
        W=W,
    )
    print(f"  inputs loaded in {time.perf_counter() - t0:.1f}s", flush=True)
    fit_kind = _resolve_fit_kind(model_name, calc)
    if fit_kind != "acsf_hoppings":
        print(f"  skip: unexpected fit_kind={fit_kind!r}", flush=True)
        return

    os.makedirs(os.path.join(ensemble_dir, model_name), exist_ok=True)
    for p in pending:
        rng = np.random.default_rng(int(seed) + int(round(1000 * p)))
        print(f"  SubSamp p={p:g} n={nsamples} …", flush=True)
        t1 = time.perf_counter()
        ensemble_samples = get_subsamp_ensemble(
            fit_kind=fit_kind,
            xtrain=xdata_train,
            ytrain=ydata_train,
            calc=calc,
            params=params,
            bounds=bounds,
            p_subset=float(p),
            nsamples=int(nsamples),
            rng=rng,
            pod_hyperparams_str=None,
            lammps_exec=None,
            tetb_pod_kw=None,
            ridge_acsf=float(ridge_acsf),
        )
        ypred_samples, _ = evaluate_ensemble(ensemble_samples, xdata, ydata, calc)
        ens_keys = list(ensemble_samples.keys())
        ypred_samples_test = slice_ypred_test_from_full(
            ypred_samples, xdata, xdata_test, ens_keys,
        )
        if ypred_samples_test is None:
            ypred_samples_test, _ = evaluate_ensemble(
                ensemble_samples, xdata_test, ydata_test, calc,
            )
        out = _subsamp_path(ensemble_dir, model_name, float(p))
        payload = {
            "ensemble": ensemble_samples,
            "ypred_samples": ypred_samples,
            "ypred_samples_test": ypred_samples_test,
            "ydata": ydata,
            "ydata_test": ydata_test,
            "xdata": xdata,
            "xdata_test": xdata_test,
            "model_name": model_name,
            "p_subset": float(p),
            "nsamples": int(nsamples),
            "fit_kind": fit_kind,
            "ypred_bestfit": ypred_bestfit,
        }
        if os.path.exists(out):
            os.remove(out)
        with open(out, "wb") as f:
            pickle.dump(payload, f)
        print(f"  wrote {out} ({time.perf_counter() - t1:.1f}s)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ensemble-dir", type=str, default="ensembles")
    p.add_argument(
        "--p-values",
        type=float,
        nargs="+",
        default=DEFAULT_P,
        help=f"Sampling fractions (default: {DEFAULT_P}).",
    )
    p.add_argument("--nsamples", type=int, default=30)
    p.add_argument("--seed", type=int, default=135726)
    p.add_argument("--ridge-acsf", type=float, default=0.1)
    p.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Optional subset of ACSF_hoppings_sk_* folder names (default: all with MCMC).",
    )
    p.add_argument("--force", action="store_true", help="Overwrite existing SubSamp pickles.")
    args = p.parse_args()

    models = args.models or discover_acsf_sk_models(args.ensemble_dir)
    if not models:
        raise SystemExit(f"No ACSF_hoppings_sk MCMC ensembles under {args.ensemble_dir!r}")
    print(f"Models: {len(models)}; p={args.p_values}; nsamples={args.nsamples}", flush=True)

    for i, model_name in enumerate(models, 1):
        print(f"\n=== [{i}/{len(models)}] {model_name} ===", flush=True)
        generate_for_model(
            model_name,
            list(args.p_values),
            nsamples=args.nsamples,
            seed=args.seed,
            ridge_acsf=args.ridge_acsf,
            ensemble_dir=args.ensemble_dir,
            force=args.force,
        )
    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
