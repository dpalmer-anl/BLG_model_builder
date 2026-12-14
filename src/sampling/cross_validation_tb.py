"""Grouped k-fold cross-validation for the ``MK`` / ``LETB*`` tight-binding hopping models.

Used by ``run_cv.py --family tb``.  The folds are the same as for
``ACSF_hoppings_sk``: GroupKFold over whole *configurations* of the training split
(stacking x |strain| groups plus ``disorder``, see
:func:`blg_model_builder.sampling.cross_validation.hopping_group_labels`), so every
fold keeps all neighbour shells.  Each fold refits the model with
:func:`blg_model_builder.fitting.model_fit.fit_hopping_model` (bounded L-BFGS-B
warm-started from the best-fit parameters) and scores the held-out hopping RMSE.

The result pickle ``<out_dir>/<model>_cv.pkl`` has the same keys as the ACSF ones
(``fold_params``, ``fold_rmse``, ``rmse_mean``, ``rmse_se`` ...) with
``family="TB_hoppings"``.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
from sklearn.model_selection import GroupKFold

from blg_model_builder.data.loader import load_hopping_data
from blg_model_builder.fitting.model_fit import fit_hopping_model
from blg_model_builder.fitting.model_inputs import get_model_inputs
from blg_model_builder.models.registry import canonical_name

#: Default MK / LETB models of ``run_cv.py --family tb``.
TB_CV_MODELS = (
    "MK",
    "LETB_interlayer",
    "LETB_intralayer_NN_val_1",
    "LETB_intralayer_NN_val_2",
    "LETB_intralayer_NN_val_3",
    "LETB",
)

TB_FAMILY = "TB_hoppings"


def _hopping_type(model_name: str) -> str:
    """``load_hopping_data`` selection that holds the structures of *model_name*."""
    if model_name == "LETB_interlayer":
        return "interlayer"
    if model_name.startswith("LETB_intralayer"):
        return "intralayer"
    return "all"


def cv_tb_model(
    model_name: str,
    *,
    n_splits: int,
    seed: int,
    out_dir: Path,
    skip_existing: bool,
    fit_maxiter: int = 200,
) -> Dict[str, Any]:
    """Grouped k-fold CV of one ``MK`` / ``LETB*`` model; returns the saved payload."""
    # Imported here: cross_validation is a heavy module that also imports this one lazily.
    from blg_model_builder.sampling.cross_validation import (
        _hopping_rmse,
        _mean_se,
        _n_splits_for,
        _result_complete,
        _save_result,
        _training_indices,
        hopping_group_labels,
    )

    name = canonical_name(model_name)
    out_path = out_dir / f"{name}_cv.pkl"

    atoms = load_hopping_data(hopping_type=_hopping_type(name))["atoms"]
    train_idx = _training_indices(len(atoms), seed)
    groups = hopping_group_labels(atoms)[train_idx]
    n_fold = _n_splits_for(groups, n_splits)
    if skip_existing and _result_complete(out_path, n_fold):
        print(f"{name}: existing CV result, skipping", flush=True)
        with open(out_path, "rb") as fh:
            return pickle.load(fh)

    calc, x_tr_all, _, _, y_tr_all, _, _, _, params, bounds = get_model_inputs(
        name, data_split_seed=seed,
    )
    model = calc["hopping"]
    x_train: List[Any] = list(x_tr_all["hopping"])
    y_train: List[np.ndarray] = list(y_tr_all["hopping"])
    p0 = np.asarray(params["hopping"], dtype=float)
    b0 = np.asarray(bounds["hopping"], dtype=float)
    if len(x_train) != len(groups):
        raise RuntimeError(
            f"{name}: {len(x_train)} training blocks but {len(groups)} group labels"
        )
    print(
        f"{name}: {len(x_train)} training configs, {np.unique(groups).size} groups, "
        f"{n_fold}-fold, n_params={p0.size}",
        flush=True,
    )

    fold_params: List[np.ndarray] = []
    fold_rmse: List[float] = []
    fold_n_test: List[int] = []
    fold_test_groups: List[List[str]] = []
    splitter = GroupKFold(n_splits=n_fold)
    for fold, (tr, te) in enumerate(splitter.split(np.zeros(len(x_train)), groups=groups)):
        x_tr = [x_train[i] for i in tr]
        y_tr = [y_train[i] for i in tr]
        p_fold, _ = fit_hopping_model(
            model, x_tr, y_tr, p0, b0, maxiter=int(fit_maxiter), label=f"{name} fold {fold + 1}",
        )
        preds = [np.asarray(model(x_train[i], p_fold), dtype=float) for i in te]
        rmse = _hopping_rmse([y_train[i] for i in te], preds)
        fold_params.append(np.asarray(p_fold, dtype=np.float64))
        fold_rmse.append(rmse)
        fold_n_test.append(int(len(te)))
        fold_test_groups.append(sorted(set(str(g) for g in groups[te])))
        print(
            f"  fold {fold + 1}/{n_fold}  RMSE={rmse:.6g}  n_test={len(te)}  "
            f"held_out={fold_test_groups[-1]}",
            flush=True,
        )

    mean, se = _mean_se(fold_rmse)
    payload = {
        "model_name": name,
        "family": TB_FAMILY,
        "n_params": int(p0.size),
        "n_splits": n_fold,
        "n_train": int(len(x_train)),
        "grouping": "config_stacking_abs_strain_v1",
        "groups": [str(g) for g in groups],
        "fold_params": fold_params,
        "fold_rmse": fold_rmse,
        "fold_n_test": fold_n_test,
        "fold_test_groups": fold_test_groups,
        "rmse_mean": mean,
        "rmse_se": se,
        "rmse_units": "hopping",
        "fit_maxiter": int(fit_maxiter),
    }
    print(f"  CV RMSE = {mean:.6g} ± {se:.6g} (SE)  n_params={p0.size}", flush=True)
    _save_result(out_path, payload)
    return payload


def run_tb_cv(
    models: Sequence[str],
    *,
    n_splits: int,
    seed: int,
    out_dir: Path,
    skip_existing: bool,
    fit_maxiter: int,
) -> List[Dict[str, Any]]:
    """Run :func:`cv_tb_model` for each model, then write the summary CSV and plot."""
    from blg_model_builder.sampling.cross_validation import (
        plot_rmse_vs_complexity,
        write_summary_csv,
    )

    records = [
        cv_tb_model(
            m, n_splits=n_splits, seed=seed, out_dir=out_dir,
            skip_existing=skip_existing, fit_maxiter=fit_maxiter,
        )
        for m in models
    ]
    records = [r for r in records if np.isfinite(r.get("rmse_mean", np.nan))]
    plot_rmse_vs_complexity(
        records,
        out_dir / "TB_hoppings_cv_rmse_vs_complexity.png",
        ylabel="CV hopping RMSE",
        title="MK / LETB grouped CV",
    )
    write_summary_csv(records, out_dir / "TB_hoppings_cv_summary.csv")
    return records
