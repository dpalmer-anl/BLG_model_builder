"""Model-selection criteria (BIC, AIC, RMSE) from MCMC ensembles.

The criteria are evaluated at the MCMC temperature weight ``T_weight`` that
minimises the miscalibration area, read from the calibration ``.npz`` written
by :mod:`blg_model_builder.analysis.calibration` (run
``plot_calibration_metrics.py --calculate`` first).  The ensemble pickle
nearest to that temperature supplies per-member predictions ``f_s`` on the
validation/test split (``ypred_samples_test`` / ``ydata_test``).  With

* ``C_s = sum_i (y_i - f_s(x_i))^2`` the residual cost of member ``s``
  (total energies or hoppings, unweighted -- the MCMC cost),
* ``C_min = min_s C_s`` the cost of the maximum-likelihood member,
* ``N`` validation observations, ``k`` MCMC parameters and
  ``T = T_weight * T0_ref`` (``T0_ref`` from the ``.npz`` metadata),

the normalised MCMC likelihood gives::

    ln L = -(N/2) ln(pi T) - C_min / T
    BIC  = k ln(N) - 2 ln L
    AIC  = 2k + 2 C_min / T
    RMSE = sqrt(C_min / N)

Example
-------
::

    from blg_model_builder.analysis.model_selection import criteria_at_min_miscalibration

    stats = criteria_at_min_miscalibration(
        "calibration_metrics/calibration_ACSF_hoppings_sk_M_10_W_0_mcmc_hopping.npz",
        "ACSF_hoppings_sk_M_10_W_0",
        target="hopping",
    )
    print(stats["k"], stats["bic"], stats["aic"], stats["rmse"])
"""
from __future__ import annotations

import os
import sys
from typing import Any, Dict, Optional, Tuple

import numpy as np

from blg_model_builder.analysis.calibration import (
    ensemble_predictions_to_matrix,
    flatten_reference_hoppings,
    load_calibration_metrics,
    metric_at_min_miscalibration,
)
from blg_model_builder.analysis.ensemble_io import discover_mcmc_files, load_ensemble_pickle

CRITERIA: Tuple[str, ...] = ("bic", "aic", "rmse")


def ln_normalized_likelihood_from_cost(C_hat: float, *, n: int, T: float) -> float:
    """``ln L = -(n/2) ln(pi T) - C_hat / T`` (NaN for invalid input)."""
    if n < 1 or not np.isfinite(C_hat) or C_hat < 0.0 or not (np.isfinite(T) and T > 0.0):
        return float("nan")
    return float(-0.5 * float(n) * np.log(np.pi * T) - C_hat / T)


def bic_from_cost(C_min: float, *, n: int, k: int, T: float) -> float:
    """``BIC = k ln(n) - 2 ln L`` with the normalised likelihood above."""
    if n < 2 or k < 1:
        return float("nan")
    lnL = ln_normalized_likelihood_from_cost(C_min, n=n, T=T)
    if not np.isfinite(lnL):
        return float("nan")
    return float(k * np.log(float(n)) - 2.0 * lnL)


def aic_from_cost(C_min: float, *, k: int, T: float) -> float:
    """``AIC = 2k + 2 C_min / T`` (likelihood ``exp(-C_min / T)``)."""
    if k < 1 or not np.isfinite(C_min) or C_min < 0.0 or not (np.isfinite(T) and T > 0.0):
        return float("nan")
    return float(2.0 * k + 2.0 * C_min / T)


def rmse_from_cost(C_min: float, *, n: int) -> float:
    """``RMSE = sqrt(C_min / n)``."""
    if n < 1 or not np.isfinite(C_min) or C_min < 0.0:
        return float("nan")
    return float(np.sqrt(C_min / float(n)))


def n_params_from_ensemble(ensemble: Any) -> int:
    """Number of sampled parameters ``k`` of an MCMC ``ensemble`` dict
    (``{name: (n_members, n_params_name)}``)."""
    if not isinstance(ensemble, dict):
        return 0
    k = 0
    for val in ensemble.values():
        arr = np.asarray(val)
        if arr.ndim >= 2:
            k += int(arr.shape[-1])
        elif arr.ndim == 1:
            k += int(arr.size)
    return k


def _test_costs_and_n(d: Dict[str, Any], target: str) -> Tuple[np.ndarray, int]:
    """Per-member cost ``C_s`` and observation count ``N`` on the test split."""
    ypred, ydata = d.get("ypred_samples_test"), d.get("ydata_test")
    key = "energy" if target == "energy" else "hopping"
    if not (isinstance(ypred, dict) and key in ypred and isinstance(ydata, dict) and key in ydata):
        return np.empty(0, dtype=float), 0
    if key == "hopping":
        y = flatten_reference_hoppings(ydata[key])
    else:
        y = np.asarray(ydata[key], dtype=float).ravel()
    n = int(y.size)
    Y = ensemble_predictions_to_matrix(ypred[key])
    if Y.ndim != 2 or Y.shape[0] == 0 or Y.shape[1] == 0 or n == 0:
        return np.empty(0, dtype=float), n
    L = min(n, Y.shape[1])
    return np.sum((Y[:, :L] - y[None, :L]) ** 2, axis=1), n


def criteria_for_mcmc_pickle(
    d: Dict[str, Any],
    *,
    T_weight: float,
    target: str,
    T0_ref: float = 1.0,
) -> Dict[str, float]:
    """BIC, AIC and RMSE of one loaded MCMC ensemble pickle ``d`` at ``T_weight``.

    Returns a dict with ``bic``, ``aic``, ``rmse``, ``C_min``, ``lnL``, ``n``,
    ``k``, ``T`` and ``T_weight`` (NaN where unavailable).
    """
    T0 = float(T0_ref) if np.isfinite(T0_ref) and T0_ref > 0.0 else 1.0
    T = float(T_weight) * T0
    out = {key: float("nan") for key in (*CRITERIA, "C_min", "lnL", "n", "k", "T")}
    out["T_weight"] = float(T_weight)
    costs, n = _test_costs_and_n(d, target)
    if costs.size == 0 or not np.any(np.isfinite(costs)):
        return out
    k = n_params_from_ensemble(d.get("ensemble"))
    C_min = float(np.nanmin(costs))
    out.update(
        bic=bic_from_cost(C_min, n=n, k=k, T=T),
        aic=aic_from_cost(C_min, k=k, T=T),
        rmse=rmse_from_cost(C_min, n=n),
        C_min=C_min,
        lnL=ln_normalized_likelihood_from_cost(C_min, n=n, T=T),
        n=float(n),
        k=float(k),
        T=T,
    )
    return out


def _load_nearest_pickle_with_predictions(
    model_name: str,
    T_weight: float,
    ensemble_dir: str,
) -> Optional[Dict[str, Any]]:
    """Load the MCMC pickle nearest ``T_weight`` that stores ensemble predictions."""
    ranked = sorted(discover_mcmc_files(model_name, ensemble_dir), key=lambda tp: abs(tp[0] - T_weight))
    for _, path in ranked:
        try:
            d = load_ensemble_pickle(path)
        except Exception:
            continue
        if any(isinstance(d.get(k), dict) and d[k] for k in ("ypred_samples_test", "ypred_samples")):
            return d
    return None


def criteria_at_min_miscalibration(
    metrics_path: str,
    model_name: str,
    *,
    target: str,
    ensemble_dir: str = "ensembles",
) -> Dict[str, float]:
    """BIC, AIC and RMSE at the temperature minimising the miscalibration area.

    ``metrics_path`` is the model's MCMC calibration ``.npz``.  The result of
    :func:`criteria_for_mcmc_pickle` is extended by ``control_value`` (the
    selected ``T_weight``) and ``miscalibration_area``.
    """
    T_weight, miscal, _, _ = metric_at_min_miscalibration(metrics_path, "nll")
    T0_ref = float(load_calibration_metrics(metrics_path)["meta"].get("T0_ref", 1.0))

    d = None
    if np.isfinite(T_weight):
        d = _load_nearest_pickle_with_predictions(model_name, T_weight, ensemble_dir)
        if d is None:
            print(
                f"  Warning: no MCMC pickle with predictions for {model_name!r} "
                f"under {os.path.join(ensemble_dir, model_name)!r}",
                file=sys.stderr,
                flush=True,
            )
    stats = criteria_for_mcmc_pickle(d or {}, T_weight=T_weight, target=target, T0_ref=T0_ref)
    stats["control_value"] = T_weight
    stats["miscalibration_area"] = miscal
    return stats
