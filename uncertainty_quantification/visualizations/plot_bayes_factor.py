"""
Calibration metrics for MCMC and subsampling ensembles.

Computes (per control grid point: temperature *T* for MCMC, fraction *p* for SubSamp):

- ``model_partition_function`` — mean Boltzmann weight ``mean(exp(-SSE / (T * T0)))``
- ``crps`` — continuous ranked probability score (ensemble predictive)
- ``nll`` — mean Gaussian negative log-likelihood using ensemble mean / std
  (per-point ensemble std floored at ``SIGMA_REL_FLOOR × median(σ>0)``)
- ``likelihood`` — mean Gaussian likelihood
  ``(2πσ)^(-1/2) exp(-(y-μ)²/σ²)`` using the same floored ensemble std as NLL
- ``loo_log_predictive_likelihood`` — LOO-CV mean log predictive density
  ``(1/N) Σ_i log p(y_i | X, y_{-i})`` with Gaussian ``μ_i, σ_i`` from
  ensemble members reweighted by fit to ``y_{-i}``
- ``miscalibration_area`` — PIT-based QQ miscalibration (see ``miscalibration_area``; scaled ×4)
- ``standardized_miscalibration_area`` — standardized-residual QQ miscalibration (``[-3,3]`` quantiles)

Saves arrays to ``calibration_metrics/`` and can plot:

- Mean prediction ± ensemble std vs reference (parity-style; **energy** is
  total energy divided by **each** configuration's atom count from
  ``xdata['energy']``, same convention as PES parity; no shift to minimum
  reference energy)
- Ensemble std vs per-point absolute error
- PIT QQ plot (``empirical quantiles`` on *x*, ``predictive quantiles`` on *y*;
  used for ``miscalibration_area``) and a separate standardized-residual QQ plot
  (per-point ``(y - μ_i) / σ_i``; excludes near-zero ``σ_i``; not used for
  miscalibration)
- Standardized residual histograms: pooled predictive
  ``(y_pred^{(s)}_i - μ_i) / σ_i`` vs empirical ``(y_i - μ_i) / σ_i``
  (density-normalized; no title)
- Multi-temperature PIT QQ overlay (lowest *T*, highest *T*, and *T* that
  minimizes ``miscalibration_area``, plus the ideal diagonal), colored by *T*
  (no legend; temperature colorbar only)
- Metrics vs *T* or *p*, with optional overlay for several models on the same dataset type.
  For miscalibration metrics, points are colored by temperature (same colormap /
  scale as the multi-*T* QQ plot).
- ``--plot-mcmc-vs-subsamp``: miscalibration area with bottom axis
  ``log(T/T_0)`` (MCMC) and top axis sampling fraction ``p`` (SubSamp).
- In ``--compare`` mode, **NLL** is shown as a bar chart at each model's control
  value (temperature *T* or subsampling fraction *p*) that minimizes
  ``miscalibration_area``; other metrics remain line plots.  Compare figures
  are named ``<family>_compare_<metric>_…png`` (e.g.
  ``POD_energy_POD_index_compare_crps_log_mcmc.png``).
- With ``--plot-nll-hyperparams``, ``--plot-likelihood-hyperparams``,
  ``--plot-loo-hyperparams``, ``--plot-bic-hyperparams``,
  ``--plot-waic-hyperparams``, ``--plot-aic-hyperparams``,
  ``--plot-rmse-hyperparams``, and/or ``--plot-log-evidence-hyperparams``
  (and ``--plot-metrics``), additional figures plot NLL, likelihood, LOO
  log predictive likelihood, BIC, WAIC, AIC, RMSE, and/or log model
  evidence at best calibration vs hyperparameters (POD: vs 2-body radial
  count, **one figure per ``rcut``**; ACSF: vs ``M``).

  BIC uses the normalized MCMC likelihood on the **validation/test** split
  with residual SSE ``C(θ) = Σ_i (y_i − f(x_i|θ))²`` (same cost as
  ``EMCEE_generate_ensemble`` / partition function), evaluated at the
  ensemble member that minimizes ``C`` at the best-calibration temperature
  weight ``T = τ · T0_ref``::

      L(θ̂) = 1 / (π T)^{N/2} · exp(−C(θ̂)/T)
      BIC  = k ln(N) − 2 ln(L(θ̂))

  with ``k`` = number of MCMC parameters and ``N`` = number of validation
  observations.  POD BIC figures include a REBO+KC reference line; ACSF
  figures include LETB.

  WAIC uses ``arviz.waic`` on pointwise log-likelihoods
  ``log p(y_i|θ_s)=−(y_i−f_{s,i})²/T`` from the ensemble at the
  best-calibration temperature (deviance scale; REBO+KC / LETB reference lines).

  AIC uses the same maximized likelihood as BIC:
  ``AIC = 2k − 2 ln(L̂) = 2k + 2 C_min / T``.

  RMSE uses the max-likelihood ensemble member
  ``θ̂ = argmin C`` on the validation/test split:
  ``RMSE = √(C_min / n)``.  POD figures include a REBO+KC reference line;
  ACSF figures include LETB.

  Log model evidence (linear POD_energy / ACSF_hoppings_sk only) uses the
  **validation/test** design matrix ``φ`` and max-likelihood cost ``C(ŵ)``::

      ln p = −M ln(L) − (N−M)/2 ln(2π τ C(ŵ)/M)
             − ½ ln|φᵀ φ| − M/(2τ)

  with ``τ`` the best-calibration temperature weight, ``L`` the uniform
  prior coefficient width, and ``N`` the number of validation observations.
  Enabled via ``--plot-log-evidence-hyperparams``.

When a pickle contains ``ypred_samples_test`` and ``ydata_test``, those are used
for metrics and diagnostics (test split); otherwise the full/train fields are used.

For ``--diagnostics`` with MCMC, use ``--temperatures <T>`` (first value) to select the
nearest temperature on the current grid (works with ``--auto-discover``).  For
subsamp, the first ``--p-values`` entry selects the nearest ``p``.  When neither
``--temperatures``/``--p-values`` nor ``--diagnostic-index`` is set, the grid point
with minimum ``miscalibration_area`` is used.

Examples
--------
Discover MCMC ensemble files and compute hopping metrics (default output dir)::

    cd uncertainty_quantification
    python visualizations/plot_bayes_factor.py --calculate \\
        --models ACSF_hoppings_sk_M_12_W_1 --technique mcmc --auto-discover

Default ``--models`` is all ``ACSF_hoppings_sk_M_*_W_*`` ensembles (every M, W
including M=13). Omit ``--models`` to use that set::

    python visualizations/plot_bayes_factor.py --calculate --auto-discover
    python visualizations/plot_bayes_factor.py --plot-rmse-hyperparams \\
        --plot-likelihood-hyperparams --compare --auto-discover

Compare several hopping models on one figure (same *T* grid from saved files)::

    python plot_bayes_factor.py --plot-metrics --compare \\
        --models ACSF_hoppings_M_8_W_3 ACSF_hoppings_M_10_W_4 \\
        --technique mcmc --target hopping

Wildcard model selection (matches subfolders under ``ensembles/``)::

    python plot_bayes_factor.py --calculate --models 'POD_energy_POD_index*' \\
        --technique mcmc --target energy --auto-discover

Subsampling vs *p* (glob ``*_SubSamp_ensemble_p_*.pkl``)::

    python plot_bayes_factor.py --calculate --models ACSF_hoppings_M_10_W_4 \\
        --technique subsamp --target hopping --auto-discover

NLL vs hyperparameters (POD 2-body radial; ACSF ``M`` at fixed ``W``)::

    python plot_bayes_factor.py --plot-metrics --plot-nll-hyperparams --compare \\
        --models 'POD_energy_POD_index*' 'ACSF_hoppings_sk_M_*_W_*' \\
        --technique mcmc --target energy --auto-discover

Likelihood vs hyperparameters (same layout as NLL)::

    python plot_bayes_factor.py --plot-metrics --plot-likelihood-hyperparams --compare \\
        --models 'POD_energy_POD_index*' 'ACSF_hoppings_sk_M_*_W_*' \\
        --technique mcmc --target hopping --auto-discover

BIC vs hyperparameters (POD 2-body radial; ACSF ``M`` at fixed ``W``)::

    python plot_bayes_factor.py --plot-metrics --plot-bic-hyperparams --compare \\
        --models 'POD_energy_POD_index*' 'ACSF_hoppings_sk_M_*_W_*' \\
        --technique mcmc --auto-discover

WAIC vs hyperparameters (same layout; uses ``arviz.waic``)::

    python plot_bayes_factor.py --plot-waic-hyperparams --compare \\
        --models 'POD_energy_POD_index*' 'ACSF_hoppings_sk_M_*_W_*' \\
        --technique mcmc --auto-discover

AIC vs hyperparameters (same maximized likelihood as BIC)::

    python plot_bayes_factor.py --plot-aic-hyperparams --compare \\
        --models 'POD_energy_POD_index*' 'ACSF_hoppings_sk_M_*_W_*' \\
        --technique mcmc --auto-discover

RMSE vs hyperparameters (max-likelihood θ̂ on validation/test)::

    python plot_bayes_factor.py --plot-rmse-hyperparams --compare \\
        --models 'POD_energy_POD_index*' 'ACSF_hoppings_sk_M_*_W_*' \\
        --technique mcmc --auto-discover

Log model evidence vs hyperparameters (linear POD / ACSF_sk)::

    python plot_bayes_factor.py --plot-log-evidence-hyperparams --compare \\
        --models 'POD_energy_POD_index*' 'ACSF_hoppings_sk_M_*_W_*' \\
        --technique mcmc --auto-discover
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import matplotlib.pyplot as plt


def _savefig_png(
    fig,
    out_path: Union[str, Path],
    *,
    dpi: int = 150,
    pad_inches: Optional[float] = None,
) -> None:
    """Write PNG via temp file then replace (avoids WSL/Windows overwrite locks)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        suffix=out_path.suffix or ".png",
        prefix=f".{out_path.stem}_",
        dir=str(out_path.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    save_kw: Dict[str, Any] = {"dpi": dpi, "bbox_inches": "tight"}
    if pad_inches is not None:
        save_kw["pad_inches"] = float(pad_inches)
    try:
        fig.savefig(tmp_path, **save_kw)
        os.replace(tmp_path, out_path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        # Fallback: remove stale target then direct write.
        try:
            out_path.unlink(missing_ok=True)
        except OSError:
            pass
        fig.savefig(out_path, **save_kw)


CSFONT = {"fontname": "sans-serif", "size": 20}
STANDARDIZED_QQ_LIM = 3.0
# Relative floor on ensemble predictive std (fraction of median positive σ).
# Used by Gaussian NLL / likelihood and by standardized-residual diagnostics so
# near-zero σ cannot dominate scores or inflate z-scores.
SIGMA_REL_FLOOR = 1e-3
# Shared temperature colormap for multi-T QQ overlays and miscalibration compares.
TEMPERATURE_CMAP_NAME = "viridis"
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

HERE = Path(__file__).resolve().parent
UQ_DIR = HERE.parent
REPO_ROOT = UQ_DIR.parent

_src = str(REPO_ROOT / "src")
if _src not in sys.path:
    sys.path.insert(0, _src)

# POD_energy hyperparameter grid (matches ``pod_hyperparameter_search.GRID``).
_POD_TWO_BODY_RADIAL_GRID = list(range(6, 14, 1))
_POD_THREE_BODY_RADIAL_GRID = (4, 6, 8, 10)
_POD_THREE_BODY_ANGULAR_GRID = (4, 6, 8)

# Shared layout for POD_energy and ACSF_hoppings* hyperparameter metric plots.
_HYPERPARAM_FIGSIZE = (14.0, 8.5)
_HYPERPARAM_LEGEND_BBOX = (1.02, 0.5)
_HYPERPARAM_LAYOUT_RECT = (0.0, 0.0, 0.84, 1.0)
_HYPERPARAM_SAVE_PAD_INCHES = 0.15
_HYPERPARAM_ERRORBAR_KW = dict(fmt="o-", lw=1.8, markersize=6, capsize=3)

# -----------------------------------------------------------------------------
# Core metrics (NumPy)
# -----------------------------------------------------------------------------


def _trapz_yx(y: np.ndarray, x: np.ndarray) -> float:
    """∫ y dx with consistent spacing (NumPy 1.x ``trapz`` / 2.x ``trapezoid``)."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def pit_values(observations: np.ndarray, forecasts: np.ndarray) -> np.ndarray:
    """Probability integral transform: PIT *u* = fraction of ensemble ≤ observation per site."""
    observations = np.asarray(observations, dtype=float).ravel()
    forecasts = np.asarray(forecasts, dtype=float)
    if forecasts.ndim == 1:
        forecasts = forecasts.reshape(1, -1)
    if observations.size != forecasts.shape[0]:
        raise ValueError(
            f"PIT: obs length {observations.size} vs forecasts rows {forecasts.shape[0]}"
        )
    return np.mean(forecasts <= observations[:, np.newaxis], axis=1)


def pit_qq_curve(
    observations: np.ndarray,
    forecasts: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return ``(predictive_quantiles, empirical_quantiles)`` for a PIT QQ plot.

    Predictive quantiles are ``linspace(0, 1, n)`` (Uniform ideal).  Empirical
    quantiles are the sorted PIT values.
    """
    u = pit_values(observations, forecasts)
    u_sorted = np.sort(np.asarray(u, dtype=float).ravel())
    predictive = np.linspace(0.0, 1.0, u_sorted.size)
    return predictive, u_sorted


def temperature_color_norm(
    temperatures: np.ndarray,
) -> Tuple[Any, Any]:
    """
    Return ``(Normalize, Colormap)`` for sampling temperatures.

    Uses a log-normalized scale when all temperatures are positive and span
    more than a factor of ~3; otherwise linear.  Shared by multi-*T* QQ and
    miscalibration compare plots so the same *T* maps to the same color.
    """
    from matplotlib.colors import LogNorm, Normalize

    t = np.asarray(temperatures, dtype=float).ravel()
    t = t[np.isfinite(t)]
    if t.size == 0:
        return Normalize(vmin=0.0, vmax=1.0), plt.get_cmap(TEMPERATURE_CMAP_NAME)
    t_min = float(np.min(t))
    t_max = float(np.max(t))
    if t_min <= 0.0 or not np.isfinite(t_min) or not np.isfinite(t_max):
        return Normalize(vmin=t_min, vmax=max(t_max, t_min + 1e-30)), plt.get_cmap(
            TEMPERATURE_CMAP_NAME
        )
    if t_max > 3.0 * t_min:
        return LogNorm(vmin=t_min, vmax=t_max), plt.get_cmap(TEMPERATURE_CMAP_NAME)
    if t_max <= t_min:
        t_max = t_min * 1.001 if t_min != 0 else 1.0
    return Normalize(vmin=t_min, vmax=t_max), plt.get_cmap(TEMPERATURE_CMAP_NAME)


def miscalibration_area(observations: np.ndarray, forecasts: np.ndarray) -> float:
    """
    Area between the QQ curve and the Uniform(0,1) diagonal.

    Uses sorted PIT values vs ``linspace(0,1,n)`` (same construction as
    ``qq_plot_example.py``), integrates ``|u_sorted - q|`` with respect to *q*,
    then multiplies by 4 so a well-calibrated Uniform PIT has scale comparable
    to a unit-square deviation budget.
    """
    observations = np.asarray(observations, dtype=float).ravel()
    forecasts = np.asarray(forecasts, dtype=float)
    if forecasts.ndim == 1:
        forecasts = forecasts.reshape(1, -1)
    n = observations.size
    if n == 0 or forecasts.shape[0] != n:
        return float("nan")
    u = pit_values(observations, forecasts)
    u_sorted = np.sort(u)
    uniform_quantiles = np.linspace(0.0, 1.0, n)
    area = _trapz_yx(np.abs(u_sorted - uniform_quantiles), uniform_quantiles)
    return float(4.0 * area)


def apply_sigma_floor(
    sigma: np.ndarray,
    sigma_rel_floor: float = SIGMA_REL_FLOOR,
    eps: float = 1e-12,
) -> np.ndarray:
    """Clip ensemble std to ``max(eps, sigma_rel_floor × median(σ>0))``."""
    sigma = np.asarray(sigma, dtype=float).ravel()
    positive = sigma[sigma > 0]
    sigma_ref = float(np.median(positive)) if positive.size else 1.0
    sigma_min = max(eps, float(sigma_rel_floor) * sigma_ref)
    return np.maximum(sigma, sigma_min)


def standardized_residual_samples(
    observations: np.ndarray,
    forecasts: np.ndarray,
    sigma_rel_floor: float = SIGMA_REL_FLOOR,
    eps: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Pooled standardized predictive and empirical residuals.

    At each observation *i* with non-degenerate ensemble spread::

        z_pred_{i,s} = (F_{i,s} - μ_i) / σ_i
        z_emp_i      = (y_i - μ_i) / σ_i

    Returns ``(z_pred.ravel(), z_emp, n_excluded)``.
    """
    observations = np.asarray(observations, dtype=float).ravel()
    forecasts = np.asarray(forecasts, dtype=float)
    if forecasts.ndim == 1:
        forecasts = forecasts.reshape(1, -1)
    if observations.size != forecasts.shape[0]:
        raise ValueError(
            "standardized_residual_samples: obs length "
            f"{observations.size} vs forecasts rows {forecasts.shape[0]}"
        )
    mu = np.mean(forecasts, axis=1)
    sigma_raw = np.std(forecasts, axis=1, ddof=0)
    positive = sigma_raw[sigma_raw > 0]
    sigma_ref = float(np.median(positive)) if positive.size else 1.0
    sigma_min = max(eps, sigma_rel_floor * sigma_ref)
    valid = sigma_raw >= sigma_min
    if not np.any(valid):
        raise ValueError(
            "standardized_residual_samples: no observations with finite "
            f"ensemble spread (sigma_min={sigma_min:g})"
        )
    sigma = np.maximum(sigma_raw[valid], sigma_min)
    z_emp = (observations[valid] - mu[valid]) / sigma
    z_pred = (forecasts[valid, :] - mu[valid, np.newaxis]) / sigma[:, np.newaxis]
    n_excluded = int(observations.size - z_emp.size)
    return z_pred.ravel(), z_emp, n_excluded


def standardized_residual_qq_quantiles(
    observations: np.ndarray,
    forecasts: np.ndarray,
    quantile_probs: Optional[np.ndarray] = None,
    quantile_hi: float = 0.97,
    sigma_rel_floor: float = SIGMA_REL_FLOOR,
    eps: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    QQ quantiles for per-point standardized ensemble and reference residuals.

    At each observation *i*, ensemble members and the reference are centered on
    the ensemble mean and scaled by the ensemble std at that site::

        z_ij = (F_ij - μ_i) / σ_i ,   z_obs_i = (y_i - μ_i) / σ_i

    Points with degenerate ensemble spread (``σ_i`` below a relative floor) are
    excluded because standardization is ill-defined there and inflates ``z_obs``.

    Returns quantiles of the pooled standardized ensemble (x-axis) and
    standardized reference values (y-axis) at common interior probability
    levels (default upper limit 0.97, as in ``qq_plot_example.py``).
    """
    z_ens, z_obs, n_excluded = standardized_residual_samples(
        observations,
        forecasts,
        sigma_rel_floor=sigma_rel_floor,
        eps=eps,
    )
    if quantile_probs is None:
        n_q = int(min(100, max(z_obs.size, 10)))
        quantile_probs = np.linspace(0.0, quantile_hi, n_q)
    else:
        quantile_probs = np.asarray(quantile_probs, dtype=float)
        quantile_probs = quantile_probs[
            (quantile_probs >= 0.0) & (quantile_probs <= quantile_hi)
        ]
    if quantile_probs.size == 0:
        raise ValueError("standardized_residual_qq_quantiles: empty quantile grid")
    observed_q = np.quantile(z_obs, quantile_probs)
    ensemble_q = np.quantile(z_ens, quantile_probs)
    return ensemble_q, observed_q, quantile_probs, n_excluded


def standardized_miscalibration_area(
    observations: np.ndarray,
    forecasts: np.ndarray,
    qq_lim: float = STANDARDIZED_QQ_LIM,
    quantile_hi: float = 0.97,
    sigma_rel_floor: float = SIGMA_REL_FLOOR,
    eps: float = 1e-12,
) -> float:
    """
    Area between the standardized-residual QQ curve and the diagonal.

    Uses ``standardized_residual_qq_quantiles`` (same construction as the
    diagnostic QQ plot), keeps only quantile pairs in ``[-qq_lim, qq_lim]``,
    integrates ``|obs_q - ens_q|`` with respect to quantile probability, and
    normalizes by ``2 * qq_lim`` so well-calibrated curves are O(1) on [0, 1].
    """
    observations = np.asarray(observations, dtype=float).ravel()
    forecasts = np.asarray(forecasts, dtype=float)
    if forecasts.ndim == 1:
        forecasts = forecasts.reshape(1, -1)
    n = observations.size
    if n == 0 or forecasts.shape[0] != n:
        return float("nan")
    try:
        ens_q, obs_q, probs, _ = standardized_residual_qq_quantiles(
            observations,
            forecasts,
            quantile_hi=quantile_hi,
            sigma_rel_floor=sigma_rel_floor,
            eps=eps,
        )
    except ValueError:
        return float("nan")
    in_range = (
        (ens_q >= -qq_lim)
        & (ens_q <= qq_lim)
        & (obs_q >= -qq_lim)
        & (obs_q <= qq_lim)
    )
    ens_q = ens_q[in_range]
    obs_q = obs_q[in_range]
    probs = probs[in_range]
    if probs.size < 2:
        return float("nan")
    area = _trapz_yx(np.abs(obs_q - ens_q), probs)
    return float(area / (2.0 * qq_lim))


def crps_ensemble(observations: np.ndarray, forecasts: np.ndarray) -> float:
    """
    CRPS for ensemble forecasts.

    Parameters
    ----------
    observations : (n_obs,)
    forecasts : (n_obs, n_ensemble_members)
    """
    observations = np.asarray(observations, dtype=float).ravel()
    forecasts = np.asarray(forecasts, dtype=float)
    if forecasts.ndim == 1:
        forecasts = forecasts.reshape(1, -1)
    if observations.shape[0] != forecasts.shape[0]:
        raise ValueError(
            f"CRPS: obs shape {observations.shape} vs forecasts {forecasts.shape}"
        )
    abs_diff = np.mean(np.abs(forecasts - observations[:, np.newaxis]), axis=1)
    m = forecasts.shape[1]
    ensemble_diff = (2.0 / (m * m)) * np.sum(
        (2 * np.arange(m) - (m - 1)) * np.sort(forecasts, axis=1), axis=1
    )
    return float(np.mean(abs_diff - 0.5 * ensemble_diff))


def mean_gaussian_nll(
    y: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    eps: float = 1e-12,
    sigma_rel_floor: float = SIGMA_REL_FLOOR,
) -> float:
    """Mean over observations of Gaussian NLL with diagonal variance.

    Ensemble std is floored at ``sigma_rel_floor × median(σ>0)`` (same relative
    scale as standardized-residual diagnostics) so near-zero predictive
    variance cannot dominate the mean.
    """
    y = np.asarray(y, dtype=float).ravel()
    mu = np.asarray(mu, dtype=float).ravel()
    sigma = apply_sigma_floor(
        np.asarray(sigma, dtype=float).ravel(),
        sigma_rel_floor=sigma_rel_floor,
        eps=eps,
    )
    if not (y.size == mu.size == sigma.size):
        raise ValueError("NLL: y, mu, sigma must broadcast to same length")
    nll = 0.5 * np.log(2.0 * np.pi * sigma**2) + (y - mu) ** 2 / (2.0 * sigma**2)
    return float(np.mean(nll))


def mean_gaussian_likelihood(
    y: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    eps: float = 1e-12,
    sigma_rel_floor: float = SIGMA_REL_FLOOR,
) -> float:
    """Mean over observations of Gaussian likelihood with diagonal variance.

    Per observation: ``(2πσ)^(-1/2) exp(-(y-μ)²/σ²)``.
    Uses the same floored ensemble predictive std as ``mean_gaussian_nll``.

    Computed in log-space (log-sum-exp) so tiny per-point values do not all
    underflow to zero before averaging.  Non-finite inputs/outputs are mapped
    with ``np.nan_to_num`` (NaN → 0).
    """
    y = np.nan_to_num(np.asarray(y, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    mu = np.nan_to_num(np.asarray(mu, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    sigma = apply_sigma_floor(
        np.nan_to_num(
            np.asarray(sigma, dtype=float).ravel(),
            nan=eps,
            posinf=eps,
            neginf=eps,
        ),
        sigma_rel_floor=sigma_rel_floor,
        eps=eps,
    )
    if not (y.size == mu.size == sigma.size):
        raise ValueError("likelihood: y, mu, sigma must broadcast to same length")
    log_lik = -0.5 * np.log(2.0 * np.pi * sigma) - ((y - mu) ** 2) / (sigma**2)
    log_lik = np.nan_to_num(log_lik, nan=-np.inf, posinf=0.0, neginf=-np.inf)
    finite = np.isfinite(log_lik)
    if not np.any(finite):
        return 0.0
    log_lik_f = log_lik[finite]
    log_max = float(np.max(log_lik_f))
    mean_lik = float(np.exp(log_max) * np.mean(np.exp(log_lik_f - log_max)))
    return float(np.nan_to_num(mean_lik, nan=0.0, posinf=0.0, neginf=0.0))


def _sanitize_likelihood(value: Any) -> float:
    """Map non-finite likelihood scalars to zero for plotting and NPZ storage."""
    return float(np.nan_to_num(float(value), nan=0.0, posinf=0.0, neginf=0.0))


LOO_LOG_PREDICTIVE_KEY = "loo_log_predictive_likelihood"


def mean_loo_gaussian_log_predictive_likelihood(
    y: np.ndarray,
    Y: np.ndarray,
    eps: float = 1e-12,
) -> float:
    """LOO-CV mean log predictive density with diagonal Gaussian forecasts.

    For each observation ``i``, ensemble members are reweighted by their
    Gaussian likelihood on the reduced training targets ``y_{-i}`` (all
    observations except ``i``).  The predictive mean ``μ_i`` and standard
    deviation ``σ_i`` at ``i`` are the weighted moments of ``Y[:, i]``.
    The per-point log score is

    ``-½ log(σ_i²) - (y_i - μ_i)² / (2 σ_i²)``,

    (no ``-½ log(2π)`` normalization constant), and the returned value is
    ``(1/N) Σ_i`` of that expression.
    """
    y = np.nan_to_num(np.asarray(y, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    Y = np.nan_to_num(np.asarray(Y, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    if Y.ndim != 2:
        raise ValueError("LOO log predictive likelihood: Y must be 2D (n_ensemble, n_obs)")
    n_obs = int(Y.shape[1])
    if y.size != n_obs or n_obs < 2:
        return float("nan")

    resid = y[np.newaxis, :] - Y
    sse_total = np.sum(resid**2, axis=1)
    sse_minus_i = sse_total[:, np.newaxis] - resid**2

    tau = float(np.std(y - np.mean(Y, axis=0)))
    if not np.isfinite(tau) or tau <= 0.0:
        tau = eps
    tau = max(tau, eps)

    log_w = -0.5 * sse_minus_i / (tau**2)
    log_w_max = np.max(log_w, axis=0, keepdims=True)
    w = np.exp(log_w - log_w_max)
    w_sum = np.sum(w, axis=0, keepdims=True)
    w = np.where(w_sum > 0.0, w / w_sum, 1.0 / float(Y.shape[0]))

    mu = np.sum(w * Y, axis=0)
    var = np.sum(w * (Y - mu) ** 2, axis=0)
    sigma = np.maximum(np.sqrt(np.maximum(var, 0.0)), eps)

    log_p = -0.5 * np.log(sigma**2) - (y - mu) ** 2 / (2.0 * sigma**2)
    log_p = np.nan_to_num(log_p, nan=-np.inf, posinf=0.0, neginf=-np.inf)
    finite = np.isfinite(log_p)
    if not np.any(finite):
        return float("nan")
    return float(np.mean(log_p[finite]))


_BOOTSTRAP_SAMPLE_FRACTION = 0.05
_N_BOOTSTRAP_REPLICATES = 10
_BOOTSTRAP_SEED = 0

CALIBRATION_SCALAR_METRICS: Tuple[str, ...] = (
    "mae",
    "crps",
    "nll",
    "likelihood",
    LOO_LOG_PREDICTIVE_KEY,
    "miscalibration_area",
    "standardized_miscalibration_area",
    "model_partition_function",
    "average_cost",
    "std_cost",
)


def metric_std_key(metric: str) -> str:
    """Bootstrap standard deviation column name for a scalar calibration metric."""
    return f"{metric}_std"


def _empty_calibration_scalar_metrics() -> Dict[str, float]:
    out: Dict[str, float] = {}
    for key in CALIBRATION_SCALAR_METRICS:
        out[key] = float("nan")
        out[metric_std_key(key)] = float("nan")
    return out


def _scalar_metrics_from_ensemble_matrix(
    Y: np.ndarray,
    y_ref: np.ndarray,
    T_weight: float,
    T0_ref: float,
) -> Dict[str, float]:
    """Scalar calibration metrics from one ensemble forecast matrix ``Y`` (n_members, n_obs)."""
    mean_pred = np.mean(Y, axis=0)
    y_std = np.std(Y, axis=0)
    F = Y.T
    diff = Y - y_ref
    cost_val = np.sum(diff**2, axis=1)
    return {
        "mae": float(np.mean(np.abs(mean_pred - y_ref))),
        "crps": crps_ensemble(y_ref, F),
        "nll": mean_gaussian_nll(y_ref, mean_pred, y_std),
        "likelihood": _sanitize_likelihood(
            mean_gaussian_likelihood(y_ref, mean_pred, y_std),
        ),
        LOO_LOG_PREDICTIVE_KEY: mean_loo_gaussian_log_predictive_likelihood(y_ref, Y),
        "miscalibration_area": miscalibration_area(y_ref, F),
        "standardized_miscalibration_area": standardized_miscalibration_area(y_ref, F),
        "model_partition_function": float(np.mean(np.exp(-cost_val / (T_weight * T0_ref)))),
        "average_cost": float(np.mean(diff**2)),
        "std_cost": float(np.std(diff**2)),
    }


def _bootstrap_calibration_scalar_metrics(
    Y: np.ndarray,
    y_ref: np.ndarray,
    T_weight: float,
    T0_ref: float,
    *,
    n_replicates: int = _N_BOOTSTRAP_REPLICATES,
    fraction: float = _BOOTSTRAP_SAMPLE_FRACTION,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Mean and std of scalar metrics over bootstrap subsamples of ensemble members."""
    n_members = int(Y.shape[0])
    if n_members <= 0:
        empty = _empty_calibration_scalar_metrics()
        return (
            {k: empty[k] for k in CALIBRATION_SCALAR_METRICS},
            {metric_std_key(k): empty[metric_std_key(k)] for k in CALIBRATION_SCALAR_METRICS},
        )

    if n_members == 1:
        single = _scalar_metrics_from_ensemble_matrix(
            Y, y_ref, T_weight, T0_ref,
        )
        return single, {metric_std_key(k): 0.0 for k in CALIBRATION_SCALAR_METRICS}

    rng = np.random.default_rng(_BOOTSTRAP_SEED)
    k = max(1, int(np.ceil(fraction * n_members)))
    replicates = [
        _scalar_metrics_from_ensemble_matrix(
            Y[rng.choice(n_members, size=k, replace=False)],
            y_ref,
            T_weight,
            T0_ref,
        )
        for _ in range(n_replicates)
    ]

    means: Dict[str, float] = {}
    stds: Dict[str, float] = {}
    for key in CALIBRATION_SCALAR_METRICS:
        vals = np.array([rep[key] for rep in replicates], dtype=float)
        means[key] = float(np.nanmean(vals))
        n_finite = int(np.count_nonzero(np.isfinite(vals)))
        stds[metric_std_key(key)] = (
            float(np.nanstd(vals, ddof=1)) if n_finite > 1 else 0.0
        )
        if key == "likelihood":
            means[key] = _sanitize_likelihood(means[key])
    return means, stds


def _flatten_reference_hoppings(y_hop: Union[list, np.ndarray]) -> np.ndarray:
    if isinstance(y_hop, list):
        return np.concatenate([np.asarray(y, dtype=float).ravel() for y in y_hop])
    return np.asarray(y_hop, dtype=float).ravel()


def _ensemble_predictions_to_matrix(yp: Any) -> np.ndarray:
    """(n_ensemble, n_obs) from MK-style stack or ACSF ragged list output."""
    if isinstance(yp, list):
        rows = []
        for r in yp:
            if isinstance(r, list):
                flat = np.concatenate([np.asarray(a, dtype=float).ravel() for a in r])
            else:
                flat = np.asarray(r, dtype=float).ravel()
            rows.append(flat)
        lens = [row.size for row in rows]
        lmin = min(lens) if lens else 0
        if lmin and max(lens) != min(lens):
            rows = [row[:lmin] for row in rows]
        return np.vstack(rows) if rows else np.empty((0, 0), dtype=float)

    yp = np.asarray(yp)
    if yp.dtype == object:
        rows = []
        for r in yp:
            flat = np.asarray(r, dtype=float).ravel()
            rows.append(flat)
        lens = [row.size for row in rows]
        lmin = min(lens) if lens else 0
        if lmin and max(lens) != min(lens):
            rows = [row[:lmin] for row in rows]
        return np.vstack(rows) if rows else np.empty((0, 0), dtype=float)

    yp = np.asarray(yp, dtype=float)
    if yp.ndim == 1:
        return yp[:, np.newaxis]
    return yp


def _T0_global(C0: Optional[float], params: Any, calc_keys: Sequence[str]) -> float:
    """Match EMCEE: T0 = C0 * (2 / n_params) (single global scale)."""
    if C0 is None or not np.isfinite(float(C0)):
        return 1.0
    n_params = sum(len(params[k]) for k in calc_keys)
    if n_params <= 0:
        n_params = 1
    t0 = float(C0) * (2.0 / float(n_params))
    return t0 if np.isfinite(t0) and t0 > 0 else 1.0


def _n_params_from_ensemble_dict(ensemble: Any) -> int:
    """Number of estimated parameters ``k`` from an MCMC ``ensemble`` dict."""
    if not isinstance(ensemble, dict) or not ensemble:
        return 0
    k = 0
    for val in ensemble.values():
        arr = np.asarray(val)
        if arr.ndim >= 2:
            k += int(arr.shape[-1])
        elif arr.ndim == 1:
            k += int(arr.size)
    return int(k)


def _n_observations_from_ydata(ydata: Any, target: str) -> int:
    """Count reference observations ``n`` for energy or hopping targets."""
    if not isinstance(ydata, dict):
        return 0
    key = "energy" if target == "energy" else "hopping"
    if key not in ydata:
        return 0
    ref = ydata[key]
    if key == "hopping":
        return int(_flatten_reference_hoppings(ref).size)
    return int(np.asarray(ref, dtype=float).ravel().size)


def _ensemble_cost_per_member(
    ypred_samples: Any,
    ydata: Dict[str, Any],
    target: str,
) -> np.ndarray:
    """
    Per-member SSE ``C_s = Σ_i (y_i − f_s,i)²`` (unweighted), matching the
    partition-function cost in :func:`_scalar_metrics_from_ensemble_matrix`.
    """
    key = "energy" if target == "energy" else "hopping"
    if not isinstance(ypred_samples, dict) or key not in ypred_samples:
        return np.empty(0, dtype=float)
    if key == "hopping":
        y_flat = _flatten_reference_hoppings(ydata[key])
        Y = _ensemble_predictions_to_matrix(ypred_samples[key])
    else:
        y_flat = np.asarray(ydata[key], dtype=float).ravel()
        Y = _ensemble_predictions_to_matrix(ypred_samples[key])
    if Y.ndim != 2 or Y.shape[0] == 0 or Y.shape[1] == 0 or y_flat.size == 0:
        return np.empty(0, dtype=float)
    if y_flat.size != Y.shape[1]:
        L = int(min(y_flat.size, Y.shape[1]))
        y_flat = y_flat[:L]
        Y = Y[:, :L]
    return np.sum((Y - y_flat[None, :]) ** 2, axis=1)


def ln_normalized_likelihood_from_cost(
    C_hat: float,
    *,
    n: int,
    T: float,
) -> float:
    """
    Log of the maximized normalized Gaussian likelihood on ``n`` observations::

        L(θ̂) = 1 / (π T)^{N/2} · exp(−C(θ̂)/T)
        ln L = −(N/2) ln(π T) − C(θ̂)/T
    """
    C_hat = float(C_hat)
    n = int(n)
    T = float(T)
    if n < 1 or not np.isfinite(C_hat) or C_hat < 0.0:
        return float("nan")
    if not (np.isfinite(T) and T > 0.0):
        return float("nan")
    return float(-0.5 * float(n) * np.log(np.pi * T) - C_hat / T)


def bic_from_cost(
    C_min: float,
    *,
    n: int,
    k: int,
    T: float,
) -> float:
    """
    Bayesian information criterion from maximized normalized MCMC likelihood.

    On ``N = n`` validation observations::

        L(θ̂) = 1 / (π T)^{N/2} · exp(−C(θ̂)/T)
        BIC  = k ln(N) − 2 ln(L(θ̂))
    """
    C_min = float(C_min)
    n = int(n)
    k = int(k)
    T = float(T)
    if n < 2 or k < 1 or not np.isfinite(C_min) or C_min < 0.0:
        return float("nan")
    if not (np.isfinite(T) and T > 0.0):
        return float("nan")
    lnL = ln_normalized_likelihood_from_cost(C_min, n=n, T=T)
    if not np.isfinite(lnL):
        return float("nan")
    return float(k * np.log(float(n)) - 2.0 * lnL)


def aic_from_cost(
    C_min: float,
    *,
    k: int,
    T: float,
) -> float:
    """
    Akaike information criterion from maximized MCMC likelihood.

    With ``L̂ = exp(−C_min / T)`` (same likelihood as BIC)::

        AIC = 2k − 2 ln(L̂) = 2k + 2 C_min / T
    """
    C_min = float(C_min)
    k = int(k)
    T = float(T)
    if k < 1 or not np.isfinite(C_min) or C_min < 0.0:
        return float("nan")
    if not (np.isfinite(T) and T > 0.0):
        return float("nan")
    return float(2.0 * k + 2.0 * C_min / T)


def rmse_from_cost(C_min: float, *, n: int) -> float:
    """
    Root-mean-square error from residual SSE at max-likelihood parameters.

    With ``C_min = Σ_i (y_i − f(x_i|θ̂))²`` and ``n`` observations::

        RMSE = √(C_min / n)
    """
    C_min = float(C_min)
    n = int(n)
    if n < 1 or not np.isfinite(C_min) or C_min < 0.0:
        return float("nan")
    return float(np.sqrt(C_min / float(n)))


def log_model_evidence_from_linear_fit(
    C_hat: float,
    *,
    N: int,
    M: int,
    tau: float,
    log_det_phiTphi: float,
    L: float,
) -> float:
    """
    Analytic log model evidence for a linear model ``y ≈ φ w``.

    ::

        ln p = −M ln(L)
               − (N−M)/2 · ln(2π τ C(ŵ)/M)
               − ½ ln|φᵀ φ|
               − M/(2τ)

    where ``τ`` is the MCMC temperature *weight* at best calibration, ``L`` is
    the uniform prior width per coefficient, ``C(ŵ)`` is the residual SSE at the
    max-likelihood weights, and ``φ`` is the **validation/test** design matrix.
    """
    C_hat = float(C_hat)
    N = int(N)
    M = int(M)
    tau = float(tau)
    log_det_phiTphi = float(log_det_phiTphi)
    L = float(L)
    if (
        N <= M
        or M < 1
        or not np.isfinite(C_hat)
        or C_hat <= 0.0
        or not (np.isfinite(tau) and tau > 0.0)
        or not (np.isfinite(L) and L > 0.0)
        or not np.isfinite(log_det_phiTphi)
    ):
        return float("nan")
    resid = 2.0 * np.pi * tau * C_hat / float(M)
    if not (np.isfinite(resid) and resid > 0.0):
        return float("nan")
    return float(
        -M * np.log(L)
        - 0.5 * (N - M) * np.log(resid)
        - 0.5 * log_det_phiTphi
        - M / (2.0 * tau)
    )


def _prior_width_from_bounds(bounds: Any, n_params: int) -> float:
    """Uniform prior interval width ``L`` from MCMC coefficient bounds."""
    b = np.asarray(bounds, dtype=float)
    n_params = int(n_params)
    if b.size == 0 or n_params < 1:
        return float("nan")
    if b.ndim == 2 and b.shape[1] == 2 and b.shape[0] >= n_params:
        widths = b[:n_params, 1] - b[:n_params, 0]
    elif b.ndim == 2 and b.shape[0] == 1 and b.size >= 2 * n_params:
        flat = b.ravel()
        # Interleaved [lo, hi, lo, hi, ...] (POD energy cache layout).
        lo = flat[0 : 2 * n_params : 2]
        hi = flat[1 : 2 * n_params : 2]
        widths = hi - lo
    elif b.ndim == 1 and b.size >= 2 * n_params:
        lo = b[0 : 2 * n_params : 2]
        hi = b[1 : 2 * n_params : 2]
        widths = hi - lo
    else:
        return float("nan")
    widths = np.asarray(widths, dtype=float)
    widths = widths[np.isfinite(widths) & (widths > 0.0)]
    if widths.size == 0:
        return float("nan")
    return float(np.median(widths))


def _log_det_phiTphi(phi: np.ndarray, *, ridge: float = 0.0) -> float:
    """``ln|φᵀ φ|`` with optional ridge for near-singular Gram matrices."""
    phi = np.asarray(phi, dtype=float)
    if phi.ndim != 2 or phi.shape[0] == 0 or phi.shape[1] == 0:
        return float("nan")
    gram = phi.T @ phi
    m = int(gram.shape[0])
    if ridge > 0.0 or not np.all(np.isfinite(gram)):
        pass
    tr = float(np.trace(gram)) if np.all(np.isfinite(gram)) else 0.0
    lam = float(ridge) + 1e-12 * (tr / max(m, 1))
    gram = gram + lam * np.eye(m, dtype=float)
    sign, logabs = np.linalg.slogdet(gram)
    if sign <= 0.0 or not np.isfinite(logabs):
        return float("nan")
    return float(logabs)


def _slice_acsf_sk_design(
    D: np.ndarray,
    *,
    M: int,
    W: int,
    M_full: int,
    W_full: int,
) -> np.ndarray:
    """Slice an SK ACSF design matrix from ``(M_full, W_full)`` down to ``(M, W)``."""
    D = np.asarray(D, dtype=float)
    nfeat_full = int(M_full + M_full * W_full)
    if D.ndim != 2 or D.shape[1] != 2 * nfeat_full:
        raise ValueError(
            f"SK ACSF expected {2 * nfeat_full} columns, got shape {D.shape}"
        )

    def _slice_half(H: np.ndarray) -> np.ndarray:
        two = H[:, :M_full]
        parts = [two[:, :M]]
        if W > 0:
            if W_full < 1:
                raise ValueError("Cannot slice W>0 from a two-body-only matrix.")
            three = H[:, M_full:].reshape(H.shape[0], M_full, W_full)
            parts.append(three[:, :M, :W].reshape(H.shape[0], M * W))
        return np.concatenate(parts, axis=1)

    return np.concatenate(
        [_slice_half(D[:, :nfeat_full]), _slice_half(D[:, nfeat_full:])],
        axis=1,
    )


def _structure_design_from_atom_descriptors(
    atom_desc: np.ndarray,
    atoms_list: Sequence[Any],
) -> np.ndarray:
    """
    Build the POD structure design matrix from per-atom descriptors.

    Environmental columns are summed within each structure.  LAMMPS POD
    coefficient vectors also include a leading constant basis equal to the
    atom count (not returned by ``compute pod/atom``), so that column is
    prepended: ``φ = [N_atoms | Σ_i D_i]``.
    """
    X = np.asarray(atom_desc, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"atom descriptors must be 2-D, got shape {X.shape}")
    env_rows: List[np.ndarray] = []
    n_atoms: List[float] = []
    i = 0
    for atoms in atoms_list:
        n = int(len(atoms))
        if i + n > X.shape[0]:
            raise ValueError(
                f"atom descriptor rows ({X.shape[0]}) shorter than structures "
                f"(need ≥ {i + n})"
            )
        env_rows.append(np.sum(X[i : i + n], axis=0))
        n_atoms.append(float(n))
        i += n
    if i != X.shape[0]:
        raise ValueError(
            f"atom descriptor rows ({X.shape[0]}) != total atoms in structures ({i})"
        )
    env = np.vstack(env_rows)
    return np.column_stack([np.asarray(n_atoms, dtype=float), env])


_POD_TRAIN_ATOMS_CACHE: Optional[List[Any]] = None
_POD_TRAIN_Y_CACHE: Optional[np.ndarray] = None
_POD_EVAL_ATOMS_CACHE: Optional[List[Any]] = None
_POD_EVAL_Y_CACHE: Optional[np.ndarray] = None
_ACSF_SK_TRAIN_CACHE: Dict[str, Any] = {}
_ACSF_SK_EVAL_CACHE: Dict[str, Any] = {}


def _load_pod_train_xy() -> Tuple[List[Any], np.ndarray]:
    """Training structures and energy targets for POD (legacy / diagnostics)."""
    global _POD_TRAIN_ATOMS_CACHE, _POD_TRAIN_Y_CACHE
    if _POD_TRAIN_ATOMS_CACHE is not None and _POD_TRAIN_Y_CACHE is not None:
        return _POD_TRAIN_ATOMS_CACHE, _POD_TRAIN_Y_CACHE
    from blg_model_builder.DataLoader import load_data_for_model

    x_train, _x_test, _x, y_train, _y_test, _y = load_data_for_model("POD_energy")
    atoms = list(x_train["energy"])
    y = np.asarray(y_train["energy"], dtype=float).ravel()
    _POD_TRAIN_ATOMS_CACHE = atoms
    _POD_TRAIN_Y_CACHE = y
    return atoms, y


def _load_pod_eval_xy() -> Tuple[List[Any], np.ndarray]:
    """Validation/test structures and energy targets for POD linear evidence."""
    global _POD_EVAL_ATOMS_CACHE, _POD_EVAL_Y_CACHE
    if _POD_EVAL_ATOMS_CACHE is not None and _POD_EVAL_Y_CACHE is not None:
        return _POD_EVAL_ATOMS_CACHE, _POD_EVAL_Y_CACHE
    from blg_model_builder.DataLoader import load_data_for_model

    _x_train, x_test, _x, _y_train, y_test, _y = load_data_for_model("POD_energy")
    atoms = list(x_test["energy"])
    y = np.asarray(y_test["energy"], dtype=float).ravel()
    _POD_EVAL_ATOMS_CACHE = atoms
    _POD_EVAL_Y_CACHE = y
    return atoms, y


def _pod_atom_descriptor_cache_path(pod_hash: str) -> Optional[str]:
    """Prefer d-optimality train caches, then UMAP train caches."""
    h = str(pod_hash).strip()
    direct = UQ_DIR / "figures" / "d_optimality" / "cache" / f"pod_train_{h}.npz"
    if direct.is_file():
        return str(direct)
    umap_root = UQ_DIR / "figures" / "umap"
    if umap_root.is_dir():
        hits = sorted(
            umap_root.glob(
                f"POD_energy_POD_index_*_{h}/train_pod_atom_descriptors.npz"
            )
        )
        if hits:
            return str(hits[0])
    return None


def _pod_hyperparams_and_rcut_for_model(
    model_name: str,
) -> Optional[Tuple[Dict[str, Any], float, str]]:
    """Resolve POD descriptor hyperparams, cutoff, and hash for an ensemble folder."""
    row = _resolve_pod_hyperparam_row(model_name)
    if row is None:
        return None
    try:
        import pandas as pd

        from blg_model_builder.pod_model_selection import pod_hyperparams_from_row

        hp, rcut, pod_hash = pod_hyperparams_from_row(pd.Series(row))
        return dict(hp), float(rcut), str(pod_hash)
    except Exception as exc:
        print(
            f"  Warning: could not resolve POD hyperparams for {model_name!r}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return None


def _compute_pod_structure_design_matrix(
    model_name: str,
    atoms: Sequence[Any],
) -> Optional[np.ndarray]:
    """Compute global POD design matrix via LAMMPS ``compute_pod_descriptors``."""
    resolved = _pod_hyperparams_and_rcut_for_model(model_name)
    if resolved is None:
        return None
    pod_hp, rcut, _pod_hash = resolved
    try:
        # Import potentials first so lammps_interface's circular import can finish.
        from blg_model_builder.potentials import ncoeff_from_params
        import blg_model_builder.potentials as _pod_potentials  # noqa: F401
        from blg_model_builder.lammps_interface import PODLammpsCalculator
    except Exception as exc:
        print(
            f"  Warning: POD LAMMPS imports failed ({exc}); skip log evidence.",
            file=sys.stderr,
            flush=True,
        )
        return None
    ncoeff = int(ncoeff_from_params(pod_hp))
    print(
        f"  Computing POD structure descriptors for {model_name} "
        f"(n_struct={len(atoms)}, ncoeff={ncoeff}) …",
        flush=True,
    )
    calc = PODLammpsCalculator(
        pod_hp,
        np.zeros(ncoeff, dtype=float),
        elements=["C"],
        cutoff=float(rcut),
    )
    try:
        phi = np.asarray(
            calc.compute_pod_descriptors(list(atoms), verbose=True),
            dtype=float,
        )
    except Exception as exc:
        print(
            f"  Warning: compute_pod_descriptors failed for {model_name!r}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return None
    finally:
        try:
            calc.close()
        except Exception:
            pass
    return phi


def _load_pod_training_design_matrix(model_name: str) -> Optional[np.ndarray]:
    """Training design matrix ``φ`` (legacy helper; evidence uses eval split)."""
    pod_hash = _pod_hash_from_model_name(model_name)
    if not pod_hash:
        return None
    atoms, _y = _load_pod_train_xy()
    n_atoms_train = int(sum(len(a) for a in atoms))
    # v3: keyed by atom count so stale caches from older training sets are ignored.
    cache_struct = (
        UQ_DIR
        / "figures"
        / "calibration"
        / "cache"
        / f"pod_train_struct_v3_{pod_hash}_natoms{n_atoms_train}.npz"
    )
    if cache_struct.is_file():
        return np.asarray(np.load(cache_struct)["descriptors"], dtype=float)

    phi: Optional[np.ndarray] = None
    atom_path = _pod_atom_descriptor_cache_path(pod_hash)
    if atom_path is not None:
        X_atom = np.asarray(np.load(atom_path)["descriptors"], dtype=float)
        if int(X_atom.shape[0]) == n_atoms_train:
            try:
                phi = _structure_design_from_atom_descriptors(X_atom, atoms)
            except ValueError as exc:
                print(
                    f"  Warning: atom-descriptor assemble failed for "
                    f"{model_name!r}: {exc}; falling back to LAMMPS.",
                    file=sys.stderr,
                    flush=True,
                )
                phi = None
        else:
            print(
                f"  Note: POD atom cache rows {X_atom.shape[0]} != train atoms "
                f"{n_atoms_train} for {model_name}; recomputing via LAMMPS.",
                flush=True,
            )

    if phi is None:
        phi = _compute_pod_structure_design_matrix(model_name, atoms)
    if phi is None:
        return None

    cache_struct.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_struct, descriptors=phi)
    print(f"  cached POD design matrix {cache_struct.name} shape={phi.shape}", flush=True)
    return phi


def _load_pod_eval_design_matrix(model_name: str) -> Optional[np.ndarray]:
    """Validation/test design matrix ``φ`` (n_struct × n_desc) for POD_energy."""
    pod_hash = _pod_hash_from_model_name(model_name)
    if not pod_hash:
        return None
    atoms, _y = _load_pod_eval_xy()
    n_atoms_eval = int(sum(len(a) for a in atoms))
    cache_struct = (
        UQ_DIR
        / "figures"
        / "calibration"
        / "cache"
        / f"pod_eval_struct_v1_{pod_hash}_natoms{n_atoms_eval}.npz"
    )
    if cache_struct.is_file():
        return np.asarray(np.load(cache_struct)["descriptors"], dtype=float)

    # Train-only atom descriptor caches do not apply; compute on validation atoms.
    phi = _compute_pod_structure_design_matrix(model_name, atoms)
    if phi is None:
        return None

    cache_struct.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_struct, descriptors=phi)
    print(
        f"  cached POD validation design matrix {cache_struct.name} "
        f"shape={phi.shape}",
        flush=True,
    )
    return phi


def _load_acsf_sk_training_design_and_y(
    *,
    M: int,
    W: int,
    r_cut: float = 6.0,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Training design matrix and hopping targets for ACSF_hoppings_sk (legacy)."""
    global _ACSF_SK_TRAIN_CACHE
    M_full = 15
    W_full = 6
    key = f"M{M_full}_W{W_full}_rcut{float(r_cut):g}"
    if key not in _ACSF_SK_TRAIN_CACHE:
        cache_path = (
            UQ_DIR
            / "figures"
            / "d_optimality"
            / "cache"
            / f"acsf_sk_train_M{M_full}_W{W_full}_rcut{float(r_cut):g}.npz"
        )
        from blg_model_builder.DataLoader import load_data_for_model

        x_train, _x_test, _x, y_train, _y_test, _y = load_data_for_model(
            "ACSF_hoppings_sk",
            M=M_full,
            W=W_full,
            r_cut=float(r_cut),
        )
        y_blocks = [
            np.asarray(b, dtype=float).ravel() for b in y_train["hopping"]
        ]
        y_flat = np.concatenate(y_blocks) if y_blocks else np.empty(0, dtype=float)
        if cache_path.is_file():
            A_full = np.asarray(np.load(cache_path)["descriptors"], dtype=float)
        else:
            x_blocks = [
                np.asarray(b, dtype=float) for b in x_train["hopping"]
            ]
            A_full = (
                np.vstack(x_blocks) if x_blocks else np.empty((0, 0), dtype=float)
            )
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache_path, descriptors=A_full)
        _ACSF_SK_TRAIN_CACHE[key] = {"A_full": A_full, "y": y_flat}
    blob = _ACSF_SK_TRAIN_CACHE[key]
    try:
        phi = _slice_acsf_sk_design(
            blob["A_full"],
            M=int(M),
            W=int(W),
            M_full=M_full,
            W_full=W_full,
        )
    except ValueError as exc:
        print(
            f"  Warning: ACSF_sk design slice failed for M={M} W={W}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return None, None
    return phi, np.asarray(blob["y"], dtype=float)


def _load_acsf_sk_eval_design_and_y(
    *,
    M: int,
    W: int,
    r_cut: float = 6.0,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Validation/test design matrix and hopping targets for ACSF_hoppings_sk."""
    global _ACSF_SK_EVAL_CACHE
    M_full = 15
    W_full = 6
    key = f"M{M_full}_W{W_full}_rcut{float(r_cut):g}"
    if key not in _ACSF_SK_EVAL_CACHE:
        cache_path = (
            UQ_DIR
            / "figures"
            / "calibration"
            / "cache"
            / f"acsf_sk_eval_M{M_full}_W{W_full}_rcut{float(r_cut):g}.npz"
        )
        from blg_model_builder.DataLoader import load_data_for_model

        _x_train, x_test, _x, _y_train, y_test, _y = load_data_for_model(
            "ACSF_hoppings_sk",
            M=M_full,
            W=W_full,
            r_cut=float(r_cut),
        )
        y_blocks = [
            np.asarray(b, dtype=float).ravel() for b in y_test["hopping"]
        ]
        y_flat = np.concatenate(y_blocks) if y_blocks else np.empty(0, dtype=float)
        if cache_path.is_file():
            A_full = np.asarray(np.load(cache_path)["descriptors"], dtype=float)
        else:
            x_blocks = [
                np.asarray(b, dtype=float) for b in x_test["hopping"]
            ]
            A_full = (
                np.vstack(x_blocks) if x_blocks else np.empty((0, 0), dtype=float)
            )
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache_path, descriptors=A_full)
            print(
                f"  cached ACSF_sk validation design {cache_path.name} "
                f"shape={A_full.shape}",
                flush=True,
            )
        _ACSF_SK_EVAL_CACHE[key] = {"A_full": A_full, "y": y_flat}
    blob = _ACSF_SK_EVAL_CACHE[key]
    try:
        phi = _slice_acsf_sk_design(
            blob["A_full"],
            M=int(M),
            W=int(W),
            M_full=M_full,
            W_full=W_full,
        )
    except ValueError as exc:
        print(
            f"  Warning: ACSF_sk validation design slice failed for "
            f"M={M} W={W}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return None, None
    return phi, np.asarray(blob["y"], dtype=float)


def _ml_weights_and_cost(
    phi: np.ndarray,
    y: np.ndarray,
    *,
    ridge: float = 0.0,
) -> Tuple[np.ndarray, float]:
    """Max-likelihood (or ridge) weights and residual SSE ``C(ŵ)=‖y−φŵ‖²``."""
    phi = np.asarray(phi, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    n_feat = int(phi.shape[1])
    if ridge > 0.0:
        gram = phi.T @ phi + float(ridge) * np.eye(n_feat, dtype=float)
        w = np.linalg.solve(gram, phi.T @ y)
    else:
        w, _, _, _ = np.linalg.lstsq(phi, y, rcond=1e-12)
    C_hat = float(np.sum((y - phi @ w) ** 2))
    return np.asarray(w, dtype=float).ravel(), C_hat


def compute_log_model_evidence_for_linear_model(
    model_name: str,
    *,
    tau: float,
    best_fit_dir: str = "best_fit_params",
) -> Dict[str, float]:
    """
    Log model evidence for POD_energy / ACSF_hoppings_sk at temperature weight ``τ``.

    Uses the **validation/test** design matrix ``φ`` and
    ``C(ŵ) = ‖y − φ ŵ‖²`` at the least-squares (POD) or ridge (ACSF_sk,
    ``λ=0.1`` matching ``fit_acsf_linear_hopping``) max-likelihood weights
    fit on that same validation split.  Prior width ``L`` is taken from
    ``best_fit_params`` bounds when available.
    """
    out = {
        "log_model_evidence": float("nan"),
        "C_hat": float("nan"),
        "N": float("nan"),
        "M": float("nan"),
        "tau": float(tau),
        "L": float("nan"),
        "log_det_phiTphi": float("nan"),
    }

    phi: Optional[np.ndarray] = None
    y: Optional[np.ndarray] = None
    ridge = 0.0
    if model_name.startswith("POD_energy"):
        phi = _load_pod_eval_design_matrix(model_name)
        if phi is None:
            return out
        _atoms, y = _load_pod_eval_xy()
    elif model_name.startswith("ACSF_hoppings_sk"):
        mw = acsf_mw_from_model(model_name)
        if mw is None:
            return out
        m_val, w_val = mw
        phi, y = _load_acsf_sk_eval_design_and_y(M=m_val, W=w_val)
        if phi is None or y is None:
            return out
        ridge = 0.1  # matches ``fit_acsf_linear_hopping`` default used in training
    else:
        print(
            f"  Warning: log model evidence only implemented for POD_energy / "
            f"ACSF_hoppings_sk (got {model_name!r})",
            file=sys.stderr,
            flush=True,
        )
        return out

    if y.size != phi.shape[0]:
        n_use = int(min(y.size, phi.shape[0]))
        print(
            f"  Warning: y length {y.size} != φ rows {phi.shape[0]} for "
            f"{model_name!r}; using first {n_use}.",
            file=sys.stderr,
            flush=True,
        )
        y = y[:n_use]
        phi = phi[:n_use, :]

    M = int(phi.shape[1])
    if M < 1:
        return out

    L = 2.0e4  # default POD / ACSF_sk uniform bound width (±1e4)
    bf_path = _best_fit_params_path(model_name, best_fit_dir)
    if bf_path is not None and os.path.isfile(bf_path):
        try:
            bf = np.load(bf_path, allow_pickle=True)
            if "bounds" in bf.files:
                L_bf = _prior_width_from_bounds(bf["bounds"], M)
                if np.isfinite(L_bf) and L_bf > 0.0:
                    L = float(L_bf)
        except Exception:
            pass

    _w, C_hat = _ml_weights_and_cost(phi, y, ridge=ridge)
    N = int(phi.shape[0])
    log_det = _log_det_phiTphi(phi)
    lme = log_model_evidence_from_linear_fit(
        C_hat,
        N=N,
        M=M,
        tau=float(tau),
        log_det_phiTphi=log_det,
        L=float(L),
    )
    out.update(
        {
            "log_model_evidence": lme,
            "C_hat": C_hat,
            "N": float(N),
            "M": float(M),
            "L": float(L),
            "log_det_phiTphi": float(log_det),
        }
    )
    return out


def log_model_evidence_at_min_miscalibration(
    metrics_path: str,
    model_name: str,
    *,
    best_fit_dir: str = "best_fit_params",
) -> Dict[str, float]:
    """Log model evidence at the temperature weight minimizing miscalibration."""
    cv, miscal, _, _ = metric_at_min_miscalibration(metrics_path, "nll")
    empty = {
        "log_model_evidence": float("nan"),
        "C_hat": float("nan"),
        "N": float("nan"),
        "M": float("nan"),
        "tau": float(cv) if np.isfinite(cv) else float("nan"),
        "L": float("nan"),
        "log_det_phiTphi": float("nan"),
        "control_value": float(cv) if np.isfinite(cv) else float("nan"),
        "miscalibration_area": float(miscal) if np.isfinite(miscal) else float("nan"),
    }
    if not np.isfinite(cv):
        return empty
    stats = compute_log_model_evidence_for_linear_model(
        model_name,
        tau=float(cv),
        best_fit_dir=best_fit_dir,
    )
    stats["control_value"] = float(cv)
    stats["miscalibration_area"] = float(miscal)
    return stats


def mcmc_pickle_nearest_temperature(
    model_name: str,
    T_weight: float,
    ensemble_root: str = "ensembles",
    *,
    require_ypred: bool = False,
) -> Optional[str]:
    """Path of the MCMC pickle whose temperature weight is nearest ``T_weight``."""
    files = discover_mcmc_files(model_name, ensemble_root)
    if not files:
        return None
    T_weight = float(T_weight)
    # Prefer nearest T first; only scan further if ypred is required and missing.
    ranked = sorted(files, key=lambda tp: abs(float(tp[0]) - T_weight))
    if not require_ypred:
        return ranked[0][1]
    for _t, path in ranked:
        if _pickle_has_usable_ypred(path):
            return path
    return ranked[0][1]


def _pickle_has_usable_ypred(path: str) -> bool:
    """True if the pickle has non-empty train or test ensemble predictions."""
    # Fast path: empty / checkpoint-only pickles are much smaller than those
    # with (n_samples × n_obs) prediction arrays.
    try:
        size = os.path.getsize(path)
    except OSError:
        return False
    if size < 8_000_000:
        # Still verify — small models can have compact predictions.
        pass
    try:
        with open(path, "rb") as f:
            d = pickle.load(f)
    except Exception:
        return False
    for key in ("ypred_samples_test", "ypred_samples"):
        yp = d.get(key)
        if isinstance(yp, dict) and yp:
            return True
    return False


def _split_ypred_ydata(
    d: Dict[str, Any],
    split: str,
) -> Tuple[Optional[Any], Optional[Dict[str, Any]]]:
    """
    Return ``(ypred, ydata)`` for ``split`` in ``{"test", "train", "full"}``.

    Train predictions are taken from ``ypred_samples`` when present.  If that
    field holds *full*-dataset predictions (more columns than the test set),
    train columns are the complement of the test indices in ``xdata``.
    """
    split = str(split).lower()
    if split == "test":
        yp = d.get("ypred_samples_test")
        yd = d.get("ydata_test")
        if isinstance(yp, dict) and yp and isinstance(yd, dict) and yd:
            return yp, yd
        return None, None

    if split == "full":
        yp = d.get("ypred_samples")
        yd = d.get("ydata")
        if isinstance(yp, dict) and yp and isinstance(yd, dict) and yd:
            return yp, yd
        return None, None

    if split != "train":
        return None, None

    yp_full = d.get("ypred_samples")
    yd_full = d.get("ydata")
    yp_test = d.get("ypred_samples_test")
    yd_test = d.get("ydata_test")
    xd_full = d.get("xdata")
    xd_test = d.get("xdata_test")

    if not (isinstance(yp_full, dict) and yp_full and isinstance(yd_full, dict) and yd_full):
        return None, None

    # If there is no test split, treat full as train.
    if not (isinstance(yp_test, dict) and yp_test and isinstance(yd_test, dict)):
        return yp_full, yd_full

    # Try to column-slice full → train (complement of test) for energy-like layouts.
    if isinstance(xd_full, dict) and isinstance(xd_test, dict):
        yp_train: Dict[str, Any] = {}
        yd_train: Dict[str, Any] = {}
        ok = True
        for key in yp_full:
            if key == "forces":
                continue
            if key not in yd_full or key not in xd_full or key not in xd_test:
                ok = False
                break
            ix_test = _test_indices_in_full_x(xd_full[key], xd_test[key])
            if ix_test is None:
                ok = False
                break
            Y = _ensemble_predictions_to_matrix(yp_full[key])
            n_full = len(xd_full[key]) if hasattr(xd_full[key], "__len__") else Y.shape[1]
            if Y.ndim != 2 or Y.shape[1] != n_full:
                y_flat = (
                    _flatten_reference_hoppings(yd_full[key])
                    if key == "hopping"
                    else np.asarray(yd_full[key], dtype=float).ravel()
                )
                if Y.shape[1] == y_flat.size and Y.shape[1] != len(ix_test):
                    yp_train[key] = Y
                    yd_train[key] = yd_full[key]
                    continue
                ok = False
                break
            train_ix = [i for i in range(n_full) if i not in set(ix_test)]
            if not train_ix:
                ok = False
                break
            yp_train[key] = Y[:, train_ix]
            y_arr = np.asarray(yd_full[key], dtype=float).ravel()
            if y_arr.size == n_full:
                yd_train[key] = y_arr[train_ix]
            else:
                ok = False
                break
        if ok and yp_train:
            return yp_train, yd_train

    return yp_full, yd_full


def _test_indices_in_full_x(x_full: Any, x_test: Any) -> Optional[List[int]]:
    """Map test entries to indices in the full dataset (object identity or numeric)."""
    if x_full is None or x_test is None:
        return None
    if isinstance(x_full, list) and isinstance(x_test, list):
        if len(x_test) > len(x_full):
            return None
        idx_map = {id(a): i for i, a in enumerate(x_full)}
        try:
            return [idx_map[id(a)] for a in x_test]
        except KeyError:
            return None
    try:
        xf = np.asarray(x_full, dtype=float)
        xt = np.asarray(x_test, dtype=float)
    except Exception:
        return None
    if xf.ndim == 1:
        xf = xf.reshape(-1, 1)
    if xt.ndim == 1:
        xt = xt.reshape(-1, 1)
    if xt.ndim != 2 or xf.ndim != 2 or xt.shape[1] != xf.shape[1]:
        return None
    idx: List[int] = []
    for r in range(len(xt)):
        dist = np.max(np.abs(xf - xt[r]), axis=1)
        m = np.where(dist < 1e-9)[0]
        if len(m) != 1:
            return None
        idx.append(int(m[0]))
    return idx


def _ensemble_params_matrix(ensemble: Any) -> Optional[np.ndarray]:
    """Stack ensemble parameter blocks into ``(n_members, k)``."""
    if not isinstance(ensemble, dict) or not ensemble:
        return None
    cols = []
    n_members = None
    for key in sorted(ensemble.keys()):
        arr = np.asarray(ensemble[key], dtype=float)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2:
            return None
        if n_members is None:
            n_members = int(arr.shape[0])
        elif int(arr.shape[0]) != n_members:
            return None
        cols.append(arr)
    if not cols:
        return None
    return np.hstack(cols)


def _best_fit_params_path(model_name: str, best_fit_dir: str = "best_fit_params") -> Optional[str]:
    """Resolve a best-fit NPZ path for ``model_name`` when present."""
    direct = os.path.join(best_fit_dir, f"{model_name}_best_fit_params.npz")
    if os.path.isfile(direct):
        return direct
    # POD_energy folders encode a hash; best-fit files use ncoeff + hash.
    pod_hash = _pod_hash_from_model_name(model_name) if model_name.startswith("POD_energy") else None
    if pod_hash:
        matches = sorted(
            glob.glob(os.path.join(best_fit_dir, f"POD_energy_*_{pod_hash}_best_fit_params.npz"))
        )
        if matches:
            return matches[0]
    # Safe slug variants (e.g. REBO+KC → REBO_Kolmogorov in metrics, but ensemble keeps +).
    safe = re.sub(r"[^\w.\-]+", "_", model_name)
    alt = os.path.join(best_fit_dir, f"{safe}_best_fit_params.npz")
    if os.path.isfile(alt):
        return alt
    return None


def _theta_hat_index_from_best_fit(
    ensemble: Any,
    model_name: str,
    best_fit_dir: str = "best_fit_params",
) -> Optional[int]:
    """
    Index of the ensemble member nearest the training best-fit parameters.

    Used when train-set predictions are not stored in the MCMC pickle (default
    EMCEE ``--eval`` is test-only).
    """
    Theta = _ensemble_params_matrix(ensemble)
    if Theta is None or Theta.size == 0:
        return None
    path = _best_fit_params_path(model_name, best_fit_dir)
    if path is None:
        return None
    try:
        bf = np.load(path)
        if "params" in bf:
            theta = np.asarray(bf["params"], dtype=float).ravel()
        else:
            # Concatenate arrays in sorted key order excluding metadata.
            keys = sorted(k for k in bf.files if k not in ("allow_pickle",))
            if not keys:
                return None
            theta = np.concatenate([np.asarray(bf[k], dtype=float).ravel() for k in keys])
    except Exception:
        return None
    if theta.size != Theta.shape[1]:
        # Try matching by truncating / pad — only accept exact.
        return None
    d2 = np.sum((Theta - theta[None, :]) ** 2, axis=1)
    if not np.any(np.isfinite(d2)):
        return None
    return int(np.nanargmin(d2))


def compute_bic_for_mcmc_pickle(
    path: str,
    *,
    T_weight: float,
    target: str,
    T0_ref: float = 1.0,
    theta_hat_on: str = "eval",
    model_name: Optional[str] = None,
    best_fit_dir: str = "best_fit_params",
) -> Dict[str, float]:
    """
    BIC at one MCMC temperature weight from ensemble predictions.

    BIC always uses the **validation/test** split for ``C``, ``n``, and ``L̂``
    (requires ``ypred_samples_test`` / ``ydata_test``).

    Parameters
    ----------
    theta_hat_on :
        ``"eval"`` (default) — ``θ̂ = argmin C`` on the validation/test split
        (same split as ``L̂``).
        ``"train"`` — ``θ̂`` from training data (argmin of train SSE when train
        predictions exist; otherwise nearest ensemble member to the training
        best-fit parameters), with ``L̂`` still on the validation/test set.
    """
    out = {
        "bic": float("nan"),
        "aic": float("nan"),
        "rmse": float("nan"),
        "C_min": float("nan"),
        "lnL": float("nan"),
        "n": float("nan"),
        "k": float("nan"),
        "T": float("nan"),
        "T_weight": float(T_weight),
        "theta_hat_on": str(theta_hat_on),
        "theta_hat_source": "",
    }
    try:
        d = load_ensemble_pickle(path)
    except Exception as exc:
        print(
            f"  Warning: could not load ensemble pickle for BIC ({path}): {exc}",
            file=sys.stderr,
            flush=True,
        )
        return out

    T0 = float(T0_ref) if np.isfinite(float(T0_ref)) and float(T0_ref) > 0.0 else 1.0
    T = float(T_weight) * T0
    k = _n_params_from_ensemble_dict(d.get("ensemble"))

    # Validation/test split only for BIC likelihood / cost / n.
    yp_test, yd_test = _split_ypred_ydata(d, "test")
    if yp_test is None or not isinstance(yd_test, dict):
        print(
            f"  Warning: no validation/test ypred/ydata for BIC ({path})",
            file=sys.stderr,
            flush=True,
        )
        return out
    costs_test = _ensemble_cost_per_member(yp_test, yd_test, target)
    if costs_test.size == 0 or not np.any(np.isfinite(costs_test)):
        return out
    n = _n_observations_from_ydata(yd_test, target)

    if str(theta_hat_on).lower() == "train":
        idx: Optional[int] = None
        source = ""
        yp_train, yd_train = _split_ypred_ydata(d, "train")
        if yp_train is not None and isinstance(yd_train, dict):
            costs_train = _ensemble_cost_per_member(yp_train, yd_train, target)
            if costs_train.size == costs_test.size and np.any(np.isfinite(costs_train)):
                idx = int(np.nanargmin(costs_train))
                source = "train_ypred"
        if idx is None and model_name:
            idx = _theta_hat_index_from_best_fit(
                d.get("ensemble"), model_name, best_fit_dir=best_fit_dir,
            )
            if idx is not None:
                source = "best_fit_nearest"
        if idx is None or idx < 0 or idx >= costs_test.size:
            return out
        C_hat = float(costs_test[idx])
        lnL = ln_normalized_likelihood_from_cost(C_hat, n=n, T=T)
        bic = bic_from_cost(C_hat, n=n, k=k, T=T)
        aic = aic_from_cost(C_hat, k=k, T=T)
        rmse = rmse_from_cost(C_hat, n=n)
        out.update(
            {
                "bic": bic,
                "aic": aic,
                "rmse": rmse,
                "C_min": C_hat,
                "lnL": float(lnL),
                "n": float(n),
                "k": float(k),
                "T": T,
                "theta_hat_source": source,
                "theta_hat_index": float(idx),
            }
        )
        return out

    # Default: θ̂ = argmin C on the validation/test split.
    C_min = float(np.nanmin(costs_test))
    lnL = ln_normalized_likelihood_from_cost(C_min, n=n, T=T)
    bic = bic_from_cost(C_min, n=n, k=k, T=T)
    aic = aic_from_cost(C_min, k=k, T=T)
    rmse = rmse_from_cost(C_min, n=n)
    out.update(
        {
            "bic": bic,
            "aic": aic,
            "rmse": rmse,
            "C_min": C_min,
            "lnL": float(lnL),
            "n": float(n),
            "k": float(k),
            "T": T,
            "theta_hat_source": "eval_argmin",
        }
    )
    return out


def bic_at_min_miscalibration(
    metrics_path: str,
    model_name: str,
    *,
    target: str,
    ensemble_root: str = "ensembles",
    T0_ref: Optional[float] = None,
    theta_hat_on: str = "eval",
    best_fit_dir: str = "best_fit_params",
) -> Dict[str, float]:
    """BIC at the temperature weight that minimizes miscalibration area."""
    cv, miscal, _, _ = metric_at_min_miscalibration(metrics_path, "nll")
    empty = {
        "bic": float("nan"),
        "aic": float("nan"),
        "rmse": float("nan"),
        "C_min": float("nan"),
        "lnL": float("nan"),
        "n": float("nan"),
        "k": float("nan"),
        "T": float("nan"),
        "T_weight": float(cv) if np.isfinite(cv) else float("nan"),
        "miscalibration_area": float(miscal) if np.isfinite(miscal) else float("nan"),
        "control_value": float(cv) if np.isfinite(cv) else float("nan"),
        "theta_hat_on": str(theta_hat_on),
        "theta_hat_source": "",
    }
    if not np.isfinite(cv):
        return empty
    pkl = mcmc_pickle_nearest_temperature(
        model_name, float(cv), ensemble_root, require_ypred=True,
    )
    if pkl is None or not os.path.isfile(pkl):
        return empty
    if T0_ref is None:
        try:
            meta = json.loads(str(np.load(metrics_path, allow_pickle=True)["meta_json"]))
            T0_ref = float(meta.get("T0_ref", 1.0))
        except Exception:
            T0_ref = resolve_T0_ref(model_name, target, ensemble_root)
    stats = compute_bic_for_mcmc_pickle(
        pkl,
        T_weight=float(cv),
        target=target,
        T0_ref=float(T0_ref),
        theta_hat_on=theta_hat_on,
        model_name=model_name,
        best_fit_dir=best_fit_dir,
    )
    stats["miscalibration_area"] = float(miscal)
    stats["control_value"] = float(cv)
    return stats


def aic_at_min_miscalibration(
    metrics_path: str,
    model_name: str,
    *,
    target: str,
    ensemble_root: str = "ensembles",
    T0_ref: Optional[float] = None,
    theta_hat_on: str = "eval",
    best_fit_dir: str = "best_fit_params",
) -> Dict[str, float]:
    """AIC at the temperature weight that minimizes miscalibration area."""
    return bic_at_min_miscalibration(
        metrics_path,
        model_name,
        target=target,
        ensemble_root=ensemble_root,
        T0_ref=T0_ref,
        theta_hat_on=theta_hat_on,
        best_fit_dir=best_fit_dir,
    )


def rmse_at_min_miscalibration(
    metrics_path: str,
    model_name: str,
    *,
    target: str,
    ensemble_root: str = "ensembles",
    T0_ref: Optional[float] = None,
    theta_hat_on: str = "eval",
    best_fit_dir: str = "best_fit_params",
) -> Dict[str, float]:
    """
    Validation/test RMSE at max-likelihood θ̂ for the best-calibration temperature.

    ``θ̂ = argmin C`` on the eval split (test when present);
    ``RMSE = √(C_min / n)``.
    """
    return bic_at_min_miscalibration(
        metrics_path,
        model_name,
        target=target,
        ensemble_root=ensemble_root,
        T0_ref=T0_ref,
        theta_hat_on=theta_hat_on,
        best_fit_dir=best_fit_dir,
    )


def _bic_baseline_stats(
    metrics_dir: str,
    *,
    technique: str,
    plot_target: str,
    model_name: str,
    legend_label: str,
    ensemble_root: str = "ensembles",
    theta_hat_on: str = "eval",
    best_fit_dir: str = "best_fit_params",
) -> Optional[Dict[str, float]]:
    """BIC / ``k`` at min-miscalibration for a baseline model (REBO+KC, LETB, …)."""
    path = metrics_npz_path(metrics_dir, model_name, technique, plot_target)
    if not os.path.isfile(path):
        safe = re.sub(r"[^\w.\-]+", "_", model_name)
        alt = os.path.join(
            metrics_dir,
            f"calibration_{safe}_{technique}_{plot_target}.npz",
        )
        path = alt if os.path.isfile(alt) else path
    if not os.path.isfile(path):
        print(
            f"  {legend_label} BIC reference skipped (no metrics at {path})",
            flush=True,
        )
        return None
    stats = bic_at_min_miscalibration(
        path,
        model_name,
        target=plot_target,
        ensemble_root=ensemble_root,
        theta_hat_on=theta_hat_on,
        best_fit_dir=best_fit_dir,
    )
    bic = float(stats.get("bic", float("nan")))
    k = float(stats.get("k", float("nan")))
    if not np.isfinite(bic):
        print(
            f"  {legend_label} BIC reference skipped (non-finite BIC)",
            flush=True,
        )
        return None
    print(
        f"  {legend_label} BIC reference @ min miscalibration: "
        f"{bic:.4f}  k={int(k) if np.isfinite(k) else -1}  "
        f"(control={stats.get('control_value', float('nan')):g}, "
        f"theta_hat_on={theta_hat_on}, source={stats.get('theta_hat_source', '')})",
        flush=True,
    )
    return {
        "bic": float(bic),
        "k": float(k),
        "C_min": float(stats.get("C_min", float("nan"))),
        "n": float(stats.get("n", float("nan"))),
        "T": float(stats.get("T", float("nan"))),
        "control_value": float(stats.get("control_value", float("nan"))),
    }


def _bic_reference_hline(
    metrics_dir: str,
    *,
    technique: str,
    plot_target: str,
    model_name: str,
    legend_label: str,
    ensemble_root: str = "ensembles",
    theta_hat_on: str = "eval",
    best_fit_dir: str = "best_fit_params",
) -> Optional[Tuple[float, str]]:
    """Return ``(BIC, legend_label)`` at min-miscalibration for a baseline model."""
    stats = _bic_baseline_stats(
        metrics_dir,
        technique=technique,
        plot_target=plot_target,
        model_name=model_name,
        legend_label=legend_label,
        ensemble_root=ensemble_root,
        theta_hat_on=theta_hat_on,
        best_fit_dir=best_fit_dir,
    )
    if stats is None:
        return None
    return float(stats["bic"]), legend_label


def _letb_bic_reference_hline(
    metrics_dir: str,
    *,
    technique: str,
    plot_target: str = "hopping",
    model_name: str = "LETB",
    ensemble_root: str = "ensembles",
    theta_hat_on: str = "eval",
) -> Optional[Tuple[float, str]]:
    return _bic_reference_hline(
        metrics_dir,
        technique=technique,
        plot_target=plot_target,
        model_name=model_name,
        legend_label="LETB",
        ensemble_root=ensemble_root,
        theta_hat_on=theta_hat_on,
    )


def _rebo_kc_bic_reference_hline(
    metrics_dir: str,
    *,
    technique: str,
    plot_target: str = "energy",
    model_name: str = "REBO+Kolmogorov_Crespi",
    ensemble_root: str = "ensembles",
    theta_hat_on: str = "eval",
) -> Optional[Tuple[float, str]]:
    return _bic_reference_hline(
        metrics_dir,
        technique=technique,
        plot_target=plot_target,
        model_name=model_name,
        legend_label="REBO+KC",
        ensemble_root=ensemble_root,
        theta_hat_on=theta_hat_on,
    )


def _rmse_reference_hline(
    metrics_dir: str,
    *,
    technique: str,
    plot_target: str,
    model_name: str,
    legend_label: str,
    ensemble_root: str = "ensembles",
    theta_hat_on: str = "eval",
    best_fit_dir: str = "best_fit_params",
) -> Optional[Tuple[float, str]]:
    """Return ``(RMSE, legend_label)`` at min-miscalibration for a baseline model."""
    path = metrics_npz_path(metrics_dir, model_name, technique, plot_target)
    if not os.path.isfile(path):
        safe = re.sub(r"[^\w.\-]+", "_", model_name)
        alt = os.path.join(
            metrics_dir,
            f"calibration_{safe}_{technique}_{plot_target}.npz",
        )
        path = alt if os.path.isfile(alt) else path
    if not os.path.isfile(path):
        print(
            f"  {legend_label} RMSE reference skipped (no metrics at {path})",
            flush=True,
        )
        return None
    stats = rmse_at_min_miscalibration(
        path,
        model_name,
        target=plot_target,
        ensemble_root=ensemble_root,
        theta_hat_on=theta_hat_on,
        best_fit_dir=best_fit_dir,
    )
    rmse = float(stats.get("rmse", float("nan")))
    if not np.isfinite(rmse):
        print(
            f"  {legend_label} RMSE reference skipped (non-finite RMSE)",
            flush=True,
        )
        return None
    print(
        f"  {legend_label} RMSE reference @ min miscalibration: "
        f"{rmse:.6g}  (control={stats.get('control_value', float('nan')):g}, "
        f"C={stats.get('C_min', float('nan')):.4g}, n={int(stats.get('n', 0))})",
        flush=True,
    )
    return float(rmse), legend_label


def _letb_rmse_reference_hline(
    metrics_dir: str,
    *,
    technique: str,
    plot_target: str = "hopping",
    model_name: str = "LETB",
    ensemble_root: str = "ensembles",
    theta_hat_on: str = "eval",
) -> Optional[Tuple[float, str]]:
    return _rmse_reference_hline(
        metrics_dir,
        technique=technique,
        plot_target=plot_target,
        model_name=model_name,
        legend_label="LETB",
        ensemble_root=ensemble_root,
        theta_hat_on=theta_hat_on,
    )


def _rebo_kc_rmse_reference_hline(
    metrics_dir: str,
    *,
    technique: str,
    plot_target: str = "energy",
    model_name: str = "REBO+Kolmogorov_Crespi",
    ensemble_root: str = "ensembles",
    theta_hat_on: str = "eval",
) -> Optional[Tuple[float, str]]:
    return _rmse_reference_hline(
        metrics_dir,
        technique=technique,
        plot_target=plot_target,
        model_name=model_name,
        legend_label="REBO+KC",
        ensemble_root=ensemble_root,
        theta_hat_on=theta_hat_on,
    )


def _ensemble_prediction_and_reference(
    ypred_samples: Any,
    ydata: Dict[str, Any],
    target: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(Y, y_flat)`` with ``Y`` shape ``(n_members, n_obs)``."""
    key = "energy" if target == "energy" else "hopping"
    if not isinstance(ypred_samples, dict) or key not in ypred_samples:
        return np.empty((0, 0), dtype=float), np.empty(0, dtype=float)
    if key == "hopping":
        y_flat = _flatten_reference_hoppings(ydata[key])
        Y = _ensemble_predictions_to_matrix(ypred_samples[key])
    else:
        y_flat = np.asarray(ydata[key], dtype=float).ravel()
        Y = _ensemble_predictions_to_matrix(ypred_samples[key])
    if Y.ndim != 2 or Y.shape[0] == 0 or Y.shape[1] == 0 or y_flat.size == 0:
        return np.empty((0, 0), dtype=float), np.empty(0, dtype=float)
    if y_flat.size != Y.shape[1]:
        L = int(min(y_flat.size, Y.shape[1]))
        y_flat = y_flat[:L]
        Y = Y[:, :L]
    return Y, y_flat


def pointwise_log_likelihood_from_residuals(
    Y: np.ndarray,
    y_flat: np.ndarray,
    T: float,
) -> np.ndarray:
    """
    Pointwise log-likelihood under the EMCEE Boltzmann likelihood.

    With joint ``log L(θ) = −C(θ)/T`` and ``C = Σ_i (y_i − f_i)²``::

        log p(y_i | θ_s) = −(y_i − f_{s,i})² / T
    """
    T = float(T)
    if not (np.isfinite(T) and T > 0.0):
        return np.empty((0, 0), dtype=float)
    return -(Y - y_flat[None, :]) ** 2 / T


def waic_from_pointwise_log_likelihood(
    log_lik: np.ndarray,
    *,
    scale: str = "deviance",
) -> Dict[str, float]:
    """
    Compute WAIC via ``arviz.waic`` from a ``(n_samples, n_obs)`` log-likelihood.

    Returns deviance-scale WAIC by default (``−2 · elpd_waic``), comparable to BIC
    (lower is better), plus ``elpd_waic``, ``p_waic``, and standard error.
    """
    out = {
        "waic": float("nan"),
        "elpd_waic": float("nan"),
        "p_waic": float("nan"),
        "waic_se": float("nan"),
        "warning": 0.0,
    }
    try:
        import arviz as az
    except ImportError as exc:
        print(
            f"  Warning: arviz is required for WAIC ({exc})",
            file=sys.stderr,
            flush=True,
        )
        return out
    ll = np.asarray(log_lik, dtype=float)
    if ll.ndim != 2 or ll.shape[0] == 0 or ll.shape[1] == 0:
        return out
    if not np.any(np.isfinite(ll)):
        return out
    # ArviZ expects (chain, draw, observation).
    idata = az.from_dict(log_likelihood={"y": ll[None, :, :]})
    try:
        w = az.waic(idata, scale=scale)
    except Exception as exc:
        print(f"  Warning: az.waic failed: {exc}", file=sys.stderr, flush=True)
        return out
    # For scale="deviance", arviz stores the deviance estimate in ``elpd_waic``.
    estimate = float(getattr(w, "elpd_waic", float("nan")))
    se = float(getattr(w, "se", float("nan")))
    p_waic = float(getattr(w, "p_waic", float("nan")))
    warn = bool(getattr(w, "warning", False))
    if scale == "deviance":
        waic_dev = estimate
        elpd = -0.5 * estimate if np.isfinite(estimate) else float("nan")
        se_dev = se
    elif scale == "log":
        elpd = estimate
        waic_dev = -2.0 * estimate if np.isfinite(estimate) else float("nan")
        se_dev = 2.0 * se if np.isfinite(se) else float("nan")
    else:  # negative_log
        elpd = -estimate if np.isfinite(estimate) else float("nan")
        waic_dev = 2.0 * estimate if np.isfinite(estimate) else float("nan")
        se_dev = 2.0 * se if np.isfinite(se) else float("nan")
    out.update(
        {
            "waic": float(waic_dev),
            "elpd_waic": float(elpd),
            "p_waic": float(p_waic),
            "waic_se": float(se_dev) if np.isfinite(se_dev) else float("nan"),
            "warning": 1.0 if warn else 0.0,
        }
    )
    return out


def compute_waic_for_mcmc_pickle(
    path: str,
    *,
    T_weight: float,
    target: str,
    T0_ref: float = 1.0,
) -> Dict[str, float]:
    """WAIC at one MCMC temperature from ensemble test/eval predictions."""
    out = {
        "waic": float("nan"),
        "elpd_waic": float("nan"),
        "p_waic": float("nan"),
        "waic_se": float("nan"),
        "n": float("nan"),
        "T": float("nan"),
        "T_weight": float(T_weight),
        "warning": 0.0,
    }
    try:
        d = load_ensemble_pickle(path)
    except Exception as exc:
        print(
            f"  Warning: could not load ensemble pickle for WAIC ({path}): {exc}",
            file=sys.stderr,
            flush=True,
        )
        return out
    try:
        yp, yd, _xd = _pick_ypred_ydata_xdata(d)
    except Exception as exc:
        print(
            f"  Warning: could not extract ypred/ydata for WAIC ({path}): {exc}",
            file=sys.stderr,
            flush=True,
        )
        return out
    if yp is None or not isinstance(yd, dict):
        return out
    Y, y_flat = _ensemble_prediction_and_reference(yp, yd, target)
    if Y.size == 0 or y_flat.size == 0:
        return out
    T0 = float(T0_ref) if np.isfinite(float(T0_ref)) and float(T0_ref) > 0.0 else 1.0
    T = float(T_weight) * T0
    log_lik = pointwise_log_likelihood_from_residuals(Y, y_flat, T)
    stats = waic_from_pointwise_log_likelihood(log_lik, scale="deviance")
    out.update(stats)
    out["n"] = float(y_flat.size)
    out["T"] = T
    return out


def waic_at_min_miscalibration(
    metrics_path: str,
    model_name: str,
    *,
    target: str,
    ensemble_root: str = "ensembles",
    T0_ref: Optional[float] = None,
) -> Dict[str, float]:
    """WAIC at the temperature weight that minimizes miscalibration area."""
    cv, miscal, _, _ = metric_at_min_miscalibration(metrics_path, "nll")
    empty = {
        "waic": float("nan"),
        "elpd_waic": float("nan"),
        "p_waic": float("nan"),
        "waic_se": float("nan"),
        "n": float("nan"),
        "T": float("nan"),
        "T_weight": float(cv) if np.isfinite(cv) else float("nan"),
        "miscalibration_area": float(miscal) if np.isfinite(miscal) else float("nan"),
        "control_value": float(cv) if np.isfinite(cv) else float("nan"),
        "warning": 0.0,
    }
    if not np.isfinite(cv):
        return empty
    pkl = mcmc_pickle_nearest_temperature(
        model_name, float(cv), ensemble_root, require_ypred=True,
    )
    if pkl is None or not os.path.isfile(pkl):
        return empty
    if T0_ref is None:
        try:
            meta = json.loads(str(np.load(metrics_path, allow_pickle=True)["meta_json"]))
            T0_ref = float(meta.get("T0_ref", 1.0))
        except Exception:
            T0_ref = resolve_T0_ref(model_name, target, ensemble_root)
    stats = compute_waic_for_mcmc_pickle(
        pkl, T_weight=float(cv), target=target, T0_ref=float(T0_ref),
    )
    stats["miscalibration_area"] = float(miscal)
    stats["control_value"] = float(cv)
    return stats


def _waic_reference_hline(
    metrics_dir: str,
    *,
    technique: str,
    plot_target: str,
    model_name: str,
    legend_label: str,
    ensemble_root: str = "ensembles",
) -> Optional[Tuple[float, str]]:
    """Return ``(WAIC, legend_label)`` at min-miscalibration for a baseline model."""
    path = metrics_npz_path(metrics_dir, model_name, technique, plot_target)
    if not os.path.isfile(path):
        safe = re.sub(r"[^\w.\-]+", "_", model_name)
        alt = os.path.join(
            metrics_dir,
            f"calibration_{safe}_{technique}_{plot_target}.npz",
        )
        path = alt if os.path.isfile(alt) else path
    if not os.path.isfile(path):
        print(
            f"  {legend_label} WAIC reference skipped (no metrics at {path})",
            flush=True,
        )
        return None
    stats = waic_at_min_miscalibration(
        path,
        model_name,
        target=plot_target,
        ensemble_root=ensemble_root,
    )
    waic = float(stats.get("waic", float("nan")))
    if not np.isfinite(waic):
        print(
            f"  {legend_label} WAIC reference skipped (non-finite WAIC)",
            flush=True,
        )
        return None
    print(
        f"  {legend_label} WAIC reference @ min miscalibration: "
        f"{waic:.4f}  (control={stats.get('control_value', float('nan')):g}, "
        f"p_waic={stats.get('p_waic', float('nan')):.4g})",
        flush=True,
    )
    return float(waic), legend_label


def _letb_waic_reference_hline(
    metrics_dir: str,
    *,
    technique: str,
    plot_target: str = "hopping",
    model_name: str = "LETB",
    ensemble_root: str = "ensembles",
) -> Optional[Tuple[float, str]]:
    return _waic_reference_hline(
        metrics_dir,
        technique=technique,
        plot_target=plot_target,
        model_name=model_name,
        legend_label="LETB",
        ensemble_root=ensemble_root,
    )


def _rebo_kc_waic_reference_hline(
    metrics_dir: str,
    *,
    technique: str,
    plot_target: str = "energy",
    model_name: str = "REBO+Kolmogorov_Crespi",
    ensemble_root: str = "ensembles",
) -> Optional[Tuple[float, str]]:
    return _waic_reference_hline(
        metrics_dir,
        technique=technique,
        plot_target=plot_target,
        model_name=model_name,
        legend_label="REBO+KC",
        ensemble_root=ensemble_root,
    )


# -----------------------------------------------------------------------------
# Ensemble pickle I/O and path discovery
# -----------------------------------------------------------------------------


def default_temperature_grid(target: str) -> np.ndarray:
    if target == "energy":
        return np.array(
            [
                1e-5,
                1e-3,
                0.01,
                0.1,
                0.2,
                0.5,
                1,
                1.5,
                2.0,
                3,
                4,
                5,
                7,
                10,
                15,
                20,
                30,
                50,
            ],
            dtype=float,
        )
    return np.array(
        [
            1e-3,
            0.01,
            0.1,
            0.5,
            1,
            1.5,
            2.0,
            3,
            5,
            10,
            20,
            30,
            50,
            100,
            150,
            200,
            300,
            500,
        ],
        dtype=float,
    )


def default_p_grid() -> np.ndarray:
    return np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], dtype=float)


_RE_MCMC_T = re.compile(r"_ensemble_T_([^/]+)\.pkl$")
_RE_SUB_P = re.compile(r"_SubSamp_ensemble_p_([^/]+)\.pkl$")
_RE_POD_INDEX_LABEL = re.compile(r"^POD_energy_POD_index_(\d+)_", re.I)
_RE_ACSF_MW = re.compile(r"^ACSF_hoppings(?:_sk)?_M_(\d+)_W_(\d+)$", re.I)


def _similar_ensemble_folder_names(
    model_name: str,
    ensemble_dir: str,
    *,
    limit: int = 8,
) -> List[str]:
    """Return ensemble subfolder names that partially match ``model_name``."""
    root = Path(ensemble_dir)
    if not root.is_dir():
        return []
    needle = model_name.lower()
    scored: List[Tuple[int, str]] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        name = child.name
        low = name.lower()
        if needle in low or low in needle:
            scored.append((0, name))
            continue
        # Same M/W tag but different ACSF variant (e.g. missing ``_sk``).
        mw = re.search(r"m[_\-](\d+)[_\-]w[_\-](\d+)", needle, re.I)
        if mw and re.search(
            rf"m[_\-]{mw.group(1)}[_\-]w[_\-]{mw.group(2)}", low, re.I,
        ):
            scored.append((1, name))
    scored.sort(key=lambda t: (t[0], t[1]))
    return [name for _, name in scored[:limit]]


def discover_mcmc_files(model_name: str, ensemble_dir: str = "ensembles") -> List[Tuple[float, str]]:
    """Return sorted (T_weight, path) for existing MCMC ensemble pickles."""
    folder = os.path.join(ensemble_dir, model_name)
    pattern = os.path.join(glob.escape(folder), f"{glob.escape(model_name)}_ensemble_T_*.pkl")
    out: List[Tuple[float, str]] = []
    for path in glob.glob(pattern):
        m = _RE_MCMC_T.search(path.replace("\\", "/"))
        if not m:
            continue
        try:
            t = float(m.group(1))
        except ValueError:
            continue
        out.append((t, path))
    out.sort(key=lambda x: x[0])
    return out


def expand_model_patterns(
    model_patterns: Sequence[str],
    ensemble_dir: str = "ensembles",
) -> List[str]:
    """Expand ``--models`` entries that contain glob wildcards.

    Each pattern is matched against immediate subdirectories of ``ensemble_dir``
    (the ensemble folder names).  Patterns without ``*``, ``?``, or ``[`` are
    passed through unchanged.
    """
    expanded: List[str] = []
    for pattern in model_patterns:
        if any(ch in pattern for ch in "*?[]"):
            search = os.path.join(ensemble_dir, pattern)
            matches = sorted(
                os.path.basename(os.path.normpath(p))
                for p in glob.glob(search)
                if os.path.isdir(p)
            )
            if not matches:
                print(
                    f"Warning: no ensemble folders match pattern {pattern!r} "
                    f"under {ensemble_dir!r}",
                    file=sys.stderr,
                )
            expanded.extend(matches)
        else:
            expanded.append(pattern)

    seen: set[str] = set()
    out: List[str] = []
    for name in expanded:
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out


def discover_subsamp_files(model_name: str, ensemble_dir: str = "ensembles") -> List[Tuple[float, str]]:
    """Return sorted (p, path) for SubSamp ensemble pickles."""
    folder = os.path.join(ensemble_dir, model_name)
    pattern = os.path.join(glob.escape(folder), f"{glob.escape(model_name)}_SubSamp_ensemble_p_*.pkl")
    out: List[Tuple[float, str]] = []
    for path in glob.glob(pattern):
        m = _RE_SUB_P.search(path.replace("\\", "/"))
        if not m:
            continue
        try:
            p = float(m.group(1))
        except ValueError:
            continue
        out.append((p, path))
    out.sort(key=lambda x: x[0])
    return out


def common_model_label(model_names: Sequence[str]) -> str:
    """
    Shared underscore-delimited prefix across ensemble folder names.

    Examples
    --------
    >>> common_model_label([
    ...     "POD_energy_POD_index_0_09fdb1c2",
    ...     "POD_energy_POD_index_9_e5aa13cf",
    ... ])
    'POD_energy_POD_index'
    >>> common_model_label([
    ...     "ACSF_hoppings_sk_M_12_W_0",
    ...     "ACSF_hoppings_sk_M_10_W_6",
    ... ])
    'ACSF_hoppings_sk'
    """
    names = [str(n).strip() for n in model_names if str(n).strip()]
    if not names:
        return ""
    if len(names) == 1:
        return names[0]
    token_lists = [n.split("_") for n in names]
    common: List[str] = []
    for parts in zip(*token_lists):
        if len(set(parts)) == 1:
            common.append(parts[0])
        else:
            break
    return "_".join(common) if common else names[0]


def _safe_filename_slug(s: str) -> str:
    """Filesystem-safe slug for model-family labels in figure names."""
    return re.sub(r"[^\w.\-]+", "_", str(s)).strip("_")


def load_ensemble_pickle(path: str) -> Dict[str, Any]:
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except (EOFError, pickle.UnpicklingError) as exc:
        # Bad file on disk (empty, truncated, or corrupt) — not a metrics-code bug.
        size = os.path.getsize(path) if os.path.isfile(path) else None
        print(
            "[pickle] failed to load ensemble pickle "
            "(empty, truncated, or corrupt — e.g. interrupted MCMC save):\n"
            f"  path: {path}\n"
            f"  size_bytes: {size}\n"
            f"  error: {type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        raise


def _pick_ypred_ydata_xdata(d: Dict[str, Any]) -> Tuple[Any, Dict[str, Any], Optional[Dict[str, Any]]]:
    """Prefer test-set ensemble predictions and matching references.

    Ensemble pickles from ``EMCEE_generate_ensemble`` / SubSamp store
    ``ypred_samples_test`` alongside ``ydata_test`` / ``xdata_test``.  When those
    are present, all calibration metrics and diagnostics use the **test** split
    so scores match the predictions.  Otherwise fall back to the full/train
    payload (``ypred_samples``, ``ydata``, ``xdata``).
    """
    yp_test = d.get("ypred_samples_test")
    if isinstance(yp_test, dict) and yp_test:
        yd_test = d.get("ydata_test")
        if isinstance(yd_test, dict) and yd_test:
            return yp_test, yd_test, d.get("xdata_test") or d.get("xdata")
    return d["ypred_samples"], d["ydata"], d.get("xdata")


def detect_target_from_pkl(path: str) -> Optional[str]:
    """Return 'energy' or 'hopping' by inspecting prediction keys in one pickle."""
    try:
        d = load_ensemble_pickle(path)
        yp_test = d.get("ypred_samples_test")
        keys = set(yp_test.keys()) if isinstance(yp_test, dict) and yp_test else set()
        if not keys:
            keys = set(d.get("ypred_samples", {}) or {})
        if "energy" in keys:
            return "energy"
        if "hopping" in keys:
            return "hopping"
    except Exception:
        pass
    return None


def detect_target_from_model_name(model_name: str) -> Optional[str]:
    """Heuristic target from ensemble folder name when pickles are unavailable."""
    if model_name.startswith("ACSF_hoppings"):
        return "hopping"
    if model_name.startswith("POD_energy"):
        return "energy"
    if model_name in ("MK",) or model_name.startswith(
        ("intralayer_LETB", "interlayer_LETB", "LETB_")
    ):
        return "hopping"
    if model_name.startswith(
        ("Tersoff", "TETB_POD", "TETB_energy", "DRIP", "Kolmogorov", "REBO")
    ):
        return "energy"
    return None


def resolve_target_for_model(
    model_name: str,
    *,
    target_arg: Optional[str],
    ensemble_root: str,
    metrics_dir: str,
    technique: str,
) -> str:
    """Choose ``energy`` vs ``hopping`` for metrics I/O (matches ``--calculate`` auto-detect)."""
    if target_arg is not None:
        return target_arg
    for tgt in ("hopping", "energy"):
        if os.path.isfile(metrics_npz_path(metrics_dir, model_name, technique, tgt)):
            return tgt
    inferred = detect_target_from_model_name(model_name)
    if inferred is not None:
        return inferred
    if technique == "mcmc":
        discovered = discover_mcmc_files(model_name, ensemble_root)
    else:
        discovered = discover_subsamp_files(model_name, ensemble_root)
    for _, pkl_path in discovered:
        if os.path.isfile(pkl_path):
            tgt = detect_target_from_pkl(pkl_path)
            if tgt is not None:
                return tgt
    return "energy"


def discover_control_grid(
    model_name: str,
    technique: str,
    ensemble_root: str,
    *,
    auto_discover: bool,
    temperatures: Optional[str],
    p_values: Optional[str],
    target: str,
) -> Tuple[np.ndarray, List[str], str]:
    """Return (control_values, pickle_paths, control_name) for metric sweeps."""
    if technique == "mcmc":
        if auto_discover:
            discovered = discover_mcmc_files(model_name, ensemble_root)
            if not discovered:
                return np.array([], dtype=float), [], "temperature"
            control_values = np.array([t for t, _ in discovered], dtype=float)
            paths = [path for _, path in discovered]
        else:
            tv = _parse_float_list(temperatures)
            if tv is None:
                tv = default_temperature_grid(target)
            control_values = tv
            paths = [
                os.path.join(
                    ensemble_root,
                    model_name,
                    f"{model_name}_ensemble_T_{t}.pkl",
                )
                for t in control_values
            ]
        return control_values, paths, "temperature"

    if auto_discover:
        discovered = discover_subsamp_files(model_name, ensemble_root)
        if not discovered:
            return np.array([], dtype=float), [], "p"
        control_values = np.array([pp for pp, _ in discovered], dtype=float)
        paths = [path for _, path in discovered]
    else:
        pv = _parse_float_list(p_values)
        if pv is None:
            pv = default_p_grid()
        control_values = pv
        paths = [
            os.path.join(
                ensemble_root,
                model_name,
                f"{model_name}_SubSamp_ensemble_p_{pp}.pkl",
            )
            for pp in control_values
        ]
    return control_values, paths, "p"


def _paths_for_stored_control_grid(
    model_name: str,
    technique: str,
    ensemble_root: str,
    control_values: np.ndarray,
    *,
    auto_discover: bool,
    temperatures: Optional[str],
    p_values: Optional[str],
    target: str,
) -> List[Optional[str]]:
    """Map each stored control value to its ensemble pickle path (or ``None``)."""
    grid_cv, grid_paths, _ = discover_control_grid(
        model_name,
        technique,
        ensemble_root,
        auto_discover=auto_discover,
        temperatures=temperatures,
        p_values=p_values,
        target=target,
    )
    path_by_cv = {float(cv): path for cv, path in zip(grid_cv, grid_paths)}
    return [path_by_cv.get(float(cv)) for cv in np.asarray(control_values, dtype=float)]


def npz_needs_metric_refresh(path: str, metric_key: str) -> bool:
    """True when saved metrics lack a usable array for ``metric_key``."""
    if not os.path.isfile(path):
        return False
    z = np.load(path, allow_pickle=True)
    if metric_key not in z.files:
        return True
    values = np.asarray(z[metric_key], dtype=float)
    return not np.any(np.isfinite(values))


def npz_needs_likelihood_refresh(path: str) -> bool:
    """Backward-compatible wrapper for likelihood column refresh checks."""
    return npz_needs_metric_refresh(path, "likelihood")


def npz_needs_bootstrap_std_refresh(path: str) -> bool:
    """True when saved metrics lack bootstrap standard-deviation columns."""
    if not os.path.isfile(path):
        return False
    z = np.load(path, allow_pickle=True)
    for key in CALIBRATION_SCALAR_METRICS:
        if metric_std_key(key) not in z.files:
            return True
    return False


def refresh_metric_column_in_npz(
    model_name: str,
    technique: str,
    target: str,
    metrics_path: str,
    metric_key: str,
    *,
    ensemble_root: str,
    auto_discover: bool,
    temperatures: Optional[str],
    p_values: Optional[str],
    no_t0_fit: bool,
    z_reference_temperature: float,
    sanitize: Optional[Any] = None,
) -> bool:
    """Fill or replace one metric column in an existing calibration NPZ."""
    if not os.path.isfile(metrics_path):
        return False

    z = np.load(metrics_path, allow_pickle=True)
    control_values = np.asarray(z["control_values"], dtype=float)
    paths = _paths_for_stored_control_grid(
        model_name,
        technique,
        ensemble_root,
        control_values,
        auto_discover=auto_discover,
        temperatures=temperatures,
        p_values=p_values,
        target=target,
    )
    if not any(p and os.path.isfile(p) for p in paths):
        print(
            f"Cannot refresh {metric_key} in {metrics_path}: no ensemble pickles.",
            file=sys.stderr,
        )
        return False

    meta = json.loads(str(z["meta_json"][()]))
    T0_ref = float(meta.get("T0_ref", 1.0))
    if not no_t0_fit:
        T0_ref = resolve_T0_ref(model_name, target, ensemble_root)

    values = np.full(control_values.size, np.nan, dtype=float)
    std_key = metric_std_key(metric_key)
    std_values = np.full(control_values.size, np.nan, dtype=float)
    n_ok = 0
    for i, (cv, path) in enumerate(zip(control_values, paths)):
        if path is None or not os.path.isfile(path):
            continue
        T_for_z = float(cv) if technique == "mcmc" else float(z_reference_temperature)
        try:
            m = compute_metrics_one_file(path, target, technique, T_for_z, T0_ref)
            val = m[metric_key]
            if sanitize is not None:
                val = sanitize(val)
            values[i] = float(val)
            std_values[i] = float(m.get(std_key, np.nan))
            n_ok += 1
        except Exception as exc:
            print(
                f"  skip {metric_key} refresh {os.path.basename(path)}: "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
            )

    if n_ok == 0:
        print(f"No {metric_key} values refreshed for {metrics_path}", file=sys.stderr)
        return False

    skip_keys = {metric_key, std_key}
    arrays = {key: np.asarray(z[key]) for key in z.files if key not in skip_keys}
    if metric_key == "likelihood":
        arrays[metric_key] = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    else:
        arrays[metric_key] = values
    arrays[std_key] = std_values
    np.savez_compressed(metrics_path, **arrays)
    print(
        f"Refreshed {metric_key} in {metrics_path} "
        f"({n_ok}/{control_values.size} grid points)",
        flush=True,
    )
    return True


def refresh_likelihood_in_npz(
    model_name: str,
    technique: str,
    target: str,
    metrics_path: str,
    *,
    ensemble_root: str,
    auto_discover: bool,
    temperatures: Optional[str],
    p_values: Optional[str],
    no_t0_fit: bool,
    z_reference_temperature: float,
) -> bool:
    """Fill or replace the ``likelihood`` column in an existing calibration NPZ."""
    return refresh_metric_column_in_npz(
        model_name,
        technique,
        target,
        metrics_path,
        "likelihood",
        ensemble_root=ensemble_root,
        auto_discover=auto_discover,
        temperatures=temperatures,
        p_values=p_values,
        no_t0_fit=no_t0_fit,
        z_reference_temperature=z_reference_temperature,
        sanitize=_sanitize_likelihood,
    )


def refresh_loo_log_predictive_likelihood_in_npz(
    model_name: str,
    technique: str,
    target: str,
    metrics_path: str,
    *,
    ensemble_root: str,
    auto_discover: bool,
    temperatures: Optional[str],
    p_values: Optional[str],
    no_t0_fit: bool,
    z_reference_temperature: float,
) -> bool:
    """Fill or replace the LOO log predictive likelihood column in a calibration NPZ."""
    return refresh_metric_column_in_npz(
        model_name,
        technique,
        target,
        metrics_path,
        LOO_LOG_PREDICTIVE_KEY,
        ensemble_root=ensemble_root,
        auto_discover=auto_discover,
        temperatures=temperatures,
        p_values=p_values,
        no_t0_fit=no_t0_fit,
        z_reference_temperature=z_reference_temperature,
    )


def ensure_metrics_npz(
    model_name: str,
    technique: str,
    target: str,
    *,
    ensemble_root: str,
    metrics_dir: str,
    auto_discover: bool,
    temperatures: Optional[str],
    p_values: Optional[str],
    no_t0_fit: bool,
    z_reference_temperature: float,
) -> Optional[str]:
    """Create calibration metrics NPZ from ensemble pickles if it is missing."""
    out = metrics_npz_path(metrics_dir, model_name, technique, target)
    if os.path.isfile(out):
        refresh_kwargs = dict(
            ensemble_root=ensemble_root,
            auto_discover=auto_discover,
            temperatures=temperatures,
            p_values=p_values,
            no_t0_fit=no_t0_fit,
            z_reference_temperature=z_reference_temperature,
        )
        if npz_needs_bootstrap_std_refresh(out):
            print(
                f"Refreshing bootstrap metric uncertainties in {out} …",
                flush=True,
            )
            control_values, paths, control_name = discover_control_grid(
                model_name,
                technique,
                ensemble_root,
                auto_discover=auto_discover,
                temperatures=temperatures,
                p_values=p_values,
                target=target,
            )
            if control_values.size > 0 and any(os.path.isfile(p) for p in paths):
                T0_ref = 1.0 if no_t0_fit else resolve_T0_ref(
                    model_name, target, ensemble_root,
                )
                run_calculate(
                    model_name,
                    technique,
                    target,
                    control_values,
                    paths,
                    control_name,
                    T0_ref,
                    metrics_dir,
                    z_reference_temperature,
                )
            return out if os.path.isfile(out) else None
        if npz_needs_likelihood_refresh(out):
            refresh_likelihood_in_npz(
                model_name, technique, target, out, **refresh_kwargs,
            )
        if npz_needs_metric_refresh(out, LOO_LOG_PREDICTIVE_KEY):
            refresh_loo_log_predictive_likelihood_in_npz(
                model_name, technique, target, out, **refresh_kwargs,
            )
        return out

    control_values, paths, control_name = discover_control_grid(
        model_name,
        technique,
        ensemble_root,
        auto_discover=auto_discover,
        temperatures=temperatures,
        p_values=p_values,
        target=target,
    )
    if control_values.size == 0 or not any(os.path.isfile(p) for p in paths):
        print(
            f"Cannot create metrics file: no {technique} ensemble pickles for "
            f"{model_name!r} under {ensemble_root!r}",
            file=sys.stderr,
        )
        return None

    print(f"Missing metrics file: {out} — computing from ensembles …", flush=True)
    T0_ref = 1.0 if no_t0_fit else resolve_T0_ref(model_name, target, ensemble_root)
    run_calculate(
        model_name,
        technique,
        target,
        control_values,
        paths,
        control_name,
        T0_ref,
        metrics_dir,
        z_reference_temperature,
    )
    return out if os.path.isfile(out) else None


# -----------------------------------------------------------------------------
# Per-target metric computation
# -----------------------------------------------------------------------------


def _metrics_hopping(
    ypred_samples: Any,
    ydata: Dict[str, Any],
    T_weight: float,
    T0_ref: float,
) -> Dict[str, Any]:
    key = "hopping"
    y_flat = _flatten_reference_hoppings(ydata[key])
    Y = _ensemble_predictions_to_matrix(ypred_samples[key])
    if Y.ndim != 2 or Y.shape[1] == 0:
        empty = _empty_calibration_scalar_metrics()
        return {
            **empty,
            "y_ref": y_flat,
            "y_mean": None,
            "y_std": None,
            "forecasts": None,
        }
    if y_flat.size != Y.shape[1]:
        L = int(min(y_flat.size, Y.shape[1]))
        print(
            f"  Warning: hopping reference length {y_flat.size} != "
            f"ensemble width {Y.shape[1]}; truncating to {L}",
            file=sys.stderr,
            flush=True,
        )
        y_flat = y_flat[:L]
        Y = Y[:, :L]
    mean_pred = np.mean(Y, axis=0)
    y_std = np.std(Y, axis=0)
    scalars, scalar_stds = _bootstrap_calibration_scalar_metrics(
        Y, y_flat, T_weight, T0_ref,
    )
    F = Y.T
    return {
        **scalars,
        **scalar_stds,
        "y_ref": y_flat,
        "y_mean": mean_pred,
        "y_std": y_std,
        "forecasts": F,
    }


def _energy_atom_counts_per_config(
    xdata: Optional[Dict[str, Any]],
    n_configs: int,
) -> np.ndarray:
    """Atoms per structure for ``ydata['energy'][:n_configs]`` (eV/atom normalization).

    ``DataLoader.train_test_split`` keeps ``xdata['energy'][i]`` aligned with
    ``ydata['energy'][i]``.  Using a single ``len(xdata['energy'][0])`` for every
    column is wrong when atom counts vary (e.g. supercell size) and can silently
    default to ``1.0`` if ``xdata['energy'][0]`` is not an ``Atoms`` instance,
    which leaves **total** energies on the plot (orders of magnitude too large).
    """
    nat = np.ones(max(int(n_configs), 0), dtype=float)
    if n_configs <= 0:
        return nat
    if xdata is None or "energy" not in xdata:
        return nat
    xv = xdata["energy"]
    if isinstance(xv, (list, tuple)):
        for i in range(min(int(n_configs), len(xv))):
            try:
                nat[i] = float(len(xv[i]))
            except Exception:
                nat[i] = 1.0
        return nat
    try:
        n0 = float(len(xv[0]))
        nat[:] = n0
    except Exception:
        pass
    return nat


def _metrics_energy(
    ypred_samples: Any,
    ydata: Dict[str, Any],
    xdata: Optional[Dict[str, Any]],
    T_weight: float,
    T0_ref: float,
) -> Dict[str, Any]:
    key = "energy"
    ye = np.asarray(ydata[key], dtype=float).ravel()
    yp = np.asarray(ypred_samples[key], dtype=float)
    if yp.ndim == 1:
        yp = yp.reshape(1, -1)
    # ``evaluate_ensemble`` stacks rows = ensemble members, cols = configurations.
    if yp.ndim == 2 and yp.shape[1] != ye.size and yp.shape[0] == ye.size:
        yp = yp.T
    n_x = 0
    if xdata is not None and "energy" in xdata:
        xv0 = xdata["energy"]
        if isinstance(xv0, (list, tuple)):
            n_x = len(xv0)
    L = int(min(ye.size, yp.shape[1], n_x)) if n_x else int(min(ye.size, yp.shape[1]))
    if L <= 0:
        empty = _empty_calibration_scalar_metrics()
        return {
            **empty,
            "y_ref": np.array([], dtype=float),
            "y_mean": None,
            "y_std": None,
            "forecasts": None,
        }
    ye = ye[:L]
    yp = yp[:, :L]
    nat = _energy_atom_counts_per_config(xdata, L)
    if L > 5 and np.all(nat == 1.0):
        print(
            "[plot_bayes_factor] warning: energy metrics used N_atoms=1 for every "
            "configuration (check pickle has aligned ``xdata_test['energy']`` list).",
            file=sys.stderr,
        )
    # Per-atom totals; same convention as PES parity (total energy / N_atoms).
    ypred_per_atom = yp / nat[np.newaxis, :]
    ydata_per_atom = ye / nat
    mean_pred = np.mean(ypred_per_atom, axis=0)
    y_std = np.std(ypred_per_atom, axis=0)
    scalars, scalar_stds = _bootstrap_calibration_scalar_metrics(
        ypred_per_atom, ydata_per_atom, T_weight, T0_ref,
    )
    F = ypred_per_atom.T
    return {
        **scalars,
        **scalar_stds,
        "y_ref": ydata_per_atom,
        "y_mean": mean_pred,
        "y_std": y_std,
        "forecasts": F,
    }


def compute_metrics_one_file(
    path: str,
    target: str,
    technique: str,
    T_weight_for_z: float,
    T0_ref: float,
) -> Dict[str, Any]:
    """Load one pickle and return metric dict + raw arrays for diagnostics."""
    d = load_ensemble_pickle(path)
    ypred, ydata, xdata = _pick_ypred_ydata_xdata(d)
    if target == "hopping":
        return _metrics_hopping(ypred, ydata, T_weight_for_z, T0_ref)
    if target == "energy":
        return _metrics_energy(ypred, ydata, xdata, T_weight_for_z, T0_ref)
    raise ValueError(f"target must be 'energy' or 'hopping', got {target!r}")


def resolve_T0_ref(
    model_name: str,
    target: str,
    ensemble_dir: str = "ensembles",
) -> float:
    """Return T0 scaling for Z.

    Reads ``T0_ref.json`` written by ``EMCEE_generate_ensemble.py`` from the
    model's ensemble directory.  Falls back to ``1.0`` without invoking LAMMPS
    or any external calculation when the sidecar is absent.
    """
    sidecar = os.path.join(ensemble_dir, model_name, "T0_ref.json")
    if os.path.isfile(sidecar):
        try:
            with open(sidecar) as f:
                data = json.load(f)
            t0 = float(data["T0_ref"])
            if np.isfinite(t0) and t0 > 0:
                return t0
        except Exception as e:
            print(f"Warning: could not read {sidecar}: {e}", file=sys.stderr)
    return 1.0


# -----------------------------------------------------------------------------
# Sweeps: calculate + save
# -----------------------------------------------------------------------------


def metrics_npz_path(
    metrics_dir: str,
    model_name: str,
    technique: str,
    target: str,
) -> str:
    safe = re.sub(r"[^\w.\-]+", "_", model_name)
    return os.path.join(
        metrics_dir,
        f"calibration_{safe}_{technique}_{target}.npz",
    )


def run_calculate(
    model_name: str,
    technique: str,
    target: str,
    control_values: np.ndarray,
    paths_by_control: Sequence[str],
    control_name: str,
    T0_ref: float,
    metrics_dir: str,
    z_reference_temperature: float,
) -> str:
    """Compute metrics along the grid and save compressed NPZ. Returns output path."""
    n = len(control_values)
    metric_arrays: Dict[str, np.ndarray] = {}
    for key in CALIBRATION_SCALAR_METRICS:
        metric_arrays[key] = np.full(n, np.nan, dtype=float)
        metric_arrays[metric_std_key(key)] = np.full(n, np.nan, dtype=float)

    for i, (cv, path) in enumerate(zip(control_values, paths_by_control)):
        if not os.path.isfile(path):
            print(f"  skip missing: {path}", file=sys.stderr)
            continue
        if technique == "mcmc":
            T_for_z = float(cv)
        else:
            T_for_z = float(z_reference_temperature)
        try:
            m = compute_metrics_one_file(path, target, technique, T_for_z, T0_ref)
        except Exception as exc:
            print(
                f"  skip {os.path.basename(path)}: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            continue
        for key in CALIBRATION_SCALAR_METRICS:
            val = m[key]
            if key == "likelihood":
                val = _sanitize_likelihood(val)
            metric_arrays[key][i] = val
            metric_arrays[metric_std_key(key)][i] = m.get(metric_std_key(key), np.nan)

    out = metrics_npz_path(metrics_dir, model_name, technique, target)
    os.makedirs(metrics_dir, exist_ok=True)
    meta = {
        "model_name": model_name,
        "technique": technique,
        "target": target,
        "control_name": control_name,
        "T0_ref": float(T0_ref),
        "z_reference_temperature": float(z_reference_temperature),
    }
    save_payload: Dict[str, Any] = {
        "control_values": control_values.astype(float),
        "control_name": np.array(control_name),
        "meta_json": np.array(json.dumps(meta)),
    }
    for key in CALIBRATION_SCALAR_METRICS:
        save_payload[key] = metric_arrays[key]
        save_payload[metric_std_key(key)] = metric_arrays[metric_std_key(key)]
    np.savez_compressed(out, **save_payload)
    print(f"Wrote {out}")
    return out


def _miscalibration_on_discovered_grid(
    control_values: np.ndarray,
    paths_by_control: Sequence[str],
    technique: str,
    target: str,
    T0_ref: float,
    z_reference_temperature: float,
    metrics_path: Optional[str] = None,
) -> np.ndarray:
    """Per-grid-point miscalibration area aligned with ``control_values``."""
    cv = np.asarray(control_values, dtype=float)
    n = int(cv.size)
    miscal = np.full(n, np.nan, dtype=float)
    if metrics_path and os.path.isfile(metrics_path):
        d = load_metrics_npz(metrics_path)
        cv_saved = np.asarray(d["control_values"], dtype=float)
        miscal_saved = np.asarray(d["miscalibration_area"], dtype=float)
        from_saved = True
        for i, c in enumerate(cv):
            hits = np.where(np.isclose(cv_saved, c, rtol=0.0, atol=1e-6))[0]
            if hits.size != 1:
                from_saved = False
                break
            miscal[i] = miscal_saved[hits[0]]
        if from_saved and np.any(np.isfinite(miscal)):
            return miscal
        miscal[:] = np.nan

    for i, (c, path) in enumerate(zip(cv, paths_by_control)):
        if not os.path.isfile(path):
            continue
        T_for_z = float(c) if technique == "mcmc" else float(z_reference_temperature)
        try:
            m = compute_metrics_one_file(path, target, technique, T_for_z, T0_ref)
            miscal[i] = m["miscalibration_area"]
        except Exception as exc:
            print(
                f"  [diagnostics] skip {os.path.basename(path)}: "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
    return miscal


def _index_min_miscalibration(
    control_values: np.ndarray,
    paths_by_control: Sequence[str],
    technique: str,
    target: str,
    T0_ref: float,
    z_reference_temperature: float,
    metrics_path: Optional[str] = None,
) -> Optional[int]:
    """Grid index with smallest finite miscalibration area on the discovered grid."""
    cv = np.asarray(control_values, dtype=float)
    miscal = _miscalibration_on_discovered_grid(
        cv,
        paths_by_control,
        technique,
        target,
        T0_ref,
        z_reference_temperature,
        metrics_path=metrics_path,
    )
    valid = np.isfinite(cv) & np.isfinite(miscal)
    if not np.any(valid):
        return None
    return int(np.argmin(np.where(valid, miscal, np.inf)))


def _resolve_diagnostic_index(
    technique: str,
    control_values: np.ndarray,
    temperatures_arg: Optional[str],
    p_values_arg: Optional[str],
    diagnostic_index_arg: Optional[int],
    *,
    paths_by_control: Optional[Sequence[str]] = None,
    target: Optional[str] = None,
    T0_ref: float = 1.0,
    z_reference_temperature: float = 1.0,
    metrics_path: Optional[str] = None,
) -> int:
    """Pick grid index for ``--diagnostics``.

    For MCMC, if ``--temperatures`` parses to at least one float, the first
    value selects the closest ``T`` in ``control_values`` (overrides
    ``--diagnostic-index``).  For ``subsamp``, the same applies to the first
    value in ``--p-values``.  Otherwise use ``diagnostic_index_arg`` if set,
    else the grid point with minimum ``miscalibration_area``, else the middle
    of the grid.
    """
    cv = np.asarray(control_values, dtype=float)
    n = int(cv.size)
    if n <= 0:
        return 0
    if technique == "mcmc":
        tv = _parse_float_list(temperatures_arg)
        if tv is not None and tv.size > 0:
            T_req = float(tv[0])
            return int(np.argmin(np.abs(cv - T_req)))
    elif technique == "subsamp":
        pv = _parse_float_list(p_values_arg)
        if pv is not None and pv.size > 0:
            p_req = float(pv[0])
            return int(np.argmin(np.abs(cv - p_req)))
    if diagnostic_index_arg is not None:
        return int(np.clip(int(diagnostic_index_arg), 0, n - 1))
    if (
        paths_by_control is not None
        and target is not None
        and len(paths_by_control) == n
    ):
        idx = _index_min_miscalibration(
            cv,
            paths_by_control,
            technique,
            target,
            T0_ref,
            z_reference_temperature,
            metrics_path=metrics_path,
        )
        if idx is not None:
            return idx
    return n // 2


def run_diagnostics_plots(
    model_name: str,
    technique: str,
    target: str,
    control_name: str,
    control_values: np.ndarray,
    paths_by_control: Sequence[str],
    T0_ref: float,
    figures_dir: str,
    z_reference_temperature: float,
    diagnostic_index: Optional[int] = None,
    metrics_path: Optional[str] = None,
) -> None:
    """Parity, PIT QQ, standardized-residual QQ/histograms, and std vs |error| at one grid point."""
    if diagnostic_index is None:
        diagnostic_index = len(control_values) // 2
    diagnostic_index = int(np.clip(diagnostic_index, 0, len(control_values) - 1))
    cv = control_values[diagnostic_index]
    path = paths_by_control[diagnostic_index]
    if not os.path.isfile(path):
        print(f"Diagnostics: file missing {path}", file=sys.stderr)
        return
    if technique == "mcmc":
        T_for_z = float(cv)
    else:
        T_for_z = float(z_reference_temperature)
    m = compute_metrics_one_file(path, target, technique, T_for_z, T0_ref)
    y_ref = m["y_ref"]
    y_mean = m["y_mean"]
    y_std = m["y_std"]
    if y_mean is None or y_std is None:
        print("Diagnostics: insufficient data for plots", file=sys.stderr)
        return

    sub = os.path.join(figures_dir, model_name)
    os.makedirs(sub, exist_ok=True)
    ctrl_tag = f"{technique}_{control_name}_{cv:g}".replace(".", "p")

    plt.figure(figsize=(6, 5))
    plt.errorbar(y_ref, y_mean, yerr=y_std, fmt="o", ms=3, alpha=0.7)
    lims = np.linspace(
        float(np.nanmin(y_ref)), float(np.nanmax(y_ref)), 50
    )
    plt.plot(lims, lims, "k-", lw=1)
    if target == "energy":
        plt.xlabel("Reference energy / atom (eV)")
        plt.ylabel("Ensemble mean ± std (eV / atom)")
    else:
        plt.xlabel("Reference")
        plt.ylabel("Ensemble mean ± std")
    plt.title(f"{model_name} ({target}) {control_name}={cv:g}")
    plt.tight_layout()
    p1 = os.path.join(sub, f"{model_name}_{ctrl_tag}_parity.png")
    plt.savefig(p1, dpi=150)
    plt.close()

    abs_err = np.abs(y_mean - y_ref)
    plt.figure(figsize=(6, 5))
    plt.scatter(abs_err, y_std, s=8, alpha=0.6)
    mx = max(float(np.nanmax(abs_err)), float(np.nanmax(y_std)))
    if mx > 0:
        plt.plot([0, mx], [0, mx], "k--", lw=1)
    plt.xlabel("|error| (MAE per point)")
    plt.ylabel("Ensemble std")
    plt.title(f"{model_name} spread vs error ({control_name}={cv:g})")
    plt.tight_layout()
    p2 = os.path.join(sub, f"{model_name}_{ctrl_tag}_std_vs_abserr.png")
    plt.savefig(p2, dpi=150)
    plt.close()

    F = m.get("forecasts")
    p3 = None
    p4 = None
    p4b = None
    p5 = None
    if F is not None and np.asarray(F).size > 0:
        predictive_q, empirical_q = pit_qq_curve(y_ref, F)
        fig, ax = plt.subplots(figsize=(6, 5))
        # x = empirical, y = predictive (same construction as multi-T QQ).
        ax.plot(empirical_q, predictive_q, "o", ms=3, alpha=0.7)
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.fill_between(
            empirical_q,
            empirical_q,
            predictive_q,
            alpha=0.25,
            color="C0",
            linewidth=0,
        )
        ax.set_xlabel("empirical quantiles", fontdict=CSFONT)
        ax.set_ylabel("predictive quantiles", fontdict=CSFONT)
        fig.tight_layout()
        p3 = os.path.join(sub, f"{model_name}_{ctrl_tag}_pit_qq.png")
        fig.savefig(p3, dpi=150)
        plt.close(fig)

        ens_q, obs_q, _, n_excl = standardized_residual_qq_quantiles(y_ref, F)
        if n_excl:
            print(
                f"  standardized QQ: excluded {n_excl}/{y_ref.size} points "
                "with degenerate ensemble spread",
                file=sys.stderr,
            )
        qq_lim = STANDARDIZED_QQ_LIM
        in_range = (
            (ens_q >= -qq_lim)
            & (ens_q <= qq_lim)
            & (obs_q >= -qq_lim)
            & (obs_q <= qq_lim)
        )
        ens_q_plot = ens_q[in_range]
        obs_q_plot = obs_q[in_range]
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(ens_q_plot, obs_q_plot, "o", ms=3, alpha=0.7, label="QQ")
        lims = np.linspace(-qq_lim, qq_lim, 50)
        ax.plot(lims, lims, "k--", lw=1, label="ideal")
        if ens_q_plot.size > 0:
            ax.fill_between(
                ens_q_plot, ens_q_plot, obs_q_plot, alpha=0.25, color="C0", linewidth=0
            )
        ax.set_xlim(-qq_lim, qq_lim)
        ax.set_ylim(-qq_lim, qq_lim)
        ax.set_xlabel("ensemble standardized quantiles", fontdict=CSFONT)
        ax.set_ylabel("empirical quantiles", fontdict=CSFONT)
        ax.legend(prop={"family": CSFONT["fontname"], "size": CSFONT["size"]})
        fig.tight_layout()
        p4 = os.path.join(sub, f"{model_name}_{ctrl_tag}_standardized_residual_qq.png")
        fig.savefig(p4, dpi=150)
        plt.close(fig)

        try:
            z_pred, z_emp, _ = standardized_residual_samples(y_ref, F)
        except ValueError as exc:
            print(f"  standardized hist: skip ({exc})", file=sys.stderr)
            z_pred = z_emp = None
        if z_pred is not None and z_emp is not None and z_pred.size and z_emp.size:
            # Shared bins; density=True → ∫ hist = 1.  Restrict the x-range to
            # bins where either density exceeds 0.01 (drop sparse tails).
            z_pred_f = z_pred[np.isfinite(z_pred)]
            z_emp_f = z_emp[np.isfinite(z_emp)]
            z_all = np.concatenate([z_pred_f, z_emp_f])
            if z_all.size:
                lo = float(np.min(z_all))
                hi = float(np.max(z_all))
                if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                    lo, hi = -STANDARDIZED_QQ_LIM, STANDARDIZED_QQ_LIM
                # Probe density on a fine grid, then keep the largest contiguous
                # run of bins with dens > 0.01 (drops sparse far tails).
                n_probe = 200
                bins = np.linspace(lo, hi, n_probe + 1)
                dens_pred, _ = np.histogram(z_pred_f, bins=bins, density=True)
                dens_emp, _ = np.histogram(z_emp_f, bins=bins, density=True)
                dens_max = np.maximum(dens_pred, dens_emp)
                above = dens_max > 0.01
                keep = np.flatnonzero(above)
                if keep.size:
                    splits = np.flatnonzero(np.diff(keep) > 1) + 1
                    runs = np.split(keep, splits)
                    keep = max(runs, key=len)
                    x_lo = float(bins[int(keep[0])])
                    x_hi = float(bins[int(keep[-1]) + 1])
                    if x_hi <= x_lo:
                        x_lo, x_hi = lo, hi
                else:
                    x_lo, x_hi = lo, hi
                # Plot on the visible window; density uses the full sample size
                # so ∫ over all ℝ remains 1 (out-of-window mass is not renormalized).
                n_bins_view = int(np.clip(np.sqrt(max(z_emp_f.size, 10)), 25, 60))
                bins_view = np.linspace(x_lo, x_hi, n_bins_view + 1)
                widths = np.diff(bins_view)
                counts_pred, _ = np.histogram(z_pred_f, bins=bins_view)
                counts_emp, _ = np.histogram(z_emp_f, bins=bins_view)
                dens_pred_v = counts_pred / max(z_pred_f.size, 1) / widths
                dens_emp_v = counts_emp / max(z_emp_f.size, 1) / widths
                # Tighten once more on the view bins (fine probe → view may still
                # leave edge bins just below the 0.01 threshold visually).
                above_v = np.maximum(dens_pred_v, dens_emp_v) > 0.01
                keep_v = np.flatnonzero(above_v)
                if keep_v.size:
                    splits_v = np.flatnonzero(np.diff(keep_v) > 1) + 1
                    runs_v = np.split(keep_v, splits_v)
                    keep_v = max(runs_v, key=len)
                    x_lo = float(bins_view[int(keep_v[0])])
                    x_hi = float(bins_view[int(keep_v[-1]) + 1])
                centers = 0.5 * (bins_view[:-1] + bins_view[1:])
                fig, ax = plt.subplots(figsize=(6, 5))
                ax.bar(
                    centers,
                    dens_pred_v,
                    width=widths,
                    align="center",
                    alpha=0.45,
                    color="C0",
                    label="predictive",
                )
                ax.bar(
                    centers,
                    dens_emp_v,
                    width=widths,
                    align="center",
                    alpha=0.45,
                    color="C1",
                    label="empirical",
                )
                ax.set_xlim(x_lo, x_hi)
                ax.set_xlabel(r"$(y - \mu_i)/\sigma_i$", fontdict=CSFONT)
                ax.set_ylabel("density", fontdict=CSFONT)
                ax.legend(prop={"family": CSFONT["fontname"], "size": CSFONT["size"]})
                fig.tight_layout()
                p4b = os.path.join(
                    sub, f"{model_name}_{ctrl_tag}_standardized_residual_hist.png"
                )
                fig.savefig(p4b, dpi=150)
                plt.close(fig)

        # Multi-temperature PIT QQ: lowest / highest / min-miscalibration T.
        p5 = _plot_multi_temperature_pit_qq(
            model_name=model_name,
            technique=technique,
            target=target,
            control_name=control_name,
            control_values=np.asarray(control_values, dtype=float),
            paths_by_control=paths_by_control,
            T0_ref=T0_ref,
            z_reference_temperature=z_reference_temperature,
            figures_subdir=sub,
            metrics_path=metrics_path,
        )

    lines = [f"           {p1}", f"           {p2}"]
    if p3:
        lines.append(f"           {p3}")
    if p4:
        lines.append(f"           {p4}")
    if p4b:
        lines.append(f"           {p4b}")
    if p5:
        lines.append(f"           {p5}")
    print("Diagnostics:\n" + "\n".join(lines))


def _plot_multi_temperature_pit_qq(
    *,
    model_name: str,
    technique: str,
    target: str,
    control_name: str,
    control_values: np.ndarray,
    paths_by_control: Sequence[str],
    T0_ref: float,
    z_reference_temperature: float,
    figures_subdir: str,
    metrics_path: Optional[str] = None,
) -> Optional[str]:
    """
    PIT QQ curves at lowest / highest / min-miscalibration control values.

    Curves are colored by temperature (or *p*); the ideal diagonal is black.
    """
    from matplotlib.cm import ScalarMappable

    cv = np.asarray(control_values, dtype=float)
    n = int(cv.size)
    if n == 0:
        return None

    order = np.argsort(cv)
    i_low = int(order[0])
    i_high = int(order[-1])
    i_opt = _index_min_miscalibration(
        cv,
        paths_by_control,
        technique,
        target,
        T0_ref,
        z_reference_temperature,
        metrics_path=metrics_path,
    )
    if i_opt is None:
        i_opt = i_low

    # Unique indices: min-miscal, lowest, highest (preserve that preference order).
    selected: list[tuple[int, str]] = []
    for idx, tag in (
        (i_opt, "min miscalibration"),
        (i_low, f"lowest {control_name}"),
        (i_high, f"highest {control_name}"),
    ):
        if any(idx == s[0] for s in selected):
            continue
        selected.append((int(idx), tag))

    norm, cmap = temperature_color_norm(cv)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot([0, 1], [0, 1], color="k", lw=2.0, zorder=1)

    for idx, tag in selected:
        path = paths_by_control[idx]
        if not path or not os.path.isfile(path):
            print(
                f"  multi-T QQ: missing file for {control_name}="
                f"{float(cv[idx]):g}",
                file=sys.stderr,
            )
            continue
        t_val = float(cv[idx])
        T_for_z = t_val if technique == "mcmc" else float(z_reference_temperature)
        try:
            m = compute_metrics_one_file(path, target, technique, T_for_z, T0_ref)
        except Exception as exc:
            print(
                f"  multi-T QQ: failed at {control_name}={t_val:g}: {exc}",
                file=sys.stderr,
            )
            continue
        F = m.get("forecasts")
        y_ref = m.get("y_ref")
        if F is None or y_ref is None or np.asarray(F).size == 0:
            continue
        pred_q, emp_q = pit_qq_curve(y_ref, F)
        color = cmap(norm(t_val))
        # x = empirical, y = predictive
        ax.plot(
            emp_q,
            pred_q,
            "-",
            lw=2.0,
            color=color,
            zorder=2,
        )

    ax.set_xlabel("empirical quantiles", fontdict=CSFONT)
    ax.set_ylabel("predictive quantiles", fontdict=CSFONT)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax)
    cbar_label = "temperature $T$" if control_name == "temperature" else control_name
    cbar.set_label(cbar_label, fontdict=CSFONT)
    fig.tight_layout()
    out = os.path.join(
        figures_subdir,
        f"{model_name}_{technique}_{control_name}_pit_qq_vs_temperature.png",
    )
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


# -----------------------------------------------------------------------------
# Plot metrics vs control (single or compare)
# -----------------------------------------------------------------------------


def load_metrics_npz(path: str) -> Dict[str, Any]:
    z = np.load(path, allow_pickle=True)
    meta = json.loads(str(z["meta_json"][()]))
    n = int(np.asarray(z["control_values"]).size)
    nan_vec = np.full(n, np.nan, dtype=float)
    zero_vec = np.zeros(n, dtype=float)
    out: Dict[str, Any] = {
        "control_values": np.asarray(z["control_values"]),
        "meta": meta,
    }
    for key in CALIBRATION_SCALAR_METRICS:
        if key in z.files:
            arr = np.asarray(z[key], dtype=float)
            if key == "likelihood":
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            out[key] = arr
        elif key == "likelihood":
            out[key] = zero_vec.copy()
        else:
            out[key] = nan_vec.copy()
        std_key = metric_std_key(key)
        if std_key in z.files:
            out[std_key] = np.asarray(z[std_key], dtype=float)
        else:
            out[std_key] = zero_vec.copy()
    return out


DEFAULT_CALIBRATION_METRICS_DIR = "calibration_metrics"


def optimal_calibration_index(metrics: Dict[str, np.ndarray]) -> Optional[int]:
    """
    Grid index that minimizes ``miscalibration_area`` among finite control values.

    Ensemble selection (compare bars, hyperparameter NLL plots,
    ``resolve_ensemble_pickle``) always uses this index — never min-NLL.
    """
    cv = np.asarray(metrics["control_values"], dtype=float)
    miscal = np.asarray(metrics["miscalibration_area"], dtype=float)
    valid = np.isfinite(cv) & np.isfinite(miscal)
    if not np.any(valid):
        return None
    return int(np.argmin(np.where(valid, miscal, np.inf)))


def optimal_temperature_miscalibration(
    model_name: str,
    metrics_dir: str = DEFAULT_CALIBRATION_METRICS_DIR,
    technique: str = "mcmc",
    target: str = "energy",
) -> Optional[float]:
    """
    Temperature *T* (or subsampling fraction *p*) that minimizes
    ``miscalibration_area`` on the saved calibration grid.

    Reads ``calibration_metrics/calibration_<model>_<technique>_<target>.npz``
    (from ``plot_bayes_factor.py --calculate``).  Returns ``None`` if the file is
    missing or has no finite miscalibration values.
    """
    path = metrics_npz_path(metrics_dir, model_name, technique, target)
    if not os.path.isfile(path):
        return None
    d = load_metrics_npz(path)
    idx = optimal_calibration_index(d)
    if idx is None:
        return None
    return float(np.asarray(d["control_values"], dtype=float)[idx])


def metrics_at_min_miscalibration(path: str) -> Tuple[float, float, float, float]:
    """
    Return ``(control_value, miscalibration_area, nll, nll_bootstrap_std)`` at the
    grid point with the smallest finite miscalibration area.
    """
    return metric_at_min_miscalibration(path, "nll")


def metric_at_min_miscalibration(path: str, metric: str) -> Tuple[float, float, float, float]:
    """
    Return ``(control_value, miscalibration_area, metric_value, metric_bootstrap_std)``
    at the grid point with the smallest finite miscalibration area.
    """
    d = load_metrics_npz(path)
    idx = optimal_calibration_index(d)
    if idx is None:
        return float("nan"), float("nan"), float("nan"), float("nan")
    cv = np.asarray(d["control_values"], dtype=float)
    miscal = np.asarray(d["miscalibration_area"], dtype=float)
    values = np.asarray(d[metric], dtype=float)
    std_values = np.asarray(d.get(metric_std_key(metric), np.zeros_like(values)), dtype=float)
    val = float(values[idx]) if idx < values.size else float("nan")
    std_val = float(std_values[idx]) if idx < std_values.size else float("nan")
    if metric == "likelihood":
        val = _sanitize_likelihood(val)
    elif not np.isfinite(val):
        val = float("nan")
    if not np.isfinite(std_val):
        std_val = float("nan")
    return float(cv[idx]), float(miscal[idx]), val, std_val


def _likelihood_reference_hline(
    metrics_dir: str,
    *,
    technique: str,
    plot_target: str,
    model_name: str,
    legend_label: str,
) -> Optional[Tuple[float, str]]:
    """Return ``(likelihood, legend_label)`` at min-miscalibration for *model_name*."""
    path = metrics_npz_path(metrics_dir, model_name, technique, plot_target)
    if not os.path.isfile(path):
        print(
            f"  {legend_label} likelihood reference skipped (no metrics at {path})",
            flush=True,
        )
        return None
    cv, miscal, likelihood, _ = metric_at_min_miscalibration(path, "likelihood")
    likelihood = _sanitize_likelihood(likelihood)
    if not (np.isfinite(likelihood) and likelihood > 0.0):
        print(
            f"  {legend_label} likelihood reference skipped (non-finite/zero at {path})",
            flush=True,
        )
        return None
    print(
        f"  {legend_label} likelihood reference @ min miscalibration: "
        f"{likelihood:.4e}  (control={cv:g}, M={miscal:.4g})",
        flush=True,
    )
    return float(likelihood), legend_label


def _letb_likelihood_reference_hline(
    metrics_dir: str,
    *,
    technique: str,
    plot_target: str = "hopping",
    model_name: str = "LETB",
) -> Optional[Tuple[float, str]]:
    """Return ``(likelihood, legend_label)`` for combined LETB if metrics exist."""
    return _likelihood_reference_hline(
        metrics_dir,
        technique=technique,
        plot_target=plot_target,
        model_name=model_name,
        legend_label="LETB",
    )


def _rebo_kc_likelihood_reference_hline(
    metrics_dir: str,
    *,
    technique: str,
    plot_target: str = "energy",
    model_name: str = "REBO+Kolmogorov_Crespi",
) -> Optional[Tuple[float, str]]:
    """Return ``(likelihood, legend_label)`` for REBO+KC if metrics exist."""
    return _likelihood_reference_hline(
        metrics_dir,
        technique=technique,
        plot_target=plot_target,
        model_name=model_name,
        legend_label="REBO+KC",
    )



def format_compare_bar_label(model_name: str, family_label: str) -> str:
    """Bar-tick label ``family (POD-index)`` for POD models."""
    m = _RE_POD_INDEX_LABEL.match(model_name)
    if m:
        return f"{family_label} ({m.group(1)})"
    mw = _RE_ACSF_MW.match(model_name)
    if mw:
        return f"{family_label} (M={mw.group(1)}, W={mw.group(2)})"
    return model_name


def _pod_hyperparam_search_dir() -> Path:
    """POD hyperparameter-search artifacts (anchored to UQ dir, not CWD)."""
    return UQ_DIR / "pod_hyperparam_search"


_POD_HP_KEY_COLS = (
    "two_body_radial",
    "three_body_radial",
    "three_body_angular",
    "rcut",
    "bessel_polynomial_degree",
    "inverse_polynomial_degree",
    "four_body_radial",
    "four_body_angular",
    "five_body_radial",
    "five_body_angular",
    "six_body_radial",
    "six_body_angular",
    "seven_body_radial",
    "seven_body_angular",
)


def _pod_search_csv_path() -> Optional[Path]:
    """Canonical POD search CSV only (``pod_hyperparam_search/pod_hyperparam_search.csv``)."""
    p = _pod_hyperparam_search_dir() / "pod_hyperparam_search.csv"
    return p if p.is_file() else None


def _load_pod_search_dataframe() -> Optional[Any]:
    """Pandas DataFrame of the canonical POD hyperparameter-search CSV."""
    try:
        import pandas as pd
    except ImportError:
        return None
    path = _pod_search_csv_path()
    if path is None:
        print(
            "Warning: pod_hyperparam_search/pod_hyperparam_search.csv not found",
            file=sys.stderr,
            flush=True,
        )
        return None
    try:
        return pd.read_csv(path)
    except Exception as exc:
        print(f"Warning: could not read {path}: {exc}", file=sys.stderr, flush=True)
        return None


def _pod_hyperparam_key_from_row(row: Any) -> Optional[str]:
    """Stable hyperparameter identity string for matching across CSV hash revisions."""
    parts: List[str] = []
    for col in _POD_HP_KEY_COLS:
        try:
            val = row[col]
        except Exception:
            return None
        if val is None or (isinstance(val, float) and not np.isfinite(val)):
            parts.append("")
        else:
            parts.append(str(val).strip())
    return "|".join(parts)


def _pod_index_from_model_name(model_name: str) -> int:
    m = _RE_POD_INDEX_LABEL.match(model_name)
    return int(m.group(1)) if m else 10**9


def _pod_hash_from_model_name(model_name: str) -> Optional[str]:
    m = _RE_POD_INDEX_LABEL.match(model_name)
    if not m:
        return None
    suffix = str(model_name[m.end() :]).strip()
    if suffix and re.fullmatch(r"[0-9a-f]+", suffix, flags=re.I):
        return suffix.lower()
    return None


def _pod_valid_two_body_radial_values(
    three_body_radial: int,
    three_body_angular: int,
) -> List[int]:
    """Valid 2-body radial counts for a fixed (n3r, n3a) slice of the POD grid."""
    out: List[int] = []
    for n2 in _POD_TWO_BODY_RADIAL_GRID:
        if three_body_radial > n2:
            continue
        if three_body_angular > three_body_radial:
            continue
        out.append(int(n2))
    return out


def _pod_valid_hyperparameter_groups() -> List[Tuple[int, int]]:
    """All valid (three_body_radial, three_body_angular) pairs from the POD grid."""
    groups: List[Tuple[int, int]] = []
    for n3r in _POD_THREE_BODY_RADIAL_GRID:
        for n3a in _POD_THREE_BODY_ANGULAR_GRID:
            if _pod_valid_two_body_radial_values(n3r, n3a):
                groups.append((int(n3r), int(n3a)))
    return groups


def _pod_ensemble_folders_by_hash(ensemble_dir: str) -> Dict[str, List[str]]:
    """Map lowercase config hash → ensemble folder names under *ensemble_dir*."""
    root = Path(ensemble_dir)
    out: Dict[str, List[str]] = {}
    if not root.is_dir():
        return out
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        name = child.name
        if not name.startswith("POD_energy_POD_index_"):
            continue
        h = _pod_hash_from_model_name(name)
        if h is None:
            continue
        out.setdefault(h, []).append(name)
    return out


_POD_LEGACY_HASH_TO_KEY: Optional[Dict[str, str]] = None


def _pod_legacy_hash_to_key() -> Dict[str, str]:
    """
    Map any known search-CSV hash → hyperparameter key.

    Ensemble folders may still use hashes from older search CSV revisions; the
    canonical ``pod_hyperparam_search.csv`` uses newer hashes for the same
    hyperparameter configs.  Scanning sibling CSVs recovers that identity.
    """
    global _POD_LEGACY_HASH_TO_KEY
    if _POD_LEGACY_HASH_TO_KEY is not None:
        return _POD_LEGACY_HASH_TO_KEY
    try:
        import pandas as pd
    except ImportError:
        _POD_LEGACY_HASH_TO_KEY = {}
        return _POD_LEGACY_HASH_TO_KEY
    mapping: Dict[str, str] = {}
    root = _pod_hyperparam_search_dir()
    if not root.is_dir():
        _POD_LEGACY_HASH_TO_KEY = mapping
        return mapping
    for path in sorted(root.rglob("*.csv")):
        try:
            df = pd.read_csv(path)
        except Exception:
            continue
        if "hash" not in getattr(df, "columns", []):
            continue
        if not all(
            c in df.columns
            for c in ("two_body_radial", "three_body_radial", "three_body_angular")
        ):
            continue
        for _, row in df.iterrows():
            h = str(row.get("hash", "")).strip().lower()
            if not h:
                continue
            key = _pod_hyperparam_key_from_row(row)
            if key is None:
                continue
            mapping.setdefault(h, key)
    _POD_LEGACY_HASH_TO_KEY = mapping
    return mapping


def _pick_pod_folder_for_row(
    pod_idx: int,
    pod_hash: str,
    folders_by_hash: Dict[str, List[str]],
    legacy_hash_to_key: Dict[str, str],
    row_key: str,
) -> Optional[str]:
    """Choose one ensemble folder for a canonical CSV row (exact hash, else legacy)."""
    h = str(pod_hash).strip().lower()
    candidates = list(folders_by_hash.get(h, []))
    if not candidates:
        legacy_hashes = [
            lh for lh, key in legacy_hash_to_key.items() if key == row_key
        ]
        for lh in legacy_hashes:
            candidates.extend(folders_by_hash.get(lh, []))
    if not candidates:
        return None
    # Prefer folder whose POD_index matches the CSV row number.
    prefer = [
        name
        for name in candidates
        if name.startswith(f"POD_energy_POD_index_{int(pod_idx)}_")
    ]
    pool = prefer or candidates
    # Stable: lowest POD_index, then name.
    pool = sorted(pool, key=lambda n: (_pod_index_from_model_name(n), n))
    return pool[0]


def discover_pod_energy_models_from_search(
    ensemble_dir: str = "ensembles",
) -> List[str]:
    """
    Map each row of ``pod_hyperparam_search/pod_hyperparam_search.csv`` to at
    most one ensemble folder.

    Matching is by config hash embedded in the folder name, with a fallback to
    older search-CSV hashes that share the same hyperparameter key (folder
    hashes were not always rewritten when the canonical CSV was regenerated).
    """
    df = _load_pod_search_dataframe()
    if df is None or len(df) == 0:
        return []
    folders_by_hash = _pod_ensemble_folders_by_hash(ensemble_dir)
    legacy_hash_to_key = _pod_legacy_hash_to_key()
    names: List[str] = []
    seen: set[str] = set()
    missing = 0
    for pod_idx, row in df.iterrows():
        key = _pod_hyperparam_key_from_row(row)
        if key is None:
            missing += 1
            continue
        folder = _pick_pod_folder_for_row(
            int(pod_idx),
            str(row["hash"]),
            folders_by_hash,
            legacy_hash_to_key,
            key,
        )
        if folder is None:
            missing += 1
            continue
        if folder in seen:
            continue
        seen.add(folder)
        names.append(folder)
    if missing:
        print(
            f"  Warning: {missing}/{len(df)} POD search CSV row(s) have no ensemble "
            f"folder under {ensemble_dir!r}",
            file=sys.stderr,
            flush=True,
        )
    print(
        f"  POD ensembles from pod_hyperparam_search.csv: {len(names)}/{len(df)}",
        flush=True,
    )
    return names


def expand_pod_energy_hyperparam_models(
    models: Sequence[str],
    ensemble_dir: str = "ensembles",
) -> List[str]:
    """
    Restrict POD_energy hyperparameter plots to ensembles listed in the
    canonical search CSV (do not keep stray glob / legacy folders).
    """
    if not any(name.startswith("POD_energy") for name in models):
        return list(models)
    discovered = discover_pod_energy_models_from_search(ensemble_dir)
    if not discovered:
        print(
            "  Warning: no POD_energy ensembles matched "
            "pod_hyperparam_search/pod_hyperparam_search.csv; "
            "leaving CLI model list unchanged.",
            file=sys.stderr,
            flush=True,
        )
        return list(models)
    # Keep non-POD CLI models; replace all POD_energy entries with CSV-matched set.
    others = [n for n in models if not n.startswith("POD_energy")]
    merged = others + discovered
    merged.sort(key=lambda n: (_pod_index_from_model_name(n), n))
    print(
        f"Restricted POD_energy hyperparameter models to CSV: "
        f"{sum(1 for n in models if n.startswith('POD_energy'))} -> {len(discovered)}",
        flush=True,
    )
    return merged


def _pod_row_dict_for_hash(pod_hash: str) -> Optional[dict]:
    df = _load_pod_search_dataframe()
    if df is None:
        return None
    target = str(pod_hash).strip().lower()
    hits = df[df["hash"].astype(str).str.lower() == target]
    if hits.empty:
        return None
    return hits.iloc[0].to_dict()


def _pod_row_dict_for_hyperparam_key(key: str) -> Optional[dict]:
    df = _load_pod_search_dataframe()
    if df is None or not key:
        return None
    for _, row in df.iterrows():
        if _pod_hyperparam_key_from_row(row) == key:
            return row.to_dict()
    return None


def _resolve_pod_hyperparam_row(model_name: str) -> Optional[dict]:
    """
    Resolve a canonical ``pod_hyperparam_search.csv`` row for an ensemble folder.

    Prefer the hash embedded in the folder name.  If that hash is from an older
    CSV revision, match via hyperparameter identity.  Do **not** fall back to
    the folder's ``POD_index`` alone — that remaps legacy folders onto the wrong
    rows after the CSV is regenerated.
    """
    pod_hash = _pod_hash_from_model_name(model_name)
    if pod_hash:
        row = _pod_row_dict_for_hash(pod_hash)
        if row is not None:
            return row
        legacy_key = _pod_legacy_hash_to_key().get(pod_hash)
        if legacy_key:
            row = _pod_row_dict_for_hyperparam_key(legacy_key)
            if row is not None:
                return row
    return None


def pod_hyperparams_from_model(model_name: str) -> Optional[Dict[str, Any]]:
    """
    Return POD search hyperparameters for ``POD_energy_POD_index_*``.

    Keys: ``two_body_radial``, ``three_body_radial``, ``three_body_angular``,
    and ``rcut`` (Å) when present in the search CSV.
    """
    row = _resolve_pod_hyperparam_row(model_name)
    if row is None:
        print(
            f"  Warning: could not resolve POD hyperparameters for {model_name!r} "
            f"against pod_hyperparam_search.csv (skipped)",
            file=sys.stderr,
            flush=True,
        )
        return None
    try:
        out: Dict[str, Any] = {
            "two_body_radial": int(row["two_body_radial"]),
            "three_body_radial": int(row["three_body_radial"]),
            "three_body_angular": int(row["three_body_angular"]),
        }
    except (KeyError, TypeError, ValueError) as exc:
        print(
            f"  Warning: invalid POD hyperparameter row for {model_name!r}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return None
    if "rcut" in row and row["rcut"] is not None and str(row["rcut"]).strip() != "":
        try:
            out["rcut"] = float(row["rcut"])
        except (TypeError, ValueError):
            pass
    return out


def pod_basis_counts_from_model(model_name: str) -> Optional[Tuple[int, int, int]]:
    """
    Return ``(two_body_radial, three_body_radial, three_body_angular)`` for a
    ``POD_energy_POD_index_*`` ensemble folder name.
    """
    hp = pod_hyperparams_from_model(model_name)
    if hp is None:
        return None
    return (
        int(hp["two_body_radial"]),
        int(hp["three_body_radial"]),
        int(hp["three_body_angular"]),
    )


def _format_rcut_slug(rcut: float) -> str:
    """Filename / label slug for a POD cutoff (e.g. ``6`` or ``6.5``)."""
    r = float(rcut)
    if abs(r - round(r)) < 1e-9:
        return str(int(round(r)))
    return f"{r:g}"


def _pod_family_label_for_rcut(rcut: Optional[float]) -> str:
    """Figure family label; separate plots when rcut differs."""
    if rcut is None or not np.isfinite(float(rcut)):
        return "POD_energy"
    return f"POD_energy_rcut{_format_rcut_slug(float(rcut))}"


def _group_pod_records_by_rcut(
    pod_records: Sequence[Dict[str, Any]],
) -> List[Tuple[Optional[float], List[Dict[str, Any]]]]:
    """Group POD records by ``rcut`` (Å); ``None`` if missing. Sorted by rcut."""
    groups: Dict[Optional[float], List[Dict[str, Any]]] = {}
    for rec in pod_records:
        rcut_raw = rec.get("rcut", None)
        key: Optional[float]
        if rcut_raw is None or (
            isinstance(rcut_raw, float) and not np.isfinite(rcut_raw)
        ):
            key = None
        else:
            try:
                key = float(rcut_raw)
            except (TypeError, ValueError):
                key = None
        groups.setdefault(key, []).append(rec)
    def _sort_key(item: Tuple[Optional[float], List[Dict[str, Any]]]):
        rcut, _ = item
        return (rcut is None, float(rcut) if rcut is not None else 0.0)

    return sorted(groups.items(), key=_sort_key)


def acsf_mw_from_model(model_name: str) -> Optional[Tuple[int, int]]:
    """Return ``(M, W)`` from an ``ACSF_hoppings*_M_*_W_*`` ensemble folder name."""
    m = _RE_ACSF_MW.match(model_name)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def acsf_family_prefix(model_name: str) -> Optional[str]:
    if model_name.startswith("ACSF_hoppings_sk"):
        return "ACSF_hoppings_sk"
    if model_name.startswith("ACSF_hoppings"):
        return "ACSF_hoppings"
    return None


def collect_hyperparam_calibration_records(
    entries: Sequence[Tuple[str, str]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Build POD and ACSF records with NLL and likelihood at min-miscalibration.

    Each record includes ``model_name``, ``nll``, ``likelihood``, hyperparameters,
    and the control value used.
    """
    pod_records: List[Dict[str, Any]] = []
    acsf_records: List[Dict[str, Any]] = []

    for model_name, path in entries:
        cv, miscal, nll, nll_std = metric_at_min_miscalibration(path, "nll")
        _, _, likelihood, likelihood_std = metric_at_min_miscalibration(path, "likelihood")
        _, _, loo_log_pred, loo_log_pred_std = metric_at_min_miscalibration(
            path, LOO_LOG_PREDICTIVE_KEY,
        )
        likelihood = _sanitize_likelihood(likelihood)
        if not np.isfinite(nll) and likelihood <= 0.0 and not np.isfinite(loo_log_pred):
            print(
                f"  Warning: no finite NLL/likelihood/LOO at min-miscalibration for "
                f"{model_name!r}",
                file=sys.stderr,
                flush=True,
            )
            continue
        print(
            f"  @ min miscalibration: {model_name}  control={cv:g}  "
            f"M={miscal:.4f}  NLL={nll:.4f}  likelihood={likelihood:.4e}  "
            f"LOO log pred={loo_log_pred:.4f}",
            flush=True,
        )

        if model_name.startswith("POD_energy"):
            hp = pod_hyperparams_from_model(model_name)
            if hp is None:
                continue
            rec: Dict[str, Any] = {
                "model_name": model_name,
                "nll": float(nll),
                "nll_std": float(nll_std),
                "likelihood": likelihood,
                "likelihood_std": float(likelihood_std),
                LOO_LOG_PREDICTIVE_KEY: float(loo_log_pred),
                f"{LOO_LOG_PREDICTIVE_KEY}_std": float(loo_log_pred_std),
                "control_value": float(cv),
                "miscalibration_area": float(miscal),
                "two_body_radial": int(hp["two_body_radial"]),
                "three_body_radial": int(hp["three_body_radial"]),
                "three_body_angular": int(hp["three_body_angular"]),
            }
            if "rcut" in hp:
                rec["rcut"] = float(hp["rcut"])
            pod_records.append(rec)
            continue

        family = acsf_family_prefix(model_name)
        if family is not None:
            mw = acsf_mw_from_model(model_name)
            if mw is None:
                continue
            m_val, w_val = mw
            acsf_records.append(
                {
                    "model_name": model_name,
                    "family": family,
                    "nll": float(nll),
                    "nll_std": float(nll_std),
                    "likelihood": likelihood,
                    "likelihood_std": float(likelihood_std),
                    LOO_LOG_PREDICTIVE_KEY: float(loo_log_pred),
                    f"{LOO_LOG_PREDICTIVE_KEY}_std": float(loo_log_pred_std),
                    "control_value": float(cv),
                    "miscalibration_area": float(miscal),
                    "M": m_val,
                    "W": w_val,
                },
            )

    return pod_records, acsf_records


def collect_nll_hyperparam_records(
    entries: Sequence[Tuple[str, str]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Backward-compatible alias for :func:`collect_hyperparam_calibration_records`."""
    return collect_hyperparam_calibration_records(entries)


def collect_bic_hyperparam_records(
    entries: Sequence[Tuple[str, str]],
    *,
    plot_target: str = "energy",
    ensemble_root: str = "ensembles",
    theta_hat_on: str = "eval",
    best_fit_dir: str = "best_fit_params",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Build POD and ACSF records with BIC at min-miscalibration temperature.

    BIC is computed from MCMC ensemble pickles (not from calibration NPZ arrays)
    on the validation/test split with normalized likelihood::

        L(θ̂) = 1 / (π T)^{N/2} · exp(−C(θ̂)/T)
        BIC  = k ln(N) − 2 ln(L(θ̂))

    with ``T = T_weight * T0_ref`` and ``N`` validation observations.

    ``theta_hat_on``: ``"eval"`` (θ̂ and L̂ on validation/test) or ``"train"``
    (θ̂ from training / best-fit, L̂ on validation/test).
    """
    del plot_target  # per-model target is auto-detected below
    pod_records: List[Dict[str, Any]] = []
    acsf_records: List[Dict[str, Any]] = []
    metric_key = "bic" if str(theta_hat_on).lower() != "train" else "bic_train_theta_test_L"

    for model_name, path in entries:
        target = resolve_target_for_model(
            model_name,
            target_arg=None,
            ensemble_root=ensemble_root,
            metrics_dir=os.path.dirname(path) or DEFAULT_CALIBRATION_METRICS_DIR,
            technique="mcmc",
        )
        bic_stats = bic_at_min_miscalibration(
            path,
            model_name,
            target=target,
            ensemble_root=ensemble_root,
            theta_hat_on=theta_hat_on,
            best_fit_dir=best_fit_dir,
        )
        bic = float(bic_stats.get("bic", float("nan")))
        if not np.isfinite(bic):
            print(
                f"  Warning: no finite BIC ({theta_hat_on}) at min-miscalibration for "
                f"{model_name!r}",
                file=sys.stderr,
                flush=True,
            )
            continue
        print(
            f"  BIC[{theta_hat_on}] @ min miscalibration: {model_name}  "
            f"control={bic_stats.get('control_value', float('nan')):g}  "
            f"BIC={bic:.4f}  C={bic_stats.get('C_min', float('nan')):.4g}  "
            f"k={int(bic_stats.get('k', 0))}  n={int(bic_stats.get('n', 0))}  "
            f"T={bic_stats.get('T', float('nan')):.4g}  "
            f"source={bic_stats.get('theta_hat_source', '')}",
            flush=True,
        )
        base = {
            "model_name": model_name,
            metric_key: bic,
            f"{metric_key}_std": 0.0,
            "bic": bic if metric_key == "bic" else float("nan"),
            "bic_std": 0.0,
            "bic_train_theta_test_L": bic if metric_key != "bic" else float("nan"),
            "bic_train_theta_test_L_std": 0.0,
            "C_min": float(bic_stats.get("C_min", float("nan"))),
            "lnL": float(bic_stats.get("lnL", float("nan"))),
            "n": float(bic_stats.get("n", float("nan"))),
            "k": float(bic_stats.get("k", float("nan"))),
            "T": float(bic_stats.get("T", float("nan"))),
            "control_value": float(bic_stats.get("control_value", float("nan"))),
            "miscalibration_area": float(
                bic_stats.get("miscalibration_area", float("nan")),
            ),
            "theta_hat_source": str(bic_stats.get("theta_hat_source", "")),
        }
        # Ensure both keys exist for plotting either mode from one collection.
        if metric_key == "bic":
            base["bic"] = bic
        else:
            base["bic_train_theta_test_L"] = bic

        if model_name.startswith("POD_energy"):
            hp = pod_hyperparams_from_model(model_name)
            if hp is None:
                continue
            rec: Dict[str, Any] = {
                **base,
                "two_body_radial": int(hp["two_body_radial"]),
                "three_body_radial": int(hp["three_body_radial"]),
                "three_body_angular": int(hp["three_body_angular"]),
            }
            if "rcut" in hp:
                rec["rcut"] = float(hp["rcut"])
            pod_records.append(rec)
            continue

        family = acsf_family_prefix(model_name)
        if family is not None:
            mw = acsf_mw_from_model(model_name)
            if mw is None:
                continue
            m_val, w_val = mw
            acsf_records.append(
                {
                    **base,
                    "family": family,
                    "M": m_val,
                    "W": w_val,
                },
            )

    return pod_records, acsf_records


def collect_waic_hyperparam_records(
    entries: Sequence[Tuple[str, str]],
    *,
    plot_target: str = "energy",
    ensemble_root: str = "ensembles",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Build POD and ACSF records with WAIC at min-miscalibration temperature.

    Pointwise log-likelihood ``log p(y_i|θ_s)=−(y_i−f_{s,i})²/T`` is passed to
    ``arviz.waic`` (deviance scale).
    """
    del plot_target
    pod_records: List[Dict[str, Any]] = []
    acsf_records: List[Dict[str, Any]] = []

    for model_name, path in entries:
        target = resolve_target_for_model(
            model_name,
            target_arg=None,
            ensemble_root=ensemble_root,
            metrics_dir=os.path.dirname(path) or DEFAULT_CALIBRATION_METRICS_DIR,
            technique="mcmc",
        )
        stats = waic_at_min_miscalibration(
            path,
            model_name,
            target=target,
            ensemble_root=ensemble_root,
        )
        waic = float(stats.get("waic", float("nan")))
        if not np.isfinite(waic):
            print(
                f"  Warning: no finite WAIC at min-miscalibration for {model_name!r}",
                file=sys.stderr,
                flush=True,
            )
            continue
        se = float(stats.get("waic_se", float("nan")))
        print(
            f"  WAIC @ min miscalibration: {model_name}  "
            f"control={stats.get('control_value', float('nan')):g}  "
            f"WAIC={waic:.4f}  se={se:.4g}  "
            f"p_waic={stats.get('p_waic', float('nan')):.4g}  "
            f"n={int(stats.get('n', 0))}  T={stats.get('T', float('nan')):.4g}"
            + ("  [Pareto warning]" if stats.get("warning", 0) else ""),
            flush=True,
        )
        base = {
            "model_name": model_name,
            "waic": waic,
            "waic_std": se if np.isfinite(se) else 0.0,
            "elpd_waic": float(stats.get("elpd_waic", float("nan"))),
            "p_waic": float(stats.get("p_waic", float("nan"))),
            "n": float(stats.get("n", float("nan"))),
            "T": float(stats.get("T", float("nan"))),
            "control_value": float(stats.get("control_value", float("nan"))),
            "miscalibration_area": float(
                stats.get("miscalibration_area", float("nan")),
            ),
        }

        if model_name.startswith("POD_energy"):
            hp = pod_hyperparams_from_model(model_name)
            if hp is None:
                continue
            rec: Dict[str, Any] = {
                **base,
                "two_body_radial": int(hp["two_body_radial"]),
                "three_body_radial": int(hp["three_body_radial"]),
                "three_body_angular": int(hp["three_body_angular"]),
            }
            if "rcut" in hp:
                rec["rcut"] = float(hp["rcut"])
            pod_records.append(rec)
            continue

        family = acsf_family_prefix(model_name)
        if family is not None:
            mw = acsf_mw_from_model(model_name)
            if mw is None:
                continue
            m_val, w_val = mw
            acsf_records.append(
                {
                    **base,
                    "family": family,
                    "M": m_val,
                    "W": w_val,
                },
            )

    return pod_records, acsf_records


def collect_aic_hyperparam_records(
    entries: Sequence[Tuple[str, str]],
    *,
    plot_target: str = "energy",
    ensemble_root: str = "ensembles",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Build POD and ACSF records with AIC at min-miscalibration temperature.

    Uses the same maximized MCMC likelihood as BIC:
    ``AIC = 2k − 2 ln(L̂) = 2k + 2 C_min / T`` with ``L̂ = exp(−C_min / T)``.
    """
    del plot_target
    pod_records: List[Dict[str, Any]] = []
    acsf_records: List[Dict[str, Any]] = []

    for model_name, path in entries:
        target = resolve_target_for_model(
            model_name,
            target_arg=None,
            ensemble_root=ensemble_root,
            metrics_dir=os.path.dirname(path) or DEFAULT_CALIBRATION_METRICS_DIR,
            technique="mcmc",
        )
        stats = aic_at_min_miscalibration(
            path,
            model_name,
            target=target,
            ensemble_root=ensemble_root,
            theta_hat_on="eval",
        )
        aic = float(stats.get("aic", float("nan")))
        if not np.isfinite(aic):
            print(
                f"  Warning: no finite AIC at min-miscalibration for {model_name!r}",
                file=sys.stderr,
                flush=True,
            )
            continue
        print(
            f"  AIC @ min miscalibration: {model_name}  "
            f"control={stats.get('control_value', float('nan')):g}  "
            f"AIC={aic:.4f}  C={stats.get('C_min', float('nan')):.4g}  "
            f"k={int(stats.get('k', 0))}  T={stats.get('T', float('nan')):.4g}",
            flush=True,
        )
        base = {
            "model_name": model_name,
            "aic": aic,
            "aic_std": 0.0,
            "C_min": float(stats.get("C_min", float("nan"))),
            "lnL": float(stats.get("lnL", float("nan"))),
            "n": float(stats.get("n", float("nan"))),
            "k": float(stats.get("k", float("nan"))),
            "T": float(stats.get("T", float("nan"))),
            "control_value": float(stats.get("control_value", float("nan"))),
            "miscalibration_area": float(
                stats.get("miscalibration_area", float("nan")),
            ),
        }

        if model_name.startswith("POD_energy"):
            hp = pod_hyperparams_from_model(model_name)
            if hp is None:
                continue
            rec: Dict[str, Any] = {
                **base,
                "two_body_radial": int(hp["two_body_radial"]),
                "three_body_radial": int(hp["three_body_radial"]),
                "three_body_angular": int(hp["three_body_angular"]),
            }
            if "rcut" in hp:
                rec["rcut"] = float(hp["rcut"])
            pod_records.append(rec)
            continue

        family = acsf_family_prefix(model_name)
        if family is not None:
            mw = acsf_mw_from_model(model_name)
            if mw is None:
                continue
            m_val, w_val = mw
            acsf_records.append(
                {
                    **base,
                    "family": family,
                    "M": m_val,
                    "W": w_val,
                },
            )

    return pod_records, acsf_records


def collect_rmse_hyperparam_records(
    entries: Sequence[Tuple[str, str]],
    *,
    plot_target: str = "energy",
    ensemble_root: str = "ensembles",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Build POD and ACSF records with validation RMSE at max-likelihood θ̂.

    At the best-calibration temperature,
    ``θ̂ = argmin C`` on the eval/test split and ``RMSE = √(C_min / n)``.
    """
    del plot_target
    pod_records: List[Dict[str, Any]] = []
    acsf_records: List[Dict[str, Any]] = []

    for model_name, path in entries:
        target = resolve_target_for_model(
            model_name,
            target_arg=None,
            ensemble_root=ensemble_root,
            metrics_dir=os.path.dirname(path) or DEFAULT_CALIBRATION_METRICS_DIR,
            technique="mcmc",
        )
        stats = rmse_at_min_miscalibration(
            path,
            model_name,
            target=target,
            ensemble_root=ensemble_root,
            theta_hat_on="eval",
        )
        rmse = float(stats.get("rmse", float("nan")))
        if not np.isfinite(rmse):
            print(
                f"  Warning: no finite RMSE at min-miscalibration for {model_name!r}",
                file=sys.stderr,
                flush=True,
            )
            continue
        print(
            f"  RMSE @ min miscalibration: {model_name}  "
            f"control={stats.get('control_value', float('nan')):g}  "
            f"RMSE={rmse:.6g}  C={stats.get('C_min', float('nan')):.4g}  "
            f"n={int(stats.get('n', 0))}",
            flush=True,
        )
        base = {
            "model_name": model_name,
            "rmse": rmse,
            "rmse_std": 0.0,
            "C_min": float(stats.get("C_min", float("nan"))),
            "n": float(stats.get("n", float("nan"))),
            "control_value": float(stats.get("control_value", float("nan"))),
            "miscalibration_area": float(
                stats.get("miscalibration_area", float("nan")),
            ),
        }

        if model_name.startswith("POD_energy"):
            hp = pod_hyperparams_from_model(model_name)
            if hp is None:
                continue
            rec: Dict[str, Any] = {
                **base,
                "two_body_radial": int(hp["two_body_radial"]),
                "three_body_radial": int(hp["three_body_radial"]),
                "three_body_angular": int(hp["three_body_angular"]),
            }
            if "rcut" in hp:
                rec["rcut"] = float(hp["rcut"])
            pod_records.append(rec)
            continue

        family = acsf_family_prefix(model_name)
        if family is not None:
            mw = acsf_mw_from_model(model_name)
            if mw is None:
                continue
            m_val, w_val = mw
            acsf_records.append(
                {
                    **base,
                    "family": family,
                    "M": m_val,
                    "W": w_val,
                },
            )

    return pod_records, acsf_records


def collect_log_evidence_hyperparam_records(
    entries: Sequence[Tuple[str, str]],
    *,
    plot_target: str = "energy",
    ensemble_root: str = "ensembles",
    best_fit_dir: str = "best_fit_params",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Build POD and ACSF_sk records with analytic log model evidence.

    Uses validation/test ``φ``, ``C(ŵ)=‖y−φŵ‖²``, and ``τ`` at min miscalibration.
    """
    del plot_target, ensemble_root
    pod_records: List[Dict[str, Any]] = []
    acsf_records: List[Dict[str, Any]] = []

    for model_name, path in entries:
        if not (
            model_name.startswith("POD_energy")
            or model_name.startswith("ACSF_hoppings_sk")
        ):
            continue
        stats = log_model_evidence_at_min_miscalibration(
            path,
            model_name,
            best_fit_dir=best_fit_dir,
        )
        lme = float(stats.get("log_model_evidence", float("nan")))
        if not np.isfinite(lme):
            print(
                f"  Warning: no finite log model evidence for {model_name!r}",
                file=sys.stderr,
                flush=True,
            )
            continue
        print(
            f"  log evidence @ min miscalibration: {model_name}  "
            f"tau={stats.get('control_value', float('nan')):g}  "
            f"ln p={lme:.6g}  C={stats.get('C_hat', float('nan')):.4g}  "
            f"N={int(stats.get('N', 0))}  M={int(stats.get('M', 0))}",
            flush=True,
        )
        base = {
            "model_name": model_name,
            "log_model_evidence": lme,
            "log_model_evidence_std": 0.0,
            "C_hat": float(stats.get("C_hat", float("nan"))),
            "N": float(stats.get("N", float("nan"))),
            # Design-matrix width (n_params); keep as ``k`` because ACSF
            # records overwrite ``M`` with the radial basis hyperparameter.
            "k": float(stats.get("M", float("nan"))),
            "M_params": float(stats.get("M", float("nan"))),
            "L": float(stats.get("L", float("nan"))),
            "tau": float(stats.get("tau", float("nan"))),
            "control_value": float(stats.get("control_value", float("nan"))),
            "miscalibration_area": float(
                stats.get("miscalibration_area", float("nan")),
            ),
        }

        if model_name.startswith("POD_energy"):
            hp = pod_hyperparams_from_model(model_name)
            if hp is None:
                continue
            rec: Dict[str, Any] = {
                **base,
                "two_body_radial": int(hp["two_body_radial"]),
                "three_body_radial": int(hp["three_body_radial"]),
                "three_body_angular": int(hp["three_body_angular"]),
            }
            if "rcut" in hp:
                rec["rcut"] = float(hp["rcut"])
            pod_records.append(rec)
            continue

        family = acsf_family_prefix(model_name)
        if family is not None:
            mw = acsf_mw_from_model(model_name)
            if mw is None:
                continue
            m_val, w_val = mw
            acsf_records.append(
                {
                    **base,
                    "family": family,
                    "M": m_val,
                    "W": w_val,
                },
            )

    return pod_records, acsf_records


def _select_metric_extremum_record(
    records: Sequence[Dict[str, Any]],
    metric_key: str,
    *,
    mode: str,
) -> Optional[Dict[str, Any]]:
    """Return the record with min or max finite ``metric_key`` value."""
    mode_l = str(mode).lower().strip()
    if mode_l not in ("min", "max"):
        raise ValueError(f"mode must be 'min' or 'max', got {mode!r}")
    best: Optional[Dict[str, Any]] = None
    best_val = float("nan")
    for rec in records:
        yv = float(rec.get(metric_key, float("nan")))
        if not np.isfinite(yv):
            continue
        if best is None:
            best = rec
            best_val = yv
            continue
        if mode_l == "min" and yv < best_val:
            best = rec
            best_val = yv
        elif mode_l == "max" and yv > best_val:
            best = rec
            best_val = yv
    return best


def _n_params_label_from_record(rec: Mapping[str, Any]) -> str:
    """Format ``selected model (n=...)`` using ``k`` when available."""
    k = float(rec.get("k", float("nan")))
    if not np.isfinite(k):
        k = float(rec.get("M_params", float("nan")))
    if np.isfinite(k):
        return f"selected model (n={int(round(k))})"
    return "selected model"


def _pod_hyperparam_selected_label(rec: Mapping[str, Any]) -> str:
    """Legend label for the selected POD model (radial/angular basis counts)."""
    n2br = int(rec["two_body_radial"])
    n3br = int(rec["three_body_radial"])
    n3ba = int(rec["three_body_angular"])
    n4br = rec.get("four_body_radial")
    n4ba = rec.get("four_body_angular")
    if n4br is None or n4ba is None:
        # Prefer values already on the record; otherwise resolve from search CSV.
        model_name = str(rec.get("model_name", "") or "")
        row = _resolve_pod_hyperparam_row(model_name) if model_name else None
        if row is not None:
            if n4br is None and row.get("four_body_radial") is not None:
                try:
                    n4br = int(row["four_body_radial"])
                except (TypeError, ValueError):
                    n4br = None
            if n4ba is None and row.get("four_body_angular") is not None:
                try:
                    n4ba = int(row["four_body_angular"])
                except (TypeError, ValueError):
                    n4ba = None
    if n4br is None or n4ba is None:
        # Each line is a complete mathtext fragment so wrapping still renders.
        return (
            rf"POD$(n^{{(2b)}}_{{r}} = {n2br},$" + "\n"
            + rf"$n^{{(3b)}}_{{r}} = {n3br},\ n^{{(3b)}}_{{a}} = {n3ba})$"
        )
    return (
        rf"POD$(n^{{(2b)}}_{{r}} = {n2br},$" + "\n"
        + rf"$n^{{(3b)}}_{{r}} = {n3br},\ n^{{(3b)}}_{{a}} = {n3ba},$" + "\n"
        + rf"$n^{{(4b)}}_{{r}} = {int(n4br)},\ n^{{(2b)}}_{{a}} = {int(n4ba)})$"
    )


def _acsf_hyperparam_selected_label(rec: Mapping[str, Any]) -> str:
    """Legend label for the selected ACSF / BDTB hopping model."""
    return f"BDTB(M = {int(rec['M'])}, W = {int(rec['W'])})"


def _mark_selected_model_on_ax(
    ax,
    x: float,
    y: float,
    *,
    label: str,
) -> None:
    """Circle a selected model point; label only appears in the legend."""
    ax.scatter(
        [float(x)],
        [float(y)],
        s=320,
        facecolors="none",
        edgecolors="crimson",
        linewidths=2.4,
        marker="o",
        zorder=6,
        label=label,
    )


def _style_hyperparam_axes(
    ax,
    fig,
    *,
    xlabel: str,
    ylabel: str,
    log_y: bool = False,
    show_title: bool = False,
    legend_outside: bool = True,
    title: str = "",
    xticks: Optional[Sequence[float]] = None,
    xlim: Optional[Tuple[float, float]] = None,
) -> None:
    """Apply shared axis styling for POD / ACSF hyperparameter metric plots."""
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if xticks is not None:
        ax.set_xticks(list(xticks))
    if xlim is not None:
        ax.set_xlim(*xlim)
    if show_title and title:
        ax.set_title(title)
    if log_y:
        ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    if legend_outside:
        ax.legend(
            bbox_to_anchor=_HYPERPARAM_LEGEND_BBOX,
            loc="center left",
            frameon=False,
        )
        fig.tight_layout(rect=_HYPERPARAM_LAYOUT_RECT)
    else:
        ax.legend(loc="best")
        fig.tight_layout()


def _save_hyperparam_figure(
    fig,
    out: str,
    *,
    dpi: int,
    n_records: int,
    n_groups: int,
) -> None:
    _savefig_png(
        fig,
        out,
        dpi=dpi,
        pad_inches=_HYPERPARAM_SAVE_PAD_INCHES,
    )
    plt.close(fig)
    print(
        f"Wrote {out}  ({n_records} models, {n_groups} grid group(s))",
        flush=True,
    )


def _plot_pod_metric_vs_two_body_radial(
    pod_records: Sequence[Dict[str, Any]],
    figures_dir: str,
    *,
    plot_target: str,
    technique: str,
    family_label: str,
    metric_key: str,
    ylabel: str,
    filename_suffix: str,
    log_y: bool = False,
    dpi: int = 150,
    show_title: bool = False,
    legend_outside: bool = True,
    reference_hline: Optional[Tuple[float, str]] = None,
    selection_mode: Optional[str] = None,
    title_metric_name: Optional[str] = None,
) -> Optional[str]:
    """Metric vs 2-body radial basis count, grouped by 3-body radial / angular.

    Parameters
    ----------
    reference_hline : (value, label) or None
        Optional dashed horizontal reference (e.g. REBO+KC likelihood).
    selection_mode : ``\"min\"`` / ``\"max\"`` / None
        If set, circle the extremal model; legend uses
        ``selected model (N_2b=..., N_3b=...)``.
    title_metric_name : unused (titles are not drawn).
    """
    del title_metric_name
    if not pod_records:
        return None

    groups: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
    for rec in pod_records:
        key = (int(rec["three_body_radial"]), int(rec["three_body_angular"]))
        groups.setdefault(key, []).append(rec)

    expected_groups = _pod_valid_hyperparameter_groups()
    plotted_keys = {(int(r["three_body_radial"]), int(r["three_body_angular"])) for r in pod_records}
    missing_groups = [g for g in expected_groups if g not in plotted_keys]
    if missing_groups:
        print(
            "  POD hyperparameter plot: no models for grid group(s) "
            + ", ".join(f"(n3r={a}, l3a={b})" for a, b in missing_groups),
            flush=True,
        )

    fig_w, fig_h = _HYPERPARAM_FIGSIZE
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    for (n3r, n3a) in sorted(groups):
        pts = sorted(groups[(n3r, n3a)], key=lambda r: int(r["two_body_radial"]))
        x = np.array([int(p["two_body_radial"]) for p in pts], dtype=float)
        y = np.array([float(p[metric_key]) for p in pts], dtype=float)
        yerr = np.array(
            [float(p.get(metric_std_key(metric_key), 0.0)) for p in pts],
            dtype=float,
        )
        expected_x = _pod_valid_two_body_radial_values(n3r, n3a)
        missing_x = sorted(set(expected_x) - set(int(v) for v in x))
        if missing_x:
            print(
                f"  POD hyperparameter plot: group (n3r={n3r}, l3a={n3a}) "
                f"missing 2-body radial value(s) {missing_x}",
                flush=True,
            )
        ax.errorbar(
            x,
            y,
            yerr=yerr,
            label=rf"$N_{{\mathrm{{3b}}}}={int(n3r) * int(n3a)}$",
            **_HYPERPARAM_ERRORBAR_KW,
        )

    if selection_mode is not None:
        sel = _select_metric_extremum_record(
            pod_records, metric_key, mode=selection_mode,
        )
        if sel is not None:
            _mark_selected_model_on_ax(
                ax,
                float(sel["two_body_radial"]),
                float(sel[metric_key]),
                label=_pod_hyperparam_selected_label(sel),
            )

    if reference_hline is not None:
        href, hlabel = reference_hline
        if np.isfinite(href) and (
            float(href) > 0.0
            or str(metric_key).startswith("bic")
            or str(metric_key).startswith("aic")
            or str(metric_key).startswith("waic")
            or str(metric_key).startswith("rmse")
        ):
            ax.axhline(
                float(href),
                color="black",
                linestyle=":",
                linewidth=1.6,
                zorder=2.5,
                label=hlabel,
            )

    _style_hyperparam_axes(
        ax,
        fig,
        xlabel=r"$n_{\mathrm{rad}}$ (2-body radial basis functions)",
        ylabel=ylabel,
        log_y=log_y,
        show_title=False,
        legend_outside=legend_outside,
        title="",
        xticks=_POD_TWO_BODY_RADIAL_GRID,
        xlim=(
            min(_POD_TWO_BODY_RADIAL_GRID) - 0.5,
            max(_POD_TWO_BODY_RADIAL_GRID) + 0.5,
        ),
    )

    tech_slug = re.sub(r"[^\w]+", "_", technique)
    selected_tag = "_selected" if selection_mode is not None else ""
    out = os.path.join(
        figures_dir,
        f"{_safe_filename_slug(family_label)}_{filename_suffix}_"
        f"{plot_target}_{tech_slug}{selected_tag}.png",
    )
    _save_hyperparam_figure(
        fig,
        out,
        dpi=dpi,
        n_records=len(pod_records),
        n_groups=len(groups),
    )
    return out


def _plot_acsf_metric_vs_M(
    acsf_records: Sequence[Dict[str, Any]],
    figures_dir: str,
    *,
    plot_target: str,
    technique: str,
    family_label: str,
    metric_key: str,
    ylabel: str,
    filename_suffix: str,
    log_y: bool = False,
    dpi: int = 150,
    show_title: bool = False,
    legend_outside: bool = True,
    reference_hline: Optional[Tuple[float, str]] = None,
    selection_mode: Optional[str] = None,
    title_metric_name: Optional[str] = None,
) -> Optional[str]:
    """Metric vs ``M`` for ACSF hopping models, grouped by fixed ``W``.

    Parameters
    ----------
    reference_hline : (value, label) or None
        Optional dashed horizontal reference (e.g. combined LETB likelihood).
    selection_mode : ``\"min\"`` / ``\"max\"`` / None
        If set, circle the extremal model; legend uses
        ``selected model (M=..., W=...)``.
    title_metric_name : unused (titles are not drawn).
    """
    del title_metric_name
    if not acsf_records:
        return None

    groups: Dict[int, List[Dict[str, Any]]] = {}
    for rec in acsf_records:
        groups.setdefault(int(rec["W"]), []).append(rec)

    fig_w, fig_h = _HYPERPARAM_FIGSIZE
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    for w_val in sorted(groups):
        pts = sorted(groups[w_val], key=lambda r: int(r["M"]))
        x = np.array([int(p["M"]) for p in pts], dtype=float)
        y = np.array([float(p[metric_key]) for p in pts], dtype=float)
        yerr = np.array(
            [float(p.get(metric_std_key(metric_key), 0.0)) for p in pts],
            dtype=float,
        )
        ax.errorbar(
            x,
            y,
            yerr=yerr,
            label=rf"$W={w_val}$",
            **_HYPERPARAM_ERRORBAR_KW,
        )

    if selection_mode is not None:
        sel = _select_metric_extremum_record(
            acsf_records, metric_key, mode=selection_mode,
        )
        if sel is not None:
            _mark_selected_model_on_ax(
                ax,
                float(sel["M"]),
                float(sel[metric_key]),
                label=_acsf_hyperparam_selected_label(sel),
            )

    if reference_hline is not None:
        href, hlabel = reference_hline
        if np.isfinite(href) and (
            float(href) > 0.0
            or str(metric_key).startswith("bic")
            or str(metric_key).startswith("aic")
            or str(metric_key).startswith("waic")
            or str(metric_key).startswith("rmse")
        ):
            ax.axhline(
                float(href),
                color="black",
                linestyle=":",
                linewidth=1.6,
                zorder=2.5,
                label=hlabel,
            )

    m_grid = sorted({int(r["M"]) for r in acsf_records})
    m_xlim = None
    if m_grid:
        m_xlim = (min(m_grid) - 0.5, max(m_grid) + 0.5)

    _style_hyperparam_axes(
        ax,
        fig,
        xlabel=r"$M$ (radial basis functions)",
        ylabel=ylabel,
        log_y=log_y,
        show_title=False,
        legend_outside=legend_outside,
        title="",
        xticks=m_grid or None,
        xlim=m_xlim,
    )

    tech_slug = re.sub(r"[^\w]+", "_", technique)
    selected_tag = "_selected" if selection_mode is not None else ""
    out = os.path.join(
        figures_dir,
        f"{_safe_filename_slug(family_label)}_{filename_suffix}_"
        f"{plot_target}_{tech_slug}{selected_tag}.png",
    )
    _save_hyperparam_figure(
        fig,
        out,
        dpi=dpi,
        n_records=len(acsf_records),
        n_groups=len(groups),
    )
    return out


def plot_pod_nll_vs_two_body_radial(
    pod_records: Sequence[Dict[str, Any]],
    figures_dir: str,
    *,
    plot_target: str,
    technique: str,
    family_label: str = "POD_energy",
    dpi: int = 150,
) -> Optional[str]:
    """NLL vs 2-body radial basis count, grouped by 3-body radial / angular."""
    return _plot_pod_metric_vs_two_body_radial(
        pod_records,
        figures_dir,
        plot_target=plot_target,
        technique=technique,
        family_label=family_label,
        metric_key="nll",
        ylabel="NLL",
        filename_suffix="nll_vs_two_body_radial",
        log_y=False,
        dpi=dpi,
    )


def plot_pod_likelihood_vs_two_body_radial(
    pod_records: Sequence[Dict[str, Any]],
    figures_dir: str,
    *,
    plot_target: str,
    technique: str,
    family_label: str = "POD_energy",
    dpi: int = 150,
    reference_hline: Optional[Tuple[float, str]] = None,
) -> Optional[str]:
    """Likelihood vs 2-body radial basis count, grouped by 3-body radial / angular."""
    return _plot_pod_metric_vs_two_body_radial(
        pod_records,
        figures_dir,
        plot_target=plot_target,
        technique=technique,
        family_label=family_label,
        metric_key="likelihood",
        ylabel=r"$\langle \mathcal{L} \rangle$",
        filename_suffix="likelihood_vs_two_body_radial",
        log_y=False,
        dpi=dpi,
        reference_hline=reference_hline,
        selection_mode="max",
    )


def plot_acsf_nll_vs_M(
    acsf_records: Sequence[Dict[str, Any]],
    figures_dir: str,
    *,
    plot_target: str,
    technique: str,
    family_label: str,
    dpi: int = 150,
) -> Optional[str]:
    """NLL vs ``M`` for ACSF hopping models, grouped by fixed ``W``."""
    return _plot_acsf_metric_vs_M(
        acsf_records,
        figures_dir,
        plot_target=plot_target,
        technique=technique,
        family_label=family_label,
        metric_key="nll",
        ylabel="NLL",
        filename_suffix="nll_vs_M",
        log_y=False,
        dpi=dpi,
    )


def plot_acsf_likelihood_vs_M(
    acsf_records: Sequence[Dict[str, Any]],
    figures_dir: str,
    *,
    plot_target: str,
    technique: str,
    family_label: str,
    dpi: int = 150,
    reference_hline: Optional[Tuple[float, str]] = None,
) -> Optional[str]:
    """Likelihood vs ``M`` for ACSF hopping models, grouped by fixed ``W``."""
    return _plot_acsf_metric_vs_M(
        acsf_records,
        figures_dir,
        plot_target=plot_target,
        technique=technique,
        family_label=family_label,
        metric_key="likelihood",
        ylabel=r"$\langle \mathcal{L} \rangle$",
        filename_suffix="likelihood_vs_M",
        log_y=False,
        dpi=dpi,
        reference_hline=reference_hline,
        selection_mode="max",
    )


def plot_pod_loo_log_predictive_vs_two_body_radial(
    pod_records: Sequence[Dict[str, Any]],
    figures_dir: str,
    *,
    plot_target: str,
    technique: str,
    family_label: str = "POD_energy",
    dpi: int = 150,
) -> Optional[str]:
    """LOO log predictive likelihood vs 2-body radial count."""
    return _plot_pod_metric_vs_two_body_radial(
        pod_records,
        figures_dir,
        plot_target=plot_target,
        technique=technique,
        family_label=family_label,
        metric_key=LOO_LOG_PREDICTIVE_KEY,
        ylabel=r"$L_{\mathrm{LOO}}$",
        filename_suffix="loo_log_predictive_vs_two_body_radial",
        log_y=False,
        dpi=dpi,
    )


def plot_acsf_loo_log_predictive_vs_M(
    acsf_records: Sequence[Dict[str, Any]],
    figures_dir: str,
    *,
    plot_target: str,
    technique: str,
    family_label: str,
    dpi: int = 150,
) -> Optional[str]:
    """LOO log predictive likelihood vs ``M`` for ACSF hopping models."""
    return _plot_acsf_metric_vs_M(
        acsf_records,
        figures_dir,
        plot_target=plot_target,
        technique=technique,
        family_label=family_label,
        metric_key=LOO_LOG_PREDICTIVE_KEY,
        ylabel=r"$L_{\mathrm{LOO}}$",
        filename_suffix="loo_log_predictive_vs_M",
        log_y=False,
        dpi=dpi,
    )


def plot_pod_bic_vs_two_body_radial(
    pod_records: Sequence[Dict[str, Any]],
    figures_dir: str,
    *,
    plot_target: str,
    technique: str,
    family_label: str = "POD_energy",
    dpi: int = 150,
    reference_hline: Optional[Tuple[float, str]] = None,
    metric_key: str = "bic",
    filename_suffix: str = "bic_vs_two_body_radial",
    ylabel: str = "BIC",
) -> Optional[str]:
    """BIC vs 2-body radial basis count, grouped by 3-body radial / angular."""
    return _plot_pod_metric_vs_two_body_radial(
        pod_records,
        figures_dir,
        plot_target=plot_target,
        technique=technique,
        family_label=family_label,
        metric_key=metric_key,
        ylabel=ylabel,
        filename_suffix=filename_suffix,
        log_y=False,
        dpi=dpi,
        reference_hline=reference_hline,
        selection_mode="min",
    )


def plot_acsf_bic_vs_M(
    acsf_records: Sequence[Dict[str, Any]],
    figures_dir: str,
    *,
    plot_target: str,
    technique: str,
    family_label: str,
    dpi: int = 150,
    reference_hline: Optional[Tuple[float, str]] = None,
    metric_key: str = "bic",
    filename_suffix: str = "bic_vs_M",
    ylabel: str = "BIC",
) -> Optional[str]:
    """BIC vs ``M`` for ACSF hopping models, grouped by fixed ``W``."""
    return _plot_acsf_metric_vs_M(
        acsf_records,
        figures_dir,
        plot_target=plot_target,
        technique=technique,
        family_label=family_label,
        metric_key=metric_key,
        ylabel=ylabel,
        filename_suffix=filename_suffix,
        log_y=False,
        dpi=dpi,
        reference_hline=reference_hline,
        selection_mode="min",
    )


def _monotone_hull_xy(
    x: np.ndarray,
    y: np.ndarray,
    *,
    side: str = "lower",
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    Open convex-hull chain from smallest ``x`` to largest ``x``.

    ``side="lower"`` / ``"upper"`` selects the lower or upper envelope
    (Andrew's monotone chain). Not a closed polygon.
    """
    side_l = str(side).lower().strip()
    if side_l not in ("lower", "upper"):
        raise ValueError(f"side must be 'lower' or 'upper', got {side!r}")
    pts = np.column_stack([np.asarray(x, dtype=float), np.asarray(y, dtype=float)])
    pts = pts[np.isfinite(pts).all(axis=1)]
    if pts.shape[0] < 2:
        return None
    # Unique by (x, y); keep one point per x (extreme y on the requested side).
    pts = np.unique(pts, axis=0)
    # For lower: prefer lowest y at each x; for upper: highest y.
    y_secondary = pts[:, 1] if side_l == "lower" else -pts[:, 1]
    order = np.lexsort((y_secondary, pts[:, 0]))
    pts = pts[order]
    _, uniq_idx = np.unique(pts[:, 0], return_index=True)
    pts = pts[np.sort(uniq_idx)]
    if pts.shape[0] < 2:
        return None

    def _cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    chain_pts: List[np.ndarray] = []
    for p in pts:
        if side_l == "lower":
            while len(chain_pts) >= 2 and _cross(chain_pts[-2], chain_pts[-1], p) <= 0.0:
                chain_pts.pop()
        else:
            while len(chain_pts) >= 2 and _cross(chain_pts[-2], chain_pts[-1], p) >= 0.0:
                chain_pts.pop()
        chain_pts.append(p)
    chain = np.asarray(chain_pts, dtype=float)
    return chain[:, 0], chain[:, 1]


def _lower_convex_hull_xy(x: np.ndarray, y: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Lower convex hull from min ``x`` to max ``x`` (open chain)."""
    return _monotone_hull_xy(x, y, side="lower")


def _upper_convex_hull_xy(x: np.ndarray, y: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Upper convex hull from min ``x`` to max ``x`` (open chain)."""
    return _monotone_hull_xy(x, y, side="upper")


def _n_params_for_model(
    model_name: str,
    *,
    metrics_path: str,
    plot_target: str,
    ensemble_root: str,
    technique: str = "mcmc",
) -> float:
    """Parameter count ``k`` from the min-miscalibration MCMC ensemble."""
    del plot_target, technique  # k is read from the ensemble dict, not target-specific
    try:
        cv, _, _, _ = metric_at_min_miscalibration(metrics_path, "likelihood")
        if not np.isfinite(cv):
            cv, _, _, _ = metric_at_min_miscalibration(metrics_path, "nll")
        if not np.isfinite(cv):
            return float("nan")
        pkl_path = mcmc_pickle_nearest_temperature(
            model_name, float(cv), ensemble_root, require_ypred=True,
        )
        if pkl_path is None or not os.path.isfile(pkl_path):
            return float("nan")
        d = load_ensemble_pickle(pkl_path)
        k = _n_params_from_ensemble_dict(d.get("ensemble"))
        return float(k) if k > 0 else float("nan")
    except Exception as exc:
        print(
            f"  Warning: could not resolve k for {model_name!r}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return float("nan")


def _likelihood_baseline_stats(
    metrics_dir: str,
    *,
    technique: str,
    plot_target: str,
    model_name: str,
    legend_label: str,
    ensemble_root: str = "ensembles",
) -> Optional[Dict[str, float]]:
    """Mean likelihood and ``k`` at min-miscalibration for a baseline model."""
    path = metrics_npz_path(metrics_dir, model_name, technique, plot_target)
    if not os.path.isfile(path):
        safe = re.sub(r"[^\w.\-]+", "_", model_name)
        alt = os.path.join(
            metrics_dir,
            f"calibration_{safe}_{technique}_{plot_target}.npz",
        )
        path = alt if os.path.isfile(alt) else path
    href = _likelihood_reference_hline(
        metrics_dir,
        technique=technique,
        plot_target=plot_target,
        model_name=model_name,
        legend_label=legend_label,
    )
    if href is None:
        return None
    likelihood, _ = href
    k = _n_params_for_model(
        model_name,
        metrics_path=path,
        plot_target=plot_target,
        ensemble_root=ensemble_root,
        technique=technique,
    )
    return {
        "likelihood": float(likelihood),
        "k": float(k),
    }


def _attach_k_to_calibration_records(
    records: Sequence[Dict[str, Any]],
    entries: Sequence[Tuple[str, str]],
    *,
    ensemble_root: str,
    technique: str,
) -> List[Dict[str, Any]]:
    """Copy records and fill ``k`` from min-miscalibration ensemble pickles."""
    path_by_name = {name: path for name, path in entries}
    out: List[Dict[str, Any]] = []
    for rec in records:
        row = dict(rec)
        if not np.isfinite(float(row.get("k", float("nan")))):
            name = str(row.get("model_name", ""))
            path = path_by_name.get(name)
            if path is not None:
                target = resolve_target_for_model(
                    name,
                    target_arg=None,
                    ensemble_root=ensemble_root,
                    metrics_dir=os.path.dirname(path) or DEFAULT_CALIBRATION_METRICS_DIR,
                    technique=technique,
                )
                row["k"] = _n_params_for_model(
                    name,
                    metrics_path=path,
                    plot_target=target,
                    ensemble_root=ensemble_root,
                    technique=technique,
                )
        out.append(row)
    return out


def plot_metric_vs_n_params(
    model_records: Sequence[Dict[str, Any]],
    figures_dir: str,
    *,
    family_label: str,
    baseline_label: str,
    baseline_k: float,
    baseline_y: float,
    metric_key: str,
    ylabel: str,
    filename_stem: str,
    plot_target: str,
    technique: str,
    hull_side: str = "lower",
    selection_mode: Optional[str] = None,
    title: Optional[str] = None,
    dpi: int = 150,
) -> Optional[str]:
    """
    Scatter metric vs number of parameters with a dotted open convex-hull overlay
    from min ``k`` to max ``k``.

    Legend shows ``family_label``, ``baseline_label``, and the selected-model
    marker when ``selection_mode`` is set (no hull entry).
    ``hull_side`` is ``\"lower\"`` (e.g. BIC) or ``\"upper\"`` (e.g. likelihood).
    """
    finite_recs: List[Dict[str, Any]] = []
    xs: List[float] = []
    ys: List[float] = []
    for rec in model_records:
        k = float(rec.get("k", float("nan")))
        yv = float(rec.get(metric_key, float("nan")))
        if np.isfinite(k) and np.isfinite(yv):
            finite_recs.append(rec)
            xs.append(k)
            ys.append(yv)
    if not xs:
        print(
            f"No finite (k, {metric_key}) points for {family_label} "
            f"{filename_stem} plot.",
            flush=True,
        )
        return None

    x_fam = np.asarray(xs, dtype=float)
    y_fam = np.asarray(ys, dtype=float)

    fig_w, fig_h = _HYPERPARAM_FIGSIZE
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    fam_color = "#1f77b4"
    base_color = "#000000"
    ax.scatter(
        x_fam,
        y_fam,
        s=46,
        c=fam_color,
        edgecolors="none",
        zorder=3,
        label=family_label,
    )
    if np.isfinite(baseline_k) and np.isfinite(baseline_y):
        ax.scatter(
            [float(baseline_k)],
            [float(baseline_y)],
            s=70,
            c=base_color,
            marker="s",
            edgecolors="none",
            zorder=4,
            label=baseline_label,
        )
        x_all = np.concatenate([x_fam, [float(baseline_k)]])
        y_all = np.concatenate([y_fam, [float(baseline_y)]])
    else:
        x_all, y_all = x_fam, y_fam

    hull = _monotone_hull_xy(x_all, y_all, side=hull_side)
    if hull is not None:
        hx, hy = hull
        ax.plot(
            hx,
            hy,
            color="0.2",
            linestyle=":",
            linewidth=1.6,
            zorder=2,
        )

    if selection_mode is not None:
        sel = _select_metric_extremum_record(
            finite_recs, metric_key, mode=selection_mode,
        )
        if sel is not None:
            _mark_selected_model_on_ax(
                ax,
                float(sel["k"]),
                float(sel[metric_key]),
                label=_n_params_label_from_record(sel),
            )

    tech_label = _SAMPLING_LABEL.get(technique, technique)
    del title  # titles omitted for these scatter figures
    ax.set_xlabel(r"Number of parameters $k$")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", frameon=False)
    fig.tight_layout()

    out = os.path.join(
        figures_dir,
        f"{family_label}_{filename_stem}_{plot_target}_{technique}.png",
    )
    out = out.replace(" ", "_")
    _savefig_png(
        fig,
        out,
        dpi=dpi,
        pad_inches=_HYPERPARAM_SAVE_PAD_INCHES,
    )
    plt.close(fig)
    print(
        f"Wrote {out}  ({len(x_fam)} {family_label} + "
        f"{'1 ' + baseline_label if np.isfinite(baseline_k) else 'no baseline'}; "
        f"{tech_label})",
        flush=True,
    )
    return out


def plot_bic_vs_n_params(
    model_records: Sequence[Dict[str, Any]],
    figures_dir: str,
    *,
    family_label: str,
    baseline_label: str,
    baseline_k: float,
    baseline_bic: float,
    plot_target: str,
    technique: str,
    dpi: int = 150,
) -> Optional[str]:
    """Scatter BIC vs ``k`` with dotted lower convex hull (min ``k`` → max ``k``)."""
    return plot_metric_vs_n_params(
        model_records,
        figures_dir,
        family_label=family_label,
        baseline_label=baseline_label,
        baseline_k=baseline_k,
        baseline_y=baseline_bic,
        metric_key="bic",
        ylabel="BIC",
        filename_stem="bic_vs_n_params",
        plot_target=plot_target,
        technique=technique,
        hull_side="lower",
        selection_mode="min",
        title="BIC",
        dpi=dpi,
    )


def plot_likelihood_vs_n_params(
    model_records: Sequence[Dict[str, Any]],
    figures_dir: str,
    *,
    family_label: str,
    baseline_label: str,
    baseline_k: float,
    baseline_likelihood: float,
    plot_target: str,
    technique: str,
    dpi: int = 150,
) -> Optional[str]:
    """
    Scatter mean likelihood vs ``k`` with dotted upper convex hull
    (min ``k`` → max ``k``).
    """
    return plot_metric_vs_n_params(
        model_records,
        figures_dir,
        family_label=family_label,
        baseline_label=baseline_label,
        baseline_k=baseline_k,
        baseline_y=baseline_likelihood,
        metric_key="likelihood",
        ylabel="Average likelihood",
        filename_stem="likelihood_vs_n_params",
        plot_target=plot_target,
        technique=technique,
        hull_side="upper",
        selection_mode="max",
        title="Average likelihood",
        dpi=dpi,
    )


def plot_log_evidence_vs_n_params(
    model_records: Sequence[Dict[str, Any]],
    figures_dir: str,
    *,
    family_label: str,
    plot_target: str,
    technique: str,
    dpi: int = 150,
) -> Optional[str]:
    """
    Scatter log model evidence vs ``k`` with dotted upper convex hull
    (min ``k`` → max ``k``).
    """
    return plot_metric_vs_n_params(
        model_records,
        figures_dir,
        family_label=family_label,
        baseline_label="",
        baseline_k=float("nan"),
        baseline_y=float("nan"),
        metric_key="log_model_evidence",
        ylabel=r"$\ln p$ (model evidence)",
        filename_stem="log_model_evidence_vs_n_params",
        plot_target=plot_target,
        technique=technique,
        hull_side="upper",
        selection_mode="max",
        title="Log model evidence",
        dpi=dpi,
    )


def plot_pod_waic_vs_two_body_radial(
    pod_records: Sequence[Dict[str, Any]],
    figures_dir: str,
    *,
    plot_target: str,
    technique: str,
    family_label: str = "POD_energy",
    dpi: int = 150,
    reference_hline: Optional[Tuple[float, str]] = None,
) -> Optional[str]:
    """WAIC vs 2-body radial basis count, grouped by 3-body radial / angular."""
    return _plot_pod_metric_vs_two_body_radial(
        pod_records,
        figures_dir,
        plot_target=plot_target,
        technique=technique,
        family_label=family_label,
        metric_key="waic",
        ylabel="WAIC",
        filename_suffix="waic_vs_two_body_radial",
        log_y=False,
        dpi=dpi,
        reference_hline=reference_hline,
    )


def plot_acsf_waic_vs_M(
    acsf_records: Sequence[Dict[str, Any]],
    figures_dir: str,
    *,
    plot_target: str,
    technique: str,
    family_label: str,
    dpi: int = 150,
    reference_hline: Optional[Tuple[float, str]] = None,
) -> Optional[str]:
    """WAIC vs ``M`` for ACSF hopping models, grouped by fixed ``W``."""
    return _plot_acsf_metric_vs_M(
        acsf_records,
        figures_dir,
        plot_target=plot_target,
        technique=technique,
        family_label=family_label,
        metric_key="waic",
        ylabel="WAIC",
        filename_suffix="waic_vs_M",
        log_y=False,
        dpi=dpi,
        reference_hline=reference_hline,
    )


def plot_pod_aic_vs_two_body_radial(
    pod_records: Sequence[Dict[str, Any]],
    figures_dir: str,
    *,
    plot_target: str,
    technique: str,
    family_label: str = "POD_energy",
    dpi: int = 150,
    reference_hline: Optional[Tuple[float, str]] = None,
) -> Optional[str]:
    """AIC vs 2-body radial basis count, grouped by 3-body radial / angular."""
    return _plot_pod_metric_vs_two_body_radial(
        pod_records,
        figures_dir,
        plot_target=plot_target,
        technique=technique,
        family_label=family_label,
        metric_key="aic",
        ylabel="AIC",
        filename_suffix="aic_vs_two_body_radial",
        log_y=False,
        dpi=dpi,
        reference_hline=reference_hline,
    )


def plot_acsf_aic_vs_M(
    acsf_records: Sequence[Dict[str, Any]],
    figures_dir: str,
    *,
    plot_target: str,
    technique: str,
    family_label: str,
    dpi: int = 150,
    reference_hline: Optional[Tuple[float, str]] = None,
) -> Optional[str]:
    """AIC vs ``M`` for ACSF hopping models, grouped by fixed ``W``."""
    return _plot_acsf_metric_vs_M(
        acsf_records,
        figures_dir,
        plot_target=plot_target,
        technique=technique,
        family_label=family_label,
        metric_key="aic",
        ylabel="AIC",
        filename_suffix="aic_vs_M",
        log_y=False,
        dpi=dpi,
        reference_hline=reference_hline,
    )


def plot_pod_rmse_vs_two_body_radial(
    pod_records: Sequence[Dict[str, Any]],
    figures_dir: str,
    *,
    plot_target: str,
    technique: str,
    family_label: str = "POD_energy",
    dpi: int = 150,
    reference_hline: Optional[Tuple[float, str]] = None,
) -> Optional[str]:
    """Validation RMSE at max-likelihood θ̂ vs 2-body radial basis count."""
    return _plot_pod_metric_vs_two_body_radial(
        pod_records,
        figures_dir,
        plot_target=plot_target,
        technique=technique,
        family_label=family_label,
        metric_key="rmse",
        ylabel="RMSE",
        filename_suffix="rmse_vs_two_body_radial",
        log_y=False,
        dpi=dpi,
        reference_hline=reference_hline,
    )


def plot_acsf_rmse_vs_M(
    acsf_records: Sequence[Dict[str, Any]],
    figures_dir: str,
    *,
    plot_target: str,
    technique: str,
    family_label: str,
    dpi: int = 150,
    reference_hline: Optional[Tuple[float, str]] = None,
) -> Optional[str]:
    """Validation RMSE at max-likelihood θ̂ vs ``M`` for ACSF hopping models."""
    return _plot_acsf_metric_vs_M(
        acsf_records,
        figures_dir,
        plot_target=plot_target,
        technique=technique,
        family_label=family_label,
        metric_key="rmse",
        ylabel="RMSE",
        filename_suffix="rmse_vs_M",
        log_y=False,
        dpi=dpi,
        reference_hline=reference_hline,
    )


def plot_pod_log_evidence_vs_two_body_radial(
    pod_records: Sequence[Dict[str, Any]],
    figures_dir: str,
    *,
    plot_target: str,
    technique: str,
    family_label: str = "POD_energy",
    dpi: int = 150,
) -> Optional[str]:
    """Log model evidence vs 2-body radial basis count for linear POD models."""
    return _plot_pod_metric_vs_two_body_radial(
        pod_records,
        figures_dir,
        plot_target=plot_target,
        technique=technique,
        family_label=family_label,
        metric_key="log_model_evidence",
        ylabel=r"$\ln p$ (model evidence)",
        filename_suffix="log_model_evidence_vs_two_body_radial",
        log_y=False,
        dpi=dpi,
        selection_mode="max",
    )


def plot_acsf_log_evidence_vs_M(
    acsf_records: Sequence[Dict[str, Any]],
    figures_dir: str,
    *,
    plot_target: str,
    technique: str,
    family_label: str,
    dpi: int = 150,
) -> Optional[str]:
    """Log model evidence vs ``M`` for linear ACSF_hoppings_sk models."""
    return _plot_acsf_metric_vs_M(
        acsf_records,
        figures_dir,
        plot_target=plot_target,
        technique=technique,
        family_label=family_label,
        metric_key="log_model_evidence",
        ylabel=r"$\ln p$ (model evidence)",
        filename_suffix="log_model_evidence_vs_M",
        log_y=False,
        dpi=dpi,
        selection_mode="max",
    )


def plot_calibration_hyperparam_figures(
    entries: Sequence[Tuple[str, str]],
    figures_dir: str,
    *,
    plot_target: str,
    technique: str,
    plot_nll: bool = False,
    plot_likelihood: bool = False,
    plot_loo: bool = False,
    plot_bic: bool = False,
    plot_waic: bool = False,
    plot_aic: bool = False,
    plot_rmse: bool = False,
    plot_log_evidence: bool = False,
    dpi: int = 150,
    metrics_dir: str = DEFAULT_CALIBRATION_METRICS_DIR,
    ensemble_root: str = "ensembles",
) -> None:
    """Generate POD/ACSF hyperparameter figures for calibration / evidence metrics."""
    if (
        not plot_nll
        and not plot_likelihood
        and not plot_loo
        and not plot_bic
        and not plot_waic
        and not plot_aic
        and not plot_rmse
        and not plot_log_evidence
    ):
        return

    pod_records: List[Dict[str, Any]] = []
    acsf_records: List[Dict[str, Any]] = []
    if plot_nll or plot_likelihood or plot_loo:
        pod_records, acsf_records = collect_hyperparam_calibration_records(entries)

    letb_lik_hline: Optional[Tuple[float, str]] = None
    rebo_kc_lik_hline: Optional[Tuple[float, str]] = None
    rebo_lik_stats: Optional[Dict[str, float]] = None
    letb_lik_stats: Optional[Dict[str, float]] = None
    if plot_likelihood:
        # Always resolve both baselines (POD+ACSF compare runs need both).
        rebo_lik_stats = _likelihood_baseline_stats(
            metrics_dir,
            technique=technique,
            plot_target="energy",
            model_name="REBO+Kolmogorov_Crespi",
            legend_label="REBO+KC",
            ensemble_root=ensemble_root,
        )
        letb_lik_stats = _likelihood_baseline_stats(
            metrics_dir,
            technique=technique,
            plot_target="hopping",
            model_name="LETB",
            legend_label="LETB",
            ensemble_root=ensemble_root,
        )
        if rebo_lik_stats is not None:
            rebo_kc_lik_hline = (
                float(rebo_lik_stats["likelihood"]),
                "REBO+KC",
            )
        if letb_lik_stats is not None:
            letb_lik_hline = (
                float(letb_lik_stats["likelihood"]),
                "LETB",
            )

    if plot_nll:
        pod_nll = [r for r in pod_records if np.isfinite(r.get("nll", np.nan))]
        if pod_nll:
            for rcut, recs in _group_pod_records_by_rcut(pod_nll):
                plot_pod_nll_vs_two_body_radial(
                    recs,
                    figures_dir,
                    plot_target=plot_target,
                    technique=technique,
                    family_label=_pod_family_label_for_rcut(rcut),
                    dpi=dpi,
                )
        elif pod_records:
            print(
                "No POD_energy models with finite NLL at min miscalibration "
                "for hyperparameter plot.",
                flush=True,
            )
        else:
            print(
                "No POD_energy models with resolvable hyperparameters for "
                "NLL hyperparameter plot.",
                flush=True,
            )

        acsf_by_family: Dict[str, List[Dict[str, Any]]] = {}
        for rec in acsf_records:
            acsf_by_family.setdefault(str(rec["family"]), []).append(rec)
        for family, recs in sorted(acsf_by_family.items()):
            plot_acsf_nll_vs_M(
                recs,
                figures_dir,
                plot_target=plot_target,
                technique=technique,
                family_label=family,
                dpi=dpi,
            )
        if not acsf_records:
            print("No ACSF_hoppings models with finite NLL for hyperparameter plot.", flush=True)

    if plot_likelihood:
        pod_lik = [r for r in pod_records if r.get("likelihood", 0.0) > 0.0]
        pod_lik = _attach_k_to_calibration_records(
            pod_lik,
            entries,
            ensemble_root=ensemble_root,
            technique=technique,
        )
        if pod_lik:
            for rcut, recs in _group_pod_records_by_rcut(pod_lik):
                plot_pod_likelihood_vs_two_body_radial(
                    recs,
                    figures_dir,
                    plot_target="energy",
                    technique=technique,
                    family_label=_pod_family_label_for_rcut(rcut),
                    dpi=dpi,
                    reference_hline=rebo_kc_lik_hline,
                )
        else:
            print(
                "No POD_energy models with finite likelihood for hyperparameter plot "
                "(rerun --calculate to populate likelihood arrays).",
                flush=True,
            )

        acsf_lik_recs = [
            r for r in acsf_records if float(r.get("likelihood", 0.0)) > 0.0
        ]
        acsf_lik_recs = _attach_k_to_calibration_records(
            acsf_lik_recs,
            entries,
            ensemble_root=ensemble_root,
            technique=technique,
        )
        acsf_by_family = {}
        for rec in acsf_lik_recs:
            acsf_by_family.setdefault(str(rec["family"]), []).append(rec)
        for family, recs in sorted(acsf_by_family.items()):
            plot_acsf_likelihood_vs_M(
                recs,
                figures_dir,
                plot_target="hopping",
                technique=technique,
                family_label=family,
                dpi=dpi,
                reference_hline=letb_lik_hline,
            )
        if not acsf_by_family:
            print(
                "No ACSF_hoppings models with finite likelihood for hyperparameter plot "
                "(rerun --calculate to populate likelihood arrays).",
                flush=True,
            )

        # Average likelihood vs number of parameters (scatter + upper convex hull).
        pod_lik_k = [
            r for r in pod_lik
            if np.isfinite(r.get("k", np.nan)) and float(r.get("likelihood", 0.0)) > 0.0
        ]
        if pod_lik_k:
            plot_likelihood_vs_n_params(
                pod_lik_k,
                figures_dir,
                family_label="POD",
                baseline_label="REBO+KC",
                baseline_k=(
                    float(rebo_lik_stats["k"])
                    if rebo_lik_stats is not None
                    else float("nan")
                ),
                baseline_likelihood=(
                    float(rebo_lik_stats["likelihood"])
                    if rebo_lik_stats is not None
                    else float("nan")
                ),
                plot_target="energy",
                technique=technique,
                dpi=dpi,
            )

        bdtb_lik_k = [
            r for r in acsf_lik_recs
            if str(r.get("family", "")) == "ACSF_hoppings_sk"
            and np.isfinite(r.get("k", np.nan))
        ]
        if bdtb_lik_k:
            plot_likelihood_vs_n_params(
                bdtb_lik_k,
                figures_dir,
                family_label="BDTB",
                baseline_label="LETB",
                baseline_k=(
                    float(letb_lik_stats["k"])
                    if letb_lik_stats is not None
                    else float("nan")
                ),
                baseline_likelihood=(
                    float(letb_lik_stats["likelihood"])
                    if letb_lik_stats is not None
                    else float("nan")
                ),
                plot_target="hopping",
                technique=technique,
                dpi=dpi,
            )

    if plot_loo:
        pod_loo = [
            r for r in pod_records
            if np.isfinite(r.get(LOO_LOG_PREDICTIVE_KEY, np.nan))
        ]
        if pod_loo:
            for rcut, recs in _group_pod_records_by_rcut(pod_loo):
                plot_pod_loo_log_predictive_vs_two_body_radial(
                    recs,
                    figures_dir,
                    plot_target=plot_target,
                    technique=technique,
                    family_label=_pod_family_label_for_rcut(rcut),
                    dpi=dpi,
                )
        else:
            print(
                "No POD_energy models with finite LOO log predictive likelihood "
                "(rerun --calculate to populate arrays).",
                flush=True,
            )

        acsf_by_family = {}
        for rec in acsf_records:
            if np.isfinite(rec.get(LOO_LOG_PREDICTIVE_KEY, np.nan)):
                acsf_by_family.setdefault(str(rec["family"]), []).append(rec)
        for family, recs in sorted(acsf_by_family.items()):
            plot_acsf_loo_log_predictive_vs_M(
                recs,
                figures_dir,
                plot_target=plot_target,
                technique=technique,
                family_label=family,
                dpi=dpi,
            )
        if not acsf_by_family:
            print(
                "No ACSF_hoppings models with finite LOO log predictive likelihood "
                "(rerun --calculate to populate arrays).",
                flush=True,
            )

    if plot_bic:
        if technique != "mcmc":
            print(
                "BIC hyperparameter plots require MCMC ensembles "
                f"(got technique={technique!r}); skipping.",
                file=sys.stderr,
                flush=True,
            )
        else:
            # Validation/test split only: θ̂ = argmin C_val, normalized L̂.
            # Collect once; reuse for hyperparam curves and BIC-vs-k scatter.
            theta_hat_on = "eval"
            metric_key = "bic"
            pod_bic, acsf_bic = collect_bic_hyperparam_records(
                entries,
                plot_target=plot_target,
                ensemble_root=ensemble_root,
                theta_hat_on=theta_hat_on,
            )
            rebo_stats = _bic_baseline_stats(
                metrics_dir,
                technique=technique,
                plot_target="energy",
                model_name="REBO+Kolmogorov_Crespi",
                legend_label="REBO+KC",
                ensemble_root=ensemble_root,
                theta_hat_on=theta_hat_on,
            )
            letb_stats = _bic_baseline_stats(
                metrics_dir,
                technique=technique,
                plot_target="hopping",
                model_name="LETB",
                legend_label="LETB",
                ensemble_root=ensemble_root,
                theta_hat_on=theta_hat_on,
            )
            rebo_hline: Optional[Tuple[float, str]] = (
                (float(rebo_stats["bic"]), "REBO+KC")
                if rebo_stats is not None
                else None
            )
            letb_hline: Optional[Tuple[float, str]] = (
                (float(letb_stats["bic"]), "LETB")
                if letb_stats is not None
                else None
            )

            pod_fin = [
                r for r in pod_bic if np.isfinite(r.get(metric_key, np.nan))
            ]
            if pod_fin:
                for rcut, recs in _group_pod_records_by_rcut(pod_fin):
                    plot_pod_bic_vs_two_body_radial(
                        recs,
                        figures_dir,
                        plot_target="energy",
                        technique=technique,
                        family_label=_pod_family_label_for_rcut(rcut),
                        dpi=dpi,
                        reference_hline=rebo_hline,
                        metric_key=metric_key,
                        filename_suffix="bic_vs_two_body_radial",
                        ylabel="BIC",
                    )
            else:
                print(
                    f"No POD_energy models with finite BIC "
                    f"(theta_hat_on={theta_hat_on}) for hyperparameter plot.",
                    flush=True,
                )

            acsf_by_family: Dict[str, List[Dict[str, Any]]] = {}
            for rec in acsf_bic:
                if np.isfinite(rec.get(metric_key, np.nan)):
                    acsf_by_family.setdefault(str(rec["family"]), []).append(rec)
            for family, recs in sorted(acsf_by_family.items()):
                plot_acsf_bic_vs_M(
                    recs,
                    figures_dir,
                    plot_target="hopping",
                    technique=technique,
                    family_label=family,
                    dpi=dpi,
                    reference_hline=letb_hline,
                    metric_key=metric_key,
                    filename_suffix="bic_vs_M",
                    ylabel="BIC",
                )
            if not acsf_by_family:
                print(
                    f"No ACSF_hoppings models with finite BIC "
                    f"(theta_hat_on={theta_hat_on}) for hyperparameter plot.",
                    flush=True,
                )

            # BIC vs number of parameters (scatter + convex hull).
            pod_k = [
                r for r in pod_fin
                if np.isfinite(r.get("k", np.nan))
            ]
            if pod_k:
                plot_bic_vs_n_params(
                    pod_k,
                    figures_dir,
                    family_label="POD",
                    baseline_label="REBO+KC",
                    baseline_k=(
                        float(rebo_stats["k"])
                        if rebo_stats is not None
                        else float("nan")
                    ),
                    baseline_bic=(
                        float(rebo_stats["bic"])
                        if rebo_stats is not None
                        else float("nan")
                    ),
                    plot_target="energy",
                    technique=technique,
                    dpi=dpi,
                )

            bdtb_k = [
                r for r in acsf_bic
                if str(r.get("family", "")) == "ACSF_hoppings_sk"
                and np.isfinite(r.get("bic", np.nan))
                and np.isfinite(r.get("k", np.nan))
            ]
            if bdtb_k:
                plot_bic_vs_n_params(
                    bdtb_k,
                    figures_dir,
                    family_label="BDTB",
                    baseline_label="LETB",
                    baseline_k=(
                        float(letb_stats["k"])
                        if letb_stats is not None
                        else float("nan")
                    ),
                    baseline_bic=(
                        float(letb_stats["bic"])
                        if letb_stats is not None
                        else float("nan")
                    ),
                    plot_target="hopping",
                    technique=technique,
                    dpi=dpi,
                )

    if plot_waic:
        if technique != "mcmc":
            print(
                "WAIC hyperparameter plots require MCMC ensembles "
                f"(got technique={technique!r}); skipping.",
                file=sys.stderr,
                flush=True,
            )
        else:
            pod_waic, acsf_waic = collect_waic_hyperparam_records(
                entries,
                plot_target=plot_target,
                ensemble_root=ensemble_root,
            )
            rebo_hline = _rebo_kc_waic_reference_hline(
                metrics_dir,
                technique=technique,
                plot_target="energy",
                ensemble_root=ensemble_root,
            )
            letb_hline = _letb_waic_reference_hline(
                metrics_dir,
                technique=technique,
                plot_target="hopping",
                ensemble_root=ensemble_root,
            )
            pod_fin = [r for r in pod_waic if np.isfinite(r.get("waic", np.nan))]
            if pod_fin:
                for rcut, recs in _group_pod_records_by_rcut(pod_fin):
                    plot_pod_waic_vs_two_body_radial(
                        recs,
                        figures_dir,
                        plot_target="energy",
                        technique=technique,
                        family_label=_pod_family_label_for_rcut(rcut),
                        dpi=dpi,
                        reference_hline=rebo_hline,
                    )
            else:
                print(
                    "No POD_energy models with finite WAIC for hyperparameter plot.",
                    flush=True,
                )

            acsf_by_family = {}
            for rec in acsf_waic:
                if np.isfinite(rec.get("waic", np.nan)):
                    acsf_by_family.setdefault(str(rec["family"]), []).append(rec)
            for family, recs in sorted(acsf_by_family.items()):
                plot_acsf_waic_vs_M(
                    recs,
                    figures_dir,
                    plot_target="hopping",
                    technique=technique,
                    family_label=family,
                    dpi=dpi,
                    reference_hline=letb_hline,
                )
            if not acsf_by_family:
                print(
                    "No ACSF_hoppings models with finite WAIC for hyperparameter plot.",
                    flush=True,
                )

    if plot_aic:
        if technique != "mcmc":
            print(
                "AIC hyperparameter plots require MCMC ensembles "
                f"(got technique={technique!r}); skipping.",
                file=sys.stderr,
                flush=True,
            )
        else:
            pod_aic, acsf_aic = collect_aic_hyperparam_records(
                entries,
                plot_target=plot_target,
                ensemble_root=ensemble_root,
            )
            pod_fin = [r for r in pod_aic if np.isfinite(r.get("aic", np.nan))]
            if pod_fin:
                for rcut, recs in _group_pod_records_by_rcut(pod_fin):
                    plot_pod_aic_vs_two_body_radial(
                        recs,
                        figures_dir,
                        plot_target="energy",
                        technique=technique,
                        family_label=_pod_family_label_for_rcut(rcut),
                        dpi=dpi,
                    )
            else:
                print(
                    "No POD_energy models with finite AIC for hyperparameter plot.",
                    flush=True,
                )

            acsf_by_family = {}
            for rec in acsf_aic:
                if np.isfinite(rec.get("aic", np.nan)):
                    acsf_by_family.setdefault(str(rec["family"]), []).append(rec)
            for family, recs in sorted(acsf_by_family.items()):
                plot_acsf_aic_vs_M(
                    recs,
                    figures_dir,
                    plot_target="hopping",
                    technique=technique,
                    family_label=family,
                    dpi=dpi,
                )
            if not acsf_by_family:
                print(
                    "No ACSF_hoppings models with finite AIC for hyperparameter plot.",
                    flush=True,
                )

    if plot_rmse:
        if technique != "mcmc":
            print(
                "RMSE hyperparameter plots require MCMC ensembles "
                f"(got technique={technique!r}); skipping.",
                file=sys.stderr,
                flush=True,
            )
        else:
            pod_rmse, acsf_rmse = collect_rmse_hyperparam_records(
                entries,
                plot_target=plot_target,
                ensemble_root=ensemble_root,
            )
            rebo_hline = _rebo_kc_rmse_reference_hline(
                metrics_dir,
                technique=technique,
                plot_target="energy",
                ensemble_root=ensemble_root,
            )
            letb_hline = _letb_rmse_reference_hline(
                metrics_dir,
                technique=technique,
                plot_target="hopping",
                ensemble_root=ensemble_root,
            )
            pod_fin = [r for r in pod_rmse if np.isfinite(r.get("rmse", np.nan))]
            if pod_fin:
                for rcut, recs in _group_pod_records_by_rcut(pod_fin):
                    plot_pod_rmse_vs_two_body_radial(
                        recs,
                        figures_dir,
                        plot_target="energy",
                        technique=technique,
                        family_label=_pod_family_label_for_rcut(rcut),
                        dpi=dpi,
                        reference_hline=rebo_hline,
                    )
            else:
                print(
                    "No POD_energy models with finite RMSE for hyperparameter plot.",
                    flush=True,
                )

            acsf_by_family = {}
            for rec in acsf_rmse:
                if np.isfinite(rec.get("rmse", np.nan)):
                    acsf_by_family.setdefault(str(rec["family"]), []).append(rec)
            for family, recs in sorted(acsf_by_family.items()):
                plot_acsf_rmse_vs_M(
                    recs,
                    figures_dir,
                    plot_target="hopping",
                    technique=technique,
                    family_label=family,
                    dpi=dpi,
                    reference_hline=letb_hline,
                )
            if not acsf_by_family:
                print(
                    "No ACSF_hoppings models with finite RMSE for hyperparameter plot.",
                    flush=True,
                )

    if plot_log_evidence:
        if technique != "mcmc":
            print(
                "Log model evidence hyperparameter plots require MCMC ensembles "
                f"(got technique={technique!r}); skipping.",
                file=sys.stderr,
                flush=True,
            )
        else:
            pod_lme, acsf_lme = collect_log_evidence_hyperparam_records(
                entries,
                plot_target=plot_target,
                ensemble_root=ensemble_root,
            )
            pod_fin = [
                r for r in pod_lme if np.isfinite(r.get("log_model_evidence", np.nan))
            ]
            if pod_fin:
                for rcut, recs in _group_pod_records_by_rcut(pod_fin):
                    plot_pod_log_evidence_vs_two_body_radial(
                        recs,
                        figures_dir,
                        plot_target="energy",
                        technique=technique,
                        family_label=_pod_family_label_for_rcut(rcut),
                        dpi=dpi,
                    )
            else:
                print(
                    "No POD_energy models with finite log model evidence "
                    "for hyperparameter plot.",
                    flush=True,
                )

            acsf_by_family = {}
            for rec in acsf_lme:
                if np.isfinite(rec.get("log_model_evidence", np.nan)):
                    acsf_by_family.setdefault(str(rec["family"]), []).append(rec)
            for family, recs in sorted(acsf_by_family.items()):
                plot_acsf_log_evidence_vs_M(
                    recs,
                    figures_dir,
                    plot_target="hopping",
                    technique=technique,
                    family_label=family,
                    dpi=dpi,
                )
            if not acsf_by_family:
                print(
                    "No ACSF_hoppings_sk models with finite log model evidence "
                    "for hyperparameter plot.",
                    flush=True,
                )

            # Log model evidence vs number of parameters (scatter + upper hull).
            pod_k = [
                r for r in pod_fin
                if np.isfinite(r.get("k", np.nan))
            ]
            if pod_k:
                plot_log_evidence_vs_n_params(
                    pod_k,
                    figures_dir,
                    family_label="POD",
                    plot_target="energy",
                    technique=technique,
                    dpi=dpi,
                )

            bdtb_k = [
                r for r in acsf_lme
                if str(r.get("family", "")) == "ACSF_hoppings_sk"
                and np.isfinite(r.get("log_model_evidence", np.nan))
                and np.isfinite(r.get("k", np.nan))
            ]
            if bdtb_k:
                plot_log_evidence_vs_n_params(
                    bdtb_k,
                    figures_dir,
                    family_label="BDTB",
                    plot_target="hopping",
                    technique=technique,
                    dpi=dpi,
                )


def plot_nll_hyperparam_figures(
    entries: Sequence[Tuple[str, str]],
    figures_dir: str,
    *,
    plot_target: str,
    technique: str,
    dpi: int = 150,
) -> None:
    """Generate POD and ACSF NLL-vs-hyperparameter figures from metric NPZs."""
    plot_calibration_hyperparam_figures(
        entries,
        figures_dir,
        plot_target=plot_target,
        technique=technique,
        plot_nll=True,
        plot_likelihood=False,
        dpi=dpi,
    )


def plot_nll_at_min_miscalibration_bar(
    entries: List[Tuple[str, str]],
    figures_dir: str,
    *,
    family_label: str,
    plot_target: str,
    technique: str,
    dpi: int = 150,
) -> Optional[str]:
    """
    Bar chart of NLL at each model's best-calibration control value.

    The control value per model is the grid point that minimizes
    ``miscalibration_area`` on that model's saved metrics curve.
    """
    if not entries:
        return None

    labels: List[str] = []
    nll_vals: List[float] = []
    nll_stds: List[float] = []
    miscals: List[float] = []

    for model_name, path in entries:
        cv, miscal, nll, nll_std = metrics_at_min_miscalibration(path)
        if not np.isfinite(nll):
            print(
                f"  Warning: no finite NLL at min-miscalibration point for {model_name!r}",
                file=sys.stderr,
                flush=True,
            )
            continue
        labels.append(format_compare_bar_label(model_name, family_label))
        nll_vals.append(float(nll))
        nll_stds.append(float(nll_std) if np.isfinite(nll_std) else 0.0)
        miscals.append(float(miscal))
        print(
            f"  NLL @ best calibration: {labels[-1]}  "
            f"control={cv:g}  NLL={nll:.4f}  M={miscal:.4f}",
            flush=True,
        )

    if not labels:
        print("No NLL values at min-miscalibration points to plot.", file=sys.stderr)
        return None

    control_name = "T" if technique == "mcmc" else "p"
    tech_label = _SAMPLING_LABEL.get(technique, technique)

    fig, ax = plt.subplots(figsize=(max(7.0, 0.75 * len(labels)), 5.0))
    x = np.arange(len(labels))
    ax.bar(
        x,
        nll_vals,
        yerr=nll_stds,
        capsize=3,
        color="steelblue",
        edgecolor="black",
        linewidth=0.6,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("NLL")
    ax.set_title(
        f"{family_label} — {plot_target}\n"
        f"NLL at {control_name} minimizing miscalibration ({tech_label})"
    )
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()

    os.makedirs(figures_dir, exist_ok=True)
    tech_slug = re.sub(r"[^\w]+", "_", technique)
    family_slug = _safe_filename_slug(family_label)
    out = os.path.join(
        figures_dir,
        f"{family_slug}_compare_nll_at_min_miscalibration_{tech_slug}.png",
    )
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")
    return out


def resolve_ensemble_pickle(
    model_name: str,
    ensemble_dir: str = "ensembles",
    temperature: Optional[float] = None,
    *,
    calibration_metrics_dir: str = DEFAULT_CALIBRATION_METRICS_DIR,
    calibration_technique: str = "mcmc",
    calibration_target: str = "energy",
) -> Tuple[str, float]:
    """
    Path to the MCMC ensemble pickle and the temperature weight used.

    If ``temperature`` is ``None``, use the grid point that minimizes
    ``miscalibration_area`` in ``calibration_metrics_dir``; if that file is
    unavailable, use the lowest discovered ``T`` on disk.
    """
    discovered = discover_mcmc_files(model_name, ensemble_dir)
    if not discovered:
        raise FileNotFoundError(
            f"No MCMC ensemble pickles for {model_name!r} under {ensemble_dir!r}"
        )

    t_req: Optional[float] = float(temperature) if temperature is not None else None
    if t_req is None:
        t_opt = optimal_temperature_miscalibration(
            model_name,
            calibration_metrics_dir,
            calibration_technique,
            calibration_target,
        )
        if t_opt is not None:
            t_req = float(t_opt)
            metrics_path = metrics_npz_path(
                calibration_metrics_dir,
                model_name,
                calibration_technique,
                calibration_target,
            )
            print(
                f"  Default T = {t_req:g} (min miscalibration_area in {metrics_path})",
                flush=True,
            )
        else:
            t_req = float(discovered[0][0])
            print(
                f"  Warning: no calibration metrics for {model_name!r} under "
                f"{calibration_metrics_dir!r}; using T={t_req:g} (lowest on disk).",
                file=sys.stderr,
                flush=True,
            )

    best = min(discovered, key=lambda x: abs(x[0] - t_req))
    return best[1], float(best[0])


_SAMPLING_LABEL = {
    "mcmc": "MCMC",
    "subsamp": "SubSamp",
}


def plot_metric_curves(
    entries: List[Tuple[str, str]],
    metric: str,
    figures_dir: str,
    x_scale: str,
    *,
    family_label: Optional[str] = None,
) -> str:
    """
    entries : list of (label, path_to_npz)
    metric : model_partition_function | crps | nll | mae | miscalibration_area
        | standardized_miscalibration_area
    x_scale : linear | log
    """
    from matplotlib.cm import ScalarMappable

    color_by_control = metric in (
        "miscalibration_area",
        "standardized_miscalibration_area",
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    technique_key: Optional[str] = None
    control_name_for_cbar = "temperature"
    all_controls: list[float] = []
    if color_by_control:
        for _label, path in entries:
            d = load_metrics_npz(path)
            all_controls.extend(
                np.asarray(d["control_values"], dtype=float).ravel().tolist()
            )
            control_name_for_cbar = str(d["meta"].get("control_name", "temperature"))
        norm, cmap = temperature_color_norm(np.asarray(all_controls, dtype=float))
    else:
        norm, cmap = None, None

    for _label, path in entries:
        d = load_metrics_npz(path)
        if technique_key is None:
            technique_key = str(d["meta"].get("technique", "mcmc"))
        x = np.asarray(d["control_values"], dtype=float)
        y = np.asarray(d[metric], dtype=float)
        yerr = np.asarray(d.get(metric_std_key(metric), np.zeros_like(y)), dtype=float)
        meta = d["meta"]
        cn = meta.get("control_name", "control")
        if x_scale == "log":
            if cn == "temperature":
                # ``control_values`` are the temperature weights from ``*_ensemble_T_<w>.pkl``.
                xplot = np.log10(np.maximum(x, 1e-300))
                xlab = r"$log(T/T_{0})$"
            else:
                xplot = np.log10(np.maximum(x, 1e-300))
                xlab = r"$\log_{10}(p)$"
        else:
            xplot = x
            xlab = cn

        finite = np.isfinite(xplot) & np.isfinite(y)
        if color_by_control and norm is not None and cmap is not None:
            # Guide line in neutral gray; markers / caps colored by temperature
            # with the same Normalize/cmap as the multi-T QQ plot.
            ax.plot(
                xplot[finite],
                y[finite],
                "-",
                color="0.75",
                lw=1.0,
                zorder=1,
            )
            t_fin = np.asarray(x[finite], dtype=float)
            y_fin = np.asarray(y[finite], dtype=float)
            ye_fin = np.asarray(yerr[finite], dtype=float)
            xp_fin = np.asarray(xplot[finite], dtype=float)
            point_colors = np.asarray([cmap(norm(float(tv))) for tv in t_fin])
            for xp_i, y_i, ye_i, col in zip(xp_fin, y_fin, ye_fin, point_colors):
                ax.errorbar(
                    xp_i,
                    y_i,
                    yerr=ye_i if np.isfinite(ye_i) else None,
                    fmt="o",
                    ms=7,
                    color=col,
                    ecolor=col,
                    elinewidth=1.2,
                    capsize=3,
                    zorder=3,
                    markeredgecolor=col,
                    markerfacecolor=col,
                )
        else:
            ax.errorbar(xplot, y, yerr=yerr, marker="o", ms=4, capsize=3)

    ax.set_xlabel(xlab)
    ylab = {
        "model_partition_function": "model_partition_function (Z)",
        "miscalibration_area": r"$\mathcal{M}$",
        "standardized_miscalibration_area": r"$\mathcal{M}_{\mathrm{std}}$",
    }.get(metric, metric)
    ax.set_ylabel(ylab)
    if metric in ("miscalibration_area", "standardized_miscalibration_area"):
        ax.set_ylim(0.0, 1.0)
    if color_by_control and norm is not None and cmap is not None:
        sm = ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax)
        cbar_label = (
            "temperature $T$"
            if control_name_for_cbar == "temperature"
            else control_name_for_cbar
        )
        cbar.set_label(cbar_label, fontdict=CSFONT)
    fig.tight_layout()
    os.makedirs(figures_dir, exist_ok=True)
    safe_metric = re.sub(r"[^\w]+", "_", metric)
    tech_slug = re.sub(r"[^\w]+", "_", technique_key or "mcmc")
    if family_label:
        family_slug = _safe_filename_slug(family_label)
        fname = f"{family_slug}_compare_{safe_metric}_{x_scale}_{tech_slug}.png"
    else:
        fname = f"compare_{safe_metric}_{x_scale}_{tech_slug}.png"
    out = os.path.join(figures_dir, fname)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")
    return out


def plot_miscalibration_mcmc_vs_subsamp(
    model_name: str,
    mcmc_metrics_path: str,
    subsamp_metrics_path: str,
    figures_dir: str,
    *,
    metric: str = "miscalibration_area",
    dpi: int = 150,
) -> str:
    """
    Overlay MCMC and SubSamp miscalibration on one figure.

    Bottom x-axis: ``log(T/T_0)`` from the MCMC grid.
    Top x-axis: sampling fraction ``p`` from the SubSamp grid.
    Each series uses its own x-scale (``twiny``), so the curves share the
    figure frame for visual comparison without forcing a T↔p map.
    """
    d_mcmc = load_metrics_npz(mcmc_metrics_path)
    d_sub = load_metrics_npz(subsamp_metrics_path)

    t = np.asarray(d_mcmc["control_values"], dtype=float)
    y_mcmc = np.asarray(d_mcmc[metric], dtype=float)
    ye_mcmc = np.asarray(d_mcmc.get(metric_std_key(metric), np.zeros_like(y_mcmc)), dtype=float)
    log_t = np.log10(np.maximum(t, 1e-300))

    p_vals = np.asarray(d_sub["control_values"], dtype=float)
    y_sub = np.asarray(d_sub[metric], dtype=float)
    ye_sub = np.asarray(d_sub.get(metric_std_key(metric), np.zeros_like(y_sub)), dtype=float)

    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    ax2 = ax.twiny()

    mcmc_color = "tab:blue"
    subsamp_color = "tab:orange"

    ok_m = np.isfinite(log_t) & np.isfinite(y_mcmc)
    if ok_m.any():
        ax.errorbar(
            log_t[ok_m],
            y_mcmc[ok_m],
            yerr=ye_mcmc[ok_m],
            fmt="o-",
            color=mcmc_color,
            ms=6,
            lw=1.8,
            capsize=3,
            label="MCMC",
            zorder=3,
        )

    ok_s = np.isfinite(p_vals) & np.isfinite(y_sub)
    if ok_s.any():
        ax2.errorbar(
            p_vals[ok_s],
            y_sub[ok_s],
            yerr=ye_sub[ok_s],
            fmt="s--",
            color=subsamp_color,
            ms=6,
            lw=1.8,
            capsize=3,
            label="SubSamp",
            zorder=3,
        )

    ylab = {
        "miscalibration_area": r"$\mathcal{M}$",
        "standardized_miscalibration_area": r"$\mathcal{M}_{\mathrm{std}}$",
    }.get(metric, metric)
    ax.set_xlabel(r"$\log(T/T_{0})$")
    ax2.set_xlabel(r"$p$ (sampling fraction)")
    ax.set_ylabel(ylab)
    if metric in ("miscalibration_area", "standardized_miscalibration_area"):
        ax.set_ylim(0.0, 1.0)

    # Combined legend from both axes.
    handles, labels = [], []
    for a in (ax, ax2):
        h, lab = a.get_legend_handles_labels()
        handles.extend(h)
        labels.extend(lab)
    if handles:
        ax.legend(handles, labels, loc="best", prop={"family": CSFONT["fontname"], "size": 14})

    ax.tick_params(axis="x", colors=mcmc_color)
    ax.xaxis.label.set_color(mcmc_color)
    ax2.tick_params(axis="x", colors=subsamp_color)
    ax2.xaxis.label.set_color(subsamp_color)

    fig.tight_layout()
    os.makedirs(figures_dir, exist_ok=True)
    safe_metric = re.sub(r"[^\w]+", "_", metric)
    safe_model = _safe_filename_slug(model_name)
    out = os.path.join(
        figures_dir,
        f"{safe_model}_miscalibration_mcmc_vs_subsamp_{safe_metric}.png",
    )
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")
    return out


def collect_min_miscalibration_values(
    model_names: Sequence[str],
    *,
    metrics_dir: str,
    target: str,
    techniques: Sequence[str] = ("mcmc", "subsamp"),
) -> Dict[str, np.ndarray]:
    """
    Per-technique arrays of minimum ``miscalibration_area`` over the control grid.

    Models missing a technique's NPZ (or with no finite miscalibration) are skipped
    for that technique only.
    """
    out: Dict[str, list[float]] = {str(t): [] for t in techniques}
    for model_name in model_names:
        for tech in techniques:
            path = metrics_npz_path(metrics_dir, model_name, tech, target)
            if not os.path.isfile(path):
                continue
            d = load_metrics_npz(path)
            idx = optimal_calibration_index(d)
            if idx is None:
                continue
            miscal = float(np.asarray(d["miscalibration_area"], dtype=float)[idx])
            if np.isfinite(miscal):
                out[str(tech)].append(miscal)
    return {k: np.asarray(v, dtype=float) for k, v in out.items()}


def plot_min_miscalibration_histogram(
    model_names: Sequence[str],
    figures_dir: str,
    *,
    metrics_dir: str = DEFAULT_CALIBRATION_METRICS_DIR,
    target: str = "hopping",
    bins: int = 40,
    dpi: int = 150,
) -> str:
    """
    Histogram of per-model minimum miscalibration area for MCMC vs SubSamp.

    No title. Legend labels are ``MCMC`` and ``SubSamp``.
    """
    values = collect_min_miscalibration_values(
        model_names,
        metrics_dir=metrics_dir,
        target=target,
        techniques=("mcmc", "subsamp"),
    )
    mcmc = values.get("mcmc", np.asarray([], dtype=float))
    sub = values.get("subsamp", np.asarray([], dtype=float))
    if mcmc.size == 0 and sub.size == 0:
        raise FileNotFoundError(
            f"No finite min-miscalibration values under {metrics_dir!r} "
            f"for target={target!r}"
        )

    all_vals = np.concatenate([a for a in (mcmc, sub) if a.size > 0])
    lo = float(np.min(all_vals))
    hi = float(np.max(all_vals))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        edges = np.linspace(0.0, 1.0, int(bins) + 1)
    else:
        pad = 0.02 * (hi - lo) if hi > lo else 0.02
        edges = np.linspace(max(0.0, lo - pad), min(1.0, hi + pad), int(bins) + 1)

    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    if mcmc.size:
        ax.hist(
            mcmc,
            bins=edges,
            alpha=0.65,
            color="tab:blue",
            edgecolor="black",
            linewidth=0.6,
            label="MCMC",
        )
    if sub.size:
        ax.hist(
            sub,
            bins=edges,
            alpha=0.65,
            color="tab:orange",
            edgecolor="black",
            linewidth=0.6,
            label="SubSamp",
        )
    ax.set_xlabel(r"$\mathcal{M}_{\mathrm{min}}$")
    ax.set_ylabel("count")
    ax.set_xlim(float(edges[0]), float(edges[-1]))
    ax.legend(prop={"family": CSFONT["fontname"], "size": 14})
    fig.tight_layout()

    os.makedirs(figures_dir, exist_ok=True)
    out = os.path.join(
        figures_dir,
        f"ACSF_hoppings_sk_min_miscalibration_histogram_{target}.png",
    )
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(
        f"Wrote {out}  (n_MCMC={mcmc.size}, n_SubSamp={sub.size}; "
        f"⟨M⟩_MCMC={float(np.mean(mcmc)) if mcmc.size else float('nan'):.4g}, "
        f"⟨M⟩_SubSamp={float(np.mean(sub)) if sub.size else float('nan'):.4g})",
        flush=True,
    )
    return out


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


def _parse_float_list(s: Optional[str]) -> Optional[np.ndarray]:
    if s is None or not str(s).strip():
        return None
    parts = str(s).replace(",", " ").split()
    return np.array([float(p) for p in parts], dtype=float)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Calibration metrics (Z, CRPS, NLL, miscalibration area) for MCMC / SubSamp.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--models",
        nargs="+",
        default=["ACSF_hoppings_sk_M_*_W_*"],
        help=(
            "One or more model_name strings (ensemble folder names under "
            "--ensemble-dir). Patterns with glob wildcards (*, ?, []) match "
            "subfolders, e.g. POD_energy_POD_index* selects every folder whose "
            "name starts with POD_energy_POD_index. Default: all "
            "ACSF_hoppings_sk_M_*_W_* ensembles (every M, W including M=13)."
        ),
    )
    p.add_argument(
        "--technique",
        choices=("mcmc", "subsamp"),
        default="mcmc",
        help="mcmc: files *_ensemble_T_*.pkl ; subsamp: *_SubSamp_ensemble_p_*.pkl",
    )
    p.add_argument(
        "--target",
        choices=("hopping", "energy"),
        default=None,
        help="Which observable block to score. Auto-detected from model name, saved "
        "metrics, or the first pkl when omitted (used by --calculate and --plot-metrics).",
    )
    p.add_argument(
        "--calculate",
        action="store_true",
        help="Compute metrics from ensemble pickles and write calibration_metrics/*.npz",
    )
    p.add_argument(
        "--plot-metrics",
        action="store_true",
        help="Plot metric curves from saved npz (use with --compare for overlay).",
    )
    p.add_argument(
        "--compare",
        action="store_true",
        help="When plotting, overlay all --models on one figure (same target/technique).",
    )
    p.add_argument(
        "--plot-min-miscal-histogram",
        action="store_true",
        help=(
            "Histogram of per-model minimum miscalibration_area for MCMC vs "
            "SubSamp (legend labels: MCMC, SubSamp; no title)."
        ),
    )
    p.add_argument(
        "--hist-bins",
        type=int,
        default=40,
        help="Number of bins for --plot-min-miscal-histogram (default: 40).",
    )
    p.add_argument(
        "--plot-mcmc-vs-subsamp",
        action="store_true",
        help=(
            "For each --models entry, plot miscalibration_area with MCMC on "
            "log(T/T_0) (bottom axis) and SubSamp on p (top axis). Requires "
            "saved calibration NPZs for both techniques (use --calculate)."
        ),
    )
    p.add_argument(
        "--auto-discover",
        action="store_true",
        help="Use glob to find all T or p values with existing pickles (ignore manual lists).",
    )
    p.add_argument(
        "--temperatures",
        type=str,
        default=None,
        help="Space-separated T weights for mcmc. With --auto-discover, still used "
             "by --diagnostics: first value picks the nearest T on the discovered grid. "
             "Without --auto-discover, this list is also the calculate grid.",
    )
    p.add_argument(
        "--p-values",
        dest="p_values",
        type=str,
        default=None,
        help="Space-separated p for subsamp. With --auto-discover, first value picks "
             "the nearest p for --diagnostics. Without --auto-discover, also the calculate grid.",
    )
    p.add_argument(
        "--metrics-dir",
        type=str,
        default="calibration_metrics",
        help="Directory for *.npz metric tables.",
    )
    p.add_argument(
        "--figures-dir",
        type=str,
        default="figures/calibration",
        help="Diagnostic and comparison figures.",
    )
    p.add_argument(
        "--ensemble-dir",
        type=str,
        default="ensembles",
        help="Root folder containing <model_name>/ ensemble pickles.",
    )
    p.add_argument(
        "--z-reference-temperature",
        type=float,
        default=1.0,
        help="For subsamp only: T in exp(-SSE/(T*T0)) when computing Z (MCMC uses each file's T).",
    )
    p.add_argument(
        "--no-t0-fit",
        action="store_true",
        help="Use T0_ref=1.0 instead of loading get_MCMC_inputs/get_C0.",
    )
    p.add_argument(
        "--diagnostics",
        action="store_true",
        help="Write parity, QQ, and std-vs-error plots for one grid point.",
    )
    p.add_argument(
        "--diagnostic-index",
        type=int,
        default=None,
        help="Index into sorted control grid for --diagnostics when --temperatures "
             "(mcmc) or --p-values (subsamp) is unset; overrides min-miscalibration default.",
    )
    p.add_argument(
        "--metric",
        action="append",
        default=None,
        help="Metric key: model_partition_function, crps, nll, mae, miscalibration_area, "
        "standardized_miscalibration_area. "
        "Repeatable. Default: Z, crps, nll, miscalibration_area, "
        "standardized_miscalibration_area.",
    )
    p.add_argument(
        "--x-scale",
        choices=("linear", "log"),
        default="log",
        help="X-axis for metric curves: log → log10(T) or log10(p).",
    )
    p.add_argument(
        "--plot-nll-hyperparams",
        action="store_true",
        help=(
            "Plot NLL at best calibration vs hyperparameters: POD_energy NLL vs "
            "2-body radial count (one figure per rcut; curves per 3-body "
            "radial/angular); ACSF_hoppings* NLL vs M (curves per W)."
        ),
    )

    p.add_argument(
        "--plot-likelihood-hyperparams",
        action="store_true",
        help=(
            "Plot mean Gaussian likelihood at best calibration vs hyperparameters: "
            "POD_energy vs 2-body radial count (one figure per rcut; curves per "
            "3-body radial/angular); ACSF_hoppings* vs M (curves per W). Requires "
            "likelihood in saved calibration NPZs (--calculate)."
        ),
    )

    p.add_argument(
        "--plot-loo-hyperparams",
        action="store_true",
        help=(
            "Plot LOO-CV mean log predictive likelihood at best calibration vs "
            "hyperparameters (same layout as NLL/likelihood; POD one figure per "
            "rcut). Requires loo_log_predictive_likelihood in saved calibration "
            "NPZs (--calculate)."
        ),
    )
    p.add_argument(
        "--plot-bic-hyperparams",
        action="store_true",
        help=(
            "Plot Bayesian information criterion (BIC) at best calibration vs "
            "hyperparameters: POD_energy BIC vs 2-body radial count (one figure "
            "per rcut; curves per 3-body radial/angular); ACSF_hoppings* BIC vs "
            "M (curves per W). Uses L=1/(pi T)^(N/2) exp(-C/T) and "
            "BIC=k ln(N)-2 ln(L) on the validation/test split "
            "(theta_hat=argmin C at min-miscalibration T)."
        ),
    )
    p.add_argument(
        "--plot-waic-hyperparams",
        action="store_true",
        help=(
            "Plot WAIC (arviz, deviance scale) at best calibration vs "
            "hyperparameters: POD_energy vs 2-body radial count; ACSF_hoppings* "
            "vs M. Pointwise log-likelihood log p(y_i|θ)=-(y_i-f_i)^2/T from "
            "ensemble predictions. Includes REBO+KC / LETB reference lines."
        ),
    )
    p.add_argument(
        "--plot-aic-hyperparams",
        action="store_true",
        help=(
            "Plot Akaike information criterion (AIC) at best calibration vs "
            "hyperparameters: POD_energy AIC vs 2-body radial count; "
            "ACSF_hoppings* AIC vs M. Uses AIC=2k-2ln(L) with the same MCMC "
            "likelihood L=exp(-C/T) as BIC."
        ),
    )
    p.add_argument(
        "--plot-rmse-hyperparams",
        action="store_true",
        help=(
            "Plot validation/test RMSE at max-likelihood parameters vs "
            "hyperparameters: POD_energy RMSE vs 2-body radial count (REBO+KC "
            "reference); ACSF_hoppings* RMSE vs M (LETB reference). "
            "RMSE=sqrt(C_min/n) with θ̂=argmin C on the eval/test split."
        ),
    )
    p.add_argument(
        "--plot-log-evidence-hyperparams",
        action="store_true",
        help=(
            "Plot analytic log model evidence for linear POD_energy and "
            "ACSF_hoppings_sk models vs hyperparameters. Uses validation/test design "
            "matrix φ, C(ŵ)=||y-φŵ||^2, prior width L, and τ at min "
            "miscalibration: ln p = -M ln(L) - (N-M)/2 ln(2π τ C/M) "
            "- 1/2 ln|φᵀφ| - M/(2τ)."
        ),
    )

    args = p.parse_args()
    if (
        not args.calculate
        and not args.plot_metrics
        and not args.diagnostics
        and not args.plot_nll_hyperparams
        and not args.plot_likelihood_hyperparams
        and not args.plot_loo_hyperparams
        and not args.plot_bic_hyperparams
        and not args.plot_waic_hyperparams
        and not args.plot_aic_hyperparams
        and not args.plot_rmse_hyperparams
        and not args.plot_log_evidence_hyperparams
        and not args.plot_mcmc_vs_subsamp
        and not args.plot_min_miscal_histogram
    ):
        p.error(
            "Select at least one of: --calculate, --plot-metrics, "
            "--diagnostics, --plot-nll-hyperparams, --plot-likelihood-hyperparams, "
            "--plot-loo-hyperparams, --plot-bic-hyperparams, "
            "--plot-waic-hyperparams, --plot-aic-hyperparams, "
            "--plot-rmse-hyperparams, --plot-log-evidence-hyperparams, "
            "--plot-mcmc-vs-subsamp, --plot-min-miscal-histogram"
        )

    # Paths such as ``ensembles/`` and ``calibration_metrics/`` are relative to
    # ``uncertainty_quantification/``, not ``visualizations/``.
    os.chdir(UQ_DIR)

    technique = args.technique
    ensemble_root = getattr(args, "ensemble_dir", "ensembles")
    models = expand_model_patterns(args.models, ensemble_root)
    if models != args.models:
        print(f"Expanded --models to {len(models)} ensemble folder(s): {models}", flush=True)
    if not models:
        p.error("No models to process (check --models patterns and --ensemble-dir).")

    for model_name in models:
        if args.calculate or args.diagnostics:
            # ── 1. Resolve target (before grid discovery) ───────────────────────
            target = resolve_target_for_model(
                model_name,
                target_arg=args.target,
                ensemble_root=ensemble_root,
                metrics_dir=args.metrics_dir,
                technique=technique,
            )
            if args.target is None:
                print(f"Auto-detected target '{target}' for {model_name}", flush=True)

            # ── 2. Discover pickle files ──────────────────────────────────────
            control_values, paths, control_name = discover_control_grid(
                model_name,
                technique,
                ensemble_root,
                auto_discover=args.auto_discover,
                temperatures=args.temperatures,
                p_values=args.p_values,
                target=target,
            )
            if control_values.size == 0 or not any(os.path.isfile(p) for p in paths):
                msg = (
                    f"No {technique} ensemble files for {model_name} under "
                    f"{ensemble_root!r} (cwd={os.getcwd()!r})"
                )
                similar = _similar_ensemble_folder_names(model_name, ensemble_root)
                if similar:
                    msg += "\n  Similar ensemble folders: " + ", ".join(similar)
                print(msg, file=sys.stderr)
                continue

            # ── 3. T0 reference (reads sidecar JSON, no LAMMPS) ──────────────
            T0_ref = 1.0 if args.no_t0_fit else resolve_T0_ref(model_name, target, ensemble_root)

            if args.calculate:
                run_calculate(
                    model_name,
                    technique,
                    target,
                    control_values,
                    paths,
                    control_name,
                    T0_ref,
                    args.metrics_dir,
                    args.z_reference_temperature,
                )

            if args.diagnostics:
                metrics_path = metrics_npz_path(
                    args.metrics_dir, model_name, technique, target,
                )
                diag_idx = _resolve_diagnostic_index(
                    technique,
                    control_values,
                    args.temperatures,
                    args.p_values,
                    args.diagnostic_index,
                    paths_by_control=paths,
                    target=target,
                    T0_ref=T0_ref,
                    z_reference_temperature=args.z_reference_temperature,
                    metrics_path=metrics_path,
                )
                tv_parsed = _parse_float_list(args.temperatures)
                pv_parsed = _parse_float_list(args.p_values)
                if technique == "mcmc" and tv_parsed is not None and tv_parsed.size > 0:
                    print(
                        f"[diagnostics] {model_name}: T_request={float(tv_parsed[0]):g} → "
                        f"T={float(control_values[diag_idx]):g} (index {diag_idx})",
                        flush=True,
                    )
                elif technique == "subsamp" and pv_parsed is not None and pv_parsed.size > 0:
                    print(
                        f"[diagnostics] {model_name}: p_request={float(pv_parsed[0]):g} → "
                        f"p={float(control_values[diag_idx]):g} (index {diag_idx})",
                        flush=True,
                    )
                elif args.diagnostic_index is None:
                    miscal = _miscalibration_on_discovered_grid(
                        control_values,
                        paths,
                        technique,
                        target,
                        T0_ref,
                        args.z_reference_temperature,
                        metrics_path=metrics_path,
                    )
                    print(
                        f"[diagnostics] {model_name}: min miscalibration → "
                        f"{control_name}={float(control_values[diag_idx]):g} "
                        f"(miscalibration_area={float(miscal[diag_idx]):g}, "
                        f"index {diag_idx})",
                        flush=True,
                    )
                run_diagnostics_plots(
                    model_name,
                    technique,
                    target,
                    control_name,
                    control_values,
                    paths,
                    T0_ref,
                    args.figures_dir,
                    args.z_reference_temperature,
                    diagnostic_index=diag_idx,
                    metrics_path=metrics_path,
                )

    if args.plot_metrics:
        metrics_to_plot = args.metric or [
            "model_partition_function",
            "crps",
            "nll",
            "miscalibration_area",
            "standardized_miscalibration_area",
        ]
        if args.compare:
            entries = []
            for model_name in models:
                plot_target = resolve_target_for_model(
                    model_name,
                    target_arg=args.target,
                    ensemble_root=ensemble_root,
                    metrics_dir=args.metrics_dir,
                    technique=technique,
                )
                if args.target is None:
                    print(f"Auto-detected target '{plot_target}' for {model_name}", flush=True)
                path = ensure_metrics_npz(
                    model_name,
                    technique,
                    plot_target,
                    ensemble_root=ensemble_root,
                    metrics_dir=args.metrics_dir,
                    auto_discover=args.auto_discover,
                    temperatures=args.temperatures,
                    p_values=args.p_values,
                    no_t0_fit=args.no_t0_fit,
                    z_reference_temperature=args.z_reference_temperature,
                )
                if path is None:
                    continue
                entries.append((model_name, path))
            if len(entries) < 1:
                print("No metric files to plot.", file=sys.stderr)
            else:
                plot_target = resolve_target_for_model(
                    entries[0][0],
                    target_arg=args.target,
                    ensemble_root=ensemble_root,
                    metrics_dir=args.metrics_dir,
                    technique=technique,
                )
                compare_label = common_model_label([name for name, _ in entries])
                metrics_for_curves = [m for m in metrics_to_plot if m != "nll"]
                for mname in metrics_for_curves:
                    plot_metric_curves(
                        entries,
                        mname,
                        args.figures_dir,
                        args.x_scale,
                        family_label=compare_label,
                    )
                if "nll" in metrics_to_plot:
                    plot_nll_at_min_miscalibration_bar(
                        entries,
                        args.figures_dir,
                        family_label=compare_label,
                        plot_target=plot_target,
                        technique=technique,
                        dpi=150,
                    )
        else:
            for model_name in models:
                plot_target = resolve_target_for_model(
                    model_name,
                    target_arg=args.target,
                    ensemble_root=ensemble_root,
                    metrics_dir=args.metrics_dir,
                    technique=technique,
                )
                if args.target is None:
                    print(f"Auto-detected target '{plot_target}' for {model_name}", flush=True)
                path = ensure_metrics_npz(
                    model_name,
                    technique,
                    plot_target,
                    ensemble_root=ensemble_root,
                    metrics_dir=args.metrics_dir,
                    auto_discover=args.auto_discover,
                    temperatures=args.temperatures,
                    p_values=args.p_values,
                    no_t0_fit=args.no_t0_fit,
                    z_reference_temperature=args.z_reference_temperature,
                )
                if path is None:
                    continue
                for mname in metrics_to_plot:
                    plot_metric_curves(
                        [(model_name, path)],
                        mname,
                        os.path.join(args.figures_dir, model_name),
                        args.x_scale,
                    )

    if (
        args.plot_nll_hyperparams
        or args.plot_likelihood_hyperparams
        or args.plot_loo_hyperparams
        or args.plot_bic_hyperparams
        or args.plot_waic_hyperparams
        or args.plot_aic_hyperparams
        or args.plot_rmse_hyperparams
        or args.plot_log_evidence_hyperparams
    ):
        hp_models = expand_pod_energy_hyperparam_models(models, ensemble_root)
        hp_entries: List[Tuple[str, str]] = []
        for model_name in hp_models:
            plot_target = resolve_target_for_model(
                model_name,
                target_arg=args.target,
                ensemble_root=ensemble_root,
                metrics_dir=args.metrics_dir,
                technique=technique,
            )
            path = ensure_metrics_npz(
                model_name,
                technique,
                plot_target,
                ensemble_root=ensemble_root,
                metrics_dir=args.metrics_dir,
                auto_discover=args.auto_discover,
                temperatures=args.temperatures,
                p_values=args.p_values,
                no_t0_fit=args.no_t0_fit,
                z_reference_temperature=args.z_reference_temperature,
            )
            if path is None:
                continue
            hp_entries.append((model_name, path))
        if not hp_entries:
            print(
                "No calibration metrics for hyperparameter plots.",
                file=sys.stderr,
            )
        else:
            plot_target = resolve_target_for_model(
                hp_entries[0][0],
                target_arg=args.target,
                ensemble_root=ensemble_root,
                metrics_dir=args.metrics_dir,
                technique=technique,
            )
            plot_calibration_hyperparam_figures(
                hp_entries,
                args.figures_dir,
                plot_target=plot_target,
                technique=technique,
                plot_nll=args.plot_nll_hyperparams,
                plot_likelihood=args.plot_likelihood_hyperparams,
                plot_loo=args.plot_loo_hyperparams,
                plot_bic=args.plot_bic_hyperparams,
                plot_waic=args.plot_waic_hyperparams,
                plot_aic=args.plot_aic_hyperparams,
                plot_rmse=args.plot_rmse_hyperparams,
                plot_log_evidence=args.plot_log_evidence_hyperparams,
                metrics_dir=args.metrics_dir,
                ensemble_root=ensemble_root,
            )

    if args.plot_mcmc_vs_subsamp:
        metrics_to_plot = args.metric or [
            "miscalibration_area",
            "standardized_miscalibration_area",
        ]
        miscal_metrics = [
            m for m in metrics_to_plot
            if m in ("miscalibration_area", "standardized_miscalibration_area")
        ]
        if not miscal_metrics:
            miscal_metrics = ["miscalibration_area"]
        for model_name in models:
            plot_target = resolve_target_for_model(
                model_name,
                target_arg=args.target,
                ensemble_root=ensemble_root,
                metrics_dir=args.metrics_dir,
                technique="mcmc",
            )
            if args.target is None:
                print(f"Auto-detected target '{plot_target}' for {model_name}", flush=True)
            mcmc_path = ensure_metrics_npz(
                model_name,
                "mcmc",
                plot_target,
                ensemble_root=ensemble_root,
                metrics_dir=args.metrics_dir,
                auto_discover=args.auto_discover,
                temperatures=args.temperatures,
                p_values=None,
                no_t0_fit=args.no_t0_fit,
                z_reference_temperature=args.z_reference_temperature,
            )
            sub_path = ensure_metrics_npz(
                model_name,
                "subsamp",
                plot_target,
                ensemble_root=ensemble_root,
                metrics_dir=args.metrics_dir,
                auto_discover=args.auto_discover,
                temperatures=None,
                p_values=args.p_values,
                no_t0_fit=args.no_t0_fit,
                z_reference_temperature=args.z_reference_temperature,
            )
            if mcmc_path is None or sub_path is None:
                print(
                    f"  skip {model_name}: need both MCMC and SubSamp metrics "
                    f"(mcmc={mcmc_path!r}, subsamp={sub_path!r})",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            out_dir = os.path.join(args.figures_dir, model_name)
            for mname in miscal_metrics:
                plot_miscalibration_mcmc_vs_subsamp(
                    model_name,
                    mcmc_path,
                    sub_path,
                    out_dir,
                    metric=mname,
                )

    if args.plot_min_miscal_histogram:
        hist_target = args.target
        if hist_target is None:
            hist_target = resolve_target_for_model(
                models[0],
                target_arg=None,
                ensemble_root=ensemble_root,
                metrics_dir=args.metrics_dir,
                technique="mcmc",
            )
            print(f"Auto-detected target '{hist_target}' for histogram", flush=True)
        plot_min_miscalibration_histogram(
            models,
            args.figures_dir,
            metrics_dir=args.metrics_dir,
            target=hist_target,
            bins=int(args.hist_bins),
        )


if __name__ == "__main__":
    main()
