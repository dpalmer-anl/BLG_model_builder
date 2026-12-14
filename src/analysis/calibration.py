"""Calibration metrics for MCMC and subsampling (SubSamp) ensembles.

An ensemble pickle stores per-member predictions of the held-out split
(``ypred_samples_test[target]``) next to the reference values
(``ydata_test[target]``), where ``target`` is ``"energy"`` or ``"hopping"``.
Pickles form a grid over a *control variable*: the temperature weight *T* for
MCMC (``ensembles/<model>/<model>_ensemble_T_<T>.pkl``) or the subsample
fraction *p* for SubSamp (``ensembles/<model>/<model>_SubSamp_ensemble_p_<p>.pkl``).
For every grid point the ensemble's predictive distribution is scored with

``crps``
    continuous ranked probability score of the ensemble forecast;
``nll``
    mean Gaussian negative log-likelihood from the ensemble mean / std, with
    the std floored at ``SIGMA_REL_FLOOR * median(std > 0)``;
``likelihood``
    mean Gaussian likelihood ``(2 pi sigma)^(-1/2) exp(-(y - mu)^2 / sigma^2)``
    with the same floored std;
``miscalibration_area``
    4 x the area between the PIT QQ curve and the diagonal (0 = calibrated).

Energies are scored per atom.  Each metric is the mean over
``N_BOOTSTRAP_REPLICATES`` random subsets of ``BOOTSTRAP_SAMPLE_FRACTION`` of
the ensemble members; the spread over subsets is stored as ``<metric>_std``.

Results are written to
``<metrics_dir>/calibration_<model>_<mcmc|subsamp>_<energy|hopping>.npz`` with
keys ``control_values``, ``control_name``, ``meta_json`` (model name,
technique, target, control name and ``T0_ref``) and one array per metric plus
its ``_std``.

Example
-------
::

    from blg_model_builder.analysis import calibration

    path = calibration.calculate_metrics_for_model(
        "ACSF_hoppings_sk_M_10_W_0", "mcmc", "hopping", auto_discover=True,
    )
    metrics = calibration.load_calibration_metrics(path)
    T_best, miscal, nll, nll_std = calibration.metric_at_min_miscalibration(path, "nll")
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from blg_model_builder.analysis.ensemble_io import (
    DEFAULT_CALIBRATION_METRICS_DIR,
    detect_target_from_model_name,
    discover_mcmc_files,
    discover_subsamp_files,
    load_ensemble_pickle,
    metrics_npz_path,
    optimal_calibration_index,
)

CALIBRATION_METRICS: Tuple[str, ...] = ("crps", "nll", "likelihood", "miscalibration_area")

# Relative floor on the ensemble std (fraction of the median positive std) so
# near-zero predictive spread cannot dominate the Gaussian NLL / likelihood.
SIGMA_REL_FLOOR = 1e-3

BOOTSTRAP_SAMPLE_FRACTION = 0.05
N_BOOTSTRAP_REPLICATES = 10
BOOTSTRAP_SEED = 0

DEFAULT_P_GRID = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], dtype=float)
DEFAULT_T_GRID = {
    "energy": np.array(
        [1e-5, 1e-3, 0.01, 0.1, 0.2, 0.5, 1, 1.5, 2.0, 3, 4, 5, 7, 10, 15, 20, 30, 50],
        dtype=float,
    ),
    "hopping": np.array(
        [1e-3, 0.01, 0.1, 0.5, 1, 1.5, 2.0, 3, 5, 10, 20, 30, 50, 100, 150, 200, 300, 500],
        dtype=float,
    ),
}


# -----------------------------------------------------------------------------
# Scores of one forecast matrix
# -----------------------------------------------------------------------------


def _trapz_yx(y: np.ndarray, x: np.ndarray) -> float:
    """Trapezoidal integral of ``y`` over ``x`` (NumPy 1.x ``trapz`` / 2.x ``trapezoid``)."""
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def pit_values(observations: np.ndarray, forecasts: np.ndarray) -> np.ndarray:
    """Probability integral transform: fraction of ensemble members <= each observation.

    ``observations`` has shape ``(n_obs,)``, ``forecasts`` ``(n_obs, n_members)``.
    """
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
    """Return ``(predictive_quantiles, empirical_quantiles)`` of the PIT QQ plot.

    Predictive quantiles are ``linspace(0, 1, n)`` (the Uniform ideal);
    empirical quantiles are the sorted PIT values.
    """
    u_sorted = np.sort(pit_values(observations, forecasts))
    return np.linspace(0.0, 1.0, u_sorted.size), u_sorted


def miscalibration_area(observations: np.ndarray, forecasts: np.ndarray) -> float:
    """Area between the PIT QQ curve and the diagonal, times 4.

    Integrates ``|u_sorted - q|`` over ``q = linspace(0, 1, n)``; the factor 4
    maps the largest possible deviation to 1.
    """
    observations = np.asarray(observations, dtype=float).ravel()
    forecasts = np.asarray(forecasts, dtype=float)
    if forecasts.ndim == 1:
        forecasts = forecasts.reshape(1, -1)
    n = observations.size
    if n == 0 or forecasts.shape[0] != n:
        return float("nan")
    predictive_q, u_sorted = pit_qq_curve(observations, forecasts)
    return float(4.0 * _trapz_yx(np.abs(u_sorted - predictive_q), predictive_q))


def apply_sigma_floor(
    sigma: np.ndarray,
    sigma_rel_floor: float = SIGMA_REL_FLOOR,
    eps: float = 1e-12,
) -> np.ndarray:
    """Clip ensemble std to ``max(eps, sigma_rel_floor * median(sigma > 0))``."""
    sigma = np.asarray(sigma, dtype=float).ravel()
    positive = sigma[sigma > 0]
    sigma_ref = float(np.median(positive)) if positive.size else 1.0
    return np.maximum(sigma, max(eps, float(sigma_rel_floor) * sigma_ref))


def crps_ensemble(observations: np.ndarray, forecasts: np.ndarray) -> float:
    """Mean CRPS of ensemble forecasts ``(n_obs, n_members)`` against ``observations``."""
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
    """Mean Gaussian negative log-likelihood with diagonal, floored variance."""
    y = np.asarray(y, dtype=float).ravel()
    mu = np.asarray(mu, dtype=float).ravel()
    sigma = apply_sigma_floor(sigma, sigma_rel_floor=sigma_rel_floor, eps=eps)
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
    """Mean of ``(2 pi sigma)^(-1/2) exp(-(y - mu)^2 / sigma^2)`` with floored ``sigma``.

    Averaged in log space (log-sum-exp) so tiny per-point values do not all
    underflow to zero.  Non-finite inputs are mapped to 0 (``sigma`` to ``eps``)
    and a non-finite result to 0.
    """
    y = np.nan_to_num(np.asarray(y, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    mu = np.nan_to_num(np.asarray(mu, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    sigma = apply_sigma_floor(
        np.nan_to_num(np.asarray(sigma, dtype=float).ravel(), nan=eps, posinf=eps, neginf=eps),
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
    return _sanitize_likelihood(mean_lik)


def _sanitize_likelihood(value: Any) -> float:
    """Map a non-finite likelihood to 0."""
    return float(np.nan_to_num(float(value), nan=0.0, posinf=0.0, neginf=0.0))


def metric_std_key(metric: str) -> str:
    """Name of the bootstrap standard-deviation array stored next to ``metric``."""
    return f"{metric}_std"


def scalar_metrics(Y: np.ndarray, y_ref: np.ndarray) -> Dict[str, float]:
    """Calibration metrics of one ensemble ``Y`` (n_members, n_obs) against ``y_ref``."""
    mean_pred = np.mean(Y, axis=0)
    y_std = np.std(Y, axis=0)
    F = Y.T
    return {
        "crps": crps_ensemble(y_ref, F),
        "nll": mean_gaussian_nll(y_ref, mean_pred, y_std),
        "likelihood": mean_gaussian_likelihood(y_ref, mean_pred, y_std),
        "miscalibration_area": miscalibration_area(y_ref, F),
    }


def bootstrap_metrics(
    Y: np.ndarray,
    y_ref: np.ndarray,
    *,
    n_replicates: int = N_BOOTSTRAP_REPLICATES,
    fraction: float = BOOTSTRAP_SAMPLE_FRACTION,
) -> Dict[str, float]:
    """Mean and std (``<metric>_std``) of :func:`scalar_metrics` over member subsets.

    Each replicate draws ``ceil(fraction * n_members)`` members without
    replacement (seeded with ``BOOTSTRAP_SEED``).
    """
    n_members = int(Y.shape[0])
    if n_members <= 0:
        return _nan_metrics()
    if n_members == 1:
        out = scalar_metrics(Y, y_ref)
        out.update({metric_std_key(k): 0.0 for k in CALIBRATION_METRICS})
        return out

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    k = max(1, int(np.ceil(fraction * n_members)))
    replicates = [
        scalar_metrics(Y[rng.choice(n_members, size=k, replace=False)], y_ref)
        for _ in range(n_replicates)
    ]
    out: Dict[str, float] = {}
    for key in CALIBRATION_METRICS:
        vals = np.array([rep[key] for rep in replicates], dtype=float)
        out[key] = float(np.nanmean(vals))
        n_finite = int(np.count_nonzero(np.isfinite(vals)))
        out[metric_std_key(key)] = float(np.nanstd(vals, ddof=1)) if n_finite > 1 else 0.0
    out["likelihood"] = _sanitize_likelihood(out["likelihood"])
    return out


def _nan_metrics() -> Dict[str, float]:
    out: Dict[str, float] = {}
    for key in CALIBRATION_METRICS:
        out[key] = float("nan")
        out[metric_std_key(key)] = float("nan")
    return out


# -----------------------------------------------------------------------------
# Forecasts from ensemble pickles
# -----------------------------------------------------------------------------


def flatten_reference_hoppings(y_hop: Any) -> np.ndarray:
    """Concatenate per-structure hopping reference arrays into one vector."""
    if isinstance(y_hop, list):
        return np.concatenate([np.asarray(y, dtype=float).ravel() for y in y_hop])
    return np.asarray(y_hop, dtype=float).ravel()


def ensemble_predictions_to_matrix(yp: Any) -> np.ndarray:
    """Stack ensemble predictions into ``(n_members, n_obs)``.

    Accepts a numeric array or a (possibly ragged) list / object array with one
    entry per member; ragged rows are truncated to the shortest one.
    """
    yp_arr = None if isinstance(yp, list) else np.asarray(yp)
    if yp_arr is None or yp_arr.dtype == object:
        rows = []
        for r in yp:
            if isinstance(r, list):
                rows.append(np.concatenate([np.asarray(a, dtype=float).ravel() for a in r]))
            else:
                rows.append(np.asarray(r, dtype=float).ravel())
        lens = [row.size for row in rows]
        lmin = min(lens) if lens else 0
        if lmin and max(lens) != lmin:
            rows = [row[:lmin] for row in rows]
        return np.vstack(rows) if rows else np.empty((0, 0), dtype=float)

    yp_arr = np.asarray(yp_arr, dtype=float)
    if yp_arr.ndim == 1:
        return yp_arr[:, np.newaxis]
    return yp_arr


def _select_split(d: Dict[str, Any]) -> Tuple[Any, Dict[str, Any], Optional[Dict[str, Any]]]:
    """Return ``(ypred, ydata, xdata)`` of the test split, else of the full payload."""
    yp_test = d.get("ypred_samples_test")
    if isinstance(yp_test, dict) and yp_test:
        yd_test = d.get("ydata_test")
        if isinstance(yd_test, dict) and yd_test:
            return yp_test, yd_test, d.get("xdata_test") or d.get("xdata")
    return d["ypred_samples"], d["ydata"], d.get("xdata")


def _energy_atom_counts(xdata: Optional[Dict[str, Any]], n_configs: int) -> np.ndarray:
    """Atoms per structure of ``xdata['energy'][:n_configs]`` (1 where unknown)."""
    nat = np.ones(max(int(n_configs), 0), dtype=float)
    if n_configs <= 0 or xdata is None or "energy" not in xdata:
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
        nat[:] = float(len(xv[0]))
    except Exception:
        pass
    return nat


def _hopping_forecasts(ypred: Dict[str, Any], ydata: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    y_ref = flatten_reference_hoppings(ydata["hopping"])
    Y = ensemble_predictions_to_matrix(ypred["hopping"])
    if Y.ndim != 2 or Y.shape[1] == 0:
        return np.empty((0, 0), dtype=float), y_ref
    if y_ref.size != Y.shape[1]:
        L = int(min(y_ref.size, Y.shape[1]))
        print(
            f"  Warning: hopping reference length {y_ref.size} != "
            f"ensemble width {Y.shape[1]}; truncating to {L}",
            file=sys.stderr,
            flush=True,
        )
        y_ref = y_ref[:L]
        Y = Y[:, :L]
    return Y, y_ref


def _energy_forecasts(
    ypred: Dict[str, Any],
    ydata: Dict[str, Any],
    xdata: Optional[Dict[str, Any]],
) -> Tuple[np.ndarray, np.ndarray]:
    ye = np.asarray(ydata["energy"], dtype=float).ravel()
    yp = np.asarray(ypred["energy"], dtype=float)
    if yp.ndim == 1:
        yp = yp.reshape(1, -1)
    if yp.ndim == 2 and yp.shape[1] != ye.size and yp.shape[0] == ye.size:
        yp = yp.T
    n_x = 0
    if xdata is not None and isinstance(xdata.get("energy"), (list, tuple)):
        n_x = len(xdata["energy"])
    L = int(min(ye.size, yp.shape[1], n_x)) if n_x else int(min(ye.size, yp.shape[1]))
    if L <= 0:
        return np.empty((0, 0), dtype=float), np.array([], dtype=float)
    nat = _energy_atom_counts(xdata, L)
    if L > 5 and np.all(nat == 1.0):
        print(
            "Warning: energy metrics used N_atoms=1 for every configuration "
            "(check the pickle has an aligned xdata_test['energy'] list).",
            file=sys.stderr,
        )
    return yp[:, :L] / nat[np.newaxis, :], ye[:L] / nat


def load_forecasts(path: str, target: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(Y, y_ref)`` from an ensemble pickle: predictions ``(n_members, n_obs)``
    and references ``(n_obs,)`` of the test split (energies per atom).

    ``Y`` has zero columns when the pickle holds no usable predictions.
    """
    ypred, ydata, xdata = _select_split(load_ensemble_pickle(path))
    if target == "hopping":
        return _hopping_forecasts(ypred, ydata)
    if target == "energy":
        return _energy_forecasts(ypred, ydata, xdata)
    raise ValueError(f"target must be 'energy' or 'hopping', got {target!r}")


def compute_metrics_one_file(path: str, target: str) -> Dict[str, float]:
    """Bootstrapped calibration metrics (and ``<metric>_std``) of one ensemble pickle."""
    Y, y_ref = load_forecasts(path, target)
    if Y.ndim != 2 or Y.shape[1] == 0:
        return _nan_metrics()
    return bootstrap_metrics(Y, y_ref)


# -----------------------------------------------------------------------------
# Control grids, targets and T0
# -----------------------------------------------------------------------------


def discover_control_grid(
    model_name: str,
    technique: str,
    ensemble_dir: str = "ensembles",
    *,
    auto_discover: bool = True,
    temperatures: Optional[Sequence[float]] = None,
    p_values: Optional[Sequence[float]] = None,
    target: str = "energy",
) -> Tuple[np.ndarray, List[str], str]:
    """Return ``(control_values, pickle_paths, control_name)`` for one model.

    With ``auto_discover`` all existing pickles are used; otherwise the grid is
    ``temperatures`` / ``p_values`` (or the defaults ``DEFAULT_T_GRID[target]`` /
    ``DEFAULT_P_GRID``) and paths may not exist.
    """
    if technique == "mcmc":
        control_name = "temperature"
        if auto_discover:
            discovered = discover_mcmc_files(model_name, ensemble_dir)
        else:
            grid = DEFAULT_T_GRID[target] if temperatures is None else temperatures
            discovered = [
                (float(t), os.path.join(ensemble_dir, model_name, f"{model_name}_ensemble_T_{t}.pkl"))
                for t in grid
            ]
    elif technique == "subsamp":
        control_name = "p"
        if auto_discover:
            discovered = discover_subsamp_files(model_name, ensemble_dir)
        else:
            grid = DEFAULT_P_GRID if p_values is None else p_values
            discovered = [
                (
                    float(p),
                    os.path.join(ensemble_dir, model_name, f"{model_name}_SubSamp_ensemble_p_{p}.pkl"),
                )
                for p in grid
            ]
    else:
        raise ValueError(f"technique must be 'mcmc' or 'subsamp', got {technique!r}")
    control_values = np.array([cv for cv, _ in discovered], dtype=float)
    return control_values, [path for _, path in discovered], control_name


def resolve_target_for_model(
    model_name: str,
    *,
    target_arg: Optional[str] = None,
    metrics_dir: str = DEFAULT_CALIBRATION_METRICS_DIR,
    technique: str = "mcmc",
) -> str:
    """``"energy"`` or ``"hopping"``: ``target_arg`` if given, else from the model
    name, else from an existing metrics file (default ``"energy"``)."""
    if target_arg is not None:
        return target_arg
    inferred = detect_target_from_model_name(model_name)
    if inferred is not None:
        return inferred
    for tgt in ("hopping", "energy"):
        if os.path.isfile(metrics_npz_path(metrics_dir, model_name, technique, tgt)):
            return tgt
    return "energy"


def resolve_T0_ref(model_name: str, ensemble_dir: str = "ensembles") -> float:
    """Temperature scale ``T0`` from ``ensembles/<model>/T0_ref.json`` (1.0 if absent).

    The sidecar is written by the MCMC sampler; physical temperature is
    ``T = T_weight * T0``.
    """
    sidecar = os.path.join(ensemble_dir, model_name, "T0_ref.json")
    if os.path.isfile(sidecar):
        try:
            with open(sidecar) as f:
                t0 = float(json.load(f)["T0_ref"])
            if np.isfinite(t0) and t0 > 0:
                return t0
        except Exception as e:
            print(f"Warning: could not read {sidecar}: {e}", file=sys.stderr)
    return 1.0


# -----------------------------------------------------------------------------
# Metric files
# -----------------------------------------------------------------------------


def compute_metrics_on_grid(
    model_name: str,
    technique: str,
    target: str,
    control_values: np.ndarray,
    paths: Sequence[str],
    control_name: str,
    *,
    T0_ref: float,
    metrics_dir: str = DEFAULT_CALIBRATION_METRICS_DIR,
) -> str:
    """Score every pickle in ``paths`` and save the metrics ``.npz``; return its path.

    Missing or unreadable pickles leave NaN at their grid point.
    """
    n = len(control_values)
    arrays: Dict[str, np.ndarray] = {}
    for key in CALIBRATION_METRICS:
        arrays[key] = np.full(n, np.nan, dtype=float)
        arrays[metric_std_key(key)] = np.full(n, np.nan, dtype=float)

    for i, path in enumerate(paths):
        if not os.path.isfile(path):
            print(f"  skip missing: {path}", file=sys.stderr)
            continue
        try:
            m = compute_metrics_one_file(path, target)
        except Exception as exc:
            print(f"  skip {os.path.basename(path)}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        for key, val in m.items():
            arrays[key][i] = val

    out = metrics_npz_path(metrics_dir, model_name, technique, target)
    os.makedirs(metrics_dir, exist_ok=True)
    meta = {
        "model_name": model_name,
        "technique": technique,
        "target": target,
        "control_name": control_name,
        "T0_ref": float(T0_ref),
    }
    np.savez_compressed(
        out,
        control_values=np.asarray(control_values, dtype=float),
        control_name=np.array(control_name),
        meta_json=np.array(json.dumps(meta)),
        **arrays,
    )
    print(f"Wrote {out}")
    return out


def calculate_metrics_for_model(
    model_name: str,
    technique: str,
    target: str,
    *,
    ensemble_dir: str = "ensembles",
    metrics_dir: str = DEFAULT_CALIBRATION_METRICS_DIR,
    auto_discover: bool = True,
    temperatures: Optional[Sequence[float]] = None,
    p_values: Optional[Sequence[float]] = None,
) -> Optional[str]:
    """Discover the control grid of ``model_name`` and write its metrics ``.npz``.

    Returns the output path, or ``None`` if no ensemble pickle exists.
    """
    control_values, paths, control_name = discover_control_grid(
        model_name,
        technique,
        ensemble_dir,
        auto_discover=auto_discover,
        temperatures=temperatures,
        p_values=p_values,
        target=target,
    )
    if not any(os.path.isfile(p) for p in paths):
        print(
            f"No {technique} ensemble pickles for {model_name!r} under {ensemble_dir!r} "
            f"(cwd={os.getcwd()!r})",
            file=sys.stderr,
        )
        return None
    return compute_metrics_on_grid(
        model_name,
        technique,
        target,
        control_values,
        paths,
        control_name,
        T0_ref=resolve_T0_ref(model_name, ensemble_dir),
        metrics_dir=metrics_dir,
    )


def ensure_metrics_npz(
    model_name: str,
    technique: str,
    target: str,
    *,
    metrics_dir: str = DEFAULT_CALIBRATION_METRICS_DIR,
    **grid_kwargs: Any,
) -> Optional[str]:
    """Path of the metrics ``.npz``, computed first if missing.

    ``grid_kwargs`` (``ensemble_dir``, ``auto_discover``, ``temperatures``,
    ``p_values``) are passed to :func:`calculate_metrics_for_model`.
    """
    out = metrics_npz_path(metrics_dir, model_name, technique, target)
    if os.path.isfile(out):
        return out
    print(f"Missing metrics file: {out} -- computing from ensembles ...", flush=True)
    return calculate_metrics_for_model(
        model_name, technique, target, metrics_dir=metrics_dir, **grid_kwargs,
    )


def load_calibration_metrics(path: str) -> Dict[str, Any]:
    """Load a metrics ``.npz`` into a dict.

    Keys: ``control_values``, ``meta`` and every name in ``CALIBRATION_METRICS``
    plus its ``_std``.  Absent metrics are NaN (likelihood: 0), absent stds 0.
    """
    z = np.load(path, allow_pickle=True)
    n = int(np.asarray(z["control_values"]).size)
    out: Dict[str, Any] = {
        "control_values": np.asarray(z["control_values"], dtype=float),
        "meta": json.loads(str(z["meta_json"][()])),
    }
    for key in CALIBRATION_METRICS:
        if key in z.files:
            out[key] = np.asarray(z[key], dtype=float)
        else:
            out[key] = np.full(n, 0.0 if key == "likelihood" else np.nan, dtype=float)
        std_key = metric_std_key(key)
        out[std_key] = np.asarray(z[std_key], dtype=float) if std_key in z.files else np.zeros(n)
    out["likelihood"] = np.nan_to_num(out["likelihood"], nan=0.0, posinf=0.0, neginf=0.0)
    return out


def metric_at_min_miscalibration(path: str, metric: str) -> Tuple[float, float, float, float]:
    """Return ``(control_value, miscalibration_area, value, bootstrap_std)`` of ``metric``
    at the grid point with the smallest finite miscalibration area (all NaN if none)."""
    d = load_calibration_metrics(path)
    idx = optimal_calibration_index(d)
    if idx is None:
        return float("nan"), float("nan"), float("nan"), float("nan")
    val = float(d[metric][idx])
    std_val = float(d[metric_std_key(metric)][idx])
    return (
        float(d["control_values"][idx]),
        float(d["miscalibration_area"][idx]),
        val if np.isfinite(val) else float("nan"),
        std_val if np.isfinite(std_val) else float("nan"),
    )
