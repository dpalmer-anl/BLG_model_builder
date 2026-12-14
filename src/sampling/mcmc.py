"""
MCMC ensemble generation with emcee.

Cost and likelihood
-------------------
The total cost is a weighted sum of squared errors over the observation types
``n`` (``energy`` or ``hopping``) of the training split::

    C(θ) = Σ_n w_n Σ_i (y_in − f_n(x_in, θ))²,    w_n = 1 / (N_n · Var(y_n))

Forces are not part of the likelihood (their weight is zero).  The sampler
targets

    log p(θ) = log prior(θ) − C(θ) / (2 T),    T = T_weight · C0 / n_params

where ``C0 = C(θ*)`` is the cost at the best fit θ*, ``T_weight`` is the
``-B`` / ``--beta`` CLI value, and the prior is uniform inside the parameter
bounds returned by :func:`blg_model_builder.fitting.model_inputs.get_model_inputs`.

Each run writes ``ensembles/<model>/<model>_ensemble_T_<T_weight>.pkl``
(relative to the current directory) containing the parameter samples and the
ensemble predictions on the test split (and optionally on the full dataset).

Models
------
Any model of :func:`get_model_inputs`::

    python run_mcmc.py -m ACSF_hoppings_sk -M 10 -W 6 -B 0.1
    python run_mcmc.py -m MK -B 0.1                          # Moon-Koshino hoppings
    python run_mcmc.py -m LETB_intralayer --nn-val 2 -B 0.1  # = LETB_intralayer_NN_val_2
    python run_mcmc.py -m LETB_interlayer -B 0.1             # LETB, LETB_interlayer, ...

Parallelization
---------------
Two back-ends are supported via the ``--parallel`` / ``--mpi`` flags:

Multiprocessing (single node, recommended default)
    python run_mcmc.py -m POD_energy --POD-index 9 --parallel
    python run_mcmc.py -m POD_energy --POD-index 9 --parallel --n-workers 8

MPI (multi-node HPC cluster via schwimmbad)
    mpiexec -n 8 python run_mcmc.py -m POD_energy --POD-index 9 --mpi

In both cases every worker process calls ``get_model_inputs`` once in its
initializer/startup, creating a fully independent LAMMPS instance.
``OMP_NUM_THREADS`` and common BLAS thread variables are forced to 1 in each
process so that LAMMPS/NumPy do not spawn additional threads that would
over-subscribe the CPU (especially under Slurm's node-wide ``OMP`` exports).
"""

import multiprocessing
import os
import sys


# Slurm and other schedulers often export OMP_NUM_THREADS to the full node count.
# emcee serial mode evaluates *one* log_probability (one LAMMPS run) at a time, so
# letting OpenMP/BLAS use dozens of threads per call oversubscribes the CPU and
# can make each evaluation orders of magnitude slower than OMP_NUM_THREADS=1.
# Force low thread counts before importing NumPy / LAMMPS.
def _clamp_cpu_thread_env_for_lammps_emcee() -> None:
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[key] = "1"


_clamp_cpu_thread_env_for_lammps_emcee()

import argparse
import pickle
from time import time

import emcee
import numpy as np

from blg_model_builder.cli.hyperparams import add_hyperparam_args
from blg_model_builder.cli.model_names import (
    add_model_name_arg,
    collect_workflow_hyperparams,
    expand_ensemble_model_name,
)
from blg_model_builder.data.loader import DEFAULT_DATA_SPLIT_SEED
from blg_model_builder.fitting.model_inputs import get_model_inputs
from blg_model_builder.fitting.model_fit import get_prediction

MCMC_DEFAULTS = {
    "n_walkers_min": 100,
    "n_samples": 20_000,
    "chain_samples": 10_000,
    "walker_init_scale": 1e-3,
    "step_size": 0.5,
    "burnin": 1000,
}

# emcee StretchMove scale used by the CLI (``main``).
CLI_STEP_SIZE = 0.1


def _ravel_observation_blocks(y):
    """Flatten training targets to 1-D: list, ndarray, or object ndarray of blocks."""
    if isinstance(y, list):
        parts = []
        for block in y:
            parts.append(np.asarray(block, dtype=float).ravel())
        if not parts:
            return np.array([], dtype=float)
        return np.concatenate(parts)

    y_arr = np.asarray(y)
    if y_arr.dtype == object:
        parts = []
        for block in y_arr.ravel():
            parts.append(np.asarray(block, dtype=float).ravel())
        if not parts:
            return np.array([], dtype=float)
        return np.concatenate(parts)

    return np.asarray(y_arr, dtype=float).ravel()


def _mae_best_fit(y_true, y_pred, *, x_train=None, model_block=None, params=None):
    """Mean absolute error for ndarray or list-of-per-structure blocks.

    When ``y_pred`` length does not match ``y_true`` (e.g. stale cache vs train
    split), recompute predictions on ``x_train`` if a calculator is provided.
    """
    yt = _ravel_observation_blocks(y_true)
    yp = _ravel_observation_blocks(y_pred)
    if yt.size != yp.size:
        if x_train is not None and model_block is not None and params is not None:
            yp = _ravel_observation_blocks(
                get_prediction(model_block, x_train, params)
            )
        if yt.size != yp.size:
            raise ValueError(
                f"MAE length mismatch: y_true has {yt.size} values, y_pred has {yp.size}."
            )
    return float(np.mean(np.abs(yt - yp)))


# ── per-process worker state (set once by pool initializer or MPI startup) ───
# LAMMPS objects are not picklable, so we cannot pass calc between processes.
# Instead, each worker builds its own LAMMPS instance and stores it here.
_W_CALC = None
_W_XDATA = None        # training xdata
_W_XDATA_TEST = None   # test xdata       (used by evaluate_ensemble)
_W_XDATA_FULL = None   # full xdata       (used by evaluate_ensemble)
_W_YDATA = None
_W_T = None
_W_WEIGHTS = None
_W_THETA_BF = None
_W_BOUNDS = None


def evaluate_ensemble(ensemble_samples, x, y, model, pool=None, dataset_id="full", verbose=True):
    """Evaluate ensemble samples; return ypred_samples (energy, forces when available) and clean_ensemble_samples.

    Samples whose predictions contain NaN/inf are dropped from both outputs.

    Parameters
    ----------
    pool : multiprocessing.Pool or schwimmbad.MPIPool, optional
        If provided, sample evaluations are distributed across workers via
        ``pool.map(_eval_ensemble_worker, tasks)``.  Workers must have all
        three xdata variants pre-loaded in their globals (done by
        ``_set_worker_globals`` / ``_pool_initializer``).
        The pool must still be open (i.e. called before ``pool.close()``).
    dataset_id : {"full", "test", "train"}
        Which pre-loaded xdata the workers should evaluate on.
        Ignored when ``pool`` is None (``x`` is used directly).
    verbose : bool
        If False, suppress per-key progress and shape logging (useful when
        calling repeatedly in a tight loop).
    """
    ypred_samples = {}
    clean_ensemble_samples = {}
    for key in ensemble_samples:
        theta = ensemble_samples[key]

        # Linear hopping models: one matrix product over all samples.
        if (
            key in ("hopping", "hoppings")
            and getattr(model.get(key), "fit_kind", None) == "acsf_linear"
        ):
            X = _stack_descriptor_blocks(x[key])
            th = np.asarray(theta, dtype=float)
            if (
                X is not None
                and th.ndim == 2
                and X.shape[1] == th.shape[1]
            ):
                preds = X @ th.T
                ypreds = np.ascontiguousarray(preds.T)
                nan_ind = np.isnan(ypreds).any(axis=1) if ypreds.ndim > 1 else np.isnan(ypreds)
                ypred_samples[key] = ypreds[~nan_ind]
                clean_ensemble_samples[key] = ensemble_samples[key][~nan_ind]
                if verbose:
                    print(
                        f"  [evaluate_ensemble] {key} ({dataset_id}): "
                        f"stacked {X.shape} @ {th.shape}",
                        flush=True,
                    )
                continue

        if pool is not None:
            tasks = [(dataset_id, key, theta[n, :]) for n in range(theta.shape[0])]
            n_tasks = len(tasks)
            # Chunk the map into ~10 batches so progress is printed regularly.
            chunk = max(1, n_tasks // 10)
            ypred_samples_list = []
            _t_eval = time()
            for start in range(0, n_tasks, chunk):
                batch = tasks[start : start + chunk]
                ypred_samples_list.extend(pool.map(_eval_ensemble_worker, batch))
                done = len(ypred_samples_list)
                elapsed = time() - _t_eval
                rate = done / elapsed if elapsed > 0 else 0
                eta = (n_tasks - done) / rate if rate > 0 else float("nan")
                if verbose:
                    print(
                        f"  [evaluate_ensemble] {key} ({dataset_id}): "
                        f"{done}/{n_tasks} samples  "
                        f"({elapsed:.1f}s elapsed, ETA {eta:.0f}s)",
                        flush=True,
                    )
        else:
            ypred_samples_list = [
                get_prediction(model[key], x[key], theta[n, :])
                for n in range(theta.shape[0])
            ]

        # Handle (energy, forces) tuple, list-of-config arrays (e.g. ACSF hoppings), vs ndarray stack
        first = ypred_samples_list[0]
        if isinstance(first, tuple) and len(first) == 2:
            # get_prediction(..., list xdata) with forces returns (energies, forces_list)
            energies_arr = np.array([r[0] for r in ypred_samples_list])
            forces_list = [r[1] for r in ypred_samples_list]
            ypreds = np.squeeze(energies_arr) if energies_arr.ndim > 1 else energies_arr
            if ypreds.ndim == 1:
                ypreds = ypreds[:, np.newaxis]
            nan_ind = np.isnan(ypreds).any(axis=1) if ypreds.ndim > 1 else np.isnan(ypreds)
            ypreds = ypreds[~nan_ind]
            forces_clean = [f for (i, f) in enumerate(forces_list) if not nan_ind[i]]
            ypred_samples[key] = ypreds
            ypred_samples["forces"] = forces_clean
            clean_ensemble_samples[key] = ensemble_samples[key][~nan_ind]
        elif isinstance(first, list) and len(first) > 0:
            # One entry per structure; each is ndarray (n_pairs_k,) — same layout as list ydata
            rows = []
            for r in ypred_samples_list:
                if not isinstance(r, list) or len(r) != len(first):
                    rows.append(np.array([np.nan], dtype=float))
                    continue
                try:
                    flat = np.concatenate(
                        [
                            np.asarray(r[k], dtype=float).ravel()
                            for k in range(len(r))
                        ]
                    )
                except (ValueError, TypeError):
                    flat = np.array([np.nan], dtype=float)
                rows.append(flat)
            lens = np.array([row.size for row in rows])
            L = int(np.min(lens)) if lens.size else 0
            if L > 0 and lens.size and np.any(lens != lens[0]):
                rows = [row[:L] for row in rows]
            ypreds = np.vstack(rows) if rows else np.empty((0, 0), dtype=float)
            nan_ind = ~np.isfinite(ypreds).all(axis=1) if ypreds.ndim == 2 else ~np.isfinite(ypreds)
            ypreds = ypreds[~nan_ind]
            ypred_samples[key] = ypreds
            clean_ensemble_samples[key] = ensemble_samples[key][~nan_ind]
        else:
            squeezed = [np.squeeze(np.asarray(r)) for r in ypred_samples_list]
            if squeezed and np.ndim(squeezed[0]) == 0:
                ypreds = np.column_stack([[s] for s in squeezed])
            else:
                ypreds = np.vstack(squeezed)
            nan_ind = np.isnan(ypreds).any(axis=1)
            ypreds = ypreds[~nan_ind]
            ypred_samples[key] = ypreds
            clean_ensemble_samples[key] = ensemble_samples[key][~nan_ind]
        if verbose:
            print("shape of cleaned " + key + " ensemble = ", np.shape(clean_ensemble_samples[key]))
    return ypred_samples, clean_ensemble_samples


def _test_indices_in_full(x_full, x_test):
    """Map each test entry to its index in the full dataset (aligned train/test split).

    ``train_test_split`` in DataLoader keeps the same Python objects for list-backed
    data (e.g. lists of ``ase.Atoms``), so identity mapping works. For ndarray-backed
    data, rows are matched numerically.
    """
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
    xf = np.asarray(x_full, dtype=float)
    xt = np.asarray(x_test, dtype=float)
    if xf.ndim == 1:
        xf = xf.reshape(-1, 1)
    if xt.ndim == 1:
        xt = xt.reshape(-1, 1)
    if xt.shape[1] != xf.shape[1]:
        return None
    idx = []
    for r in range(len(xt)):
        dist = np.max(np.abs(xf - xt[r]), axis=1)
        m = np.where(dist < 1e-9)[0]
        if len(m) != 1:
            return None
        idx.append(int(m[0]))
    return idx


def slice_ypred_test_from_full(ypred_samples, xdata, xdata_test, ensemble_keys):
    """Build test-set predictions by column-slicing full predictions.

    This is valid when each row of ``ypred_samples[key]`` has one column per full
    dataset entry in the same order as ``xdata[key]`` (e.g. batch LAMMPS energy).
    It is **invalid** for layouts where predictions are flattened across structures
    (e.g. hopping predictions); those return ``None`` so callers can evaluate
    on ``dataset_id='test'`` separately.

    Returns
    -------
    dict or None
        Test predictions mirroring ``ypred_samples``, or ``None`` if slicing is
        unsafe or indices cannot be recovered.
    """
    test_ix = {}
    for key in ensemble_keys:
        if key == "forces":
            continue
        if key not in xdata_test or key not in xdata:
            continue
        ix = _test_indices_in_full(xdata[key], xdata_test[key])
        if ix is None:
            return None
        test_ix[key] = ix

    out = {}
    for key in ensemble_keys:
        if key == "forces":
            continue
        if key not in ypred_samples or key not in test_ix:
            return None
        yp = np.asarray(ypred_samples[key])
        ix = test_ix[key]
        n_full = len(xdata[key])
        if yp.ndim != 2 or yp.shape[1] != n_full:
            return None
        out[key] = yp[:, ix]

    if "forces" in ypred_samples and "energy" in test_ix:
        ix = test_ix["energy"]
        out["forces"] = [
            [sample_f[j] for j in ix] for sample_f in ypred_samples["forces"]
        ]

    return out


def _set_worker_globals(calc, xdata_train, ydata_train, T, weights,
                        theta_best_fit, bounds,
                        xdata_test=None, xdata_full=None):
    """Write worker state into this process's module globals."""
    global _W_CALC, _W_XDATA, _W_XDATA_TEST, _W_XDATA_FULL
    global _W_YDATA, _W_T, _W_WEIGHTS, _W_THETA_BF, _W_BOUNDS
    _W_CALC = calc
    _W_XDATA = xdata_train
    _W_XDATA_TEST = xdata_test
    _W_XDATA_FULL = xdata_full
    _W_YDATA = ydata_train
    _W_T = T
    _W_WEIGHTS = weights
    _W_THETA_BF = theta_best_fit
    _W_BOUNDS = bounds


def _pool_initializer(model_name, get_mcmc_kw, T, weights, theta_best_fit, bounds):
    """Called once per worker process by multiprocessing.Pool.

    Creates a fully independent LAMMPS instance inside the worker and stores
    it in module-level globals so ``_log_prob_worker`` can access it without
    any pickling.
    """
    _clamp_cpu_thread_env_for_lammps_emcee()

    # Re-import inside the worker to avoid any shared state from fork.
    from blg_model_builder.fitting.model_inputs import get_model_inputs as _get

    _t0 = time()
    cal, xtrain, xtest, xfull, ytrain, _yt, _y, _yp, _p, _b = _get(model_name, **get_mcmc_kw)
    print(f"[timing worker pid={os.getpid()}] get_model_inputs (worker init): "
          f"{time() - _t0:.2f}s", flush=True)
    _set_worker_globals(cal, xtrain, ytrain, T, weights, theta_best_fit, bounds,
                        xdata_test=xtest, xdata_full=xfull)


def _log_prob_worker(theta):
    """Entry point called by emcee on every pool worker.

    Reads all required state from module globals (set by the pool initializer
    or the MPI rank-startup block) so that nothing needs to be pickled per call.
    """
    return log_probability(
        theta,
        _W_XDATA, _W_YDATA, _W_T,
        _W_CALC, _W_WEIGHTS, _W_THETA_BF, _W_BOUNDS,
    )


def _eval_ensemble_worker(args):
    """Entry point for parallel evaluate_ensemble.

    Args
    ----
    args : (dataset_id, key, theta_n)
        dataset_id : "train" | "test" | "full"  — selects pre-loaded xdata
        key        : model key (e.g. "energy")
        theta_n    : 1-D parameter vector for this sample

    Workers pre-load all three xdata variants in _set_worker_globals so
    nothing large needs to be pickled and sent per call.
    """
    dataset_id, key, theta_n = args
    if dataset_id == "test":
        x_key = _W_XDATA_TEST[key]
    elif dataset_id == "full":
        x_key = _W_XDATA_FULL[key]
    else:
        x_key = _W_XDATA[key]
    return get_prediction(_W_CALC[key], x_key, theta_n)


# --- cost ---------------------------------------------------------------------

def _prediction_has_nonfinite(pred):
    if pred is None:
        return False
    if isinstance(pred, (list, tuple)):
        return any(
            p is None or not np.isfinite(np.asarray(p, dtype=float)).all()
            for p in pred
        )
    a = np.asarray(pred)
    if a.dtype == object:
        return any(not np.isfinite(np.asarray(a[i], dtype=float)).all() for i in range(len(a)))
    return not np.isfinite(a.astype(float, copy=False)).all()


def _split_energy_forces(ypred):
    if isinstance(ypred, tuple) and len(ypred) == 2:
        return ypred[0], ypred[1]
    return ypred, None


def _flatten_force_pairs(ydata_forces, ypred_forces):
    """Flatten list/tuple/object array of per-config force arrays; check lengths."""
    ylist = list(ydata_forces)
    if isinstance(ypred_forces, np.ndarray) and ypred_forces.dtype == object:
        plist = [ypred_forces[i] for i in range(len(ypred_forces))]
    elif isinstance(ypred_forces, (list, tuple)):
        plist = list(ypred_forces)
    else:
        plist = [ypred_forces]
    if len(plist) != len(ylist):
        return None, None
    try:
        yflat = np.concatenate([np.ravel(np.asarray(f, dtype=float)) for f in ylist])
        pflat = np.concatenate([np.ravel(np.asarray(f, dtype=float)) for f in plist])
    except (ValueError, TypeError):
        return None, None
    if yflat.size != pflat.size:
        return None, None
    return yflat, pflat


_HOPPING_STACK_CACHE = {}
_DESCRIPTOR_STACK_CACHE = {}


def _stack_descriptor_blocks(x_key):
    """Vstack list-of-block hopping descriptors to ``(n_obs, n_feat)``."""
    if not isinstance(x_key, list):
        xa = np.asarray(x_key)
        if xa.ndim == 2 and xa.size > 0 and xa.dtype != object:
            return np.asarray(xa, dtype=float)
        return None
    cache_key = id(x_key)
    hit = _DESCRIPTOR_STACK_CACHE.get(cache_key)
    if hit is not None:
        return hit
    blocks = []
    n_feat = None
    for xb in x_key:
        if isinstance(xb, dict):  # LETB descriptor dicts are evaluated block by block
            return None
        xa = np.asarray(xb, dtype=float)
        if xa.size == 0:
            continue
        if xa.ndim != 2:
            return None
        if n_feat is None:
            n_feat = int(xa.shape[1])
        elif int(xa.shape[1]) != n_feat:
            return None
        blocks.append(xa)
    if not blocks:
        return None
    X = np.ascontiguousarray(np.vstack(blocks), dtype=float)
    _DESCRIPTOR_STACK_CACHE[cache_key] = X
    return X


def _stacked_hopping_xy(x_key, y_obs):
    """Aligned stacked descriptors and hopping targets, or None if ragged."""
    cache_key = (id(x_key), id(y_obs))
    hit = _HOPPING_STACK_CACHE.get(cache_key)
    if hit is not None:
        return hit
    if not isinstance(x_key, list) or not isinstance(y_obs, list):
        return None
    if len(x_key) != len(y_obs):
        return None
    xs = []
    ys = []
    n_feat = None
    for xb, yb in zip(x_key, y_obs):
        if isinstance(xb, dict):  # LETB descriptor dicts are evaluated block by block
            return None
        xa = np.asarray(xb, dtype=float)
        ya = np.asarray(yb, dtype=float).ravel()
        if xa.size == 0 and ya.size == 0:
            continue
        if xa.ndim != 2 or xa.shape[0] != ya.size:
            return None
        if n_feat is None:
            n_feat = int(xa.shape[1])
        elif int(xa.shape[1]) != n_feat:
            return None
        xs.append(xa)
        ys.append(ya)
    if not xs:
        return None
    X = np.ascontiguousarray(np.vstack(xs), dtype=float)
    y = np.ascontiguousarray(np.concatenate(ys), dtype=float)
    _HOPPING_STACK_CACHE[cache_key] = (X, y)
    return X, y


def _sse_hopping(ydata, ypred):
    if isinstance(ydata, list):
        if not isinstance(ypred, list) or len(ypred) != len(ydata):
            return np.inf
        sse = 0.0
        for i in range(len(ydata)):
            yi = np.asarray(ydata[i], dtype=float)
            pi = np.asarray(ypred[i], dtype=float)
            if yi.shape != pi.shape:
                return np.inf
            ri = yi - pi
            sse += float(np.nansum(ri ** 2))
        return sse
    yd = np.asarray(ydata, dtype=float)
    pr = np.asarray(ypred, dtype=float)
    if yd.shape != pr.shape:
        return np.inf
    return float(np.nansum((yd - pr) ** 2))


def _sse_energy(ydata, ypred):
    r = np.nan_to_num(np.asarray(ydata, dtype=float)) - np.nan_to_num(np.asarray(ypred, dtype=float))
    return float(np.nansum(r ** 2))


def _component_weight(weights, key, fallback_key=None):
    if isinstance(weights, dict):
        if key in weights:
            return float(weights[key])
        if fallback_key is not None and fallback_key in weights:
            return float(weights[fallback_key])
        return 1.0
    return float(weights)


def weighted_cost(key, partial_theta, x_key, y, model_block, weights):
    """Return w * SSE contribution for one model block (energy+forces together when applicable)."""
    ydict = y if isinstance(y, dict) else {"energy": y}
    y_obs = ydict[key] if key in ydict else y
    w_key = _component_weight(weights, key)

    if key in ("hopping", "hoppings"):
        stacked = _stacked_hopping_xy(x_key, y_obs)
        if stacked is not None:
            X, yflat = stacked
            if getattr(model_block, "fit_kind", None) == "acsf_linear":
                w = np.asarray(partial_theta, dtype=float).ravel()
                if X.shape[1] != w.size:
                    return np.inf
                pr = X @ w
            else:
                ypred = get_prediction(model_block, X, partial_theta)
                if _prediction_has_nonfinite(ypred):
                    return np.inf
                pr = np.asarray(ypred, dtype=float).ravel()
            if pr.size != yflat.size:
                return np.inf
            sse = float(np.nansum((yflat - pr) ** 2))
            return np.inf if not np.isfinite(sse) else w_key * sse

    ypred = get_prediction(model_block, x_key, partial_theta)
    ypred_e, ypred_f = _split_energy_forces(ypred)

    if ypred_e is None or _prediction_has_nonfinite(ypred_e):
        return np.inf

    y_f = ydict.get("forces") if isinstance(y, dict) else None

    if y_f is not None and ypred_f is not None:
        if _prediction_has_nonfinite(ypred_f):
            return np.inf
        yflat, pflat = _flatten_force_pairs(y_f, ypred_f)
        if yflat is None:
            return np.inf
        sse_e = _sse_energy(y_obs, ypred_e)
        sse_f = float(np.nansum((yflat - pflat) ** 2))
        w_f = _component_weight(weights, "forces", fallback_key=key)
        return w_key * sse_e + w_f * sse_f

    if key in ("hopping", "hoppings"):
        sse = _sse_hopping(y_obs, ypred_e)
        return np.inf if not np.isfinite(sse) else w_key * sse

    sse = _sse_energy(y_obs, ypred_e)
    return np.inf if not np.isfinite(sse) else w_key * sse


def get_C0(theta, x, y, model, weights):
    """Scalar C(θ) at ``theta`` (dict per model key), same definition as in log_probability."""
    C = 0.0
    for key in model:
        c = weighted_cost(key, theta[key], x[key], y, model[key], weights)
        if not np.isfinite(c):
            return np.inf
        C += c
    return C


# --- prior & full log-prob ----------------------------------------------------

def logprior_uniform(x: np.ndarray, bounds: np.ndarray) -> float:
    """0 inside the closed box ``[lower, upper]``, ``-inf`` outside.

    The box is closed so that parameters with ``lower == upper`` (fixed, e.g. the Tersoff
    exponent ``m``) and best-fit values sitting on a bound have finite prior.
    """
    l_bounds, u_bounds = bounds
    if all(np.less_equal(x, u_bounds)) and all(np.greater_equal(x, l_bounds)):
        return 0.0
    return -np.inf


def log_probability(theta, x, y, T, model, weights, theta_best_fit, bounds):
    """Log posterior ``log prior(θ) − C(θ) / (2 T)`` for the flat parameter vector *theta*.

    *theta* is the concatenation of the per-key parameter blocks in the order
    of ``model``; block sizes are taken from ``theta_best_fit``.
    """
    log_prior = 0.0
    cost = 0.0
    theta_ind = 0
    for key in model:
        n_key = len(theta_best_fit[key])
        partial_theta = theta[theta_ind:theta_ind + n_key]
        theta_ind += n_key
        lpu = logprior_uniform(partial_theta, (bounds[key][:, 0], bounds[key][:, 1]))
        if lpu == -np.inf:
            return -np.inf
        log_prior += lpu
        c = weighted_cost(key, partial_theta, x[key], y, model[key], weights)
        if not np.isfinite(c):
            return -np.inf
        cost += c

    return log_prior - 0.5 * cost / T


# --- sampler -----------------------------------------------------------------

def get_MCMC_ensemble(x, y, T, model, weights, theta_best_fit,
                      bounds, N_samples=None, step_size=None, pool=None,
                      *, burnin=None, n_walkers_min=None):
    """Generate MCMC ensemble using emcee.

    Parameters are dicts keyed by ``"energy"`` and/or ``"hopping"``.

    Parameters
    ----------
    pool : multiprocessing.Pool or schwimmbad.MPIPool, optional
        If provided, emcee distributes walker evaluations across the pool.
        Each worker must have already been initialized (via the pool initializer
        or the MPI rank-startup block) so ``_log_prob_worker`` can run without
        any inter-process data transfer.
    burnin : int, optional
        Number of initial MCMC steps to discard.  Default
        ``MCMC_DEFAULTS["burnin"]`` (1000), automatically capped to
        ``nsteps // 2`` when ``nsteps`` is smaller than that default.
        An explicit value is respected as long as ``0 <= burnin < nsteps``.
    n_walkers_min : int, optional
        Floor on the walker count.  Default ``MCMC_DEFAULTS["n_walkers_min"]``
        (100).  Pass ``0`` (or any value ≤ ``2 * n_params``) to keep exactly
        ``2 * n_params`` walkers.

    Returns
    -------
    sample_dict : dict of np.ndarray
    acceptance_fraction : float
    """
    if N_samples is None:
        N_samples = MCMC_DEFAULTS["n_samples"]
    if step_size is None:
        step_size = MCMC_DEFAULTS["step_size"]
    if n_walkers_min is None:
        n_walkers_min = int(MCMC_DEFAULTS["n_walkers_min"])
    else:
        n_walkers_min = int(n_walkers_min)

    nwalkers = 0
    ndim = {}
    for key in model:
        nwalkers += int(2 * len(theta_best_fit[key]))
        ndim[key] = len(theta_best_fit[key])

    nwalkers = max(nwalkers, n_walkers_min)
    print("nwalkers =", nwalkers)

    # One walker evaluation per process at a time: never let OMP/BLAS spawn
    # threads inside a single LAMMPS evaluation (destroys cluster throughput).
    _clamp_cpu_thread_env_for_lammps_emcee()
    if pool is None:
        print(
            "Serial MCMC: OMP/BLAS thread env clamped to 1 per process "
            f"(OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')!r})",
            flush=True,
        )

    theta_walkers = None
    for it, key in enumerate(model):
        scale = MCMC_DEFAULTS["walker_init_scale"] * np.abs(theta_best_fit[key])
        new_block = np.random.normal(
            loc=theta_best_fit[key], scale=scale, size=(nwalkers, ndim[key])
        )
        # Start every walker inside the prior box (fixed parameters collapse onto
        # their bound, parameters at a bound keep their value).
        new_block = np.clip(new_block, bounds[key][:, 0], bounds[key][:, 1])
        if it == 0:
            theta_walkers = new_block
            print("starting walkers")
        else:
            theta_walkers = np.append(theta_walkers, new_block, axis=1)

    move = emcee.moves.StretchMove(a=step_size)
    nsteps = N_samples
    print("running", nsteps)

    if pool is not None:
        # Workers evaluate log_probability using their own LAMMPS instances
        # stored in module globals.  No args are passed per-call.
        log_fn = _log_prob_worker
        log_args = ()
    else:
        log_fn = log_probability
        log_args = (x, y, T, model, weights, theta_best_fit, bounds)

    sampler = emcee.EnsembleSampler(
        nwalkers, np.shape(theta_walkers)[1], log_fn,
        args=log_args,
        moves=move,
        pool=pool,
    )

    _t_run = time()
    # Parameters of very different scale (and fixed ones) make the raw walker matrix
    # ill-conditioned; the stretch move is affine invariant, so skip emcee's check.
    sampler.run_mcmc(theta_walkers, nsteps, progress=False, skip_initial_state_check=True)
    _dt_run = time() - _t_run
    print(f"[timing] sampler.run_mcmc: {_dt_run:.2f}s total  |  "
          f"{_dt_run / nsteps:.2f}s/step  |  "
          f"~{_dt_run / nsteps / nwalkers * 1000:.1f}ms per walker eval",
          flush=True)

    acceptance_fraction = sampler.acceptance_fraction
    print("Mean acceptance fraction: {:.8f}".format(np.mean(acceptance_fraction)))

    default_burnin = int(MCMC_DEFAULTS["burnin"])
    if burnin is None:
        burnin = default_burnin
        if nsteps <= burnin:
            burnin = nsteps // 2
            print(
                f"  burnin={burnin} (capped from {default_burnin} because "
                f"nsteps={nsteps})",
                flush=True,
            )
    else:
        burnin = int(burnin)
        if burnin < 0:
            raise ValueError(f"burnin must be >= 0, got {burnin}")
        if burnin >= nsteps:
            raise ValueError(
                f"burnin={burnin} must be < nsteps={nsteps} so that "
                "posterior samples remain after discard."
            )
        print(f"  burnin={burnin} (explicit)", flush=True)

    samples = sampler.get_chain(flat=True, discard=burnin)
    if samples.size == 0:
        raise ValueError(
            f"MCMC produced no posterior samples after discarding burnin={burnin} "
            f"of {nsteps} steps. Increase --nsteps (or --n-steps) so that "
            f"nsteps > burnin ({default_burnin} by default)."
        )
    if len(samples) > MCMC_DEFAULTS["chain_samples"]:
        samples = samples[::int(len(samples) / MCMC_DEFAULTS["chain_samples"])]

    print("Shape of ensemble =", np.shape(samples))
    sample_dict = {}
    theta_ind = 0
    for key in model:
        sample_dict[key] = samples[:, theta_ind:theta_ind + len(theta_best_fit[key])]
        theta_ind += len(theta_best_fit[key])
    return sample_dict, np.mean(acceptance_fraction)


# --- CLI ---------------------------------------------------------------------

def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run emcee MCMC ensemble sampling for BLG models.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
--------
ACSF hopping model (serial):
  python run_mcmc.py -m ACSF_hoppings_sk -M 10 -W 6 -B 0.01

POD energy model selected from the hyperparameter search, on all CPU cores:
  python run_mcmc.py -m POD_energy --POD-index 9 -B 0.001 --parallel

Multiprocessing with 8 workers:
  python run_mcmc.py -m POD_energy --POD-index 9 --parallel --n-workers 8

MPI across 8 ranks (requires schwimmbad):
  mpiexec -n 8 python run_mcmc.py -m POD_energy --POD-index 9 --mpi
""",
    )
    add_model_name_arg(parser)
    parser.add_argument(
        "-B", "--beta", type=float, default=1.0,
        help="Temperature weight T_weight in T = T_weight * C0 / n_params (default: 1).",
    )
    parser.add_argument(
        "-M", "--M", type=int, default=10,
        help=(
            "Number of radial basis functions; appended to bare model names as "
            "``_M_<M>`` (e.g. ACSF_hoppings_sk -> ACSF_hoppings_sk_M_10_W_6)."
        ),
    )
    parser.add_argument(
        "-W", "--W", type=int, default=6,
        help="Number of angular terms; appended to bare model names as ``_W_<W>``.",
    )
    parser.add_argument(
        "--POD-index",
        type=int,
        default=None,
        dest="pod_index",
        help=(
            "Select a POD potential by 0-based row index in "
            "pod_hyperparam_search.csv. The row's hash must "
            "have an associated pod_hyperparam_search_cache fit."
        ),
    )
    parser.add_argument(
        "--parallel", action="store_true",
        help="Distribute walker evaluations across CPU cores using multiprocessing.Pool.",
    )
    parser.add_argument(
        "--n-workers", type=int, default=None,
        dest="n_workers",
        help="Number of worker processes for --parallel (default: all CPU cores).",
    )
    parser.add_argument(
        "--mpi", action="store_true",
        help="Distribute walker evaluations across MPI ranks (requires schwimmbad). "
             "Launch with: mpiexec -n N python run_mcmc.py --mpi",
    )
    parser.add_argument(
        "--eval-full", action="store_true", dest="eval_full",
        help=(
            "Evaluate the ensemble on the full dataset (train + test) in addition to "
            "the test set. By default only the test set is evaluated, which is faster "
            "for batch-backed calculators that run LAMMPS on all configs regardless."
        ),
    )
    parser.add_argument(
        "--n-steps",
        "--nsteps",
        "--n-samples",
        type=int,
        default=None,
        dest="n_steps",
        help=(
            f"Number of MCMC steps "
            f"(default: {MCMC_DEFAULTS['n_samples']} from MCMC_DEFAULTS)."
        ),
    )
    parser.add_argument(
        "--burnin",
        type=int,
        default=None,
        help=(
            "Number of initial MCMC steps to discard when forming the ensemble "
            f"(default: {MCMC_DEFAULTS['burnin']}, or nsteps//2 when nsteps is "
            "smaller than that default). Pass an explicit value to override."
        ),
    )
    parser.add_argument(
        "--n-walkers-min",
        type=int,
        default=None,
        dest="n_walkers_min",
        help=(
            "Minimum number of emcee walkers "
            f"(default: {MCMC_DEFAULTS['n_walkers_min']}). "
            "Walker count is otherwise 2 * n_params; pass 0 to keep exactly "
            "2 * n_params with no floor."
        ),
    )
    parser.add_argument(
        "--data-split-seed",
        type=int,
        default=DEFAULT_DATA_SPLIT_SEED,
        dest="data_split_seed",
        help=(
            "RNG seed for the train/validation dataset split in DataLoader "
            f"(default: {DEFAULT_DATA_SPLIT_SEED}). Non-default seeds write ensembles under "
            "ensembles/<model>/split_seed_<seed>/ and use a seed-tagged "
            "best-fit cache so existing T-grid runs are not overwritten."
        ),
    )
    add_hyperparam_args(parser)
    return parser


def _mcmc_inputs_kwargs(args, cli_hyperparams):
    """Keyword dict for ``get_model_inputs`` (shared by main process and pool workers)."""
    kw = {
        "M": args.M,
        "W": args.W,
        "data_split_seed": int(args.data_split_seed),
    }
    if args.pod_index is not None:
        from blg_model_builder.fitting.pod_selection import pod_hyperparams_for_index

        pod_hp, pod_cutoff, pod_hash = pod_hyperparams_for_index(args.pod_index)
        kw["pod_hyperparams"] = pod_hp
        kw["pod_cutoff"] = pod_cutoff
        kw["pod_hash"] = pod_hash
    # Generic CLI hyperparameters override everything above so users can
    # tune any model-specific knob (e.g. --two_body_radial 2) without a
    # dedicated flag.
    kw.update(cli_hyperparams)
    return kw


def _data_weights(ydata_train):
    """Per-type cost weights ``w_n = 1 / (N_n Var(y_n))``; forces get weight 0."""
    weights = {"energy": 0.0, "forces": 0.0, "hopping": 0.0}
    for key, y in ydata_train.items():
        if key == "forces":
            continue
        y_flat = _ravel_observation_blocks(y)
        weights[key] = 1.0 / y_flat.size / np.var(y_flat)
    return weights


def _start_pool(args, model_name, mcmc_kw, T, weights, params, bounds,
                calc, xdata_train, ydata_train, xdata_test, xdata):
    """Return an MPI or multiprocessing pool, or ``None`` for serial sampling.

    With ``--mpi`` every rank has already built its own calculator in ``main``;
    worker ranks serve tasks from inside this call and exit when the master
    closes the pool.
    """
    if args.mpi:
        try:
            from schwimmbad import MPIPool
        except ImportError:
            sys.exit(
                "ERROR: schwimmbad is not installed. "
                "Install it with: pip install schwimmbad"
            )
        _set_worker_globals(calc, xdata_train, ydata_train, T, weights, params, bounds,
                            xdata_test=xdata_test, xdata_full=xdata)
        pool = MPIPool()
        if not pool.is_master():
            pool.wait()
            sys.exit(0)
        return pool

    if args.parallel:
        n_workers = args.n_workers or os.cpu_count()
        print(f"Multiprocessing pool: {n_workers} workers (spawning + worker init) ...",
              flush=True)
        return multiprocessing.Pool(
            processes=n_workers,
            initializer=_pool_initializer,
            initargs=(model_name, mcmc_kw, T, weights, params, bounds),
        )
    return None


def _evaluate_predictions(ensemble_samples, calc, xdata, ydata, xdata_test, ydata_test,
                          pool, eval_full):
    """Ensemble predictions on the full set (only if *eval_full*) and on the test set.

    Returns ``(ypred_samples, ypred_samples_test)``; ``ypred_samples`` is ``None``
    unless *eval_full*.
    """
    if not eval_full:
        print(
            "[evaluate_ensemble] evaluating test set only "
            "(use --eval-full to also evaluate the full dataset).",
            flush=True,
        )
        ypred_samples_test, _ = evaluate_ensemble(
            ensemble_samples, xdata_test, ydata_test, calc,
            pool=pool, dataset_id="test",
        )
        return None, ypred_samples_test

    # Test-set predictions are sliced from the full predictions when the
    # layouts allow it (see ``slice_ypred_test_from_full``), avoiding a second pass.
    ypred_samples, _ = evaluate_ensemble(
        ensemble_samples, xdata, ydata, calc,
        pool=pool, dataset_id="full",
    )
    ypred_samples_test = slice_ypred_test_from_full(
        ypred_samples, xdata, xdata_test, list(ensemble_samples.keys()),
    )
    if ypred_samples_test is None:
        print(
            "[evaluate_ensemble] could not derive test predictions from full "
            "(e.g. non-columnar hopping layout); running test set separately.",
            flush=True,
        )
        ypred_samples_test, _ = evaluate_ensemble(
            ensemble_samples, xdata_test, ydata_test, calc,
            pool=pool, dataset_id="test",
        )
    else:
        print(
            "[evaluate_ensemble] test predictions = slice of full (no second pass).",
            flush=True,
        )
    return ypred_samples, ypred_samples_test


def _ensemble_path(model_name, temperature_weight, data_split_seed):
    """``ensembles/<model>[/split_seed_<seed>]/<model>_ensemble_T_<T_weight>.pkl``."""
    ensemble_dir = os.path.join("ensembles", model_name)
    if data_split_seed != DEFAULT_DATA_SPLIT_SEED:
        ensemble_dir = os.path.join(ensemble_dir, f"split_seed_{data_split_seed}")
    return os.path.join(ensemble_dir, f"{model_name}_ensemble_T_{temperature_weight}.pkl")


def _save_ensemble(filename, payload):
    """Pickle *payload* to *filename*; retry without xdata if the dump fails (e.g. disk quota)."""
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    if os.path.exists(filename):
        os.remove(filename)
    try:
        with open(filename, "wb") as fh:
            pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    except OSError as exc:
        print(f"  pickle dump failed ({exc}); retrying without xdata/xdata_test", flush=True)
        slim = {k: v for k, v in payload.items() if k not in ("xdata", "xdata_test")}
        if os.path.exists(filename):
            os.remove(filename)
        with open(filename, "wb") as fh:
            pickle.dump(slim, fh, protocol=pickle.HIGHEST_PROTOCOL)


def main() -> None:
    # Required for multiprocessing on Windows / macOS ("spawn" default).
    # Safe to call on Linux too (overrides "fork" default for safety with LAMMPS).
    multiprocessing.set_start_method("spawn", force=True)

    parser = _build_arg_parser()
    args, unknown = parser.parse_known_args()
    if args.parallel and args.mpi:
        parser.error("--parallel and --mpi are mutually exclusive.")
    cli_hyperparams = collect_workflow_hyperparams(args, unknown)
    if cli_hyperparams:
        print(f"[EMCEE] CLI hyperparameters: {cli_hyperparams}", flush=True)

    mcmc_kw = _mcmc_inputs_kwargs(args, cli_hyperparams)
    model_name = expand_ensemble_model_name(args.model_name, args, mcmc_kw)
    temperature_weight = float(args.beta)
    data_split_seed = int(args.data_split_seed)
    print(f"[EMCEE] data_split_seed={data_split_seed}", flush=True)
    if "pod_hash" in mcmc_kw:
        print(
            f"[EMCEE] POD_index={int(args.pod_index)} "
            f"(hash={mcmc_kw['pod_hash']}, rcut={mcmc_kw.get('pod_cutoff', 'unknown')})",
            flush=True,
        )

    # With MPI every rank builds its own calculator here before entering the
    # pool; with multiprocessing the workers do it in _pool_initializer.
    print("[timing] starting get_model_inputs ...", flush=True)
    _t0 = time()
    calc, xdata_train, xdata_test, xdata, ydata_train, ydata_test, ydata, \
        ypred_bestfit, params, bounds = get_model_inputs(model_name, **mcmc_kw)
    print(f"[timing] get_model_inputs: {time() - _t0:.2f}s", flush=True)

    for key in calc:
        mae = _mae_best_fit(
            ydata_train[key],
            ypred_bestfit[key],
            x_train=xdata_train.get(key),
            model_block=calc[key],
            params=params[key],
        )
        print(key, " MAE from best fit =", mae)

    weights = _data_weights(ydata_train)
    print("weights =", weights)

    _t0 = time()
    C0 = get_C0(params, xdata_train, ydata_train, calc, weights)
    print(f"[timing] get_C0 (best-fit cost eval): {time() - _t0:.2f}s", flush=True)
    n_params = sum(len(params[k]) for k in calc)
    # Frederiksen et al. use C = Σ (y - f)² / 2 and T0 = 2 C0 / n_params; with
    # C = Σ (y - f)² here the equivalent reference temperature is C0 / n_params.
    temperature = temperature_weight * C0 / n_params
    print("C0 (weighted SSE at best fit):", C0)
    print("T = T_weight * C0 / n_params:", temperature)

    print("running MCMC for", model_name)
    start = time()

    _t0 = time()
    pool = _start_pool(args, model_name, mcmc_kw, temperature, weights, params, bounds,
                       calc, xdata_train, ydata_train, xdata_test, xdata)
    if pool is not None:
        print(f"[timing] pool ready: {time() - _t0:.2f}s", flush=True)

    filename = _ensemble_path(model_name, temperature_weight, data_split_seed)
    payload = {
        "ensemble": None,
        "ypred_samples": None,
        "ypred_samples_test": None,
        "ydata": ydata,
        "ydata_test": ydata_test,
        "xdata": xdata,
        "xdata_test": xdata_test,
    }
    _t0 = time()
    try:
        ensemble_samples, _acceptance = get_MCMC_ensemble(
            xdata_train, ydata_train, temperature, calc, weights,
            params, bounds, N_samples=args.n_steps, step_size=CLI_STEP_SIZE,
            pool=pool,
            burnin=args.burnin,
            n_walkers_min=args.n_walkers_min,
        )
        print(f"[timing] get_MCMC_ensemble: {time() - _t0:.2f}s", flush=True)

        # Checkpoint the samples immediately so a job timeout during the
        # (possibly slow) evaluation below cannot lose them.
        payload["ensemble"] = ensemble_samples
        print(f"[checkpoint] saving ensemble (no predictions yet) → {filename}", flush=True)
        _save_ensemble(filename, payload)
        print("[checkpoint] done", flush=True)

        # Evaluate before pool.close() so workers can still process tasks.
        print("getting ypred samples")
        _t0_eval = time()
        ypred_samples, ypred_samples_test = _evaluate_predictions(
            ensemble_samples, calc, xdata, ydata, xdata_test, ydata_test,
            pool, args.eval_full,
        )
        print(f"[timing] evaluate_ensemble: {time() - _t0_eval:.2f}s", flush=True)
    finally:
        if pool is not None:
            pool.close()
            if hasattr(pool, "join"):  # multiprocessing.Pool only; MPIPool has no join()
                pool.join()
    print(f"[timing] MCMC + evaluate_ensemble + pool teardown: {time() - _t0:.2f}s",
          flush=True)
    if ypred_samples is not None:
        for key in calc:
            print(key, " shape", np.shape(ypred_samples[key]))
    print("total time =", time() - start)

    payload["ypred_samples"] = ypred_samples
    payload["ypred_samples_test"] = ypred_samples_test
    print(f"saving model (with predictions) → {filename}")
    _save_ensemble(filename, payload)


if __name__ == "__main__":
    main()
