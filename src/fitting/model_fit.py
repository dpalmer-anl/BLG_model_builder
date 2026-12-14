"""Best-fit parameter estimation for the supported models.

* :func:`fit_acsf_linear_hopping` — (ridge) least squares for the linear
  ACSF Slater-Koster hopping model (``ACSF_hoppings_sk``).
* :func:`fit_hopping_model` — bounded least squares for the non-linear Moon-Koshino
  and LETB hopping models (``MK``, ``LETB*``).
* :func:`fit_pod` — POD energy model (``POD_energy``) via LAMMPS ``fitpod``.
* :func:`fit_lammps_potential` — classical LAMMPS potentials (Tersoff, KC, DRIP and
  their hybrids; see :mod:`blg_model_builder.models.baseline_models`) by L-BFGS-B on
  an energy-only loss.
* :func:`get_prediction` — evaluate a model function on a single input or on a
  list of per-structure inputs.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile

import ase.io
import numpy as np
import scipy.optimize

from blg_model_builder.models.potentials import default_lammps_exec


def fit_acsf_linear_hopping(
    xdata,
    ydata,
    *,
    ridge: float = 0.1,
    rcond: float | None = None,
):
    """Fit ``t_ij = X_ij @ w`` by (ridge) least squares for ACSF descriptor rows.

    ``get_acsf_hoppings_sk(descriptors, w)`` is linear in ``w``; this stacks all
    training pairs and solves the normal equations or dense ``lstsq``.

    Parameters
    ----------
    xdata : list of ndarray
        ACSF matrices per structure, each ``(n_k, n_features)``.
    ydata : list of ndarray
        Target hoppings per structure, each ``(n_k,)`` aligned with ``xdata[k]``.
    ridge : float, optional
        Tikhonov regularization ``λ``. If ``λ > 0``, solves
        ``(XᵀX + λ I) w = Xᵀ y``. Use a small value (e.g. ``1e-8``) if the
        design matrix is rank-deficient.
    rcond : float, optional
        Cutoff for small singular values in ``numpy.linalg.lstsq`` when
        ``ridge == 0``. Default ``1e-12``.

    Returns
    -------
    params : ndarray, shape (n_features,)
        Weights ``w`` for ``get_acsf_hoppings_sk``.
    ypred_bestfit : list of ndarray
        Predictions ``X_k @ w`` for each training structure (same lengths as ``ydata``).
    """
    if not isinstance(xdata, list) or not isinstance(ydata, list):
        raise TypeError("fit_acsf_linear_hopping expects list-valued xdata and ydata")
    if len(xdata) != len(ydata):
        raise ValueError("xdata and ydata must have the same number of structures")
    if len(xdata) == 0:
        raise ValueError("no training structures for ACSF linear fit")

    desc_list = [np.asarray(d, dtype=np.float64) for d in xdata]
    y_list = [np.asarray(y, dtype=np.float64) for y in ydata]

    n_feat = None
    for k, (Xk, yk) in enumerate(zip(desc_list, y_list)):
        if Xk.ndim != 2:
            raise ValueError(f"xdata[{k}] must be 2-D, got shape {Xk.shape}")
        if yk.ndim != 1:
            yk = yk.reshape(-1)
        if Xk.shape[0] != yk.shape[0]:
            raise ValueError(
                f"xdata[{k}] has {Xk.shape[0]} rows but ydata[{k}] has length {yk.shape[0]}"
            )
        if n_feat is None:
            n_feat = Xk.shape[1]
        elif Xk.shape[1] != n_feat:
            raise ValueError(
                f"Inconsistent n_features: got {Xk.shape[1]} at index {k}, expected {n_feat}"
            )

    if n_feat is None or n_feat == 0:
        raise ValueError("descriptor dimension is zero")

    X_flat = np.vstack(desc_list)
    y_flat = np.concatenate([y.reshape(-1) for y in y_list])

    if X_flat.shape[0] < n_feat:
        print(
            f"warning: ACSF linear fit has {X_flat.shape[0]} rows and {n_feat} features (underdetermined)"
        )

    print(f"fitting ACSF linear model with {n_feat} parameters ({X_flat.shape[0]} pair samples)")

    if ridge > 0.0:
        xtx = X_flat.T @ X_flat
        rhs = X_flat.T @ y_flat
        w = np.linalg.solve(xtx + ridge * np.eye(n_feat, dtype=np.float64), rhs)
    else:
        rc = 1e-12 if rcond is None else rcond
        w, _, rank, _ = np.linalg.lstsq(X_flat, y_flat, rcond=rc)
        if rank < n_feat:
            print(f"warning: design matrix rank {rank} < n_features {n_feat}")

    ypred_bestfit = [Xk @ w for Xk in desc_list]

    return np.asarray(w, dtype=np.float64), ypred_bestfit


def _stack_hopping_blocks(xdata):
    """Stack 2-D / 1-D descriptor blocks to one array, or ``None`` for dict blocks."""
    if not all(isinstance(x, np.ndarray) for x in xdata):
        return None
    nonempty = [x for x in xdata if x.size]
    if not nonempty:
        return None
    return np.concatenate(nonempty, axis=0)


def fit_hopping_model(
    model,
    xdata,
    ydata,
    p0,
    bounds,
    *,
    maxiter: int = 5000,
    label: str = "hopping model",
):
    """Least-squares fit of a non-linear hopping model (``MK``, ``LETB*``).

    Minimises ``sum_k || t_k - model(x_k, p) ||²`` over all training structures
    with bounded L-BFGS-B, starting from ``p0``.

    Parameters
    ----------
    model : callable
        ``model(descriptors, params)`` returning the hoppings of one block
        (e.g. a :class:`blg_model_builder.models.tb_models.TBModelBase`).
    xdata, ydata : list
        Descriptor blocks (arrays or LETB descriptor dicts) and the reference
        hoppings of the same structures.
    p0 : ndarray, shape (n_params,)
        Starting parameters (inside ``bounds``).
    bounds : ndarray, shape (n_params, 2)
        Lower / upper bound of every parameter.
    maxiter : int
        L-BFGS-B iteration limit.

    Returns
    -------
    params : ndarray, shape (n_params,)
    ypred_bestfit : list of ndarray
        Predictions for every training structure (same lengths as ``ydata``).
    """
    if not isinstance(xdata, list) or not isinstance(ydata, list):
        raise TypeError("fit_hopping_model expects list-valued xdata and ydata")
    if len(xdata) != len(ydata) or not xdata:
        raise ValueError("xdata and ydata must be non-empty and have the same length")
    y_list = [np.asarray(y, dtype=float).ravel() for y in ydata]
    y_flat = np.concatenate(y_list)
    stacked = _stack_hopping_blocks(xdata)

    def predict_flat(params):
        if stacked is not None:
            return np.asarray(model(stacked, params), dtype=float).ravel()
        return np.concatenate([np.asarray(model(x, params), dtype=float).ravel() for x in xdata])

    def loss(params):
        try:
            pred = predict_flat(params)
        except (FloatingPointError, OverflowError, ValueError):
            return 1e30
        if pred.shape != y_flat.shape or not np.all(np.isfinite(pred)):
            return 1e30
        return float(np.sum((y_flat - pred) ** 2))

    p0 = np.asarray(p0, dtype=float).ravel()
    bounds = np.asarray(bounds, dtype=float)
    print(f"fitting {label} with {p0.size} parameters ({y_flat.size} pair samples)", flush=True)
    with np.errstate(all="ignore"):
        result = scipy.optimize.minimize(
            loss, p0, method="L-BFGS-B", bounds=[tuple(b) for b in bounds],
            options={"maxiter": int(maxiter)},
        )
        params = np.asarray(result.x, dtype=float)
        ypred_bestfit = [np.asarray(model(x, params), dtype=float).ravel() for x in xdata]
    print(
        f"[{label}] done: nit={result.nit} SSE={result.fun:.6g} "
        f"RMSE={np.sqrt(result.fun / y_flat.size):.6g} {result.message}", flush=True,
    )
    return params, ypred_bestfit


def fit_pod(
    hyperparams_str,
    atoms_list,
    lammps_exec: str | None = None,
    *,
    regularization: float = 1e-12,
    weight_energy: float = 1000.0,
    weight_force: float = 1.0,
):
    """Fit a POD potential via LAMMPS ``fitpod``.

    The fit runs in a temporary sub-directory of the current working directory,
    which is removed afterwards.

    Parameters
    ----------
    hyperparams_str : str
        Content of the ``C_param.pod`` descriptor file
        (see :func:`~blg_model_builder.models.potentials.pod_hyperparams_to_str`).
    atoms_list : list of ase.Atoms
        Training structures with energies / forces in a
        ``SinglePointCalculator``.
    lammps_exec : str, optional
        LAMMPS executable (run through the shell, so e.g. ``"mpirun -np 4 lmp"``
        also works).  Defaults to
        :func:`~blg_model_builder.models.potentials.default_lammps_exec`.
    regularization : float, optional
        L2 Tikhonov regularization for the LAMMPS ``fitpod`` least-squares
        solve.  Larger values constrain coefficient magnitudes more tightly,
        which improves stability on out-of-distribution (OOD) geometries
        (e.g. twisted bilayer graphene) at the cost of slightly worse
        in-distribution accuracy.  Typical range: ``1e-12`` (essentially
        unregularized) to ``1e-2`` (aggressive).  ``1e-4`` is a good starting
        point for production models that must evaluate OOD structures.
    weight_energy : float, optional
        Relative weight of the energy residuals in the least-squares fit
        (``fitting_weight_energy`` in the LAMMPS data file).  Default 1000.
    weight_force : float, optional
        Relative weight of the force residuals (``fitting_weight_force``).
        Default 1.

    Returns
    -------
    ndarray
        Fitted POD coefficients (contents of ``C_coefficients.pod``).
    """
    if lammps_exec is None:
        lammps_exec = default_lammps_exec()
    original_dir = os.getcwd()
    # Unique per-call directory so concurrent fits do not collide.
    fit_dir = tempfile.mkdtemp(prefix="tmp_pod_fit_", dir=original_dir)
    os.chdir(fit_dir)
    try:
        os.mkdir("TrainingData")
        os.mkdir("TestData")
        ase.io.write("TrainingData/C_data.xyz", atoms_list, format="extxyz")
        ase.io.write("TestData/C_data.xyz", atoms_list, format="extxyz")
        with open("C_param.pod", "w") as f:
            f.write(hyperparams_str)

        with open("C_data.pod", "w") as f:
            f.write(
                f"file_format extxyz\n"
                f"                    file_extension xyz\n"
                f"                    path_to_training_data_set 'TrainingData/'\n"
                f"                    path_to_test_data_set 'TestData/'\n"
                f"                    fitting_weight_energy {weight_energy!r}\n"
                f"                    fitting_weight_force {weight_force!r}\n"
                f"                    fitting_regularization_parameter {regularization!r}\n"
                f"                    error_analysis_for_training_data_set 1\n"
                f"                    error_analysis_for_test_data_set 0\n"
                f"                    basename_for_output_files C\n"
                f"                    precision_for_pod_coefficients 12"
            )

        with open("fit.pod", "w") as f:
            f.write(
                "units metal\n"
                "fitpod C_param.pod C_data.pod"
            )

        subprocess.call(lammps_exec + " -in fit.pod", shell=True)
        coeff_path = "C_coefficients.pod"
        if not os.path.isfile(coeff_path):
            raise FileNotFoundError(
                f"{coeff_path} not found after fitpod. "
                f"LAMMPS executable likely failed: {lammps_exec!r}. "
                "Check that it runs from this shell (set LAMMPS_EXEC, and "
                "LD_LIBRARY_PATH if liblammps.so cannot be found)."
            )
        best_fit_params = np.loadtxt(coeff_path, skiprows=1)
    finally:
        os.chdir(original_dir)
        shutil.rmtree(fit_dir, ignore_errors=True)
    return best_fit_params


def _batch_energies(evaluator, atoms_list, params):
    """Energies (and forces) of *atoms_list* from an ``(atoms, params) -> (E, F)`` evaluator."""
    energies, forces = get_prediction(evaluator, atoms_list, params)
    return np.asarray(energies, dtype=float), forces


def init_energy_shift(evaluator, atoms_train, y_train, p, bounds, *, per_atom_shift=False, label="model"):
    """Set the shift entry (last element) of a flat parameter vector analytically.

    The shift is chosen so the mean model energy matches the mean training energy
    (per atom when ``per_atom_shift``); its bounds are widened around that value
    (+-50 eV/atom, or +-10 energy ranges for an absolute shift).  A parameter vector
    without a shift entry is not accepted -- append a placeholder first.

    Returns ``(params, bounds)`` copies with the last entry / row replaced.
    """
    p = np.asarray(p, dtype=float).copy()
    bounds = np.asarray(bounds, dtype=float).copy()
    y = np.asarray(y_train, dtype=float)
    n_atoms = np.array([len(a) for a in atoms_train], dtype=float)
    e_raw, _ = _batch_energies(evaluator, atoms_train, np.append(p[:-1], 0.0))
    if not np.all(np.isfinite(e_raw)):
        raise RuntimeError(f"{label}: initial parameters give non-finite energies")
    if per_atom_shift:
        shift0 = float(np.mean((y - e_raw) / n_atoms))
        shift_bounds = [shift0 - 50.0, shift0 + 50.0]
    else:
        shift0 = float(np.mean(y - e_raw))
        span = max(float(np.ptp(y)), 1.0)
        shift_bounds = [shift0 - 10.0 * span, shift0 + 10.0 * span]
    p[-1] = shift0
    bounds[-1] = shift_bounds
    print(f"[{label}] shift = {shift0:.6f} eV{'/atom' if per_atom_shift else ''}", flush=True)
    return p, bounds


def fit_lammps_potential(
    evaluator,
    atoms_train,
    y_train,
    p0,
    bounds,
    *,
    per_atom_shift: bool = False,
    maxiter: int = 100,
    ftol: float = 1e-12,
    eps: float = 1e-5,
    checkpoint=None,
    label: str = "model",
):
    """Fit a classical LAMMPS potential to total energies with L-BFGS-B.

    The flat parameter vector is ``[potential parameters..., shift]``.  The energy
    shift is initialised analytically so the mean model energy matches the mean
    training energy (per atom for ``per_atom_shift``, i.e. REBO models with their
    ``E0``) and is then fitted together with the potential parameters.  The potential
    parameters are optimised as relative deviations from ``p0`` (scale
    ``max(|p0|, 1)``), which keeps the parameters of very different magnitude
    well conditioned; the loss is ``||E_data - E_model|| / (sqrt(n) * std(E_data))``.

    Parameters
    ----------
    evaluator : callable
        ``evaluator(atoms, params) -> (energy, forces)`` over the (prepared) batch;
        ``atoms`` must come from *atoms_train*.
    atoms_train : list of ase.Atoms
    y_train : array-like
        Reference total energies.
    p0 : array-like, shape (n + 1,)
        Initial flat parameters; the last entry (shift) is overwritten.
    bounds : array-like, shape (n + 1, 2)
        Parameter bounds; the last row (shift bounds) is overwritten.
    per_atom_shift : bool
        Treat the last parameter as a per-atom offset.
    maxiter : int
        Maximum number of L-BFGS-B iterations.
    checkpoint : callable, optional
        ``checkpoint(params, iteration)`` called after every iteration.

    Returns
    -------
    params : ndarray, shape (n + 1,)
    bounds : ndarray, shape (n + 1, 2)
        Bounds with the shift row set.
    ypred_energy : ndarray
        Fitted training energies.
    ypred_forces : list of ndarray
        Fitted training forces.
    """
    p0, bounds = init_energy_shift(
        evaluator, atoms_train, y_train, p0, bounds, per_atom_shift=per_atom_shift, label=label
    )
    y = np.asarray(y_train, dtype=float)
    n_phys = p0.size - 1
    shift0 = float(p0[-1])
    shift_bounds = [float(v) for v in bounds[-1]]

    phys0 = p0[:n_phys].copy()
    scale = np.maximum(np.abs(phys0), 1.0)
    u_lo = np.minimum((bounds[:n_phys, 0] - phys0) / scale, -1e-12)
    u_hi = np.maximum((bounds[:n_phys, 1] - phys0) / scale, 1e-12)
    # Parameters whose lower and upper bounds coincide (e.g. the Tersoff exponent m)
    # stay fixed; they are not optimised.
    free = (bounds[:n_phys, 1] - bounds[:n_phys, 0]) > 1e-12 * scale
    u_lo, u_hi = u_lo[free], u_hi[free]
    bounds_u = list(zip(u_lo.tolist(), u_hi.tolist())) + [tuple(shift_bounds)]

    y_std = float(np.std(y)) if float(np.std(y)) > 1e-12 else 1.0
    weight = 1.0 / (np.sqrt(max(len(y), 1)) * y_std)

    def pack(x):
        u = np.zeros(n_phys)
        u[free] = np.asarray(x[:-1])
        return np.append(phys0 + u * scale, x[-1])

    state = {"calls": 0, "iter": 0, "last": float("nan")}

    def loss(x):
        state["calls"] += 1
        energies, _ = _batch_energies(evaluator, atoms_train, pack(x))
        if not np.all(np.isfinite(energies)):
            return 1e300
        state["last"] = float(weight * np.linalg.norm(y - energies))
        return state["last"]

    def callback(xk):
        state["iter"] += 1
        p_now = pack(xk)
        print(
            f"[{label}] L-BFGS-B iter {state['iter']}: loss={state['last']:.6g} "
            f"({state['calls']} evaluations)", flush=True,
        )
        if checkpoint is not None:
            checkpoint(p_now, state["iter"])

    x0 = np.append(np.zeros(int(free.sum())), shift0)
    print(f"[{label}] fitting {int(free.sum()) + 1} parameters on {len(y)} structures", flush=True)
    result = scipy.optimize.minimize(
        loss, x0, method="L-BFGS-B", bounds=bounds_u, callback=callback,
        options={"maxiter": int(maxiter), "ftol": ftol, "eps": eps},
    )
    params = pack(result.x)
    print(
        f"[{label}] done: nit={result.nit} nfev={result.nfev} {result.message}", flush=True
    )
    ypred_energy, ypred_forces = _batch_energies(evaluator, atoms_train, params)
    return params, bounds, ypred_energy, ypred_forces

def get_prediction(method, xdata, params):
    """Evaluate ``method(x, params)`` on ``xdata``.

    ``method`` may return a scalar / array or an ``(energy, forces)`` tuple.
    If ``xdata`` is a list (one entry per structure), ``method`` is called per
    entry and the result is a list of predictions, or
    ``(energies_array, forces_list)`` when ``method`` returns forces.
    Otherwise ``method(xdata, params)`` is returned unchanged.
    """
    if isinstance(xdata, list):
        y_pred_energy = []
        y_pred_forces = []
        for x in xdata:
            yval = method(x, params)
            if isinstance(yval, (list, tuple)) and len(yval) >= 2:
                y_pred_energy.append(yval[0])
                y_pred_forces.append(yval[1])
            else:
                y_pred_energy.append(yval)
                y_pred_forces.append(None)

        if all(f is None for f in y_pred_forces):
            return y_pred_energy
        return np.array(y_pred_energy), y_pred_forces  # forces: list (ragged n_atoms per config)

    return method(xdata, params)
