"""
Relax twisted bilayer graphene (TBLG) with MCMC ensemble draws of ``POD_energy`` or a classical
potential (Tersoff / KC / DRIP / REBO hybrids; ``+LJ_continuum`` names put the bilayer on the
fixed continuum hBN substrate and reuse the base-model ensemble).

For each ensemble selected with ``--models`` (glob wildcards allowed;
``POD_energy_POD_index*`` expands to the passing rows of
``data/pod_hyperparam_search/pod_hyperparam_search.csv`` that have a fit cache
and an ensemble folder) and the twist angle ``--twist-angle``:

* Build a commensurate TBLG supercell with ``flatgraphene``.
* Take the parameter draws from a pre-screened subset under
  ``--propagation-dir`` when one exists for ``(model, T, twist)``; otherwise
  shuffle the MCMC ensemble with ``--seed``.  Sample ``i`` is row ``i`` of
  that list.
* Relax samples ``0 .. --n-samples-1`` with the POD calculator (LAMMPS CG by
  default; ``--relax-min-style fire`` for FIRE, ``--relax-backend ase`` for
  ASE LBFGS with a small maxstep, which checkpoints the trajectory every 1000
  steps).
* Write ``<output-dir>/<model>/T<T>/theta<θ>deg/<model>_T<T>_theta<θ>deg_sampleNNNN.traj``
  with the initial and relaxed frames.  The relaxed frame stores total
  energy, forces and per-atom energies (``local_energy`` array).  If the
  relaxation raises, a ``..._FAIL.traj`` with the initial (and last) frame is
  written instead; non-converged relaxations that do not raise are saved as
  ordinary trajectories.
* With ``--skip-existing`` (default) only *pending* samples are relaxed: those
  without a trajectory, or whose final frame exceeds ``--relax-ftol`` (these
  resume from their last frame).

``--build-propagation-subset`` instead screens the shuffled ensemble until
``--n-samples`` draws relax to ``3 ≤ min/max layer separation ≤ 4`` Å with
``max|F| < 1e-4`` eV/Å, writes the subset ``.npz`` and exits.

Without ``--models`` the passing POD model with the lowest calibration NLL
(``calibration_metrics/``) is used.

Samples are distributed round-robin over parallel tasks: ``mpi4py`` ranks
under ``mpirun`` / ``srun``, or ``SLURM_PROCID`` / ``SLURM_NTASKS`` when
``srun`` starts independent (non-MPI) Python processes.

Examples
--------
::

    python uncertainty_quantification/analysis/propagation/run_uq_propagation_relaxation.py \\
        --models 'POD_energy_POD_index*' --temperature 0.1 --twist-angle 9.43 --n-samples 10

    mpirun -np 32 python uncertainty_quantification/analysis/propagation/run_uq_propagation_relaxation.py \\
        --models POD_energy_POD_index_27_b17b22afb666496b --twist-angle 1.08

    # classical potentials, with and without the fixed hBN substrate
    python uncertainty_quantification/analysis/propagation/run_uq_propagation_relaxation.py \\
        --models REBO+DRIP REBO+DRIP+LJ_continuum POD+LJ_continuum_POD_index_15_8bb97b2162397248 \\
        --temperature 1 --twist-angle 1.08 --n-samples 10
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import re
import sys
from typing import Any, Optional, Tuple

import numpy as np

from blg_model_builder.analysis.ensemble_io import (
    DEFAULT_CALIBRATION_METRICS_DIR,
    expand_model_patterns,
    load_ensemble_pickle,
    load_metrics_npz,
    metrics_npz_path,
    resolve_ensemble_pickle,
)
from blg_model_builder.analysis.model_runtime import (
    DEFAULT_ENSEMBLE_SHUFFLE_SEED,
    apply_uq_parameters,
    build_uq_calculator,
    is_uq_energy_model,
    prepare_structure_for_model,
    shuffle_ensemble,
)
from blg_model_builder.cli.hyperparams import add_hyperparam_args
from blg_model_builder.cli.model_names import (
    add_energy_models_arg,
    collect_workflow_hyperparams,
)
from blg_model_builder.data.strain_data import LAT_CON
from blg_model_builder.fitting.pod_selection import pod_energy_ensemble_names_from_csv

DEFAULT_N_SAMPLES = 500
DEFAULT_TWIST_ANGLE = 9.43
DEFAULT_LAT_CON = LAT_CON
DEFAULT_INITIAL_SEP = 3.35
DEFAULT_OUTPUT_DIR = "trajectories/relaxation"
DEFAULT_PROPAGATION_DIR = os.path.join("ensembles", "propagation")

# Acceptance criteria for pre-screened propagation subsets.
PROPAGATION_SEP_MIN_A = 3.0
PROPAGATION_SEP_MAX_A = 4.0
PROPAGATION_FMAX_MAX = 1e-4  # eV/Å; matches DEFAULT_RELAX_FTOL below

# TBLG relaxation defaults (LAMMPS minimize / ASE LBFGS).
DEFAULT_RELAX_ETOL = 0
DEFAULT_RELAX_FTOL = 1e-4
DEFAULT_RELAX_MAXITER = 20_000
DEFAULT_RELAX_MAXEVAL = 20_000
DEFAULT_RELAX_BACKEND = "lammps"
DEFAULT_RELAX_MIN_STYLE = "cg"

# Interval (ASE optimizer steps) between overwriting the sample ``.traj`` file.
ASE_RELAX_TRAJ_CHECKPOINT_INTERVAL = 1000


# ---------------------------------------------------------------------------
# Parallel sample assignment
# ---------------------------------------------------------------------------


def _mpi_state() -> tuple[Any, int, int]:
    """Return ``(comm_or_None, rank, size)`` for parallel sample assignment.

    Preference order:

    1. ``mpi4py`` world with ``size > 1`` (``mpirun`` / PMI-aware ``srun``).
    2. ``SLURM_PROCID`` / ``SLURM_NTASKS`` when ``srun`` launches independent
       Python processes that do not share an MPI world (otherwise every task
       would see ``rank=0, size=1`` and redo all samples).
    3. Serial ``(None, 0, 1)``.
    """
    try:
        from mpi4py import MPI  # noqa: PLC0415

        comm = MPI.COMM_WORLD
        if comm.Get_size() > 1:
            return comm, int(comm.Get_rank()), int(comm.Get_size())
    except Exception:
        pass

    ntasks = os.environ.get("SLURM_NTASKS") or os.environ.get("SLURM_NPROCS")
    procid = os.environ.get("SLURM_PROCID")
    if ntasks is not None and procid is not None:
        size, rank = int(ntasks), int(procid)
        if size > 1:
            if not (0 <= rank < size):
                raise RuntimeError(
                    f"Invalid Slurm task id: SLURM_PROCID={rank}, SLURM_NTASKS={size}"
                )
            return None, rank, size

    return None, 0, 1


def _partition_index_list(indices: list[int], rank: int, size: int) -> list[int]:
    """Round-robin share of ``indices`` for ``rank`` out of ``size`` tasks."""
    if size < 1:
        raise ValueError(f"parallel size must be >= 1, got {size}")
    if not (0 <= rank < size):
        raise ValueError(f"rank must satisfy 0 <= rank < size, got rank={rank}, size={size}")
    return list(indices[rank::size])


def _rank_print(rank: int, size: int, msg: str) -> None:
    """Print ``msg``, prefixed with the rank when running in parallel."""
    print(f"[rank {rank}] {msg}" if size > 1 else msg, flush=True)


# ---------------------------------------------------------------------------
# Model selection
# ---------------------------------------------------------------------------


def _pattern_has_pod_wildcard(pattern: str) -> bool:
    return "POD_energy" in pattern and any(ch in pattern for ch in "*?[]")


def expand_models_for_relaxation(model_patterns: list[str], ensemble_dir: str) -> list[str]:
    """
    Expand ``--models`` patterns into ensemble folder names.

    POD wildcard patterns (e.g. ``POD_energy_POD_index*``) resolve from the
    passing rows of the hyperparameter-search CSV that have a fit cache and an
    ensemble folder; other patterns are globbed under ``ensemble_dir``.
    """
    pod_wildcards = [p for p in model_patterns if _pattern_has_pod_wildcard(p)]
    other_patterns = [p for p in model_patterns if p not in pod_wildcards]

    models: list[str] = []
    if other_patterns:
        models.extend(expand_model_patterns(other_patterns, ensemble_dir))
    if pod_wildcards:
        models.extend(
            name
            for name in pod_energy_ensemble_names_from_csv(ensemble_dir=ensemble_dir)
            if any(fnmatch.fnmatch(name, pattern) for pattern in pod_wildcards)
        )
    return list(dict.fromkeys(models))


def select_pod_model_lowest_nll(
    ensemble_dir: str,
    calibration_metrics_dir: str,
    *,
    calibration_technique: str = "mcmc",
    calibration_target: str = "energy",
) -> str:
    """Passing hyperparameter-search POD model with the lowest calibration NLL."""
    candidates = pod_energy_ensemble_names_from_csv(ensemble_dir=ensemble_dir)
    if not candidates:
        raise ValueError(
            "No POD_energy ensemble folders found for passing rows in "
            f"pod_hyperparam_search.csv with associated fit caches under {ensemble_dir!r}."
        )
    best_name: Optional[str] = None
    best_nll = float("inf")
    for model_name in candidates:
        path = metrics_npz_path(
            calibration_metrics_dir, model_name, calibration_technique, calibration_target,
        )
        if not os.path.isfile(path):
            continue
        nll_arr = np.asarray(load_metrics_npz(path)["nll"], dtype=float)
        nll_min = float(np.nanmin(nll_arr)) if nll_arr.size else float("nan")
        if np.isfinite(nll_min) and nll_min < best_nll:
            best_nll = nll_min
            best_name = model_name
    if best_name is None:
        raise ValueError(
            "No passing POD model from pod_hyperparam_search.csv has a finite "
            f"calibration NLL under {calibration_metrics_dir!r}."
        )
    print(
        f"Auto-selected POD model {best_name!r} (lowest NLL = {best_nll:.6g} "
        f"among {len(candidates)} passing CSV models)",
        flush=True,
    )
    return best_name


# ---------------------------------------------------------------------------
# TBLG geometry (flatgraphene)
# ---------------------------------------------------------------------------


def _ensure_mol_id_from_z(atoms) -> None:
    """Assign ``mol-id`` ∈ {1, 2} (bottom, top layer) by z-coordinate if not already set."""
    if atoms.has("mol-id"):
        return
    z = atoms.positions[:, 2]
    mol = np.where(z < float(np.median(z)), np.int8(1), np.int8(2))
    if float(np.mean(z[mol == 1])) > float(np.mean(z[mol == 2])):
        mol = np.where(mol == 1, np.int8(2), np.int8(1))
    atoms.set_array("mol-id", mol)


def _remove_atoms_outside_cell(atoms_object) -> None:
    """Delete atoms whose Cartesian positions move under ``Atoms.wrap()``.

    Replaces ``flatgraphene.twist.remove_atoms_outside_cell``: some
    ``flatgraphene`` versions leave duplicate periodic images in the
    supercell (inflating the atom count ~3×).
    """
    original_positions = atoms_object.get_positions()
    temp = atoms_object.copy()
    temp.wrap()
    wrapped_positions = temp.get_positions()
    out_of_bounds = [
        i
        for i in range(original_positions.shape[0])
        if not np.allclose(original_positions[i], wrapped_positions[i])
    ]
    if out_of_bounds:
        del atoms_object[out_of_bounds]


def build_tblg_atoms(
    theta_deg: float,
    *,
    lat_con: float = DEFAULT_LAT_CON,
    sep: float = DEFAULT_INITIAL_SEP,
    h_vac: float = 20.0,
):
    """Build a commensurate TBLG supercell with ``flatgraphene`` (``mol-id`` set per layer)."""
    try:
        import flatgraphene as fg
    except ImportError as exc:
        raise ImportError(
            "flatgraphene is required for TBLG structure generation. "
            "Install it in the active environment."
        ) from exc

    fg.twist.remove_atoms_outside_cell = _remove_atoms_outside_cell
    p, q, _ = fg.twist.find_p_q(float(theta_deg), a_tol=0.01)
    atoms = fg.twist.make_graphene(
        cell_type="hex",
        n_layer=2,
        p=p,
        q=q,
        lat_con=float(lat_con),
        sym=["C", "C"],
        mass=[12.01, 12.01],
        sep=float(sep),
        h_vac=float(h_vac),
    )
    _ensure_mol_id_from_z(atoms)
    return atoms


def layer_separation_metrics(atoms) -> Tuple[float, float]:
    """``(max_sep, min_sep)`` = ``2·max|z − ⟨z⟩|``, ``2·min|z − ⟨z⟩|`` in Å."""
    z = np.asarray(atoms.get_positions(wrap=False), dtype=float)[:, 2]
    dz = np.abs(z - float(np.mean(z)))
    return 2.0 * float(np.max(dz)), 2.0 * float(np.min(dz))


def _max_force(atoms) -> float:
    f = np.asarray(atoms.get_forces(), dtype=float)
    return float(np.max(np.linalg.norm(f, axis=1)))


# ---------------------------------------------------------------------------
# Trajectory files
# ---------------------------------------------------------------------------


def _safe_filename_part(s: str) -> str:
    return re.sub(r"[^\w.\-+]+", "_", str(s))


def relaxation_output_dir(
    output_dir: str,
    model_name: str,
    temperature_label: str,
    twist_angle: float,
) -> str:
    """Directory that holds the trajectories of one (model, T, twist) job."""
    return os.path.join(
        output_dir,
        _safe_filename_part(model_name),
        f"T{_safe_filename_part(temperature_label)}",
        f"theta{float(twist_angle):g}deg",
    )


def _trajectory_paths(
    output_dir: str,
    model_name: str,
    temperature_label: str,
    twist_angle: float,
    sample_index: int,
) -> Tuple[str, str]:
    """``(ok_path, fail_path)`` of the trajectory for one sample in ``output_dir``."""
    base = os.path.join(
        output_dir,
        f"{_safe_filename_part(model_name)}"
        f"_T{_safe_filename_part(temperature_label)}"
        f"_theta{twist_angle:g}deg"
        f"_sample{sample_index:04d}",
    )
    return f"{base}.traj", f"{base}_FAIL.traj"


def _existing_relaxation_trajectory(traj_path: str, fail_traj_path: str) -> Optional[str]:
    """Return the path to an existing OK or FAIL trajectory, or ``None``."""
    for path in (traj_path, fail_traj_path):
        if os.path.isfile(path):
            return path
    return None


def _final_fmax_from_traj(traj_path: str) -> Optional[float]:
    """Max per-atom force on the last frame, or ``None`` if unavailable."""
    try:
        from ase.io import read  # noqa: PLC0415

        atoms = read(str(traj_path), index=-1)
    except Exception:
        return None
    try:
        forces = np.asarray(atoms.get_forces(), dtype=float)
    except Exception:
        forces = atoms.arrays.get("forces")
        if forces is None:
            return None
        forces = np.asarray(forces, dtype=float)
    if forces.shape != (len(atoms), 3) or not np.all(np.isfinite(forces)):
        return None
    return float(np.max(np.linalg.norm(forces, axis=1)))


def trajectory_meets_relax_ftol(traj_path: str, ftol: float = DEFAULT_RELAX_FTOL) -> bool:
    """True if the last frame has forces and ``max_i ||F_i|| ≤ ftol``."""
    fmax = _final_fmax_from_traj(traj_path)
    return fmax is not None and float(fmax) <= float(ftol)


def pending_relaxation_sample_indices(
    output_dir: str,
    model_name: str,
    temperature_label: str,
    twist_angle: float,
    n_samples: int,
    *,
    ftol: float = DEFAULT_RELAX_FTOL,
) -> list[int]:
    """
    Sample indices in ``0 .. n_samples-1`` that still need a relaxation.

    An index is done only when an OK or FAIL trajectory exists and its final
    frame meets ``ftol``.  Trajectories above ``ftol`` (or without forces) are
    pending so that relaxation can resume from their last frame.
    """
    out_dir = relaxation_output_dir(output_dir, model_name, temperature_label, twist_angle)
    pending: list[int] = []
    for sample_index in range(int(n_samples)):
        existing = _existing_relaxation_trajectory(
            *_trajectory_paths(out_dir, model_name, temperature_label, twist_angle, sample_index)
        )
        if existing is None or not trajectory_meets_relax_ftol(existing, ftol=ftol):
            pending.append(sample_index)
    return pending


def _local_energies_via_lammps(calc, atoms) -> Optional[np.ndarray]:
    """Per-atom energies (eV) from a live LAMMPS instance via ``pe/atom``, if possible."""
    lmp = getattr(calc, "_lmp", None)
    if lmp is None:
        return None
    n_atoms = len(atoms)
    compute_id = "peatom_uq_relax"
    try:
        try:
            lmp.command(f"uncompute {compute_id}")
        except Exception:
            pass
        lmp.command(f"compute {compute_id} all pe/atom")
        lmp.command("run 0")
        if hasattr(lmp, "numpy") and hasattr(lmp.numpy, "extract_compute"):
            # Copy: the extracted array is a view into LAMMPS-owned memory.
            pe = np.array(lmp.numpy.extract_compute(compute_id, 1, 1), dtype=float).ravel()
        else:
            try:
                from lammps import LMP_STYLE_ATOM, LMP_TYPE_VECTOR
            except ImportError:
                LMP_STYLE_ATOM, LMP_TYPE_VECTOR = 1, 1
            ptr = lmp.extract_compute(compute_id, LMP_STYLE_ATOM, LMP_TYPE_VECTOR)
            pe = np.asarray([float(ptr[i]) for i in range(n_atoms)], dtype=float)
        if pe.size != n_atoms or not np.all(np.isfinite(pe)):
            return None
        return pe
    except Exception:
        return None
    finally:
        try:
            lmp.command(f"uncompute {compute_id}")
        except Exception:
            pass


def _evaluate_energy_forces_local(
    atoms,
) -> tuple[Optional[float], Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Evaluate total energy, forces, and local (per-atom) energies on ``atoms``.

    Returns ``(energy, forces, local_energies)``; any entry may be ``None`` if
    unavailable.  Local energies prefer ``Atoms.get_potential_energies()``, then
    LAMMPS ``compute pe/atom`` when the calculator holds a live LAMMPS instance.
    """
    if atoms.calc is None:
        return None, None, None

    try:
        energy: Optional[float] = float(atoms.get_potential_energy())
    except Exception:
        energy = None
    try:
        forces: Optional[np.ndarray] = np.asarray(atoms.get_forces(), dtype=float)
        if forces.shape != (len(atoms), 3) or not np.all(np.isfinite(forces)):
            forces = None
    except Exception:
        forces = None
    try:
        local: Optional[np.ndarray] = np.asarray(atoms.get_potential_energies(), dtype=float).ravel()
        if local.shape != (len(atoms),) or not np.all(np.isfinite(local)):
            local = None
    except Exception:
        local = None
    if local is None:
        local = _local_energies_via_lammps(atoms.calc, atoms)
    return energy, forces, local


def _attach_singlepoint_results(
    atoms,
    *,
    energy: Optional[float],
    forces: Optional[np.ndarray],
    local_energies: Optional[np.ndarray] = None,
) -> None:
    """Attach a SinglePointCalculator so traj I/O keeps energy / forces / local E."""
    from ase.calculators.singlepoint import SinglePointCalculator

    kwargs: dict = {}
    if energy is not None and np.isfinite(energy):
        kwargs["energy"] = float(energy)
        atoms.info["energy"] = float(energy)
        atoms.info["total_energy"] = float(energy)
    if forces is not None:
        kwargs["forces"] = np.asarray(forces, dtype=float)
    if local_energies is not None:
        loc = np.asarray(local_energies, dtype=float).ravel()
        if loc.shape == (len(atoms),) and np.all(np.isfinite(loc)):
            kwargs["energies"] = loc
            atoms.set_array("local_energy", loc)
    atoms.calc = SinglePointCalculator(atoms, **kwargs) if kwargs else None


def _labelled_frame(
    atoms,
    frame: str,
    status: str,
    *,
    with_results: bool = False,
    error_message: str = "",
):
    """Calculator-free copy of ``atoms`` tagged with ``frame`` / ``relaxation_status``.

    With ``with_results`` the energy, forces and local energies of
    ``atoms.calc`` are evaluated and stored on the copy.
    """
    if with_results:
        energy, forces, local_e = _evaluate_energy_forces_local(atoms)
    out = atoms.copy()
    out.calc = None
    out.info = dict(out.info)
    out.info["frame"] = frame
    out.info["relaxation_status"] = status
    if error_message:
        out.info["relaxation_error"] = str(error_message)[:2000]
    _ensure_mol_id_from_z(out)
    if with_results:
        _attach_singlepoint_results(out, energy=energy, forces=forces, local_energies=local_e)
    return out


def _write_frames(traj_path: str, frames) -> None:
    from ase.io.trajectory import Trajectory

    with Trajectory(traj_path, mode="w") as traj:
        for frame in frames:
            traj.write(frame)


def _write_success_trajectory(traj_path: str, initial, relaxed) -> None:
    """Write the initial and relaxed frames (relaxed with energy / forces / local E)."""
    _write_frames(traj_path, [
        _labelled_frame(initial, "initial", "OK"),
        _labelled_frame(relaxed, "relaxed", "OK", with_results=True),
    ])


def _write_progress_trajectory(traj_path: str, initial, current) -> None:
    """Overwrite ``traj_path`` with the initial and current (checkpoint) frames."""
    _write_frames(traj_path, [
        _labelled_frame(initial, "initial", "IN_PROGRESS"),
        _labelled_frame(current, "checkpoint", "IN_PROGRESS", with_results=True),
    ])


def _write_fail_trajectory(traj_path: str, initial, *, failed_atoms=None, error_message: str = "") -> None:
    """Write a failed-relaxation trajectory (filename should end with ``_FAIL.traj``)."""
    frames = [_labelled_frame(initial, "initial", "FAIL", error_message=error_message)]
    if failed_atoms is not None:
        frames.append(_labelled_frame(failed_atoms, "failed", "FAIL", error_message=error_message))
    _write_frames(traj_path, frames)


# ---------------------------------------------------------------------------
# Relaxation of one ensemble draw
# ---------------------------------------------------------------------------


def relax_tblg_sample(
    atoms_template,
    calc,
    theta: np.ndarray,
    traj_path: str,
    *,
    relax_backend: str,
    etol: float,
    ftol: float,
    maxiter: int,
    maxeval: int,
    set_params_fn=None,
    fail_traj_path: Optional[str] = None,
    write_trajectory: bool = True,
    log_path: Optional[str] = None,
    dump_path: Optional[str] = None,
    full_trajectory: bool = False,
    dump_every: int = 100,
    min_style: str = DEFAULT_RELAX_MIN_STYLE,
):
    """
    Relax one ensemble draw ``theta`` starting from ``atoms_template`` and write ``traj_path``.

    On LAMMPS / optimizer failure, write ``fail_traj_path`` (default:
    ``traj_path`` with a ``_FAIL`` suffix) containing the initial frame and
    the last available structure, labelled ``relaxation_status=FAIL``, then
    re-raise with the path attached as ``exc.fail_traj_path``.  Relaxations
    that stop without converging (but do not raise) are saved as successes.

    Parameters
    ----------
    relax_backend
        ``"lammps"`` (LAMMPS minimize with ``min_style``) or ``"ase"`` (ASE LBFGS).
    etol, ftol, maxiter, maxeval
        Stopping criteria; ``ftol`` is the max per-atom force (eV/Å).
    write_trajectory
        If False, skip writing ``.traj`` files (use on non-root MPI ranks
        during a multi-rank LAMMPS minimize).
    log_path
        Optional optimizer / LAMMPS log file path.
    dump_path
        Optional LAMMPS ``dump`` file path (full minimize trajectory).  Ignored
        for the ASE backend.
    full_trajectory
        Keep the full relaxation history: with ASE, LBFGS writes every step to
        ``traj_path``; with LAMMPS, the dump / log (derived from ``traj_path``
        if not given) hold the history and the initial + final frames go to
        ``<traj_path stem>_endpoints.traj``.
    dump_every
        LAMMPS dump interval (force evaluations) when ``dump_path`` is used.
    min_style
        LAMMPS ``min_style`` (``"cg"`` or ``"fire"``); ignored for ASE.
    """
    atoms = atoms_template.copy()
    apply_uq_parameters(calc, theta, set_params_fn)
    atoms.calc = calc
    _ensure_mol_id_from_z(atoms)

    initial = atoms.copy()
    initial.calc = calc

    root_no_ext, ext = os.path.splitext(traj_path)
    fail_path = fail_traj_path or f"{root_no_ext}_FAIL{ext}"
    backend = str(relax_backend).strip().lower()
    if full_trajectory:
        if log_path is None:
            log_path = f"{root_no_ext}.log"
        if backend == "lammps" and dump_path is None:
            dump_path = f"{root_no_ext}.dump"

    try:
        if backend == "lammps":
            relaxed = calc.relax_structure(
                atoms,
                relax_backend="lammps",
                etol=etol,
                ftol=ftol,
                maxiter=maxiter,
                maxeval=maxeval,
                dump_path=dump_path,
                log_path=log_path,
                dump_every=dump_every,
                min_style=min_style,
            )
            relaxed.calc = calc
            _ensure_mol_id_from_z(relaxed)
            if write_trajectory:
                summary_path = f"{root_no_ext}_endpoints.traj" if full_trajectory else traj_path
                _write_success_trajectory(summary_path, initial, relaxed)
            return relaxed

        if backend == "ase":
            from ase.optimize import LBFGS
            from blg_model_builder.models.potentials import _ASE_FIRE_MAXSTEP

            # A small maxstep keeps POD TBLG relaxations stable.
            dyn_kw: dict = {
                "logfile": log_path if (write_trajectory and log_path) else None,
                "maxstep": _ASE_FIRE_MAXSTEP,
            }
            if write_trajectory and full_trajectory:
                dyn_kw["trajectory"] = traj_path
            dyn = LBFGS(atoms, **dyn_kw)
            if write_trajectory and not full_trajectory:
                # Periodic checkpoint so long runs can resume; replaced by the final write.
                dyn.attach(
                    lambda: _write_progress_trajectory(traj_path, initial, atoms),
                    interval=int(ASE_RELAX_TRAJ_CHECKPOINT_INTERVAL),
                )
            dyn.run(fmax=ftol, steps=maxiter)
            atoms.calc = calc
            _ensure_mol_id_from_z(atoms)
            if write_trajectory and not full_trajectory:
                _write_success_trajectory(traj_path, initial, atoms)
            return atoms

        raise ValueError(f"Unknown relax_backend {relax_backend!r}; use 'lammps' or 'ase'.")
    except Exception as exc:
        if write_trajectory:
            try:
                failed_atoms = atoms.copy()
                failed_atoms.calc = None
            except Exception:
                failed_atoms = None
            _write_fail_trajectory(
                fail_path,
                initial,
                failed_atoms=failed_atoms,
                error_message=f"{type(exc).__name__}: {exc}",
            )
        setattr(exc, "fail_traj_path", fail_path)
        raise


# ---------------------------------------------------------------------------
# Pre-screened propagation ensemble subsets
# ---------------------------------------------------------------------------


def propagation_subset_path(
    propagation_dir: str,
    model_name: str,
    temperature_label: str,
    twist_angle: float,
) -> str:
    """Path for a TBLG-relaxation-validated parameter subset ``.npz``."""
    base = (
        f"{_safe_filename_part(model_name)}"
        f"_T{_safe_filename_part(temperature_label)}"
        f"_theta{float(twist_angle):g}deg"
        f"_relaxation_subset"
    )
    return os.path.join(propagation_dir, f"{base}.npz")


def passes_propagation_criteria(
    atoms,
    *,
    sep_lo: float = PROPAGATION_SEP_MIN_A,
    sep_hi: float = PROPAGATION_SEP_MAX_A,
    fmax_max: float = PROPAGATION_FMAX_MAX,
) -> Tuple[bool, float, float, float]:
    """
    Return ``(ok, max_sep, min_sep, fmax)`` for a relaxed structure.

    Requires ``sep_lo ≤ min_sep ≤ max_sep ≤ sep_hi`` and ``fmax < fmax_max``.
    """
    max_sep, min_sep = layer_separation_metrics(atoms)
    fmax = _max_force(atoms)
    ok = (
        np.isfinite(max_sep)
        and np.isfinite(min_sep)
        and np.isfinite(fmax)
        and sep_lo <= min_sep <= sep_hi
        and sep_lo <= max_sep <= sep_hi
        and fmax < fmax_max
    )
    return bool(ok), float(max_sep), float(min_sep), float(fmax)


def save_propagation_subset(
    path: str,
    *,
    params: np.ndarray,
    source_indices: np.ndarray,
    model_name: str,
    temperature: float,
    twist_angle: float,
    max_sep: np.ndarray,
    min_sep: np.ndarray,
    fmax: np.ndarray,
    seed: int,
    source_ensemble_pkl: str,
) -> None:
    """Write an accepted parameter subset together with its screening metadata."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    np.savez_compressed(
        path,
        params=np.asarray(params, dtype=float),
        source_indices=np.asarray(source_indices, dtype=np.int64),
        max_sep=np.asarray(max_sep, dtype=float),
        min_sep=np.asarray(min_sep, dtype=float),
        fmax=np.asarray(fmax, dtype=float),
        model_name=np.asarray(model_name),
        temperature=np.asarray(float(temperature)),
        twist_angle=np.asarray(float(twist_angle)),
        seed=np.asarray(int(seed)),
        source_ensemble_pkl=np.asarray(source_ensemble_pkl),
        sep_lo=np.asarray(PROPAGATION_SEP_MIN_A),
        sep_hi=np.asarray(PROPAGATION_SEP_MAX_A),
        fmax_max=np.asarray(PROPAGATION_FMAX_MAX),
        relax_backend=np.asarray(DEFAULT_RELAX_BACKEND),
        relax_etol=np.asarray(DEFAULT_RELAX_ETOL),
        relax_ftol=np.asarray(DEFAULT_RELAX_FTOL),
        relax_maxiter=np.asarray(DEFAULT_RELAX_MAXITER),
        relax_maxeval=np.asarray(DEFAULT_RELAX_MAXEVAL),
    )


def load_propagation_subset(path: str) -> np.ndarray:
    """Load a screened parameter array shaped ``(n_samples, n_params)``."""
    with np.load(path, allow_pickle=True) as z:
        return np.asarray(z["params"], dtype=float)


_PARTIAL_LIST_KEYS = ("params", "source_indices", "max_sep", "min_sep", "fmax")
_PARTIAL_COUNT_KEYS = ("n_tried", "n_fail", "n_reject")


def _save_propagation_partial(path: str, state: dict) -> None:
    """Checkpoint accepted propagation samples so long screening runs can resume."""
    if not state["params"]:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    np.savez_compressed(
        path,
        params=np.vstack(state["params"]),
        source_indices=np.asarray(state["source_indices"], dtype=np.int64),
        max_sep=np.asarray(state["max_sep"], dtype=float),
        min_sep=np.asarray(state["min_sep"], dtype=float),
        fmax=np.asarray(state["fmax"], dtype=float),
        **{key: np.asarray(int(state[key])) for key in _PARTIAL_COUNT_KEYS},
    )


def _load_propagation_partial(path: str) -> dict:
    """Screening state from a checkpoint, or an empty state when none exists."""
    state: dict = {key: [] for key in _PARTIAL_LIST_KEYS}
    state.update({key: 0 for key in _PARTIAL_COUNT_KEYS})
    if not os.path.isfile(path):
        return state
    with np.load(path, allow_pickle=True) as z:
        state["params"] = [np.asarray(row, dtype=float).ravel() for row in z["params"]]
        state["source_indices"] = [int(x) for x in np.asarray(z["source_indices"]).ravel()]
        for key in ("max_sep", "min_sep", "fmax"):
            state[key] = [float(x) for x in np.asarray(z[key]).ravel()]
        for key in _PARTIAL_COUNT_KEYS:
            if key in z.files:
                state[key] = int(np.asarray(z[key]).item())
    print(
        f"  Resuming from {path}: accepted={len(state['params'])}, "
        f"tried={state['n_tried']}, fail={state['n_fail']}, reject={state['n_reject']}",
        flush=True,
    )
    return state


def _remove_files(*paths: str) -> None:
    for path in paths:
        if os.path.isfile(path):
            try:
                os.remove(path)
            except OSError:
                pass


def build_propagation_subset(
    *,
    model_name: str,
    atoms_template,
    ensemble: np.ndarray,
    temperature: float,
    twist_angle: float,
    n_samples: int,
    seed: int,
    source_ensemble_pkl: str,
    out_path: str,
    calc,
    set_params_fn=None,
    relax_backend: str = DEFAULT_RELAX_BACKEND,
    etol: float = DEFAULT_RELAX_ETOL,
    ftol: float = DEFAULT_RELAX_FTOL,
    maxiter: int = DEFAULT_RELAX_MAXITER,
    maxeval: int = DEFAULT_RELAX_MAXEVAL,
    min_style: str = DEFAULT_RELAX_MIN_STYLE,
) -> str:
    """
    Screen shuffled ensemble draws until ``n_samples`` pass the separation /
    force criteria; write ``out_path`` and return it.

    Uses the same :func:`relax_tblg_sample` settings as production relaxations.
    Progress is checkpointed to ``<out_path>.partial.npz``.
    """
    ensemble_shuffled = shuffle_ensemble(ensemble, seed)
    partial_path = f"{out_path}.partial.npz"
    state = _load_propagation_partial(partial_path)
    tmp_dir = os.path.join(os.path.dirname(os.path.abspath(out_path)) or ".", "_tmp_screen")
    os.makedirs(tmp_dir, exist_ok=True)

    print(
        f"  Screening for {n_samples} propagation samples "
        f"(sep ∈ [{PROPAGATION_SEP_MIN_A:g}, {PROPAGATION_SEP_MAX_A:g}] Å, "
        f"fmax < {PROPAGATION_FMAX_MAX:g} eV/Å)\n"
        f"  Relax settings: backend={relax_backend} min_style={min_style} "
        f"etol={etol:g} ftol={ftol:g} maxiter={maxiter} maxeval={maxeval}",
        flush=True,
    )

    for src_i in range(state["n_tried"], ensemble_shuffled.shape[0]):
        if len(state["params"]) >= n_samples:
            break
        theta = ensemble_shuffled[src_i]
        state["n_tried"] += 1
        traj_path = os.path.join(tmp_dir, f"screen_{state['n_tried']:06d}.traj")
        fail_path = os.path.join(tmp_dir, f"screen_{state['n_tried']:06d}_FAIL.traj")
        print(
            f"  try {state['n_tried']} (accepted {len(state['params'])}/{n_samples}) …",
            flush=True,
        )
        try:
            relaxed = relax_tblg_sample(
                atoms_template,
                calc,
                theta,
                traj_path,
                relax_backend=relax_backend,
                etol=etol,
                ftol=ftol,
                maxiter=maxiter,
                maxeval=maxeval,
                set_params_fn=set_params_fn,
                fail_traj_path=fail_path,
                min_style=min_style,
            )
        except Exception as exc:
            state["n_fail"] += 1
            print(f"    reject FAIL ({type(exc).__name__}: {exc})", flush=True)
            _remove_files(traj_path, fail_path)
            continue

        ok, max_sep, min_sep, fmax = passes_propagation_criteria(relaxed)
        _remove_files(traj_path, fail_path)
        if not ok:
            state["n_reject"] += 1
            print(
                f"    reject criteria min_sep={min_sep:.4f} max_sep={max_sep:.4f} "
                f"fmax={fmax:.3e}",
                flush=True,
            )
            continue

        state["params"].append(np.asarray(theta, dtype=float).ravel().copy())
        state["source_indices"].append(int(src_i))
        state["max_sep"].append(max_sep)
        state["min_sep"].append(min_sep)
        state["fmax"].append(fmax)
        _save_propagation_partial(partial_path, state)
        print(
            f"    ACCEPT #{len(state['params'])} "
            f"min_sep={min_sep:.4f} max_sep={max_sep:.4f} fmax={fmax:.3e}",
            flush=True,
        )

    counts = (
        f"tried={state['n_tried']}, fail={state['n_fail']}, reject={state['n_reject']}"
    )
    if len(state["params"]) < n_samples:
        raise RuntimeError(
            f"Only found {len(state['params'])}/{n_samples} accepted samples ({counts})."
        )

    save_propagation_subset(
        out_path,
        params=np.vstack(state["params"]),
        source_indices=np.asarray(state["source_indices"], dtype=np.int64),
        model_name=model_name,
        temperature=temperature,
        twist_angle=twist_angle,
        max_sep=np.asarray(state["max_sep"], dtype=float),
        min_sep=np.asarray(state["min_sep"], dtype=float),
        fmax=np.asarray(state["fmax"], dtype=float),
        seed=seed,
        source_ensemble_pkl=source_ensemble_pkl,
    )
    print(f"  Wrote {out_path}  ({len(state['params'])} samples; {counts})", flush=True)
    try:
        os.rmdir(tmp_dir)
    except OSError:
        pass
    _remove_files(partial_path)
    return out_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="TBLG relaxation UQ propagation from POD_energy MCMC ensembles.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    add_energy_models_arg(p, required=False)
    p.add_argument("--ensemble-dir", default="ensembles")
    p.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="MCMC temperature weight T for ensemble pickle (nearest match). "
        "Default: T that minimizes miscalibration_area in --calibration-metrics-dir.",
    )
    p.add_argument(
        "--calibration-metrics-dir",
        default=DEFAULT_CALIBRATION_METRICS_DIR,
        help="Directory with calibration_*.npz from plot_calibration_metrics.py --calculate.",
    )
    p.add_argument(
        "--calibration-target",
        default="energy",
        help="Target key in calibration npz (default: energy).",
    )
    p.add_argument(
        "--n-samples",
        type=int,
        default=DEFAULT_N_SAMPLES,
        help="Target number of unique ensemble samples to relax "
        "(successful and FAIL both count). Under mpirun/srun, pending sample "
        "indices (those without an existing OK/FAIL trajectory when "
        "--skip-existing) are partitioned round-robin across tasks.",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_ENSEMBLE_SHUFFLE_SEED,
        help="RNG seed for ensemble shuffle (must match run_uq_propagation_elasticity.py).",
    )
    p.add_argument(
        "--twist-angle",
        "--theta",
        type=float,
        default=DEFAULT_TWIST_ANGLE,
        dest="twist_angle",
        help="Twist angle in degrees (flatgraphene commensurate cell). "
        "``--theta`` is an alias.",
    )
    p.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for relaxation trajectory files.",
    )
    p.add_argument("--lat-con", type=float, default=DEFAULT_LAT_CON)
    p.add_argument("--initial-sep", type=float, default=DEFAULT_INITIAL_SEP)
    p.add_argument(
        "--relax-backend",
        choices=("lammps", "ase"),
        default=DEFAULT_RELAX_BACKEND,
        help="Geometry optimizer backend (default: lammps). "
        "lammps: LAMMPS minimize (see --relax-min-style); "
        "ase: ASE LBFGS with small maxstep.",
    )
    p.add_argument(
        "--relax-min-style",
        choices=("cg", "fire"),
        default=DEFAULT_RELAX_MIN_STYLE,
        help=(
            "LAMMPS min_style when --relax-backend lammps "
            f"(default: {DEFAULT_RELAX_MIN_STYLE}). Ignored for ASE."
        ),
    )
    p.add_argument("--relax-etol", type=float, default=DEFAULT_RELAX_ETOL)
    p.add_argument("--relax-ftol", type=float, default=DEFAULT_RELAX_FTOL)
    p.add_argument("--relax-maxiter", type=int, default=DEFAULT_RELAX_MAXITER)
    p.add_argument("--relax-maxeval", type=int, default=DEFAULT_RELAX_MAXEVAL)
    p.add_argument(
        "--propagation-dir",
        default=DEFAULT_PROPAGATION_DIR,
        help="Directory for pre-screened relaxation parameter subsets "
        "(default: ensembles/propagation).",
    )
    p.add_argument(
        "--build-propagation-subset",
        action="store_true",
        help="Screen the shuffled ensemble with this script's relax settings "
        "until --n-samples pass sep∈[3,4] Å and fmax<1e-4 eV/Å; write the "
        "subset under --propagation-dir and exit (rank 0 only under MPI).",
    )
    p.add_argument(
        "--ignore-propagation-subset",
        action="store_true",
        help="Do not load a pre-screened subset even if one exists.",
    )
    p.add_argument(
        "--skip-existing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Before assigning work, drop sample indices whose OK/FAIL "
        "trajectory already exists under --output-dir AND meets --relax-ftol "
        "(default: true).  Existing trajectories above ftol (or without "
        "forces) stay pending and are resumed from their last frame. "
        "Use --no-skip-existing to assign/rerun all 0..n_samples-1 from the "
        "pristine TBLG template.",
    )
    add_hyperparam_args(p)
    return p


def _select_models(args, parser: argparse.ArgumentParser) -> list[str]:
    if args.models:
        models = expand_models_for_relaxation(args.models, args.ensemble_dir)
        if not models:
            parser.error("No models matched --models patterns.")
        return models
    try:
        return [
            select_pod_model_lowest_nll(
                args.ensemble_dir,
                args.calibration_metrics_dir,
                calibration_target=args.calibration_target,
            )
        ]
    except ValueError as exc:
        parser.error(str(exc))


def _check_mpi_assignment(comm, my_indices: list[int], pending: list[int], n_target: int, is_root: bool) -> None:
    """Raise if MPI ranks disagree on the pending list (e.g. filesystem lag)."""
    from mpi4py import MPI  # noqa: PLC0415

    counts = np.zeros(n_target, dtype=np.int32)
    counts[my_indices] = 1
    totals = np.zeros(n_target, dtype=np.int32)
    comm.Allreduce(counts, totals, op=MPI.SUM)
    expected = np.zeros(n_target, dtype=np.int32)
    expected[pending] = 1
    if is_root and not np.array_equal(totals, expected):
        bad = np.where(totals != expected)[0]
        raise RuntimeError(
            f"Sample-index collision/gap across MPI ranks at indices "
            f"{bad[:20].tolist()} (totals min={totals.min()}, max={totals.max()})"
        )


def _relax_one_assigned_sample(
    args,
    *,
    model_name: str,
    t_label: str,
    out_dir: str,
    sample_index: int,
    n_target: int,
    theta: np.ndarray,
    tblg_template,
    calc_obj,
    set_params_fn,
    rank: int,
    size: int,
) -> str:
    """Relax one sample (resuming an unconverged trajectory); return ``"ok"``, ``"fail"`` or ``"skip"``."""
    traj_path, fail_traj_path = _trajectory_paths(
        out_dir, model_name, t_label, args.twist_angle, sample_index,
    )
    tag = f"sample {sample_index + 1}/{n_target}"
    atoms_start = tblg_template
    resume_from: Optional[str] = None
    # Re-check: another task may have finished this index since assignment.
    existing = (
        _existing_relaxation_trajectory(traj_path, fail_traj_path) if args.skip_existing else None
    )
    if existing is not None:
        if trajectory_meets_relax_ftol(existing, ftol=float(args.relax_ftol)):
            _rank_print(rank, size, f"{tag}: skip converged {os.path.basename(existing)}")
            return "skip"
        try:
            from ase.io import read  # noqa: PLC0415

            atoms_start = read(str(existing), index=-1).copy()
            atoms_start.calc = None
            resume_from = existing
        except Exception as exc:
            _rank_print(
                rank, size,
                f"{tag}: could not read {os.path.basename(existing)} ({exc}); "
                "restarting from pristine TBLG",
            )
            atoms_start = tblg_template

    resume_note = f" (resume {os.path.basename(resume_from)})" if resume_from else ""
    _rank_print(rank, size, f"{tag}{resume_note} …")
    try:
        relaxed = relax_tblg_sample(
            atoms_start,
            calc_obj,
            theta,
            traj_path,
            relax_backend=args.relax_backend,
            etol=args.relax_etol,
            ftol=args.relax_ftol,
            maxiter=args.relax_maxiter,
            maxeval=args.relax_maxeval,
            set_params_fn=set_params_fn,
            fail_traj_path=fail_traj_path,
            min_style=args.relax_min_style,
        )
    except Exception as exc:
        print(f"    FAIL ({type(exc).__name__}: {exc})", file=sys.stderr)
        _rank_print(rank, size, f"saved {getattr(exc, 'fail_traj_path', fail_traj_path)}")
        return "fail"

    _rank_print(rank, size, f"saved {traj_path}")
    max_sep, min_sep = layer_separation_metrics(relaxed)
    _rank_print(rank, size, f"max layer separation = {max_sep:.6f} Å  (2·max|z−⟨z⟩|)")
    _rank_print(rank, size, f"min layer separation = {min_sep:.6f} Å  (2·min|z−⟨z⟩|)")
    _rank_print(rank, size, f"max |F| = {_max_force(relaxed):.4e} eV/Å")
    return "ok"


def _propagate_model(
    args,
    model_name: str,
    tblg_template,
    cli_hyperparams: dict,
    comm,
    rank: int,
    size: int,
) -> None:
    """Relax this task's share of the pending samples of one ensemble (or build its subset)."""
    is_root = rank == 0
    pkl_path, t_used = resolve_ensemble_pickle(
        model_name,
        args.ensemble_dir,
        args.temperature,
        calibration_metrics_dir=args.calibration_metrics_dir,
        calibration_target=args.calibration_target,
    )
    t_label = f"{t_used:g}"
    if is_root:
        print(f"  Ensemble pickle: {pkl_path}  (T={t_label})", flush=True)
    ensemble = np.asarray(load_ensemble_pickle(pkl_path)["ensemble"]["energy"], dtype=float)

    # Each MPI rank owns its own LAMMPS instance (COMM_SELF).
    calc_obj, set_params_fn, load_name = build_uq_calculator(
        model_name, extra_kw=cli_hyperparams or None,
    )
    if is_root:
        print(f"  Calculator: {load_name}", flush=True)
    # ``+LJ_continuum`` models: lift the bilayer onto the fixed substrate.
    tblg_template = prepare_structure_for_model(model_name, tblg_template.copy(), calc_obj)
    calc_obj.prepare_batch([tblg_template])

    subset_path = propagation_subset_path(
        args.propagation_dir, model_name, t_label, args.twist_angle,
    )
    if args.build_propagation_subset:
        if is_root:
            build_propagation_subset(
                model_name=model_name,
                atoms_template=tblg_template,
                ensemble=ensemble,
                temperature=float(t_used),
                twist_angle=float(args.twist_angle),
                n_samples=int(args.n_samples),
                seed=int(args.seed),
                source_ensemble_pkl=pkl_path,
                out_path=subset_path,
                calc=calc_obj,
                set_params_fn=set_params_fn,
                relax_backend=args.relax_backend,
                etol=args.relax_etol,
                ftol=args.relax_ftol,
                maxiter=args.relax_maxiter,
                maxeval=args.relax_maxeval,
                min_style=args.relax_min_style,
            )
        calc_obj.close()
        return

    if not args.ignore_propagation_subset and os.path.isfile(subset_path):
        ensemble_pool = load_propagation_subset(subset_path)
        if is_root:
            print(
                f"  Using pre-screened propagation subset: {subset_path}  "
                f"({ensemble_pool.shape[0]} samples)",
                flush=True,
            )
    else:
        ensemble_pool = shuffle_ensemble(ensemble, args.seed)
        if is_root:
            print(
                f"  Shuffled ensemble (seed={args.seed}): "
                f"{ensemble_pool.shape[0]} members",
                flush=True,
            )

    # Global sample index i always maps to row i of the pool.
    n_target = min(int(args.n_samples), int(ensemble_pool.shape[0]))
    work = np.asarray(ensemble_pool[:n_target], dtype=float)
    out_dir = relaxation_output_dir(args.output_dir, model_name, t_label, args.twist_angle)
    if args.skip_existing:
        pending = pending_relaxation_sample_indices(
            args.output_dir, model_name, t_label, args.twist_angle, n_target,
            ftol=float(args.relax_ftol),
        )
        if is_root:
            print(
                f"  converged trajectories (fmax≤{args.relax_ftol:g}): "
                f"{n_target - len(pending)}/{n_target}  pending: {len(pending)}",
                flush=True,
            )
    else:
        pending = list(range(n_target))

    if not pending:
        if is_root:
            print(
                f"  Nothing to do for {model_name} at θ={args.twist_angle:g}° "
                f"(all {n_target} trajectories meet relax_ftol={args.relax_ftol:g}).",
                flush=True,
            )
        calc_obj.close()
        return

    my_indices = _partition_index_list(pending, rank, size)
    if is_root:
        print(
            f"  target {n_target} unique ensemble samples "
            f"({len(pending)} pending assigned across {size} parallel task(s))",
            flush=True,
        )
    _rank_print(
        rank, size,
        f"assigned {len(my_indices)}/{len(pending)} pending sample indices "
        f"(first={my_indices[0] if my_indices else 'none'}, "
        f"last={my_indices[-1] if my_indices else 'none'})",
    )
    if comm is not None:
        _check_mpi_assignment(comm, my_indices, pending, n_target, is_root)
        if is_root:
            os.makedirs(out_dir, exist_ok=True)
        comm.Barrier()
    else:
        os.makedirs(out_dir, exist_ok=True)

    outcomes = {"ok": 0, "fail": 0, "skip": 0}
    for sample_index in my_indices:
        outcome = _relax_one_assigned_sample(
            args,
            model_name=model_name,
            t_label=t_label,
            out_dir=out_dir,
            sample_index=sample_index,
            n_target=n_target,
            theta=work[sample_index],
            tblg_template=tblg_template,
            calc_obj=calc_obj,
            set_params_fn=set_params_fn,
            rank=rank,
            size=size,
        )
        outcomes[outcome] += 1
    calc_obj.close()

    if comm is not None:
        from mpi4py import MPI  # noqa: PLC0415

        totals = {k: int(comm.allreduce(v, op=MPI.SUM)) for k, v in outcomes.items()}
        if is_root:
            skip_part = f", {totals['skip']} skipped" if totals["skip"] else ""
            print(
                f"  Finished {model_name}: {totals['ok'] + totals['fail']}/{n_target} saved "
                f"({totals['ok']} OK, {totals['fail']} FAIL{skip_part}) "
                f"(pool size {ensemble_pool.shape[0]}, ranks={size})",
                flush=True,
            )
    else:
        # Slurm tasks without MPI cannot reduce; each reports its own slice.
        skip_part = f", {outcomes['skip']} skipped" if outcomes["skip"] else ""
        _rank_print(
            rank, size,
            f"Finished {model_name}: local {outcomes['ok'] + outcomes['fail']}/{len(my_indices)} "
            f"assigned samples saved ({outcomes['ok']} OK, {outcomes['fail']} FAIL{skip_part}); "
            f"global target {n_target} unique samples across {size} tasks",
        )


def main() -> None:
    """Relax ensemble samples; under ``mpirun -np N`` / ``srun`` samples are split by rank."""
    comm, rank, size = _mpi_state()
    is_root = rank == 0

    parser = _build_parser()
    args, unknown = parser.parse_known_args()
    cli_hyperparams = collect_workflow_hyperparams(
        args, unknown, extra_reserved=("theta", "twist_angle"),
    )
    if cli_hyperparams and is_root:
        print(f"  CLI hyperparameters: {cli_hyperparams}", flush=True)

    models = _select_models(args, parser)
    if is_root:
        print(f"Models: {models}", flush=True)
        if args.skip_existing:
            print(
                "Skip-existing: enabled (skip only OK/FAIL trajs that meet "
                f"relax_ftol={args.relax_ftol:g}; otherwise resume from last frame)",
                flush=True,
            )
        if size > 1:
            backend = "mpi4py" if comm is not None else "SLURM_PROCID"
            print(
                f"Sample-parallel: {size} tasks via {backend} "
                f"(each unique ensemble index assigned to exactly one task)",
                flush=True,
            )
        print(
            f"\nBuilding TBLG at θ={args.twist_angle:g}° "
            f"(lat_con={args.lat_con:g} Å, sep={args.initial_sep:g} Å) …",
            flush=True,
        )
    tblg_template = build_tblg_atoms(args.twist_angle, lat_con=args.lat_con, sep=args.initial_sep)
    if is_root:
        print(f"  n_atoms={len(tblg_template)}", flush=True)

    for model_name in models:
        if is_root:
            print(f"\n--- Model: {model_name} ---", flush=True)
        if not is_uq_energy_model(model_name):
            if is_root:
                print(
                    f"  Warning: unsupported model (need a POD_energy ensemble or a classical model); "
                    f"skipping {model_name!r}.",
                    file=sys.stderr,
                )
            continue
        _propagate_model(args, model_name, tblg_template, cli_hyperparams, comm, rank, size)
        if comm is not None:
            comm.Barrier()

    if is_root:
        print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
