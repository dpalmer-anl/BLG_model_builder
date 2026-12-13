import subprocess
import sys
from datetime import datetime
import glob
import os
import re

import ase.io
import numpy as np

from blg_model_builder.ensemble_io import (
    DEFAULT_CALIBRATION_METRICS_DIR,
    load_metrics_npz,
    metrics_npz_path,
    optimal_temperature_miscalibration,
    resolve_ensemble_pickle,
)
from blg_model_builder.pod_model_selection import (
    pod_energy_ensemble_names_from_csv,
    pod_row_for_index,
)

from run_uq_propagation_relaxation import (
    DEFAULT_N_SAMPLES as RELAX_DEFAULT_N_SAMPLES,
    DEFAULT_OUTPUT_DIR as RELAX_DEFAULT_OUTPUT_DIR,
    DEFAULT_RELAX_BACKEND as RELAX_DEFAULT_BACKEND,
    DEFAULT_RELAX_ETOL as RELAX_DEFAULT_ETOL,
    DEFAULT_RELAX_FTOL as RELAX_DEFAULT_FTOL,
    DEFAULT_RELAX_MAXEVAL as RELAX_DEFAULT_MAXEVAL,
    DEFAULT_RELAX_MAXITER as RELAX_DEFAULT_MAXITER,
    DEFAULT_RELAX_MIN_STYLE as RELAX_DEFAULT_MIN_STYLE,
    pending_relaxation_sample_indices,
)
from run_cv_uq_propagation_relaxation import (
    DEFAULT_ENSEMBLE_NAME as CV_RELAX_ENSEMBLE_NAME,
    DEFAULT_TEMPERATURE_LABEL as CV_RELAX_TEMPERATURE_LABEL,
)
from uq_model_runtime import (
    pod_ensemble_name_for_extep_ilp,
    pod_ensemble_name_for_lj_continuum,
)


MCMC_TASK_LIST_DIR = "mcmc_task_lists"

_RE_POD_INDEX = re.compile(r"^POD_energy_POD_index_(\d+)_", re.I)


def _pod_rcut_for_ensemble_name(model_name: str) -> float | None:
    """Return ``rcut`` (Å) from the POD search CSV for a ``POD_energy_POD_index_*`` name."""
    m = _RE_POD_INDEX.match(str(model_name))
    if m is None:
        return None
    try:
        row = pod_row_for_index(int(m.group(1)))
        return float(row["rcut"])
    except Exception:
        return None


def pod_energy_models_sorted_by_nll(
    *,
    ensemble_dir: str = "ensembles",
    calibration_metrics_dir: str = DEFAULT_CALIBRATION_METRICS_DIR,
    calibration_technique: str = "mcmc",
    calibration_target: str = "energy",
    rcut: float | None = None,
    rcut_atol: float = 1e-6,
) -> list[tuple[str, float]]:
    """Return ``(ensemble_name, min_nll)`` for POD_energy models, lowest NLL first.

    If ``rcut`` is set, only models whose search-CSV cutoff matches (Å) are kept.
    """
    candidates = pod_energy_ensemble_names_from_csv(ensemble_dir=ensemble_dir)
    ranked: list[tuple[str, float]] = []
    for model_name in candidates:
        if rcut is not None:
            model_rcut = _pod_rcut_for_ensemble_name(model_name)
            if model_rcut is None or abs(model_rcut - float(rcut)) > rcut_atol:
                continue
        path = metrics_npz_path(
            calibration_metrics_dir,
            model_name,
            calibration_technique,
            calibration_target,
        )
        if not os.path.isfile(path):
            continue
        nll_arr = np.asarray(load_metrics_npz(path)["nll"], dtype=float)
        nll_min = float(np.nanmin(nll_arr)) if nll_arr.size else float("nan")
        if np.isfinite(nll_min):
            ranked.append((model_name, nll_min))
    ranked.sort(key=lambda item: item[1])
    return ranked


def _pod_ensemble_pkl_exists(model_name: str, pod_index: int, tw: float) -> bool:
    """True if an ensemble pickle already exists for (pod_index, temperature)."""
    pattern = (
        f"ensembles/{model_name}_POD_index_{pod_index}_*/"
        f"{model_name}_POD_index_{pod_index}_*_ensemble_T_{tw}.pkl"
    )
    if glob.glob(pattern):
        return True
    if model_name == "TETB_POD":
        pattern = (
            f"ensembles/TETB_POD_*_POD_index_{pod_index}_*/"
            f"TETB_POD_*_POD_index_{pod_index}_*_ensemble_T_{tw}.pkl"
        )
        return bool(glob.glob(pattern))
    return False


def _relaxation_job_pending_count(
    model_name: str,
    twist_angle: float,
    *,
    temperature: float | None = None,
    n_samples: int = RELAX_DEFAULT_N_SAMPLES,
    output_dir: str = RELAX_DEFAULT_OUTPUT_DIR,
    ensemble_dir: str = "ensembles",
    calibration_metrics_dir: str = DEFAULT_CALIBRATION_METRICS_DIR,
    ftol: float = RELAX_DEFAULT_FTOL,
) -> tuple[int, str]:
    """
    Return ``(n_pending, temperature_label)`` for a relaxation job.

    If ``temperature`` is given, use it directly (no ensemble pickle needed).
    Otherwise resolve T like ``run_uq_propagation_relaxation.py`` (min
    miscalibration-area T, which requires ensemble pickles on disk).
    Pending = missing traj, or existing final frame above ``ftol``.
    """
    if temperature is not None:
        t_used = float(temperature)
    else:
        ensemble_model = model_name
        if str(model_name).startswith("POD+extep+ILP"):
            ensemble_model = pod_ensemble_name_for_extep_ilp(model_name)
        elif str(model_name).startswith("POD+LJ_continuum"):
            ensemble_model = pod_ensemble_name_for_lj_continuum(model_name)
        _pkl, t_used = resolve_ensemble_pickle(
            ensemble_model,
            ensemble_dir,
            temperature=None,
            calibration_metrics_dir=calibration_metrics_dir,
        )
    t_label = f"{t_used:g}"
    pending = pending_relaxation_sample_indices(
        output_dir,
        model_name,
        t_label,
        float(twist_angle),
        int(n_samples),
        ftol=float(ftol),
    )
    return len(pending), t_label


def _ensure_mcmc_calibration_metrics(
    model_name: str,
    *,
    metrics_dir: str = DEFAULT_CALIBRATION_METRICS_DIR,
    ensemble_dir: str = "ensembles",
    target: str = "energy",
) -> str:
    """Ensure MCMC calibration NPZ exists; compute via ``plot_bayes_factor`` if needed.

    Returns the metrics NPZ path.  Requires ensemble pickles under ``ensemble_dir``
    when computing from scratch (e.g. on campuscluster).
    """
    metrics_path = metrics_npz_path(metrics_dir, model_name, "mcmc", target)
    t_opt = optimal_temperature_miscalibration(
        model_name, metrics_dir, "mcmc", target,
    )
    if os.path.isfile(metrics_path) and t_opt is not None:
        return metrics_path

    reason = (
        "missing" if not os.path.isfile(metrics_path)
        else "no finite miscalibration_area"
    )
    print(
        f"[relaxation] calibration metrics {reason} for {model_name} "
        f"({metrics_path}); running plot_bayes_factor.py --calculate …",
        flush=True,
    )
    cmd = [
        sys.executable,
        os.path.join("visualizations", "plot_bayes_factor.py"),
        "--calculate",
        "--auto-discover",
        "--technique",
        "mcmc",
        "--target",
        str(target),
        "--models",
        str(model_name),
        "--metrics-dir",
        str(metrics_dir),
        "--ensemble-dir",
        str(ensemble_dir),
    ]
    print(f"[relaxation] {' '.join(cmd)}", flush=True)
    subprocess.check_call(cmd)

    if not os.path.isfile(metrics_path):
        raise FileNotFoundError(
            f"[relaxation] plot_bayes_factor.py --calculate finished but "
            f"{metrics_path!r} was not written (check ensembles for "
            f"{model_name!r} under {ensemble_dir!r})."
        )
    t_opt = optimal_temperature_miscalibration(
        model_name, metrics_dir, "mcmc", target,
    )
    if t_opt is None:
        raise RuntimeError(
            f"[relaxation] {metrics_path!r} exists but has no finite "
            f"miscalibration_area grid for {model_name!r}."
        )
    return metrics_path


def collect_pod_mcmc_tasks(
    model_name: str,
    pod_index_array,
    t_weight_array,
    *,
    n_steps: int | None = None,
    burnin: int | None = None,
    skip_existing: bool = True,
) -> list[str]:
    """Build run_MCMC.py shell commands for every (pod_index, temperature) pair."""
    tasks = []
    for pod_index in pod_index_array:
        for tw in t_weight_array:
            if skip_existing and _pod_ensemble_pkl_exists(model_name, pod_index, tw):
                continue
            cmd = (
                f"python run_MCMC.py -m {model_name} "
                f"--POD-index {int(pod_index)} -B {tw}"
            )
            if n_steps is not None:
                cmd += f" --n-steps {int(n_steps)}"
            if burnin is not None:
                cmd += f" --burnin {int(burnin)}"
            tasks.append(cmd)
    return tasks


def partition_tasks_into_jobs(tasks: list[str], njobs: int) -> list[list[str]]:
    """Split *tasks* into at most *njobs* contiguous chunks (drop empty chunks)."""
    if not tasks:
        return []
    njobs = min(max(1, njobs), len(tasks))
    base, extra = divmod(len(tasks), njobs)
    chunks: list[list[str]] = []
    start = 0
    for job_i in range(njobs):
        size = base + (1 if job_i < extra else 0)
        if size <= 0:
            continue
        chunks.append(tasks[start : start + size])
        start += size
    return chunks


def write_mcmc_task_file(
    job_index: int,
    tasks: list[str],
    *,
    prefix: str = "pod_mcmc",
) -> str:
    """Write one command per line; return the task-file path."""
    os.makedirs(MCMC_TASK_LIST_DIR, exist_ok=True)
    path = os.path.join(MCMC_TASK_LIST_DIR, f"{prefix}_job_{job_index:03d}.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(tasks))
        fh.write("\n")
    return path


def _acsf_ensemble_pkl_exists(model_name: str, M: int, W: int, tw: float) -> bool:
    """True if an ACSF ensemble pickle already exists for (M, W, temperature)."""
    ensemble_name = f"{model_name}_M_{int(M)}_W_{int(W)}"
    pattern = (
        f"ensembles/{ensemble_name}/"
        f"{ensemble_name}_ensemble_T_{tw}.pkl"
    )
    return bool(glob.glob(pattern))


def _acsf_split_seed_ensemble_pkl_exists(
    model_name: str,
    M: int,
    W: int,
    tw: float,
    seed: int,
) -> bool:
    """True if an ACSF ensemble exists for (M, W, T, data-split seed).

    Seed ``42`` uses the default ensemble path (no ``split_seed_*`` subdir);
    other seeds live under ``ensembles/<name>/split_seed_<seed>/``.
    """
    ensemble_name = f"{model_name}_M_{int(M)}_W_{int(W)}"
    fname = f"{ensemble_name}_ensemble_T_{tw}.pkl"
    if int(seed) == 42:
        path = os.path.join("ensembles", ensemble_name, fname)
    else:
        path = os.path.join(
            "ensembles", ensemble_name, f"split_seed_{int(seed)}", fname
        )
    return os.path.isfile(path)


def collect_acsf_sk_mcmc_tasks(
    model_name: str,
    M: int,
    W: int,
    t_weight_array,
    *,
    n_steps: int | None = None,
    burnin: int | None = None,
    skip_existing: bool = True,
) -> list[str]:
    """Build run_MCMC.py commands for one (M, W) over all temperatures."""
    tasks = []
    for tw in t_weight_array:
        if skip_existing and _acsf_ensemble_pkl_exists(model_name, M, W, tw):
            continue
        cmd = (
            f"python run_MCMC.py -m {model_name} -M {int(M)} -W {int(W)} -B {tw}"
        )
        if n_steps is not None:
            cmd += f" --n-steps {int(n_steps)}"
        if burnin is not None:
            cmd += f" --burnin {int(burnin)}"
        tasks.append(cmd)
    return tasks


def collect_acsf_sk_split_seed_mcmc_tasks(
    model_name: str,
    M: int,
    W: int,
    t_weight_array,
    seed_array,
    *,
    skip_existing: bool = True,
) -> list[str]:
    """Build ``run_MCMC.py`` commands for every (seed, temperature) pair."""
    tasks = []
    for seed in seed_array:
        seed_i = int(seed)
        for tw in t_weight_array:
            if skip_existing and _acsf_split_seed_ensemble_pkl_exists(
                model_name, M, W, tw, seed_i
            ):
                continue
            tasks.append(
                f"python run_MCMC.py -m {model_name} -M {int(M)} -W {int(W)} "
                f"-B {tw} --data-split-seed {seed_i}"
            )
    return tasks


def submit_acsf_sk_mcmc_jobs(
    model_name: str,
    M_array,
    W_array,
    t_weight_array,
    batch_options: dict,
    *,
    n_steps: int | None = None,
    burnin: int | None = None,
    nmax_tasks: int = 64,
    submit_fn=None,
    skip_existing: bool = False,
) -> int:
    """Submit one Slurm job per (M, W); temperatures run in parallel via srun.

    Each job writes a task file of ``run_MCMC.py`` commands (one per T) and
    launches ``ntasks = min(n_temps, nmax_tasks)`` Slurm tasks through
    :mod:`run_mcmc_task_runner`.

    Returns the number of jobs submitted.
    """
    if submit_fn is None:
        submit_fn = submit_batch_file_uiuc_cc

    M_unique = list(dict.fromkeys(int(m) for m in M_array))
    W_unique = list(dict.fromkeys(int(w) for w in W_array))

    submitted = 0
    job_i = 0
    for M in M_unique:
        for W in W_unique:
            tasks = collect_acsf_sk_mcmc_tasks(
                model_name,
                M,
                W,
                t_weight_array,
                n_steps=n_steps,
                burnin=burnin,
                skip_existing=skip_existing,
            )
            if not tasks:
                print(
                    f"[submit_acsf_sk_mcmc_jobs] skip {model_name} M={M} W={W}: "
                    "no pending temperatures",
                    flush=True,
                )
                continue

            ntasks = min(len(tasks), nmax_tasks)
            tag = f"{model_name}_M_{M}_W_{W}"
            task_file = write_mcmc_task_file(job_i, tasks, prefix=tag)
            opts = batch_options.copy()
            opts["--ntasks"] = ntasks
            opts["--cpus-per-task"] = 1
            opts["--job-name"] = tag
            opts["--output"] = f"{tag}_%j.log"
            if ntasks > 1:
                executable = (
                    f"srun python run_mcmc_task_runner.py --tasks-file {task_file}\n"
                )
            else:
                executable = (
                    f"python run_mcmc_task_runner.py --tasks-file {task_file}\n"
                )
            print(
                f"[submit_acsf_sk_mcmc_jobs] {tag}: {len(tasks)} temperature(s), "
                f"ntasks={ntasks}, n_steps={n_steps}, file={task_file}",
                flush=True,
            )
            submit_fn(executable, opts)
            submitted += 1
            job_i += 1

    print(
        f"[submit_acsf_sk_mcmc_jobs] submitted {submitted} job(s) "
        f"({len(M_unique)} M × {len(W_unique)} W)",
        flush=True,
    )
    return submitted


def submit_acsf_sk_split_seed_mcmc_jobs(
    model_name: str,
    M: int,
    W: int,
    t_weight_array,
    seed_array,
    batch_options: dict,
    *,
    nmax_tasks: int = 64,
    submit_fn=None,
    skip_existing: bool = True,
) -> int:
    """Submit one Slurm job for split-seed ACSF MCMC; (seed, T) run via srun.

    Each task is ``run_MCMC.py ... --data-split-seed <seed> -B <T>``.  Tasks
    are written to a task file and launched in parallel through
    :mod:`run_mcmc_task_runner` (same pattern as :func:`submit_acsf_sk_mcmc_jobs`).

    Returns the number of jobs submitted (0 or 1).
    """
    if submit_fn is None:
        submit_fn = submit_batch_file_uiuc_cc

    tasks = collect_acsf_sk_split_seed_mcmc_tasks(
        model_name,
        M,
        W,
        t_weight_array,
        seed_array,
        skip_existing=skip_existing,
    )
    if not tasks:
        print(
            f"[submit_acsf_sk_split_seed_mcmc_jobs] skip "
            f"{model_name} M={int(M)} W={int(W)}: no pending (seed, T) tasks",
            flush=True,
        )
        return 0

    ntasks = min(len(tasks), nmax_tasks)
    tag = f"{model_name}_M_{int(M)}_W_{int(W)}_splitseed"
    task_file = write_mcmc_task_file(0, tasks, prefix=tag)
    opts = batch_options.copy()
    opts["--ntasks"] = ntasks
    opts["--cpus-per-task"] = 1
    opts["--job-name"] = tag
    opts["--output"] = f"{tag}_%j.log"
    if ntasks > 1:
        executable = (
            f"srun python run_mcmc_task_runner.py --tasks-file {task_file}\n"
        )
    else:
        executable = (
            f"python run_mcmc_task_runner.py --tasks-file {task_file}\n"
        )
    print(
        f"[submit_acsf_sk_split_seed_mcmc_jobs] {tag}: {len(tasks)} task(s), "
        f"ntasks={ntasks}, file={task_file}",
        flush=True,
    )
    submit_fn(executable, opts)
    return 1


def submit_pod_mcmc_jobs(
    model_name: str,
    pod_index_array,
    t_weight_array,
    batch_options: dict,
    *,
    n_steps: int | None = None,
    burnin: int | None = None,
    njobs: int = 20,
    nmax_tasks: int = 64,
    submit_fn=None,
    skip_existing: bool = True,
) -> int:
    """Submit Slurm jobs that run MCMC over all POD indices and temperatures.

    Each job launches ``ntasks`` Slurm tasks via ``srun``; each task runs a
  disjoint subset of commands through :mod:`run_mcmc_task_runner`.

    Returns the number of jobs submitted.
    """
    if submit_fn is None:
        submit_fn = submit_batch_file_uiuc_cc

    all_tasks = collect_pod_mcmc_tasks(
        model_name,
        pod_index_array,
        t_weight_array,
        n_steps=n_steps,
        burnin=burnin,
        skip_existing=skip_existing,
    )
    if not all_tasks:
        print(f"[submit_pod_mcmc_jobs] no pending tasks for {model_name}")
        return 0

    job_chunks = partition_tasks_into_jobs(all_tasks, njobs)
    print(
        f"[submit_pod_mcmc_jobs] {len(all_tasks)} tasks -> {len(job_chunks)} job(s) "
        f"(njobs={njobs}, nmax_tasks={nmax_tasks}, n_steps={n_steps})",
        flush=True,
    )

    submitted = 0
    for job_i, chunk in enumerate(job_chunks):
        ntasks = min(len(chunk), nmax_tasks)
        task_file = write_mcmc_task_file(job_i, chunk, prefix="pod_mcmc")
        opts = batch_options.copy()
        opts["--ntasks"] = ntasks
        opts["--job-name"] = f"{model_name}_mcmc_{job_i:03d}"
        opts["--output"] = f"{model_name}_mcmc_{job_i:03d}_%j.log"
        if ntasks > 1:
            executable = f"srun python run_mcmc_task_runner.py --tasks-file {task_file}\n"
        else:
            executable = f"python run_mcmc_task_runner.py --tasks-file {task_file}\n"
        print(
            f"[submit_pod_mcmc_jobs] job {job_i}: {len(chunk)} tasks, "
            f"ntasks={ntasks}, file={task_file}",
            flush=True,
        )
        submit_fn(executable, opts)
        submitted += 1
    return submitted


def _named_model_ensemble_pkl_exists(model_name: str, tw: float) -> bool:
    """True if ``ensembles/<model>/<model>_ensemble_T_<tw>.pkl`` exists."""
    path = os.path.join(
        "ensembles",
        model_name,
        f"{model_name}_ensemble_T_{tw}.pkl",
    )
    return os.path.isfile(path)


def collect_named_model_mcmc_tasks(
    model_name: str,
    t_weight_array,
    *,
    n_steps: int | None = None,
    burnin: int | None = None,
    n_walkers_min: int | None = None,
    extra_cli: str = "",
    skip_existing: bool = True,
) -> list[str]:
    """Build ``run_MCMC.py`` commands for one named model over all temperatures."""
    extra = str(extra_cli or "").strip()
    tasks = []
    for tw in t_weight_array:
        if skip_existing and _named_model_ensemble_pkl_exists(model_name, tw):
            continue
        cmd = f"python run_MCMC.py -m {model_name} -B {tw}"
        if n_steps is not None:
            cmd += f" --n-steps {int(n_steps)}"
        if burnin is not None:
            cmd += f" --burnin {int(burnin)}"
        if n_walkers_min is not None:
            cmd += f" --n-walkers-min {int(n_walkers_min)}"
        if extra:
            cmd += f" {extra}"
        tasks.append(cmd)
    return tasks


def submit_named_model_mcmc_jobs(
    model_name: str,
    t_weight_array,
    batch_options: dict,
    *,
    n_steps: int | None = None,
    burnin: int | None = None,
    n_walkers_min: int | None = None,
    extra_cli: str = "",
    nmax_tasks: int = 64,
    submit_fn=None,
    skip_existing: bool = True,
    job_prefix: str | None = None,
) -> int:
    """Submit one Slurm job; temperatures run in parallel via ``srun``.

    Writes a task file of ``run_MCMC.py`` commands (one per pending T) and
    launches ``ntasks = min(n_temps, nmax_tasks)`` Slurm tasks through
    :mod:`run_mcmc_task_runner`.

    Returns the number of jobs submitted (0 or 1).
    """
    if submit_fn is None:
        submit_fn = submit_batch_file_uiuc_cc

    tasks = collect_named_model_mcmc_tasks(
        model_name,
        t_weight_array,
        n_steps=n_steps,
        burnin=burnin,
        n_walkers_min=n_walkers_min,
        extra_cli=extra_cli,
        skip_existing=skip_existing,
    )
    if not tasks:
        print(
            f"[submit_named_model_mcmc_jobs] skip {model_name}: "
            "no pending temperatures",
            flush=True,
        )
        return 0

    ntasks = min(len(tasks), nmax_tasks)
    tag = job_prefix or re.sub(r"[^\w.-]+", "_", model_name)
    task_file = write_mcmc_task_file(0, tasks, prefix=tag)
    opts = batch_options.copy()
    opts["--ntasks"] = ntasks
    opts["--cpus-per-task"] = 1
    opts["--job-name"] = tag
    opts["--output"] = f"{tag}_%j.log"
    if ntasks > 1:
        executable = (
            f"srun python run_mcmc_task_runner.py --tasks-file {task_file}\n"
        )
    else:
        executable = (
            f"python run_mcmc_task_runner.py --tasks-file {task_file}\n"
        )
    print(
        f"[submit_named_model_mcmc_jobs] {model_name}: {len(tasks)} temperature(s), "
        f"ntasks={ntasks}, n_steps={n_steps}, burnin={burnin}, "
        f"n_walkers_min={n_walkers_min}, file={task_file}",
        flush=True,
    )
    submit_fn(executable, opts)
    return 1


def submit_batch_file_uiuc_cc(executable,batch_options,
                                 conda_env='blg_uq'):

    sbatch_file="job"+str(hash(datetime.now()) )+".sbatch"
    batch_copy = batch_options.copy()

    prefix="#SBATCH "
    with open(sbatch_file,"w+") as f:
        f.write("#!/bin/bash\n")

        modules=batch_copy["modules"]

        for key in batch_copy:
            if key == "modules":
                continue
            f.write(prefix+key+' '+str(batch_copy[key])+"\n")

        for m in modules:
            f.write("module load "+m+"\n")
        f.write("export OMP_NUM_THREADS=1\n")
        f.write("\nsource activate "+conda_env+"\n")
        f.write(executable)
    subprocess.call("sbatch "+sbatch_file,shell=True)
        

def submit_batch_file_delta(executable,batch_options,
                                 conda_env='myenv'):

    sbatch_file="job"+str(hash(datetime.now()) )+".sbatch"
    batch_copy = batch_options.copy()

    prefix="#SBATCH "
    with open(sbatch_file,"w+") as f:
        f.write("#!/bin/bash\n")

        modules=batch_copy["modules"]

        for key in batch_copy:
            if key == "modules":
                continue
            f.write(prefix+key+'='+str(batch_copy[key])+"\n")

        for m in modules:
            f.write("module load "+m+"\n")
        
        f.write("\nconda activate "+conda_env+"\n")
        f.write("conda deactivate\n")
        f.write("\nconda activate "+conda_env+"\n")
        f.write("export OMP_NUM_THREADS=1\n")
        f.write(executable)
    subprocess.call("sbatch "+sbatch_file,shell=True)

def submit_batch_file_aurora(executable,batch_options,
                                 conda_env='/lus/flare/projects/qmchamm/dpalmer3/venv/bin/activate',
                                 dir='/lus/flare/projects/qmchamm/dpalmer3/BLG_model_builder/PYMC_uncertainty_quanitification'):

    sbatch_file="job"+str(hash(datetime.now()) )+".qsub"
    batch_copy = batch_options.copy()

    prefix="#PBS "
    with open(sbatch_file,"w+") as f:
        f.write("#!/bin/bash\n")

        modules=batch_copy["modules"]

        for key in batch_copy:
            if key == "modules":
                continue
            f.write(prefix+key+' '+str(batch_copy[key])+"\n")

        f.write("\nsource "+conda_env+"\n")
        f.write("export MPICH_GPU_SUPPORT_ENABLED=1\n")
        f.write("export OMP_NUM_THREADS=1\n")
        for m in modules:
            f.write("module load "+m+"\n")
        f.write('cd '+dir+"\n")
        f.write(executable)
    subprocess.call("qsub "+sbatch_file,shell=True)

if __name__=="__main__":

    mcmc_uq = False
    mcmc_split_seed_uq = False
    mcmc_rebo_kc_uq = False
    cv_uq = False
    relaxation = True
    cv_relaxation = False
    lj_substrate_relaxation = False
    allegro_relaxation = False
    band_structure = False
    mean_relax_tb_uq_bands = False
    relax_uq_mean_tb_bands = False
    bands_kgrid = False
    arpes_band_gap_comparison = False
    rerelax = False
    batch_options_uiuc_cc= {
                 '--partition':'qmchamm',
                 #'--partition':'secondary',
                 '--nodes':1,
                 '--ntasks':32,
                 '--cpus-per-task':1,
                 '--time':'48:00:00',
                 '--output':'uq.log',
                 '--job-name':'uq',
                 'modules':['anaconda/2023-Mar/3']
        }
    batch_options_delta = {
            "--nodes":"1",
            "--time":"48:00:00",
            "--account":"bcmp-delta-gpu",
            "--partition":"gpuA100x4,gpuA40x4",
            #"--partition":"gpuA100x8",
            "--job-name":"prod",
            "--gpus-per-task":"1",
            "--cpus-per-task":"1",
            "--ntasks-per-node":"1",
            "--mem":"208g",
            "modules":['pytorch-conda/2.8']}

    batch_options_delta_cpu = {
            "--nodes":"1",
            "--time":"8:00:00",
            "--account":"bcmp-delta-cpu",
            "--partition":"cpu",
            "--job-name":"prod",
            "--cpus-per-task":"1",
            "--ntasks-per-node":"1",
            "--mem":"20g",
            "modules":['pytorch-conda/2.8']}
    
    batch_options_aurora = {
            "-A": "qmchamm",
            "-N": "job_name",
            "-l": "select=1:ncpus=1:ngpus=1,walltime=06:00:00,filesystems=flare",
            "-q": "prod",
            "modules":['frameworks']}

    batch_options = batch_options_uiuc_cc


    """int_type = ['interlayer','intralayer'] 
    energy_model = ['Classical','TETB']
    tb_model = ['MK','popov','LETB']
    calc_type = ['python','lammps']"""

    # Best grouped-CV models (lowest mean CV RMSE):
    #   ACSF_hoppings_sk_M_15_W_5
    #   POD_energy_r213_r36_a36_r44_a44_r52_a52  (rcut=7 Å)
    model_names = ["ACSF_hoppings_sk", "POD_energy"]

    if mcmc_uq:
        T_weight_array = np.array(
            [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 5.0]
        )
        n_mcmc_steps = 10_000

        batch_options_mcmc = {
            "--partition": "qmchamm",
            "--nodes": 1,
            "--cpus-per-task": 1,
            "--time": "48:00:00",
            "--job-name": "bestCV_mcmc",
            "--output": "bestCV_mcmc_%j.log",
            "modules": ["anaconda/2023-Mar/3"],
        }

        # ACSF: lowest CV RMSE at M=15, W=5.
        print(
            f"[mcmc_uq] ACSF_hoppings_sk best-CV M=15 W=5, "
            f"n_steps={n_mcmc_steps}, n_T={len(T_weight_array)}",
            flush=True,
        )
        submit_acsf_sk_mcmc_jobs(
            "ACSF_hoppings_sk",
            [15],
            [5],
            T_weight_array,
            batch_options_mcmc,
            n_steps=n_mcmc_steps,
            skip_existing=True,
        )

        # POD: lowest CV RMSE model = CSV POD_index 96
        # (hash 314377c0b8c0abee, r213/r36/a36/r44/a44/r52/a52, rcut=7).
        # Use --POD-index so get_MCMC_inputs loads the search-fit cache
        # (under pod_hyperparam_search_cache or search_results_5bodyterms/).
        best_pod_index = 96
        print(
            f"[mcmc_uq] POD_energy POD_index={best_pod_index} "
            f"(best-CV hash 314377c0b8c0abee), "
            f"n_steps={n_mcmc_steps}, n_T={len(T_weight_array)}",
            flush=True,
        )
        submit_pod_mcmc_jobs(
            "POD_energy",
            [best_pod_index],
            T_weight_array,
            batch_options_mcmc,
            n_steps=n_mcmc_steps,
            njobs=1,
            nmax_tasks=64,
            skip_existing=True,
        )

    if mcmc_split_seed_uq:
        # Split-seed miscalibration study for ACSF_hoppings_sk_M_9_W_6:
        # five T around min miscalibration (0.25) × several train/val seeds.
        # Non-default seeds write under ensembles/.../split_seed_<seed>/.
        split_seed_model = "ACSF_hoppings_sk"
        split_seed_M = 9
        split_seed_W = 6
        split_seed_T = np.array([0.05, 0.1, 0.25, 0.5, 0.75])
        split_seed_array = [1, 2, 3, 4]  # seed 42 already has default ensembles
        batch_options_sk_splitseed = {
            "--partition": "qmchamm",
            "--nodes": 1,
            "--cpus-per-task": 1,
            "--time": "48:00:00",
            "--job-name": "ACSF_sk_splitseed",
            "--output": "ACSF_sk_splitseed_%j.log",
            "modules": ["anaconda/2023-Mar/3"],
        }
        submit_acsf_sk_split_seed_mcmc_jobs(
            split_seed_model,
            split_seed_M,
            split_seed_W,
            split_seed_T,
            split_seed_array,
            batch_options_sk_splitseed,
            skip_existing=True,
        )

    if mcmc_rebo_kc_uq:
        # REBO+Kolmogorov_Crespi MCMC over the same T grid as mcmc_uq.
        # One Slurm job; temperatures run in parallel via srun + task runner.
        # Short chain: 500 steps, exactly 2*n_params walkers, burnin=100.
        rebo_kc_model = "REBO+Kolmogorov_Crespi"
        rebo_kc_T = np.array(
            [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 5.0]
        )
        rebo_kc_n_steps = 500
        rebo_kc_burnin = 100
        rebo_kc_n_walkers_min = 0  # keep exactly 2 * n_params (no floor of 100)
        batch_options_rebo_kc = {
            "--partition": "qmchamm",
            "--nodes": 1,
            "--cpus-per-task": 1,
            "--time": "48:00:00",
            "--job-name": "REBO_KC_mcmc",
            "--output": "REBO_KC_mcmc_%j.log",
            "modules": ["anaconda/2023-Mar/3"],
        }
        submit_named_model_mcmc_jobs(
            rebo_kc_model,
            rebo_kc_T,
            batch_options_rebo_kc,
            n_steps=rebo_kc_n_steps,
            burnin=rebo_kc_burnin,
            n_walkers_min=rebo_kc_n_walkers_min,
            nmax_tasks=64,
            skip_existing=True,
            job_prefix="REBO_KC_mcmc",
        )

    if cv_uq:
        psubset_arr = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
        for mt in model_tuple:
            for p in psubset_arr:
                if len(mt)==4:
                    nn_val = mt[-1]
                else:
                    nn_val=1
                hyper_param_str = "int_"+str(mt[0])+"_e_"+str(mt[1])+"_tb_"+str(mt[2])+"_p_"+str(p)+"_nn_"+str(nn_val)

                executable = "python run_SubSamp.py -i "+str(mt[0])+" -e "+str(mt[1])+" -t "+str(mt[2]) +" -p "+str(p)+" -n "+str(nn_val)
                batch_options["--job-name"]=hyper_param_str
                batch_options["--output"]= hyper_param_str+".log"
                print(executable)
                #submit_batch_file_uiuc_cc(executable,batch_options)
                subprocess.call(executable,shell=True)

    if relaxation:
        # MCMC ensemble for the lowest-CV-RMSE POD hyperparams (same model as
        # mcmc_uq): CSV POD_index 96 / search hash 314377c0b8c0abee
        # (r213/r36/a36/r44/a44/r52/a52, rcut=7).  Ensemble pickles are on
        # campuscluster; T is chosen from calibration_metrics (min
        # miscalibration_area) without requiring local ensemble files.
        relaxation_model = "POD_energy_POD_index_96_314377c0b8c0abee"
        ntasks = 32
        twist_angle = np.array(
            [
                0.6616, 0.7351, 0.83, 0.88, 0.93, 0.99, 1.05, 1.08,
                1.12, 1.16, 1.2, 1.47, 1.89, 2.88,
            ]
        )

        metrics_path = _ensure_mcmc_calibration_metrics(relaxation_model)
        t_opt = optimal_temperature_miscalibration(
            relaxation_model,
            DEFAULT_CALIBRATION_METRICS_DIR,
            "mcmc",
            "energy",
        )
        if t_opt is None:
            raise RuntimeError(
                f"[relaxation] no usable miscalibration grid for "
                f"{relaxation_model!r} after ensuring {metrics_path!r}."
            )
        metrics = load_metrics_npz(metrics_path)
        ctrl = np.asarray(metrics["control_values"], dtype=float)
        miscal = np.asarray(metrics["miscalibration_area"], dtype=float)
        i_opt = int(np.nanargmin(miscal))
        print(
            f"[relaxation] model={relaxation_model}\n"
            f"  calibration: {metrics_path}\n"
            f"  min miscalibration_area={float(miscal[i_opt]):.6g} "
            f"at T={float(ctrl[i_opt]):g} "
            f"(using T={float(t_opt):g})",
            flush=True,
        )

        print(
            f"[relaxation] submitting MCMC relaxations at T={float(t_opt):g} "
            f"(skip only trajs with fmax≤{RELAX_DEFAULT_FTOL:g}; "
            f"else resume from last frame)",
            flush=True,
        )
        for t in twist_angle:
            n_pending, t_label = _relaxation_job_pending_count(
                relaxation_model,
                float(t),
                temperature=float(t_opt),
            )
            if n_pending <= 0:
                print(
                    f"[relaxation] skip {relaxation_model} θ={t:g}° T={t_label}: "
                    f"all {RELAX_DEFAULT_N_SAMPLES} trajectories meet "
                    f"ftol={RELAX_DEFAULT_FTOL:g}",
                    flush=True,
                )
                continue
            print(
                f"[relaxation] queue {relaxation_model} θ={t:g}° T={t_label}: "
                f"{n_pending}/{RELAX_DEFAULT_N_SAMPLES} samples pending "
                f"(missing or fmax>{RELAX_DEFAULT_FTOL:g})",
                flush=True,
            )
            hyper_param_str = relaxation_model + "_a_" + str(t)

            # Sample-parallel: each Slurm task owns a disjoint subset of
            # *pending* ensemble indices (mpi4py world or SLURM_PROCID fallback).
            batch_options["--ntasks"] = ntasks
            batch_options["--cpus-per-task"] = 1
            batch_options["--output"] = hyper_param_str + ".log"
            batch_options["--job-name"] = hyper_param_str
            executable = (
                f"srun python run_uq_propagation_relaxation.py "
                f"--models {relaxation_model} --twist-angle {t} "
                f"--temperature {float(t_opt):g} "
                f"--relax-backend {RELAX_DEFAULT_BACKEND} "
                f"--relax-min-style {RELAX_DEFAULT_MIN_STYLE} "
                f"--relax-etol {RELAX_DEFAULT_ETOL:g} "
                f"--relax-ftol {RELAX_DEFAULT_FTOL:g} "
                f"--relax-maxiter {RELAX_DEFAULT_MAXITER} "
                f"--relax-maxeval {RELAX_DEFAULT_MAXEVAL}\n"
            )
            print(executable)
            submit_batch_file_uiuc_cc(executable, batch_options)

    if cv_relaxation:
        # Within-SE POD CV fold ensemble (10 models × 7 folds = 70 vectors).
        relaxation_model = CV_RELAX_ENSEMBLE_NAME
        temperature_label = CV_RELAX_TEMPERATURE_LABEL
        n_cv_samples = 70
        ntasks = 35
        twist_angle = np.array(
            [
                0.6616, 0.7351, 0.83, 0.88, 0.93, 0.99, 1.05, 1.08,
                1.12, 1.16, 1.2, 1.47, 1.89, 2.88,
            ]
        )
        batch_options_cv = dict(batch_options)
        batch_options_cv["--partition"] = "secondary"
        batch_options_cv["--time"] = "04:00:00"
        batch_options_cv["--ntasks"] = ntasks
        batch_options_cv["--cpus-per-task"] = 1

        print(
            f"[cv_relaxation] submitting CV ensemble {relaxation_model} "
            f"(T={temperature_label}, {n_cv_samples} fold vectors, "
            f"ntasks={ntasks}, partition={batch_options_cv.get('--partition')}, "
            f"time={batch_options_cv.get('--time')}; "
            f"skip only trajs with fmax≤{RELAX_DEFAULT_FTOL:g})",
            flush=True,
        )
        for t in twist_angle:
            n_pending = len(
                pending_relaxation_sample_indices(
                    RELAX_DEFAULT_OUTPUT_DIR,
                    relaxation_model,
                    temperature_label,
                    float(t),
                    n_cv_samples,
                    ftol=float(RELAX_DEFAULT_FTOL),
                )
            )
            if n_pending <= 0:
                print(
                    f"[cv_relaxation] skip {relaxation_model} θ={t:g}° "
                    f"T={temperature_label}: all {n_cv_samples} trajectories "
                    f"meet ftol={RELAX_DEFAULT_FTOL:g}",
                    flush=True,
                )
                continue
            print(
                f"[cv_relaxation] queue {relaxation_model} θ={t:g}° "
                f"T={temperature_label}: {n_pending}/{n_cv_samples} samples "
                f"pending (missing or fmax>{RELAX_DEFAULT_FTOL:g})",
                flush=True,
            )
            hyper_param_str = f"{relaxation_model}_a_{t:g}"
            batch_options_cv["--output"] = hyper_param_str + ".log"
            batch_options_cv["--job-name"] = hyper_param_str
            executable = (
                f"srun python run_cv_uq_propagation_relaxation.py "
                f"--twist-angle {t} "
                f"--ensemble-name {relaxation_model} "
                f"--temperature-label {temperature_label} "
                f"--relax-backend {RELAX_DEFAULT_BACKEND} "
                f"--relax-min-style {RELAX_DEFAULT_MIN_STYLE} "
                f"--relax-etol {RELAX_DEFAULT_ETOL:g} "
                f"--relax-ftol {RELAX_DEFAULT_FTOL:g} "
                f"--relax-maxiter {RELAX_DEFAULT_MAXITER} "
                f"--relax-maxeval {RELAX_DEFAULT_MAXEVAL}\n"
            )
            print(executable)
            submit_batch_file_uiuc_cc(executable, batch_options_cv)

    if lj_substrate_relaxation:
        # POD (C–C) + fixed continuum LJ hBN bulk substrate.
        # Reuses the POD_energy MCMC ensemble; continuum ε,σ,q stay fixed.
        relaxation_model = "POD+LJ_continuum"
        uq_arr = ["mcmc"]
        ntasks = 32
        twist_angle = np.array([0.6616, 0.7351, 0.83, 0.88, 0.93, 0.99, 1.05, 1.08, 1.12, 1.16, 1.2, 1.47])

        model_names = [relaxation_model]
        print(
            f"[lj-substrate relaxation] submitting model {relaxation_model} "
            f"(skip only trajs with fmax≤{RELAX_DEFAULT_FTOL:g}; "
            f"else resume from last frame)",
            flush=True,
        )
        for mt in model_names:
            for t in twist_angle:
                # Pending check uses underlying POD ensemble folder name.
                n_pending, t_label = _relaxation_job_pending_count(mt, float(t))
                if n_pending <= 0:
                    print(
                        f"[lj-substrate relaxation] skip {mt} θ={t:g}° T={t_label}: "
                        f"all {RELAX_DEFAULT_N_SAMPLES} trajectories meet "
                        f"ftol={RELAX_DEFAULT_FTOL:g}",
                        flush=True,
                    )
                    continue
                print(
                    f"[lj-substrate relaxation] queue {mt} θ={t:g}° T={t_label}: "
                    f"{n_pending}/{RELAX_DEFAULT_N_SAMPLES} samples pending "
                    f"(missing or fmax>{RELAX_DEFAULT_FTOL:g})",
                    flush=True,
                )
                hyper_param_str = mt + "_ljsub_a_" + str(t)

                batch_options["--ntasks"] = ntasks
                batch_options["--cpus-per-task"] = 1
                batch_options["--output"] = hyper_param_str + ".log"
                batch_options["--job-name"] = hyper_param_str
                executable = (
                    f"srun python run_uq_propagation_relaxation.py "
                    f"--models {mt} --twist-angle {t} "
                    f"--with-lj-substrate "
                    f"--relax-backend {RELAX_DEFAULT_BACKEND} "
                    f"--relax-min-style {RELAX_DEFAULT_MIN_STYLE} "
                    f"--relax-etol {RELAX_DEFAULT_ETOL:g} "
                    f"--relax-ftol {RELAX_DEFAULT_FTOL:g} "
                    f"--relax-maxiter {RELAX_DEFAULT_MAXITER} "
                    f"--relax-maxeval {RELAX_DEFAULT_MAXEVAL}\n"
                )
                print(executable)
                submit_batch_file_uiuc_cc(executable, batch_options)

    if allegro_relaxation:
        # One Slurm job per twist; uses allegro_env (nequip/allegro/torch).
        # Fit is auto-skipped when allegro_blg_rcut6 already has a checkpoint.
        allegro_twist_angles = np.array([0.83,0.88,0.93,0.99,1.05,1.08,1.12,1.16,1.2,1.47])
        batch_options_allegro = batch_options.copy()
        batch_options_allegro["--ntasks"] = 1
        batch_options_allegro["--cpus-per-task"] = 1
        for t in allegro_twist_angles:
            hyper_param_str = f"allegro_relax_a_{t:g}"
            batch_options_allegro["--job-name"] = hyper_param_str
            batch_options_allegro["--output"] = f"{hyper_param_str}.log"
            executable = (
                f"python fit_allegro_and_relax.py --twist-angle {t:g}\n"
            )
            print(executable)
            submit_batch_file_uiuc_cc(
                executable, batch_options_allegro, conda_env="allegro_env",
            )

    if rerelax:
        files = glob.glob("TETB_relaxations/TETB_energy_popov_t_*",recursive=True)
        print("num files = ",len(files))
        njobs=0
        for file in files:
            theta_val = float(file.split("_")[-2])
            hyper_param_str = "e_TETB_tb_popov_uq_mcmc_a_"+str(theta_val)
            batch_options["--output"]= hyper_param_str+".log"
            
            wall_time="3:00:00"
            batch_options["--time"] = wall_time
            atoms_file = os.path.join(file,"mcmc_theta_"+str(theta_val)+".traj")
            try:
                atoms = ase.io.read(atoms_file)
            except Exception as e:
                print(f"failed with exception {e}")
                continue
            forces = atoms.get_forces()
            if np.abs(np.max(forces)) < 1e-3:
                continue
            #print("tol = ",1e-3,"max force = ",np.max(forces)," mean force = ",np.mean(forces))
            executable = "python run_uq_propagation.py -c "+file+" -q rerelax -t popov -e TETB -u mcmc" 
            #print(executable)
            njobs +=1
            submit_batch_file_delta(executable,batch_options)
            #exit()
        print("njobs = ",njobs)

    _BANDS_TWIST = np.array([0.83,0.88,0.93,0.99,1.05,1.08,1.12,1.16,1.2,1.47])
    # Min-BIC POD62 + ACSF M8W6 (remaining samples skip existing npz).
    _BANDS_RELAX_MODEL = "POD_energy_POD_index_62_2364379d3dc3a254"
    _BANDS_TB_MODEL = "ACSF_hoppings_sk_M_8_W_6"

    if band_structure:
        # Campus Cluster CPU (same partition/modules style as EMCEE MCMC jobs).
        batch_options = dict(batch_options_uiuc_cc)
        batch_options["--ntasks"] = 1
        batch_options["--cpus-per-task"] = 1
        uq_arr = ["mcmc"]
        twist_angle = np.array([2.88])
        relaxation_model = _BANDS_RELAX_MODEL
        tb_model = _BANDS_TB_MODEL
        for t in twist_angle:
            hyper_param_str = relaxation_model+"_tb_"+tb_model+"_a_"+str(t)

            executable = (
                "python run_uq_propagation_bands.py"
                " --models "+relaxation_model
                +" --tb-model "+tb_model
                +" --twist-angle "+str(t)
                +"\n"
            )
            batch_options["--job-name"]=hyper_param_str
            batch_options["--output"]= hyper_param_str+".log"
            print(executable)
            submit_batch_file_uiuc_cc(executable, batch_options)
            #exit()


    if mean_relax_tb_uq_bands:
        batch_options = batch_options_delta
        # Mean POD geometry × full TB hopping ensemble (min-miscalibration T).
        twist_angle = np.array([0.99])
        relaxation_model = _BANDS_RELAX_MODEL
        tb_model = _BANDS_TB_MODEL
        for t in twist_angle:
            hyper_param_str = "mean_relax_tb_uq_"+relaxation_model+"_tb_"+tb_model+"_a_"+str(t)
            executable = (
                "python run_uq_propagation_bands.py"
                " --models "+relaxation_model
                +" --tb-model "+tb_model
                +" --twist-angle "+str(t)
                +" --mean-structure"
                +" --output-dir bands/propagation_mean_relax\n"
            )
            batch_options["--job-name"] = hyper_param_str
            batch_options["--output"] = hyper_param_str+".log"
            batch_options["--ntasks"] = 1
            print(executable)
            submit_batch_file_delta(executable, batch_options)

    if relax_uq_mean_tb_bands:
        batch_options = batch_options_delta
        # POD relaxation ensemble × mean TB hopping parameters (min-miscalibration T).
        twist_angle = np.array([0.99])
        relaxation_model = _BANDS_RELAX_MODEL
        tb_model = _BANDS_TB_MODEL
        for t in twist_angle:
            hyper_param_str = "relax_uq_mean_tb_"+relaxation_model+"_tb_"+tb_model+"_a_"+str(t)
            executable = (
                "python run_uq_propagation_bands.py"
                " --models "+relaxation_model
                +" --tb-model "+tb_model
                +" --twist-angle "+str(t)
                +" --mean-tb"
                +" --output-dir bands/propagation_mean_tb\n"
            )
            batch_options["--job-name"] = hyper_param_str
            batch_options["--output"] = hyper_param_str+".log"
            batch_options["--ntasks"] = 1
            print(executable)
            submit_batch_file_delta(executable, batch_options)

    if bands_kgrid:
        # Ensemble geometry × ensemble TB on a 10×10×1 mesh; save Fermi-window evecs.
        batch_options = batch_options_delta
        twist_angle = _BANDS_TWIST
        relaxation_model = _BANDS_RELAX_MODEL
        tb_model = _BANDS_TB_MODEL
        for t in twist_angle:
            hyper_param_str = "bands_kgrid_"+relaxation_model+"_tb_"+tb_model+"_a_"+str(t)
            executable = (
                "python run_uq_propagation_bands.py"
                " --models "+relaxation_model
                +" --tb-model "+tb_model
                +" --twist-angle "+str(t)
                +" --k-mesh 10 10 1"
                +" --save-eigenvectors"
                +" --compressed"
                +" --output-dir bands/propagation_kgrid\n"
            )
            batch_options["--job-name"] = hyper_param_str
            batch_options["--output"] = hyper_param_str+".log"
            batch_options["--ntasks"] = 1
            print(executable)
            submit_batch_file_delta(executable, batch_options)

    if arpes_band_gap_comparison:
        # ARPES cut V (kx=0, ky path): save evals + W^λ(p_z), not full evecs.
        batch_options = batch_options_delta
        twist_angle = np.array([0.99, 1.05, 1.08, 1.12, 1.16, 1.2, 1.47, 1.89, 2.88])
        relaxation_model = _BANDS_RELAX_MODEL
        tb_model = _BANDS_TB_MODEL
        for t in twist_angle:
            hyper_param_str = (
                "arpes_band_gap_"+relaxation_model+"_tb_"+tb_model+"_a_"+str(t)
            )
            executable = (
                "python run_uq_propagation_bands.py"
                " --models "+relaxation_model
                +" --tb-model "+tb_model
                +" --twist-angle "+str(t)
                +" --arpes-ky-path"
                +" --arpes-pz 5.0"
                +" --energy-window-ev 2.0"
                +" --compressed"
                +" --output-dir bands/arpes_band_gap\n"
            )
            batch_options["--job-name"] = hyper_param_str
            batch_options["--output"] = hyper_param_str+".log"
            batch_options["--ntasks"] = 1
            print(executable)
            submit_batch_file_delta(executable, batch_options)


    

