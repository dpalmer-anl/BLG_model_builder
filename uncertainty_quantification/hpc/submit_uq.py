#!/usr/bin/env python3
"""
Write and submit a SLURM / PBS batch script that runs one command or a task list.

Supported sites (``--site``):

=========  =========  ==========================================  ==========
site       scheduler  environment activation                      submit
=========  =========  ==========================================  ==========
uiuc_cc    SLURM      ``source activate <env>``                   ``sbatch``
delta      SLURM      ``conda activate <env>``                    ``sbatch``
aurora     PBS        ``source <env>`` (venv activate script)     ``qsub``
=========  =========  ==========================================  ==========

The command to run follows ``--``.  Alternatively ``--tasks-file`` gives a
text file with one shell command per line; the job then runs
``run_mcmc_task_runner.py`` on ``--ntasks`` ranks (default: one per command),
each rank executing every ``ntasks``-th command (``srun`` on SLURM,
``mpiexec`` on PBS).  ``--dry-run`` writes and prints the batch script
without submitting it.

Scheduler account / partition / environment defaults can be set with the
environment variables ``BLG_HPC_ACCOUNT``, ``BLG_HPC_PARTITION`` and
``BLG_CONDA_ENV`` (conda env name; on aurora ``BLG_VENV_ACTIVATE``, the path
of a venv ``activate`` script).  The batch script is written to the current
directory, which is also the working directory of the job.

Examples
--------
One MCMC run on Delta::

    python submit_uq.py --site delta --job-name mcmc --ntasks 16 \\
        --walltime 12:00:00 --account X -- \\
        python ../sample/run_mcmc.py -m POD_energy --POD-index 9 --parallel

writes ``mcmc_<timestamp>.sbatch``::

    #!/bin/bash
    #SBATCH --job-name=mcmc
    #SBATCH --nodes=1
    #SBATCH --ntasks=16
    #SBATCH --cpus-per-task=1
    #SBATCH --time=12:00:00
    #SBATCH --output=mcmc_%j.log
    #SBATCH --account=X
    module load pytorch-conda/2.8

    conda activate blg_uq
    conda deactivate

    conda activate blg_uq
    export OMP_NUM_THREADS=1
    python ../sample/run_mcmc.py -m POD_energy --POD-index 9 --parallel

A list of independent commands (one per line in ``tasks.txt``) on the UIUC
campus cluster, one SLURM task per command::

    python submit_uq.py --site uiuc_cc --job-name mcmc_T --partition P \\
        --walltime 48:00:00 --tasks-file tasks.txt --dry-run

    #!/bin/bash
    #SBATCH --job-name mcmc_T
    #SBATCH --nodes 1
    #SBATCH --ntasks 4
    #SBATCH --cpus-per-task 1
    #SBATCH --time 48:00:00
    #SBATCH --output mcmc_T_%j.log
    #SBATCH --partition P
    module load anaconda/2023-Mar/3
    export OMP_NUM_THREADS=1

    source activate blg_uq
    srun python /path/to/hpc/run_mcmc_task_runner.py --tasks-file /path/to/tasks.txt
"""

from __future__ import annotations

import argparse
import math
import os
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from run_mcmc_task_runner import load_tasks

TASK_RUNNER = Path(__file__).resolve().with_name("run_mcmc_task_runner.py")

SITES = ("uiuc_cc", "delta", "aurora")
SITE_MODULES = {
    "uiuc_cc": ["anaconda/2023-Mar/3"],
    "delta": ["pytorch-conda/2.8"],
    "aurora": ["frameworks"],
}
DEFAULT_CONDA_ENV = "blg_uq"


# ---------------------------------------------------------------------------
# Batch-file writers
# ---------------------------------------------------------------------------


def _default_script_name(batch_options: dict, suffix: str) -> str:
    job = batch_options.get("--job-name", batch_options.get("-N", "job"))
    return f"{job}_{datetime.now():%Y%m%d_%H%M%S}{suffix}"


def _write_and_submit(script_name: str, lines: list[str], submit_cmd: str, dry_run: bool) -> str:
    """Write ``lines`` to ``script_name``; print it (``dry_run``) or submit it."""
    text = "\n".join(lines)
    if not text.endswith("\n"):
        text += "\n"
    with open(script_name, "w") as f:
        f.write(text)
    if dry_run:
        print(f"# {script_name} (not submitted)\n{text}", end="")
    else:
        subprocess.call([submit_cmd, script_name])
    return script_name


def _directive_lines(prefix: str, batch_options: dict, sep: str) -> list[str]:
    return [f"{prefix}{key}{sep}{value}" for key, value in batch_options.items() if key != "modules"]


def submit_batch_file_uiuc_cc(
    executable: str,
    batch_options: dict,
    conda_env: str = DEFAULT_CONDA_ENV,
    *,
    workdir: str | None = None,
    script_name: str | None = None,
    dry_run: bool = False,
) -> str:
    """SLURM script for the UIUC campus cluster (``#SBATCH --key value``).

    ``batch_options`` maps ``#SBATCH`` flags to values; the optional key
    ``"modules"`` lists modules to load.  Returns the script path.
    """
    lines = ["#!/bin/bash", *_directive_lines("#SBATCH ", batch_options, " ")]
    lines += [f"module load {m}" for m in batch_options.get("modules", [])]
    lines += ["export OMP_NUM_THREADS=1", "", f"source activate {conda_env}"]
    if workdir:
        lines.append(f"cd {workdir}")
    lines.append(executable)
    return _write_and_submit(
        script_name or _default_script_name(batch_options, ".sbatch"), lines, "sbatch", dry_run,
    )


def submit_batch_file_delta(
    executable: str,
    batch_options: dict,
    conda_env: str = DEFAULT_CONDA_ENV,
    *,
    workdir: str | None = None,
    script_name: str | None = None,
    dry_run: bool = False,
) -> str:
    """SLURM script for NCSA Delta (``#SBATCH --key=value``).

    ``batch_options`` maps ``#SBATCH`` flags to values; the optional key
    ``"modules"`` lists modules to load.  Returns the script path.
    """
    lines = ["#!/bin/bash", *_directive_lines("#SBATCH ", batch_options, "=")]
    lines += [f"module load {m}" for m in batch_options.get("modules", [])]
    # The first activation after `module load` does not always take effect on
    # Delta; deactivating and re-activating makes it reliable.
    lines += [
        "",
        f"conda activate {conda_env}",
        "conda deactivate",
        "",
        f"conda activate {conda_env}",
        "export OMP_NUM_THREADS=1",
    ]
    if workdir:
        lines.append(f"cd {workdir}")
    lines.append(executable)
    return _write_and_submit(
        script_name or _default_script_name(batch_options, ".sbatch"), lines, "sbatch", dry_run,
    )


def submit_batch_file_aurora(
    executable: str,
    batch_options: dict,
    conda_env: str | None = None,
    *,
    workdir: str | None = None,
    script_name: str | None = None,
    dry_run: bool = False,
) -> str:
    """PBS script for ALCF Aurora (``#PBS -key value``).

    ``conda_env`` is the path of a venv ``activate`` script (skipped when
    None).  PBS jobs start in ``$HOME``, so pass ``workdir`` to ``cd`` into
    the run directory.  Returns the script path.
    """
    lines = ["#!/bin/bash", *_directive_lines("#PBS ", batch_options, " "), ""]
    if conda_env:
        lines.append(f"source {conda_env}")
    lines += ["export MPICH_GPU_SUPPORT_ENABLED=1", "export OMP_NUM_THREADS=1"]
    lines += [f"module load {m}" for m in batch_options.get("modules", [])]
    if workdir:
        lines.append(f"cd {workdir}")
    lines.append(executable)
    return _write_and_submit(
        script_name or _default_script_name(batch_options, ".qsub"), lines, "qsub", dry_run,
    )


SUBMITTERS = {
    "uiuc_cc": submit_batch_file_uiuc_cc,
    "delta": submit_batch_file_delta,
    "aurora": submit_batch_file_aurora,
}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Write and submit a SLURM/PBS batch script (command after `--`).",
        usage="%(prog)s --site SITE [options] (-- COMMAND ... | --tasks-file FILE)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--site", required=True, choices=SITES)
    p.add_argument("--job-name", default="blg")
    p.add_argument("--nodes", type=int, default=1)
    p.add_argument(
        "--ntasks",
        type=int,
        default=None,
        help="Scheduler tasks (default: 1, or the number of commands in --tasks-file).",
    )
    p.add_argument("--cpus-per-task", type=int, default=1)
    p.add_argument("--gpus-per-task", type=int, default=None)
    p.add_argument("--mem", default=None, help="SLURM --mem (e.g. 64g).")
    p.add_argument("--walltime", default="12:00:00", help="HH:MM:SS (default: 12:00:00).")
    p.add_argument(
        "--partition",
        "--queue",
        default=os.environ.get("BLG_HPC_PARTITION"),
        help="SLURM partition / PBS queue (default: $BLG_HPC_PARTITION).",
    )
    p.add_argument(
        "--account",
        default=os.environ.get("BLG_HPC_ACCOUNT"),
        help="Allocation to charge (default: $BLG_HPC_ACCOUNT).",
    )
    p.add_argument(
        "--filesystems",
        default="flare",
        help="PBS filesystems resource (aurora only; default: flare).",
    )
    p.add_argument(
        "--module",
        action="append",
        default=None,
        help="Module to load (repeatable; default: site-specific).",
    )
    p.add_argument(
        "--env",
        default=None,
        help=(
            "Conda env name (default: $BLG_CONDA_ENV or blg_uq); on aurora the "
            "path of a venv activate script (default: $BLG_VENV_ACTIVATE)."
        ),
    )
    p.add_argument(
        "--workdir",
        default=None,
        help="Directory to cd into before running (default: current directory on aurora).",
    )
    p.add_argument(
        "--batch-option",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Extra scheduler directive, e.g. --batch-option=--constraint=a100 (repeatable).",
    )
    p.add_argument(
        "--tasks-file",
        default=None,
        help="File with one shell command per line, distributed over --ntasks ranks.",
    )
    p.add_argument("--dry-run", action="store_true", help="Write and print the script; do not submit.")
    return p


def _slurm_options(args, ntasks: int) -> dict:
    opts = {
        "--job-name": args.job_name,
        "--nodes": args.nodes,
        "--ntasks": ntasks,
        "--cpus-per-task": args.cpus_per_task,
        "--time": args.walltime,
        "--output": f"{args.job_name}_%j.log",
    }
    optional = {
        "--partition": args.partition,
        "--account": args.account,
        "--mem": args.mem,
        "--gpus-per-task": args.gpus_per_task,
    }
    opts.update({k: v for k, v in optional.items() if v is not None})
    return opts


def _pbs_options(args, ntasks: int) -> dict:
    select = f"select={args.nodes}:ncpus={math.ceil(ntasks * args.cpus_per_task / args.nodes)}"
    if args.gpus_per_task:
        select += f":ngpus={math.ceil(ntasks * args.gpus_per_task / args.nodes)}"
    resources = [select, f"walltime={args.walltime}"]
    if args.filesystems:
        resources.append(f"filesystems={args.filesystems}")
    opts = {"-N": args.job_name, "-l": ",".join(resources)}
    if args.account:
        opts["-A"] = args.account
    if args.partition:
        opts["-q"] = args.partition
    return opts


def _parse_batch_options(items: list[str]) -> dict:
    out = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise ValueError(f"--batch-option expects KEY=VALUE, got {item!r}")
        out[key] = value
    return out


def main(argv: list[str] | None = None) -> str:
    argv = list(sys.argv[1:] if argv is None else argv)
    command: list[str] = []
    if "--" in argv:
        split = argv.index("--")
        argv, command = argv[:split], argv[split + 1:]

    p = _build_parser()
    args = p.parse_args(argv)
    if bool(command) == bool(args.tasks_file):
        p.error("give exactly one of `-- COMMAND ...` or --tasks-file")

    if args.tasks_file:
        tasks_file = Path(args.tasks_file).resolve()
        ntasks = args.ntasks or len(load_tasks(str(tasks_file)))
        executable = f"python {TASK_RUNNER} --tasks-file {tasks_file}"
        if ntasks > 1:
            launcher = "srun" if args.site != "aurora" else f"mpiexec -n {ntasks}"
            executable = f"{launcher} {executable}"
    else:
        ntasks = args.ntasks or 1
        executable = shlex.join(command)

    if args.site == "aurora":
        batch_options = _pbs_options(args, ntasks)
        env = args.env or os.environ.get("BLG_VENV_ACTIVATE")
        workdir = args.workdir or os.getcwd()
    else:
        batch_options = _slurm_options(args, ntasks)
        env = args.env or os.environ.get("BLG_CONDA_ENV", DEFAULT_CONDA_ENV)
        workdir = args.workdir
    try:
        batch_options.update(_parse_batch_options(args.batch_option))
    except ValueError as exc:
        p.error(str(exc))
    batch_options["modules"] = args.module if args.module is not None else SITE_MODULES[args.site]

    return SUBMITTERS[args.site](
        executable, batch_options, env, workdir=workdir, dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
