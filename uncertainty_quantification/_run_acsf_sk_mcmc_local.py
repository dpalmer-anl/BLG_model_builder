#!/usr/bin/env python3
"""Fill missing ACSF_hoppings_sk MCMC ensembles (all M, W including M=13).

Existing pickles are left in place.  M=13 is generated first, then any
missing temperatures on the standard T grid for M=6..15, W=0..6.
"""
from __future__ import annotations

import os
import pickle
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.chdir(HERE)

FAMILY = "ACSF_hoppings_sk"
M_GRID = [6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
W_GRID = [0, 1, 2, 3, 4, 5, 6]
T_GRID = [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 5.0]
LOG = HERE / "_run_acsf_sk_mcmc_local.log"
JOB_LOG_DIR = HERE / "_run_acsf_sk_mcmc_local_logs"
BLG_UQ_PYTHON = Path(
    os.environ.get(
        "BLG_UQ_PYTHON",
        "/home/dpalmer/miniconda3/envs/blg_uq/bin/python",
    )
)
SRC_DIR = HERE.parent / "src"
N_JOBS = int(os.environ.get("ACSF_SK_MCMC_N_JOBS", "4"))
_LOG_LOCK = threading.Lock()


def pkl_path(M: int, W: int, tw: float) -> Path:
    name = f"{FAMILY}_M_{int(M)}_W_{int(W)}"
    return HERE / "ensembles" / name / f"{name}_ensemble_T_{tw}.pkl"


def pkl_complete(path: Path) -> bool:
    """True if the pickle exists and has test-set hopping predictions.

    Full ACSF SK ensembles with ``ypred_samples_test`` are ~100 MB; MCMC
    checkpoints written before prediction evaluation are a few MB.
    """
    if not path.is_file():
        return False
    size = path.stat().st_size
    if size < 20_000_000:
        return False
    if size >= 80_000_000:
        return True
    try:
        with open(path, "rb") as fh:
            data = pickle.load(fh)
        ypt = data.get("ypred_samples_test")
        return isinstance(ypt, dict) and ypt.get("hopping") is not None
    except Exception:
        return False


def pending_jobs() -> list[tuple[int, int, float]]:
    jobs: list[tuple[int, int, float]] = []
    m_order = [13] + [m for m in M_GRID if m != 13]
    for M in m_order:
        for W in W_GRID:
            for tw in T_GRID:
                path = pkl_path(M, W, tw)
                if pkl_complete(path):
                    continue
                if path.is_file():
                    try:
                        path.unlink()
                    except OSError:
                        pass
                jobs.append((int(M), int(W), float(tw)))
    return jobs


def _env() -> dict:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    src = str(SRC_DIR)
    old_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = src if not old_pp else src + os.pathsep + old_pp
    return env


def run_one(
    python: str,
    i: int,
    n_total: int,
    M: int,
    W: int,
    tw: float,
) -> tuple[int, int, int, float, int, float]:
    cmd = [
        python,
        "run_MCMC.py",
        "-m",
        FAMILY,
        "-M",
        str(M),
        "-W",
        str(W),
        "-B",
        str(tw),
    ]
    line = f"[{i}/{n_total}] {' '.join(cmd)}"
    print(line, flush=True)
    JOB_LOG_DIR.mkdir(exist_ok=True)
    job_log = JOB_LOG_DIR / f"M{M}_W{W}_T{tw}.log"
    t0 = time.time()
    with open(job_log, "w", encoding="utf-8") as fh:
        fh.write(f"=== {line} ===\n")
        fh.flush()
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=_env())
    dt = time.time() - t0
    with _LOG_LOCK:
        with open(LOG, "a", encoding="utf-8") as fh:
            fh.write(f"{line}\n  rc={proc.returncode}  {dt:.1f}s\n")
    return i, M, W, tw, int(proc.returncode), dt


def main() -> int:
    jobs = pending_jobs()
    print(f"{len(jobs)} pending ACSF_hoppings_sk MCMC jobs", flush=True)
    if not jobs:
        return 0
    python = str(BLG_UQ_PYTHON if BLG_UQ_PYTHON.is_file() else Path(sys.executable))
    print(f"python={python}  concurrent_jobs={N_JOBS}", flush=True)
    n_fail = 0
    n_ok = 0
    with ThreadPoolExecutor(max_workers=max(1, N_JOBS)) as ex:
        futs = [
            ex.submit(run_one, python, i, len(jobs), M, W, tw)
            for i, (M, W, tw) in enumerate(jobs, 1)
        ]
        for fut in as_completed(futs):
            i, M, W, tw, rc, dt = fut.result()
            status = "ok" if rc == 0 else f"FAIL rc={rc}"
            msg = f"  [{i}/{len(jobs)}] {status}  {dt:.1f}s  {pkl_path(M, W, tw).name}"
            print(msg, flush=True)
            if rc != 0:
                n_fail += 1
            else:
                n_ok += 1
    print(f"done: {n_ok} ok, {n_fail} failed", flush=True)
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
