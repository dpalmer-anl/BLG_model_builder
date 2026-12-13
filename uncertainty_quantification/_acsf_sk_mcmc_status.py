#!/usr/bin/env python3
"""Read-only status for the ACSF_hoppings_sk MCMC fill + replot pipeline.

Does not delete or rewrite ensemble pickles. Uses file size only
(same thresholds as the fill runner) so it stays fast.

Usage (from uncertainty_quantification/, WSL)::

    python _acsf_sk_mcmc_status.py
    watch -n 30 python _acsf_sk_mcmc_status.py
"""
from __future__ import annotations

import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAMILY = "ACSF_hoppings_sk"
M_GRID = [6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
W_GRID = [0, 1, 2, 3, 4, 5, 6]
T_GRID = [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 5.0]
NOHUP = HERE / "_run_acsf_sk_mcmc_nohup.out"
LOG = HERE / "_run_acsf_sk_mcmc_local.log"
JOB_LOG_DIR = HERE / "_run_acsf_sk_mcmc_local_logs"
TOTAL = len(M_GRID) * len(W_GRID) * len(T_GRID)

_RE_PROC = re.compile(
    r"run_MCMC\.py\s+-m\s+ACSF_hoppings_sk\s+-M\s+(\d+)\s+-W\s+(\d+)\s+-B\s+([0-9.]+)"
)
_RE_RESUME = re.compile(
    r"_resume_acsf_sk_mcmc\.sh|_run_acsf_sk_mcmc_local\.py|plot_bayes_factor\.py"
)
_RE_OK = re.compile(r"\[\d+/\d+\] ok\s+")
_RE_FAIL = re.compile(r"\[\d+/\d+\] FAIL rc=(-?\d+)")


def pkl_path(M: int, W: int, tw: float) -> Path:
    name = f"{FAMILY}_M_{int(M)}_W_{int(W)}"
    return HERE / "ensembles" / name / f"{name}_ensemble_T_{tw}.pkl"


def looks_complete(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size >= 80_000_000
    except OSError:
        return False


def _ps_lines() -> list[str]:
    try:
        out = subprocess.check_output(
            ["ps", "-eo", "pid,etime,pcpu,cmd"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return []
    return [ln for ln in out.splitlines() if _RE_RESUME.search(ln) or _RE_PROC.search(ln)]


def _stage(ps_lines: list[str]) -> str:
    if any("plot_bayes_factor.py --calculate" in ln for ln in ps_lines):
        return "calculating calibration metrics"
    if any("plot-rmse-hyperparams" in ln or "plot-likelihood-hyperparams" in ln for ln in ps_lines):
        return "replotting RMSE / likelihood"
    if any("run_MCMC.py" in ln for ln in ps_lines):
        return "MCMC fill (workers running)"
    if any("_run_acsf_sk_mcmc_local.py" in ln or "_resume_acsf_sk_mcmc.sh" in ln for ln in ps_lines):
        return "pipeline alive (between jobs or waiting)"
    if NOHUP.is_file() and "=== done " in NOHUP.read_text(encoding="utf-8", errors="replace"):
        return "finished"
    return "not running"


def _tail(path: Path, n: int = 8) -> list[str]:
    if not path.is_file():
        return []
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:]
    except OSError:
        return []


def main() -> int:
    complete: dict[tuple[int, int], int] = defaultdict(int)
    n_complete = 0
    for M in M_GRID:
        for W in W_GRID:
            for tw in T_GRID:
                if looks_complete(pkl_path(M, W, tw)):
                    complete[(M, W)] += 1
                    n_complete += 1
    n_missing = TOTAL - n_complete
    m13_done = sum(complete[(13, W)] for W in W_GRID)
    m13_tot = len(W_GRID) * len(T_GRID)

    ps_lines = _ps_lines()
    inflight = []
    for ln in ps_lines:
        m = _RE_PROC.search(ln)
        if m:
            inflight.append(f"M={m.group(1)} W={m.group(2)} T={m.group(3)}")

    ok = fail = 0
    fail_rc: Counter[str] = Counter()
    if LOG.is_file():
        for line in LOG.read_text(encoding="utf-8", errors="replace").splitlines():
            if _RE_OK.search(line):
                ok += 1
            fm = _RE_FAIL.search(line)
            if fm:
                fail += 1
                fail_rc[fm.group(1)] += 1

    print(f"stage: {_stage(ps_lines)}")
    print(f"ensembles: {n_complete}/{TOTAL} complete  ({n_missing} missing)")
    print(f"M=13: {m13_done}/{m13_tot} complete")
    print("M=13 by W:", " ".join(f"W{W}={complete[(13, W)]}/{len(T_GRID)}" for W in W_GRID))
    if inflight:
        print("running now:", ", ".join(inflight))
    else:
        print("running now: none")
    extra = f"  rc={dict(fail_rc)}" if fail_rc else ""
    print(f"logged this session: {ok} ok, {fail} failed{extra}")
    print()
    print("recent nohup:")
    for line in _tail(NOHUP, 10):
        print(" ", line)
    if JOB_LOG_DIR.is_dir() and inflight:
        print()
        print("in-flight job logs:")
        for spec in inflight:
            parts = dict(p.split("=", 1) for p in spec.split())
            log = JOB_LOG_DIR / f"M{parts['M']}_W{parts['W']}_T{parts['T']}.log"
            last = _tail(log, 3)
            print(f"  {log.name}: {last[-1] if last else '(empty)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
