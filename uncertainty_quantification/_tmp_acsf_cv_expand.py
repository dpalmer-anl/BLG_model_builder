#!/usr/bin/env python3
"""Expand ACSF CV M/W grids until mean CV RMSE clearly rises with n_params."""
from __future__ import annotations

import csv
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

UQ = Path(__file__).resolve().parent
SRC = (UQ / "../src/CV_generate_ensemble.py").resolve()
SUMMARY = UQ / "ensembles/cv/ACSF_hoppings_sk_cv_summary.csv"
CV_PY = SRC


def _patch_grids(m_max: int, w_max: int) -> None:
    text = SRC.read_text(encoding="utf-8")
    text2, n1 = re.subn(
        r"ACSF_M_GRID = .+",
        f"ACSF_M_GRID = list(range(6, {m_max + 1}))  # M = 6 … {m_max}",
        text,
        count=1,
    )
    text2, n2 = re.subn(
        r"ACSF_W_GRID = .+",
        f"ACSF_W_GRID = list(range(0, {w_max + 1}))  # W = 0 … {w_max}",
        text2,
        count=1,
    )
    if n1 != 1 or n2 != 1:
        raise RuntimeError(f"Failed to patch grids (n1={n1}, n2={n2})")
    SRC.write_text(text2, encoding="utf-8")
    print(f"Patched ACSF grids: M=6..{m_max}, W=0..{w_max}", flush=True)


def _load_rows():
    rows = []
    with open(SUMMARY, newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append(
                {
                    "name": r["model_name"],
                    "n_params": int(float(r["n_params"])),
                    "rmse": float(r["rmse_mean"]),
                    "se": float(r["rmse_se"]),
                }
            )
    return rows


def _analyze(rows):
    rows = sorted(rows, key=lambda r: r["n_params"])
    best = min(rows, key=lambda r: r["rmse"])
    n_best = best["n_params"]
    # Models past the minimum: bin by n_params into coarse quantiles of the
    # high-complexity half and require a clear rise relative to the best.
    past = [r for r in rows if r["n_params"] > n_best]
    if len(past) < 8:
        return False, best, {
            "reason": f"only {len(past)} models with n_params > n_best={n_best}",
        }

    # Sort past by n_params; take last ~40% as the high-complexity tail.
    past_sorted = sorted(past, key=lambda r: r["n_params"])
    k = max(5, int(0.4 * len(past_sorted)))
    tail = past_sorted[-k:]
    mid = past_sorted[: max(5, len(past_sorted) // 3)]
    tail_mean = float(np.mean([r["rmse"] for r in tail]))
    mid_mean = float(np.mean([r["rmse"] for r in mid]))
    # Require: (1) high-n tail mean clearly above best, and
    # (2) high-n tail mean above the early-past mean (monotonic-ish rise).
    rise_vs_best = tail_mean - best["rmse"]
    rise_vs_mid = tail_mean - mid_mean
    # "Noticeable": at least ~15% relative rise vs best, and absolute rise
    # larger than a few typical SEs (~0.0005).
    ok = (
        rise_vs_best >= max(0.15 * best["rmse"], 5e-4)
        and rise_vs_mid >= max(0.05 * best["rmse"], 2e-4)
        and best["n_params"] < rows[-1]["n_params"]
    )
    info = {
        "n_models": len(rows),
        "n_past": len(past),
        "n_tail": len(tail),
        "best": best,
        "tail_mean": tail_mean,
        "mid_mean": mid_mean,
        "rise_vs_best": rise_vs_best,
        "rise_vs_mid": rise_vs_mid,
        "max_n": rows[-1]["n_params"],
        "max_name": rows[-1]["name"],
    }
    return ok, best, info


def _run_cv() -> None:
    cmd = [
        sys.executable,
        "-u",
        str(SRC),
        "--family",
        "acsf",
    ]
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(UQ), check=True)


def _replot() -> None:
    cmd = [
        sys.executable,
        "-u",
        str(UQ / "visualizations/plot_cv_rmse_hyperparams.py"),
        "--cv-dir",
        "ensembles/cv",
        "--family",
        "acsf",
    ]
    subprocess.run(cmd, cwd=str(UQ), check=True)


def main() -> None:
    # Start beyond current frontier and grow until the CV curve turns up.
    plan = [
        (25, 8),
        (30, 10),
        (35, 12),
        (40, 14),
        (45, 16),
        (50, 18),
    ]
    for m_max, w_max in plan:
        _patch_grids(m_max, w_max)
        _run_cv()
        rows = _load_rows()
        ok, best, info = _analyze(rows)
        print(
            f"\n=== after M≤{m_max}, W≤{w_max}: n={info.get('n_models')} "
            f"best={best['name']} rmse={best['rmse']:.6g} n={best['n_params']} ===",
            flush=True,
        )
        for k, v in info.items():
            if k == "best":
                continue
            print(f"  {k}: {v}", flush=True)
        _replot()
        if ok:
            print("\nClear minimum detected; stopping expansion.", flush=True)
            return
        print("No clear upturn yet; expanding further…", flush=True)

    print("Reached expansion plan end without a clear upturn.", flush=True)
    sys.exit(2)


if __name__ == "__main__":
    main()
