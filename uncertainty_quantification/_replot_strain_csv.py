#!/usr/bin/env python3
"""Replot strain figures from existing CSV (updated SP-strain ylabel)."""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

UQ = Path(__file__).resolve().parent
os.chdir(UQ)
sys.path.insert(0, str(UQ))

from visualizations.plot_tblg_strain_fields_twist import (
    AngleStrainStats,
    write_strain_figures,
)


def load_csv(path: Path):
    stats = []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            st = AngleStrainStats(
                theta=float(row["theta_deg"]), n=int(float(row["n"]))
            )
            for k, v in row.items():
                if k in ("theta_deg", "n"):
                    continue
                if k.endswith("_mean"):
                    st.mean[k[: -len("_mean")]] = float(v)
                elif k.endswith("_std"):
                    st.std[k[: -len("_std")]] = float(v)
            stats.append(st)
    return stats


def main() -> int:
    csv_path = (
        UQ
        / "trajectories/relaxation/POD_energy_POD_index_15_8bb97b2162397248"
        / "T0.1"
        / "strain_field_metrics_vs_twist.csv"
    )
    if not csv_path.is_file():
        print(f"missing {csv_path}", file=sys.stderr)
        return 1
    stats = load_csv(csv_path)
    out_dir = csv_path.parent
    write_strain_figures(stats, out_dir, dpi=150)
    print(f"Replotted from {csv_path} (n={stats[0].n} at θ={stats[0].theta})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
