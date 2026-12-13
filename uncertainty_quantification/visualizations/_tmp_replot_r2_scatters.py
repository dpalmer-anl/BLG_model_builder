#!/usr/bin/env python3
"""Replot only correlation scatters (with R²) from cached metrics."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from plot_ph_asymmetry_vs_structure import (  # noqa: E402
    METRIC_SPECS,
    _load_cache,
    plot_scatter,
)

DIRS = [
    HERE.parent
    / "bands"
    / "propagation_mean_tb"
    / "POD_energy_POD_index_15_8bb97b2162397248"
    / "T0.1"
    / "ACSF_hoppings_sk_M_9_W_6_tbT0.25"
    / "theta0.99deg",
    HERE.parent
    / "bands"
    / "propagation"
    / "POD_energy_POD_index_15_8bb97b2162397248"
    / "T0.1"
    / "ACSF_hoppings_sk_M_9_W_6_tbT0.25",
]


def main() -> int:
    for d in DIRS:
        cache = d / "ph_asymmetry_structure_metrics.npz"
        if not cache.is_file():
            print(f"skip (no cache yet): {d}")
            continue
        records = _load_cache(cache)
        for attr, _short, xlabel in METRIC_SPECS:
            plot_scatter(
                records,
                x_attr=attr,
                xlabel=xlabel,
                out_path=d / f"ph_asymmetry_vs_{attr}.png",
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
