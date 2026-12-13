#!/usr/bin/env python3
import os
import sys
import traceback
from pathlib import Path

UQ = Path(__file__).resolve().parent
os.chdir(UQ)
sys.path.insert(0, str(UQ))

from visualizations.plot_tblg_strain_fields_twist import main

if __name__ == "__main__":
    argv = sys.argv[1:] or [
        "--trajectories-dir",
        "trajectories/relaxation/POD_energy_POD_index_15_8bb97b2162397248",
        "--n-workers",
        "2",
    ]
    try:
        raise SystemExit(main(argv))
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
