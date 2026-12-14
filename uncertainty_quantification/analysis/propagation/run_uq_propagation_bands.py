#!/usr/bin/env python3
"""Band structures of UQ-relaxed TBLG with an ACSF_hoppings_sk hopping ensemble.

Run after ``run_uq_propagation_relaxation.py`` with the same ``--models`` /
``--twist-angle``.

Examples::

    python run_uq_propagation_bands.py --models 'POD_energy_POD_index*' --twist-angle 9.43
    python run_uq_propagation_bands.py --models REBO+DRIP+LJ_continuum --twist-angle 9.43
    python run_uq_propagation_bands.py --models POD_energy_POD_index_15_8bb97b2162397248 \\
        --twist-angle 2.88 --arpes-ky-path

Outputs (``bands/`` by default) go under ``$BLG_RESULTS_DIR`` (default ``<repo>/results``).
"""
from blg_model_builder.analysis.bands import main
from blg_model_builder.paths import enter_results_dir

if __name__ == "__main__":
    enter_results_dir()
    main()
