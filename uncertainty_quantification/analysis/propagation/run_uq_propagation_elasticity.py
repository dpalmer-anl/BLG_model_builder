#!/usr/bin/env python3
"""Elastic constants of AB / AA bilayer graphene propagated through a POD_energy or classical-potential ensemble.

Examples::

    python run_uq_propagation_elasticity.py --models 'POD_energy_POD_index*' --n-samples 100 --include-dft
    python run_uq_propagation_elasticity.py --models REBO+DRIP REBO+DRIP+LJ_continuum --n-samples 100
    python run_uq_propagation_elasticity.py --models POD_energy_POD_index_15_8bb97b2162397248 --no-plots

Outputs (plots and summary JSON under ``--figures-dir``) go under
``$BLG_RESULTS_DIR`` (default ``<repo>/results``).
"""
from blg_model_builder.analysis.elasticity import main
from blg_model_builder.paths import enter_results_dir

if __name__ == "__main__":
    enter_results_dir()
    main()
