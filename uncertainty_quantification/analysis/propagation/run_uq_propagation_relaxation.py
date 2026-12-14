#!/usr/bin/env python3
"""Relax twisted bilayer graphene with every member of a POD_energy or classical-potential ensemble.

Examples::

    python run_uq_propagation_relaxation.py --models 'POD_energy_POD_index*' --twist-angle 9.43
    srun python run_uq_propagation_relaxation.py \\
        --models POD_energy_POD_index_15_8bb97b2162397248 --twist-angle 2.88 --n-samples 100
    python run_uq_propagation_relaxation.py --models REBO+DRIP REBO+DRIP+LJ_continuum --twist-angle 9.43

Outputs (``trajectories/relaxation/`` by default) go under ``$BLG_RESULTS_DIR``
(default ``<repo>/results``).
"""
from blg_model_builder.analysis.relaxation import main
from blg_model_builder.paths import enter_results_dir

if __name__ == "__main__":
    enter_results_dir()
    main()
