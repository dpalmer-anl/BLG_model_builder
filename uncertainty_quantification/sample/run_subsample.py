#!/usr/bin/env python3
"""Build a subsampling (refit-on-random-subsets) ensemble of one model.

Examples::

    python run_subsample.py -m POD_energy --POD-index 9 --p-values 0.2 0.5 0.8
    python run_subsample.py -m ACSF_hoppings_sk -M 9 -W 6 -p 0.5 -n 30
    python run_subsample.py -m MK -p 0.5 -n 30                          # also LETB*
    python run_subsample.py -m REBO+DRIP -p 0.5 -n 30 --fit-maxiter 30   # classical potentials

Outputs (``ensembles/<model>/``) go under ``$BLG_RESULTS_DIR``
(default ``<repo>/results``).
"""
from blg_model_builder.paths import enter_results_dir
from blg_model_builder.sampling.subsample import main

if __name__ == "__main__":
    enter_results_dir()
    main()
