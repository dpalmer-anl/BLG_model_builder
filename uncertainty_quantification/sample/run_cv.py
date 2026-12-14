#!/usr/bin/env python3
"""Grouped k-fold cross-validation of ACSF_hoppings_sk, MK / LETB, POD_energy and classical potentials.

Examples::

    python run_cv.py --family acsf --n-splits 7
    python run_cv.py --family pod --jobs 8
    python run_cv.py --family tb --tb-models MK LETB_interlayer LETB_intralayer_NN_val_2
    python run_cv.py --family classical --classical-models REBO+DRIP Tersoff --fit-maxiter 30

Outputs (``ensembles/cv/`` by default) go under ``$BLG_RESULTS_DIR``
(default ``<repo>/results``).
"""
from blg_model_builder.paths import enter_results_dir
from blg_model_builder.sampling.cross_validation import main

if __name__ == "__main__":
    enter_results_dir()
    main()
