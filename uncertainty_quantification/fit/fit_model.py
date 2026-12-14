#!/usr/bin/env python3
"""Fit POD_energy / ACSF_hoppings_sk / MK / LETB / classical-potential models and cache best-fit parameters.

Examples::

    python fit_model.py --models POD_energy --POD-index 9
    python fit_model.py --models ACSF_hoppings_sk -M 10 -W 6
    python fit_model.py --models MK LETB LETB_interlayer LETB_intralayer_NN_val_2   # tight-binding
    python fit_model.py --models REBO+DRIP Tersoff+DRIP --fit-maxiter 100   # classical
    python fit_model.py --models REBO+Kolmogorov_Crespi --refit             # ignore cached/shipped fit

Outputs go under ``$BLG_RESULTS_DIR`` (default ``<repo>/results``).
"""
from blg_model_builder.fitting.fit_cli import main
from blg_model_builder.paths import enter_results_dir

if __name__ == "__main__":
    enter_results_dir()
    main()
