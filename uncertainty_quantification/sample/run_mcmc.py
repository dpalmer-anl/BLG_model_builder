#!/usr/bin/env python3
"""Sample a parameter ensemble of one model with emcee MCMC.

Examples::

    python run_mcmc.py -m POD_energy --POD-index 9 -B 0.1 --parallel
    python run_mcmc.py -m ACSF_hoppings_sk -M 9 -W 6 -B 1.0
    python run_mcmc.py -m MK -B 0.1                           # Moon-Koshino hoppings
    python run_mcmc.py -m LETB_intralayer --nn-val 2 -B 0.1   # LETB, LETB_interlayer, ...
    python run_mcmc.py -m REBO+DRIP -B 1.0 --parallel          # classical potentials
    python run_mcmc.py -m REBO+Kolmogorov_Crespi+LJ_continuum  # same ensemble as REBO+KC

Classical models: Tersoff, Kolmogorov_Crespi, DRIP, Tersoff+Kolmogorov_Crespi, Tersoff+DRIP,
REBO+Kolmogorov_Crespi, REBO+DRIP (needs a best-fit from ``fit_model.py`` or the shipped
seed).  ``+LJ_continuum`` names share the ensemble of their base model.

Outputs (``ensembles/<model>/``) go under ``$BLG_RESULTS_DIR``
(default ``<repo>/results``).
"""
from blg_model_builder.paths import enter_results_dir
from blg_model_builder.sampling.mcmc import main

if __name__ == "__main__":
    enter_results_dir()
    main()
