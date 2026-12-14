#!/usr/bin/env python3
"""Grid search over POD_energy descriptor hyperparameters.

Each grid point is fitted, relaxed on twisted bilayers and scored; results are
appended to ``pod_hyperparam_search.json`` / ``.csv``.

Examples::

    python pod_hyperparameter_search.py
    python pod_hyperparameter_search.py --fresh --level-of-theory MBD

Outputs go under ``$BLG_RESULTS_DIR`` (default ``<repo>/results``); ``main()``
enters that directory itself.
"""
from blg_model_builder.fitting.pod_search import main

if __name__ == "__main__":
    main()
