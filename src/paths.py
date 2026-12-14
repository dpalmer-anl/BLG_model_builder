"""Filesystem locations shared by the library and the workflow scripts.

* ``DATA_DIR``      -- training / validation data shipped with the repository.
* ``results_dir()`` -- root for everything the workflows generate
  (``best_fit_params/``, ``ensembles/``, ``calibration_metrics/``, ...).
  Defaults to ``<repo>/results``; set ``BLG_RESULTS_DIR`` to put it elsewhere
  (for example on a scratch filesystem on an HPC system).
* ``enter_results_dir()`` -- ``chdir`` into the results root.  The workflow
  scripts use relative output paths such as ``ensembles/<model>/`` and call this
  once at start-up so that those paths resolve inside the results root.
"""
from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
DATA_DIR = REPO_ROOT / "data"
POD_SEARCH_DIR = DATA_DIR / "pod_hyperparam_search"


def results_dir() -> Path:
    """Return (and create) the root directory for generated output."""
    root = Path(os.environ.get("BLG_RESULTS_DIR", REPO_ROOT / "results")).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    return root


def enter_results_dir() -> Path:
    """``chdir`` into :func:`results_dir` and return it."""
    root = results_dir()
    os.chdir(root)
    return root
