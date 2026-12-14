"""
pytest configuration for blg_model_builder.

Install the package in editable mode and run from any directory::

    pip install -e ".[test]"
    pytest -v                 # fast tests (no LAMMPS needed)
    pytest -v -m slow         # LAMMPS-backed POD test (needs LAMMPS_EXEC, see README)

Workflows write ``best_fit_params/``, ``ensembles/`` etc. relative to the
working directory, so every test runs inside its own temporary directory.
"""
import pytest


@pytest.fixture(autouse=True)
def _isolated_workdir(tmp_path, monkeypatch):
    """Run each test in an empty temporary directory."""
    monkeypatch.chdir(tmp_path)
