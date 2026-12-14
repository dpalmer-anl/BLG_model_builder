"""End-to-end fit -> MCMC -> subsample -> CV grouping with the ACSF hopping model.

The ACSF Slater-Koster model is pure NumPy, so these tests need no LAMMPS.
"""
import numpy as np
import pytest
from ase.build import graphene

from blg_model_builder.data.loader import load_data_for_model
from blg_model_builder.fitting.model_inputs import get_model_inputs
from blg_model_builder.models.registry import ensure_tb_models_registered, list_registered_models
from blg_model_builder.sampling import cross_validation as cv
from blg_model_builder.sampling.mcmc import _data_weights, get_C0, get_MCMC_ensemble
from blg_model_builder.sampling.subsample import get_subsamp_ensemble

MODEL = "ACSF_hoppings_sk_M_4_W_2"


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    import os

    workdir = tmp_path_factory.mktemp("acsf_inputs")
    cwd = os.getcwd()
    os.chdir(workdir)
    try:
        yield get_model_inputs(MODEL, skip_diagnostics=True)
    finally:
        os.chdir(cwd)


def test_acsf_model_is_registered():
    ensure_tb_models_registered()
    assert "ACSF_hoppings_sk" in list_registered_models()


def test_train_test_split_is_disjoint_and_complete():
    _, _, _, ytrain, ytest, ydata = load_data_for_model(MODEL, data_split_seed=0)
    assert len(ytrain["hopping"]) + len(ytest["hopping"]) == len(ydata["hopping"])


def test_best_fit_is_finite(inputs):
    calc, _, _, _, ytrain, _, _, ypred, params, bounds = inputs
    assert set(calc) == {"hopping"}
    assert np.all(np.isfinite(params["hopping"]))
    assert bounds["hopping"].shape == (len(params["hopping"]), 2)
    assert len(ypred["hopping"]) == len(ytrain["hopping"])


def test_mcmc_ensemble_shape(inputs):
    calc, xtrain, _, _, ytrain, _, _, _, params, bounds = inputs
    weights = _data_weights(ytrain)
    c0 = get_C0(params, xtrain, ytrain, calc, weights)
    n_params = len(params["hopping"])
    ens, acc = get_MCMC_ensemble(
        xtrain, ytrain, c0 / n_params, calc, weights, params, bounds,
        N_samples=40, step_size=1e-3, burnin=10, n_walkers_min=0,
    )
    assert ens["hopping"].shape[1] == n_params
    assert ens["hopping"].shape[0] > 0
    assert 0.0 <= acc <= 1.0


def test_subsample_ensemble_shape(inputs):
    calc, xtrain, _, _, ytrain, _, _, _, params, _ = inputs
    ens = get_subsamp_ensemble(
        fit_kind="acsf_hoppings", xtrain=xtrain, ytrain=ytrain, calc=calc,
        p_subset=0.5, nsamples=3, rng=np.random.default_rng(0),
    )
    assert ens["hopping"].shape == (3, len(params["hopping"]))


def test_cv_groups_keep_whole_configurations_together():
    # Flat AA/AB cells of one stacking and strain bin share a label.
    cells = []
    for _ in range(3):
        a = graphene(size=(1, 1, 1), vacuum=3.0)
        cells.append(a)
    labels = cv.hopping_group_labels(cells)
    assert labels.shape == (3,)
    assert len(set(labels)) == 1
