"""Moon-Koshino (``MK``) and local-environment (``LETB*``) tight-binding hopping models.

Covers name parsing, the hopping functions and descriptors, data loading, and the
fit -> MCMC -> subsample -> CV -> calibration -> bands workflow.  Everything is pure
NumPy (no LAMMPS).  The combined ``LETB`` fit takes about two minutes, so its fit test is
marked ``slow``.
"""
import os
import pickle
from pathlib import Path

import numpy as np
import pytest

from blg_model_builder.analysis import bands
from blg_model_builder.analysis.calibration import resolve_target_for_model
from blg_model_builder.analysis.ensemble_io import detect_target_from_model_name
from blg_model_builder.cli.model_names import expand_ensemble_model_name
from blg_model_builder.data.geom_tools import get_bilayer_atoms
from blg_model_builder.data.loader import load_data_for_model
from blg_model_builder.fitting.model_fit import fit_hopping_model
from blg_model_builder.fitting.model_inputs import get_model_inputs
from blg_model_builder.models.registry import (
    canonical_name,
    ensure_tb_models_registered,
    is_hopping_model,
    list_registered_models,
)
from blg_model_builder.models.tb_descriptors import (
    get_letb_hopping_descriptors,
    letb_interlayer_descriptors_array,
    get_disp,
)
from blg_model_builder.models.tb_models import (
    create_tb_model,
    letb_interlayer,
    letb_intralayer_t01,
    mk_hopping,
)
from blg_model_builder.paths import DATA_DIR
from blg_model_builder.sampling.mcmc import _data_weights, get_C0, get_MCMC_ensemble
from blg_model_builder.sampling.subsample import _resolve_fit_kind, get_subsamp_ensemble

TB_MODELS = {
    # canonical name -> number of parameters
    "MK": 3,
    "LETB_interlayer": 10,
    "LETB_intralayer_NN_val_1": 2,
    "LETB_intralayer_NN_val_2": 4,
    "LETB_intralayer_NN_val_3": 4,
    "LETB": 20,
}
FAST_MODELS = [m for m in TB_MODELS if m != "LETB"]


def _shipped(name):
    with np.load(DATA_DIR / "initial_params" / f"{name}_best_fit_params_estimate.npz") as f:
        return np.asarray(f["params"], float), np.asarray(f["bounds"], float)


# ---------------------------------------------------------------------------
# names / registry
# ---------------------------------------------------------------------------

def test_models_are_registered():
    ensure_tb_models_registered()
    names = list_registered_models()
    for base in ("ACSF_hoppings_sk", "MK", "LETB", "LETB_interlayer", "LETB_intralayer"):
        assert base in names


@pytest.mark.parametrize("alias, expected", [
    ("MK", "MK"),
    ("LETB", "LETB"),
    ("LETB_hoppings", "LETB"),
    ("LETB_interlayer", "LETB_interlayer"),
    ("interlayer_LETB", "LETB_interlayer"),
    ("LETB_intralayer_NN_val_2", "LETB_intralayer_NN_val_2"),
    ("intralayer_LETB_NN_val_3", "LETB_intralayer_NN_val_3"),
    ("intralayer_LETB", "LETB_intralayer_NN_val_1"),   # with nn_val=1 below
])
def test_canonical_names_and_aliases(alias, expected):
    assert canonical_name(alias, {"nn_val": 1}) == expected
    assert is_hopping_model(alias)


def test_name_wins_over_nn_val_hyperparameter():
    assert canonical_name("LETB_intralayer_NN_val_2", {"nn_val": 1}) == "LETB_intralayer_NN_val_2"


def test_bare_intralayer_requires_nn_val():
    with pytest.raises(ValueError):
        canonical_name("LETB_intralayer")
    assert canonical_name("LETB_intralayer", {"nn_val": 3}) == "LETB_intralayer_NN_val_3"


def test_unrelated_names_are_not_hopping_models():
    assert not is_hopping_model("Tersoff")
    assert not is_hopping_model("not_a_model")


def test_cli_name_expansion():
    class Args:
        pass
    assert expand_ensemble_model_name("MK", Args(), {}) == "MK"
    assert expand_ensemble_model_name("LETB_intralayer", Args(), {"nn_val": 2}) == "LETB_intralayer_NN_val_2"
    assert expand_ensemble_model_name("interlayer_LETB", Args(), {}) == "LETB_interlayer"
    with pytest.raises(ValueError):
        expand_ensemble_model_name("LETB_intralayer", Args(), {})


def test_target_and_fit_kind():
    for name in TB_MODELS:
        assert detect_target_from_model_name(name) == "hopping"
        assert resolve_target_for_model(name) == "hopping"
        assert _resolve_fit_kind(name) == "tb_hoppings"


# ---------------------------------------------------------------------------
# hopping functions / descriptors
# ---------------------------------------------------------------------------

def test_shipped_initial_params():
    for name, n in TB_MODELS.items():
        p, b = _shipped(name)
        assert p.shape == (n,)
        assert b.shape == (n, 2)
        assert np.all(p >= b[:, 0]) and np.all(p <= b[:, 1])


def test_mk_hopping_formula():
    a, b, c = _shipped("MK")[0]
    r = np.array([[1.42, 0.0, 0.0], [0.0, 0.0, 3.35], [2.0, 1.0, 3.0]])
    d = np.linalg.norm(r, axis=1)
    n2 = (r[:, 2] / d) ** 2
    # Moon-Koshino: V_pp-pi = a exp(-b (r - a0)), V_pp-sigma = c exp(-b (r - d0))
    v_pi = a * np.exp(-b * (d - 1.42))
    v_sigma = c * np.exp(-b * (d - 3.35))
    out = np.asarray(mk_hopping(r, np.array([a, b, c])))
    assert out.shape == (3,)
    assert np.all(np.isfinite(out))
    assert out[0] == pytest.approx(a, rel=1e-6)   # purely in-plane bond at r = a0
    assert out[1] == pytest.approx(c, rel=1e-6)   # purely vertical bond at r = d0
    expected = v_pi * (1 - n2) + v_sigma * n2
    assert out[2] == pytest.approx(expected[2], rel=1e-6)


def test_letb_functions_accept_empty_input():
    assert np.asarray(letb_intralayer_t01(np.zeros((0, 1)), np.array([-2.7, 0.1]))).size == 0
    assert np.asarray(letb_interlayer(np.zeros((0, 3)), _shipped("LETB_interlayer")[0])).size == 0


@pytest.fixture(scope="module")
def ab_bilayer():
    return get_bilayer_atoms(3.35, 0.0)


def test_letb_descriptor_shapes(ab_bilayer):
    disp, i, j, di, dj = get_disp(ab_bilayer, cutoff=6.0, type="interlayer")
    dsc = letb_interlayer_descriptors_array(
        ab_bilayer.get_cell(), disp, ab_bilayer.positions, di, dj, i, j,
    )
    assert dsc.shape == (len(i), 3)
    assert np.allclose(dsc[:, 0], np.linalg.norm(disp, axis=1))
    dsc_all, (pi, pj, pv) = get_letb_hopping_descriptors(ab_bilayer, cutoff=6.0)
    assert dsc_all["n_intra"] + dsc_all["n_inter"] <= len(pi)
    assert pv.shape == (len(pi), 3)


@pytest.mark.parametrize("name", list(TB_MODELS))
def test_bloch_hamiltonian_is_hermitian_with_graphene_dirac_point(name, ab_bilayer):
    """H_k from the directed pair list (H + H†)/2 is Hermitian; MK/LETB keep the K-point bands of BLG."""
    model = create_tb_model(name)
    params, _ = _shipped(name)
    hop, i, j, v = model.hopping_pairs(ab_bilayer, params, r_cut=6.0)
    assert model.directed_pairs
    assert len(hop) == len(i) == len(j) == len(v)
    n = len(ab_bilayer)
    k = np.array([4.0 * np.pi / (3.0 * 2.46), 0.0, 0.0])
    h = np.zeros((n, n), dtype=complex)
    np.add.at(h, (i, j), np.asarray(hop) * np.exp(1j * (v @ k)))
    h = 0.5 * (h + h.conj().T)
    assert np.allclose(h, h.conj().T)
    ev = np.linalg.eigvalsh(h)
    assert np.all(np.isfinite(ev))
    if name in ("MK", "LETB"):
        # AB bilayer at K: two low-energy bands near the Dirac point, split-off bands ~ +-0.38 eV
        mid = np.mean(ev[1:3])
        assert abs(ev[1] - ev[2]) < 0.1
        assert abs((ev[3] - mid) - 0.38) < 0.1
        assert abs((mid - ev[0]) - 0.38) < 0.1


# ---------------------------------------------------------------------------
# data / fit
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", FAST_MODELS)
def test_load_data_for_model(name):
    xtr, xte, x, ytr, yte, y = load_data_for_model(name, data_split_seed=0)
    assert len(ytr["hopping"]) + len(yte["hopping"]) == len(y["hopping"])
    assert len(x["hopping"]) == len(y["hopping"])
    for xb, yb in zip(x["hopping"][:3], y["hopping"][:3]):
        n = len(yb)
        assert (xb.shape[0] if hasattr(xb, "shape") else n) == n


def test_load_data_for_aliases_matches_canonical():
    ref = load_data_for_model("LETB_interlayer", data_split_seed=0)[-1]["hopping"]
    alias = load_data_for_model("interlayer_LETB", data_split_seed=0)[-1]["hopping"]
    assert len(ref) == len(alias)
    assert all(np.array_equal(a, b) for a, b in zip(ref, alias))


@pytest.fixture(scope="module", params=FAST_MODELS)
def tb_inputs(request, tmp_path_factory):
    workdir = tmp_path_factory.mktemp("tb_" + request.param)
    cwd = os.getcwd()
    os.chdir(workdir)
    try:
        yield request.param, get_model_inputs(request.param, skip_diagnostics=True), workdir
    finally:
        os.chdir(cwd)


def test_fit_writes_cache_and_beats_estimate(tb_inputs):
    name, (calc, xtr, _, _, ytr, _, _, ypred, params, bounds), workdir = tb_inputs
    n = TB_MODELS[name]
    assert set(calc) == {"hopping"}
    assert params["hopping"].shape == (n,)
    assert bounds["hopping"].shape == (n, 2)
    assert np.all(np.isfinite(params["hopping"]))
    assert len(ypred["hopping"]) == len(ytr["hopping"])
    assert (workdir / "best_fit_params" / f"{name}_best_fit_params.npz").is_file()

    y = np.concatenate([np.ravel(b) for b in ytr["hopping"]])
    pred = np.concatenate([np.ravel(b) for b in ypred["hopping"]])
    p0, _ = _shipped(name)
    pred0 = np.concatenate([np.ravel(calc["hopping"](xb, p0)) for xb in xtr["hopping"]])
    assert np.sum((y - pred) ** 2) <= np.sum((y - pred0) ** 2) * (1.0 + 1e-6)


def test_cached_fit_is_reused(tb_inputs, monkeypatch, capsys):
    name, (_, _, _, _, _, _, _, _, params, _), workdir = tb_inputs
    monkeypatch.chdir(workdir)
    capsys.readouterr()
    again = get_model_inputs(name, skip_diagnostics=True)[8]
    assert "fitting" not in capsys.readouterr().out  # loaded from best_fit_params/
    assert np.array_equal(params["hopping"], again["hopping"])


def test_mcmc_ensemble_shape(tb_inputs):
    name, (calc, xtr, _, _, ytr, _, _, _, params, bounds), _ = tb_inputs
    weights = _data_weights(ytr)
    c0 = get_C0(params, xtr, ytr, calc, weights)
    n = TB_MODELS[name]
    assert np.isfinite(c0) and c0 > 0
    ens, acc = get_MCMC_ensemble(
        xtr, ytr, c0 / n, calc, weights, params, bounds,
        N_samples=20, step_size=1e-3, burnin=5, n_walkers_min=0,
    )
    assert ens["hopping"].shape[1] == n
    assert ens["hopping"].shape[0] > 0
    assert 0.0 <= acc <= 1.0


def test_subsample_ensemble_shape(tb_inputs):
    name, (calc, xtr, _, _, ytr, _, _, _, params, bounds), _ = tb_inputs
    ens = get_subsamp_ensemble(
        fit_kind="tb_hoppings", xtrain=xtr, ytrain=ytr, calc=calc,
        p_subset=0.5, nsamples=2, rng=np.random.default_rng(0),
        base_model=name, params0=params["hopping"], bounds0=bounds["hopping"], fit_maxiter=3,
    )
    assert ens["hopping"].shape == (2, TB_MODELS[name])


def test_fit_hopping_model_recovers_noise_free_parameters():
    rng = np.random.default_rng(1)
    model = create_tb_model("LETB_intralayer_NN_val_1")
    truth = np.array([-2.5, 0.2])
    x = [rng.uniform(1.3, 1.5, size=(30, 1)) for _ in range(4)]
    y = [np.asarray(model(xb, truth)) for xb in x]
    bounds = np.array([[-4.0, -1.0], [-1.0, 1.0]])
    p, pred = fit_hopping_model(model, x, y, np.array([-3.0, 0.0]), bounds, maxiter=200)
    assert np.allclose(p, truth, atol=1e-3)
    assert len(pred) == len(y)


# ---------------------------------------------------------------------------
# calibration / model selection / CV / bands
# ---------------------------------------------------------------------------

def _write_mcmc_pickle(name, inputs, T=0.1, n_steps=20):
    calc, xtr, xte, x, ytr, yte, y, ypred, params, bounds = inputs
    weights = _data_weights(ytr)
    c0 = get_C0(params, xtr, ytr, calc, weights)
    n = len(params["hopping"])
    ens, _ = get_MCMC_ensemble(
        xtr, ytr, T * c0 / n, calc, weights, params, bounds,
        N_samples=n_steps, step_size=1e-3, burnin=5, n_walkers_min=0,
    )
    from blg_model_builder.sampling.mcmc import evaluate_ensemble
    ypred_samples, _ = evaluate_ensemble(ens, xte, yte, calc)
    path = os.path.join("ensembles", name, f"{name}_ensemble_T_{T:g}.pkl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump({
            "ensemble": ens, "ypred_samples": ypred_samples, "ypred_samples_test": ypred_samples, "ydata": yte, "ydata_test": yte,
            "xdata": xte, "xdata_test": xte, "model_name": name, "ypred_bestfit": ypred,
        }, fh)
    return path


def test_calibration_and_model_selection_on_mcmc_ensemble(tb_inputs):
    name = tb_inputs[0]
    _write_mcmc_pickle(name, tb_inputs[1])
    from blg_model_builder.analysis.calibration import calculate_metrics_for_model
    from blg_model_builder.analysis.model_selection import criteria_at_min_miscalibration

    out = calculate_metrics_for_model(
        name, "mcmc", "hopping", ensemble_dir="ensembles", metrics_dir="calibration_metrics",
    )
    assert out is not None
    stats = criteria_at_min_miscalibration(
        os.path.join("calibration_metrics", f"calibration_{name}_mcmc_hopping.npz"),
        name, target="hopping", ensemble_dir="ensembles",
    )
    assert stats["k"] == TB_MODELS[name]
    assert np.isfinite(stats["bic"]) and np.isfinite(stats["aic"]) and np.isfinite(stats["rmse"])


def test_cv_groups_and_folds_for_tb_model():
    from blg_model_builder.sampling.cross_validation_tb import cv_tb_model

    payload = cv_tb_model(
        "LETB_intralayer_NN_val_1", n_splits=3, seed=42, out_dir=Path("cv"),
        skip_existing=False, fit_maxiter=5,
    )
    assert payload["family"] == "TB_hoppings"
    assert payload["n_params"] == 2
    assert len(payload["fold_rmse"]) == 3
    assert np.isfinite(payload["rmse_mean"])
    assert os.path.isfile(os.path.join("cv", "LETB_intralayer_NN_val_1_cv.pkl"))


def test_bands_name_parsing():
    assert bands._parse_tb_model_name("ACSF_hoppings_sk_M_9_W_6") == (9, 6, "ACSF_hoppings_sk_M_9_W_6")
    assert bands._parse_tb_model_name("MK") == (None, None, "MK")
    assert bands._parse_tb_model_name("interlayer_LETB") == (None, None, "LETB_interlayer")
    with pytest.raises(ValueError):
        bands._parse_tb_model_name("nonsense")


@pytest.mark.parametrize("name", ["MK", "LETB", "LETB_interlayer", "LETB_intralayer_NN_val_2"])
def test_build_bands_for_tb_models(name, ab_bilayer):
    params, _ = _shipped(name)
    kvec = np.array([[0.0, 0.0, 0.0], [4.0 * np.pi / (3.0 * 2.46), 0.0, 0.0]])
    atoms = ab_bilayer.copy()
    evals, fermi, evecs, lo, hi, idx, nper, arpes = bands._build_bands(
        atoms, params, kvec, None, None, 6.0, n_keep=2, tb_model=name,
    )
    assert evals.shape == (2, 4)
    assert np.all(np.isfinite(evals))
    assert np.isfinite(fermi)


@pytest.mark.slow
def test_letb_combined_fit_and_mcmc():
    calc, xtr, _, _, ytr, _, _, ypred, params, bounds = get_model_inputs("LETB", skip_diagnostics=True)
    assert params["hopping"].shape == (20,)
    weights = _data_weights(ytr)
    c0 = get_C0(params, xtr, ytr, calc, weights)
    ens, _ = get_MCMC_ensemble(
        xtr, ytr, c0 / 20, calc, weights, params, bounds,
        N_samples=5, step_size=1e-3, burnin=1, n_walkers_min=0,
    )
    assert ens["hopping"].shape[1] == 20
