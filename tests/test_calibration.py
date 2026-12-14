"""Calibration metrics and model-selection criteria on synthetic ensembles."""
import numpy as np
import pytest

from blg_model_builder.analysis import calibration as cal
from blg_model_builder.analysis import model_selection as ms


def _ensemble(n_obs=200, n_members=100, spread=1.0, seed=0):
    """Observations ~ N(0, 1); forecasts ~ N(0, spread**2) for every observation."""
    rng = np.random.default_rng(seed)
    obs = rng.normal(size=n_obs)
    forecasts = rng.normal(scale=spread, size=(n_obs, n_members))
    return obs, forecasts


def test_calibrated_ensemble_has_small_miscalibration():
    obs, fc = _ensemble(spread=1.0)
    assert cal.miscalibration_area(obs, fc) < 0.1


def test_overconfident_ensemble_is_more_miscalibrated():
    obs, calibrated = _ensemble(spread=1.0)
    _, overconfident = _ensemble(spread=0.1)
    assert cal.miscalibration_area(obs, overconfident) > cal.miscalibration_area(obs, calibrated)


def test_crps_of_perfect_ensemble_is_zero():
    obs = np.linspace(-1, 1, 10)
    fc = np.repeat(obs[:, None], 5, axis=1)
    assert cal.crps_ensemble(obs, fc) == pytest.approx(0.0, abs=1e-12)


def test_nll_decreases_when_prediction_improves():
    y = np.zeros(50)
    sigma = np.full(50, 0.5)
    assert cal.mean_gaussian_nll(y, y, sigma) < cal.mean_gaussian_nll(y, y + 1.0, sigma)


def test_scalar_metrics_keys():
    obs, fc = _ensemble()
    out = cal.scalar_metrics(fc.T, obs)
    assert set(out) == set(cal.CALIBRATION_METRICS)


def test_information_criteria():
    # RMSE: sqrt(C / n); AIC: 2k + 2C/T; BIC adds k ln(n) in place of 2k.
    assert ms.rmse_from_cost(4.0, n=100) == pytest.approx(0.2)
    assert ms.aic_from_cost(3.0, k=5, T=1.5) == pytest.approx(10.0 + 4.0)
    bic = ms.bic_from_cost(3.0, n=100, k=5, T=1.5)
    lnl = ms.ln_normalized_likelihood_from_cost(3.0, n=100, T=1.5)
    assert bic == pytest.approx(5 * np.log(100) - 2 * lnl)


def test_information_criteria_reject_invalid_input():
    assert np.isnan(ms.rmse_from_cost(-1.0, n=10))
    assert np.isnan(ms.aic_from_cost(1.0, k=0, T=1.0))
    assert np.isnan(ms.bic_from_cost(1.0, n=1, k=2, T=1.0))
