import numpy as np
import pytest

from heston import HestonCalibrator, HestonParams, MarketData

TRUE = HestonParams(v0=0.04, kappa=1.5, theta=0.05, sigma=0.4, rho=-0.7)


def test_recovers_parameters_without_noise():
    market = MarketData.generate_synthetic(TRUE, n_strikes=10, noise=0.0)
    fit = HestonCalibrator(market).calibrate(method="lm")
    np.testing.assert_allclose(fit.params.to_array(), TRUE.to_array(), rtol=0.01)


def test_fit_reaches_the_noise_floor():
    np.random.seed(42)
    market = MarketData.generate_synthetic(TRUE, n_strikes=10, noise=0.003)
    fit = HestonCalibrator(market).calibrate(method="lm")
    assert fit.rmse_iv == pytest.approx(0.003, rel=0.25)
