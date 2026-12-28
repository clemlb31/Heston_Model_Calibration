import numpy as np
import pytest

from heston import BlackScholes, HestonParams, HestonPricer

SPY_LIKE = HestonParams(v0=0.018, kappa=10.45, theta=0.0207, sigma=1.004, rho=-0.663)


def monte_carlo_call(S0, K, T, r, q, p, n_paths=200_000, n_steps=400, seed=0):
    """Full-truncation Euler scheme, an independent check of the Fourier price."""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    x, v = np.full(n_paths, np.log(S0)), np.full(n_paths, p.v0)
    for _ in range(n_steps):
        z1 = rng.standard_normal(n_paths)
        z2 = p.rho * z1 + np.sqrt(1 - p.rho**2) * rng.standard_normal(n_paths)
        vp = np.maximum(v, 0)
        x += (r - q - vp / 2) * dt + np.sqrt(vp * dt) * z1
        v += p.kappa * (p.theta - vp) * dt + p.sigma * np.sqrt(vp * dt) * z2
    payoff = np.exp(-r * T) * np.maximum(np.exp(x) - K, 0)
    return payoff.mean(), payoff.std() / np.sqrt(n_paths)


@pytest.mark.parametrize("K", [90, 100, 110])
def test_matches_monte_carlo(K):
    p = HestonParams(v0=0.04, kappa=1.5, theta=0.05, sigma=0.4, rho=-0.7)
    price, err = monte_carlo_call(100, K, 0.5, 0.03, 0.01, p)
    assert HestonPricer(100, 0.03, 0.01).call_price(K, 0.5, p) == pytest.approx(price, abs=4 * err)


@pytest.mark.parametrize("T", [15 / 365, 0.25, 2.0])
def test_reduces_to_black_scholes_without_vol_of_vol(T):
    p = HestonParams(v0=0.04, kappa=1.0, theta=0.04, sigma=1e-3, rho=0.0)
    K = np.array([85.0, 100.0, 115.0])
    prices = HestonPricer(100, 0.03, 0.01).call_prices_vectorized(K, np.full(3, T), p)
    np.testing.assert_allclose(prices, BlackScholes.price(100, K, T, 0.03, 0.01, 0.2), atol=1e-4)


def test_short_maturity_prices_are_converged():
    """Regression test: a fixed upper bound of 100 truncated the Fourier integral.

    At 15 days it moved prices by up to $0.29 on SPY and produced implied
    volatilities of zero on deep in-the-money strikes.
    """
    K = np.arange(400.0, 536.0, 5.0)
    T = np.full(len(K), 15 / 365.25)
    default = HestonPricer(467.41, 0.05, 0.013).call_prices_vectorized(K, T, SPY_LIKE)
    fine = HestonPricer(467.41, 0.05, 0.013, du=0.05, u_cap=20_000, tail_tol=1e-12)
    np.testing.assert_allclose(default, fine.call_prices_vectorized(K, T, SPY_LIKE), atol=1e-4)
    assert np.all(np.diff(default) < 0)  # decreasing in strike
    assert np.all(np.diff(default, 2) > -1e-4)  # convex in strike
