"""Calibrate Heston to one snapshot of SPY calls and compare it with Black-Scholes.

    python download_spy.py     # writes data/ (needs yfinance)
    python main.py             # prints the results, writes outputs/smiles.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from heston import BlackScholes, HestonCalibrator, HestonPricer, MarketData

DATA = Path("data")
HOLD_OUT_EVERY = 5


def model_ivs(market, params):
    prices = HestonPricer(market.S0, market.r, market.q).call_prices_vectorized(
        market.strikes, market.maturities, params)
    return np.array([
        BlackScholes.implied_vol(p, market.S0, K, T, market.r, market.q)
        for p, K, T in zip(prices, market.strikes, market.maturities)])


def rmse(model, market):
    """Implied-volatility error, in volatility points."""
    return 100 * np.sqrt(np.mean((model - market.market_ivs) ** 2))


def report(fit, test, params):
    days = fit.df["maturity_days"]
    flat = fit.market_ivs.mean()
    by_maturity = fit.df.groupby(days)["implied_volatility"].mean()
    print(f"\n{'Model':34}{'fitted':>10}{'held out':>10}")
    print(f"{'One volatility':34}{rmse(flat, fit):10.2f}{rmse(flat, test):10.2f}")
    print(f"{'One volatility per maturity':34}"
          f"{rmse(days.map(by_maturity).values, fit):10.2f}"
          f"{rmse(test.df['maturity_days'].map(by_maturity).values, test):10.2f}")
    print(f"{'Heston (5 parameters)':34}"
          f"{rmse(model_ivs(fit, params), fit):10.2f}{rmse(model_ivs(test, params), test):10.2f}")


def plot(market, params, path):
    ivs = model_ivs(market, params)
    days = market.df["maturity_days"].values
    available = np.unique(days)
    chosen = [available[np.abs(available - t).argmin()] for t in (14, 31, 73, 136, 197, 367)]
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True, sharey=True)
    for ax, d in zip(axes.flat, chosen):
        m = days == d
        ax.plot(market.strikes[m] / market.S0, 100 * market.market_ivs[m], "o",
                ms=3.5, color="#9aa5b1", label="Market")
        ax.plot(market.strikes[m] / market.S0, 100 * ivs[m], color="#1f4e79", lw=1.8, label="Heston")
        ax.set_title(f"{d} days", fontsize=10)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0, 0].legend(frameon=False)
    fig.supxlabel("Strike / spot", fontsize=10)
    fig.supylabel("Implied volatility (%)", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)


def main():
    market = MarketData.from_yahoo(DATA / "spy_options_market.csv", DATA / "spy_options_metadata.json")
    print(market)
    held_out = np.arange(len(market.strikes)) % HOLD_OUT_EVERY == 0
    fit, test = market.subset(~held_out), market.subset(held_out)

    result = HestonCalibrator(fit).calibrate(method="lm")
    print(result)
    report(fit, test, result.params)
    plot(market, result.params, Path("outputs/smiles.png"))


if __name__ == "__main__":
    main()
