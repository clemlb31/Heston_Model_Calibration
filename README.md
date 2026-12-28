# Heston Model Calibration

Calibration of the Heston stochastic-volatility model to listed SPY options, with semi-analytic Fourier pricing and three optimisers compared on the same data. Python, NumPy and SciPy only.

$$dS_t = (r-q)\,S_t\,dt + \sqrt{v_t}\,S_t\,dW^1_t \qquad dv_t = \kappa(\theta - v_t)\,dt + \sigma\sqrt{v_t}\,dW^2_t \qquad d\langle W^1, W^2\rangle_t = \rho\,dt$$

## What it does

- **Pricing.** Fourier inversion with the numerically stable form of the characteristic function (Albrecher et al., 2007). The integration range adapts to maturity, so 15-day options are priced as accurately as one-year ones.
- **Market data.** Builds one volatility surface per day from raw option chains: liquidity, moneyness, maturity and no-arbitrage filters, spot inferred from deep in-the-money calls.
- **Calibration.** Minimises vega-weighted price errors, which are first-order implied-volatility errors. One parameter set can be fitted jointly to several days, each keeping its own spot.
- **Optimisers.** Levenberg-Marquardt-style least squares (local), differential evolution (global), and a hybrid that refines the global solution locally.

## Quick start

```bash
git clone https://github.com/clemlb31/Heston_Model_Calibration.git
cd Heston_Model_Calibration
pip install -r requirements.txt
pytest
```

```python
from heston import HestonCalibrator, HestonParams, MarketData

true = HestonParams(v0=0.04, kappa=1.5, theta=0.05, sigma=0.4, rho=-0.7)
market = MarketData.generate_synthetic(true, n_strikes=10, noise=0.003)
print(HestonCalibrator(market).calibrate(method="lm"))
```

For real data, download the [SPY option chains 2019-2024](https://www.kaggle.com/datasets/shankerabhigyan/s-and-p500-options-spy-implied-volatility-2019-24) from Kaggle into `data/`, then run `python main.py` or open `calibration.ipynb`.

## Results

Recovering known parameters from 50 synthetic options with 0.3 volatility points of noise:

| Method | Evaluations | IV RMSE | v0 | kappa | theta | sigma | rho |
|---|---|---|---|---|---|---|---|
| True values | | | 0.0400 | 1.500 | 0.0500 | 0.400 | -0.700 |
| Least squares | 47 | 0.27% | 0.0398 | 1.348 | 0.0511 | 0.409 | -0.694 |
| Differential evolution | 3,183 | 0.27% | 0.0396 | 1.072 | 0.0545 | 0.397 | -0.695 |
| Hybrid | 1,810 | 0.27% | 0.0398 | 1.348 | 0.0511 | 0.409 | -0.694 |

All three reach the noise floor. They disagree on kappa and theta, which compensate each other when maturities stop at one year: a good fit does not mean the parameters are identified. Local least squares finds the same optimum as the hybrid with about 40 times fewer evaluations.

<!-- SPY-RESULTS: to be filled after re-running calibration.ipynb with the corrected pricer. Do not publish before. -->

## Tests

The pricer is checked against an independent Monte Carlo simulation, against Black-Scholes in the zero vol-of-vol limit, and for convergence at short maturities. The calibrator must recover known parameters without noise and reach the noise floor with it.

## Limits

- Constant interest rate and dividend yield (5% and 1.3% by default), not a term structure.
- Calls only, with the vendor's implied volatilities as input. SPY options are American; early exercise is ignored.
- The fit is in-sample. Pricing the next day with today's parameters is the natural next test.

## Reference

H. Albrecher, P. Mayer, W. Schoutens, J. Tistaert, *The Little Heston Trap*, Wilmott Magazine, 2007.
