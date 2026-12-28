# Heston Model Calibration

Calibration of the Heston stochastic-volatility model to listed SPY options, with semi-analytic Fourier pricing and three optimisers compared on the same data. Python, NumPy and SciPy.

**Result:** on 1,294 SPY calls quoted on 17 March 2026, five parameters fit the whole surface with an error of 0.46 volatility points, against 4.0 for a single Black-Scholes volatility. The error is the same on options held out of the fit.

![Market and Heston smiles for six maturities](outputs/smiles.png)

$$dS_t = (r-q)\,S_t\,dt + \sqrt{v_t}\,S_t\,dW^1_t \qquad dv_t = \kappa(\theta - v_t)\,dt + \sigma\sqrt{v_t}\,dW^2_t \qquad d\langle W^1, W^2\rangle_t = \rho\,dt$$

## What it does

- **Pricing.** Fourier inversion with the numerically stable form of the characteristic function (Albrecher et al., 2007). The integration range adapts to maturity, so 15-day options are priced as accurately as one-year ones.
- **Market data.** Builds one volatility surface per day from raw option chains: liquidity, moneyness, maturity and no-arbitrage filters. Implied volatilities are recomputed from mid quotes.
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

On real data, with a fresh snapshot from Yahoo Finance (quotes are not redistributed here, so your numbers will differ):

```bash
pip install yfinance
python download_spy.py
python main.py
```

`calibration.ipynb` fits several days jointly on the Kaggle SPY option chains 2019-2024.

## Results

Recovering known parameters from 50 synthetic options with 0.3 volatility points of noise:

| Method | Evaluations | IV RMSE | v0 | kappa | theta | sigma | rho |
|---|---|---|---|---|---|---|---|
| True values | | | 0.0400 | 1.500 | 0.0500 | 0.400 | -0.700 |
| Least squares | 47 | 0.27% | 0.0398 | 1.348 | 0.0511 | 0.409 | -0.694 |
| Differential evolution | 3,183 | 0.27% | 0.0396 | 1.072 | 0.0545 | 0.397 | -0.695 |
| Hybrid | 1,810 | 0.27% | 0.0398 | 1.348 | 0.0511 | 0.409 | -0.694 |

All three reach the noise floor. They disagree on kappa and theta, which compensate each other when maturities stop at one year: a good fit does not mean the parameters are identified. Local least squares finds the same optimum as the hybrid with about 40 times fewer evaluations.

### SPY, 17 March 2026

1,294 calls, 21 maturities from 14 to 367 days, strikes within 15% of spot. One option in five is held out. Implied-volatility RMSE, in volatility points:

| Model | Fitted (1,035) | Held out (259) |
|---|---|---|
| One volatility | 4.04 | 3.95 |
| One volatility per maturity | 3.81 | 3.74 |
| **Heston, 5 parameters** | **0.46** | **0.46** |

v0 = 0.035, kappa = 4.19, theta = 0.061, sigma = 1.22, rho = -0.83. The Feller condition is violated, which is common for equity index surfaces.

**Data cleaning matters as much as the model.** Five stale quotes, each dearer than a call with a lower strike, were enough to double the error on the fitted options (0.96 instead of 0.46). They are removed by that no-arbitrage rule, without looking at the model.

## Tests

The loader must recover known volatilities and drop stale or wide quotes. The pricer is checked against an independent Monte Carlo simulation, against Black-Scholes in the zero vol-of-vol limit, and for convergence at short maturities. The calibrator must recover known parameters without noise and reach the noise floor with it.

## Limits

- One day, one underlying. The held-out options come from the same day as the fitted ones, so this tests interpolation on the surface, not forecasting.
- One constant rate (4.2%, the 10-year yield) and one dividend yield (1.3%), not a term structure.
- Calls only. SPY options are American; early exercise is ignored.
- The largest errors are at 14 days, where a diffusion model without jumps cannot follow the smile.

## Reference

H. Albrecher, P. Mayer, W. Schoutens, J. Tistaert, *The Little Heston Trap*, Wilmott Magazine, 2007.
