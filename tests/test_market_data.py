import json

import numpy as np
import pandas as pd
import pytest

from heston import BlackScholes, MarketData

S0, R, Q, IV = 100.0, 0.04, 0.01, 0.2


@pytest.fixture
def snapshot(tmp_path):
    rows = []
    for expiration, days in (("2026-04-16", 30), ("2026-09-13", 180)):
        for K in np.arange(90, 111, 2.0):
            mid = BlackScholes.price(S0, K, days / 365, R, Q, IV)
            rows.append(dict(expiration=expiration, strike=K, bid=mid - 0.01, ask=mid + 0.01, volume=10))
    csv, meta = tmp_path / "chain.csv", tmp_path / "meta.json"
    meta.write_text(json.dumps(dict(spot=S0, risk_free_rate=R, dividend_yield=Q, date="2026-03-17")))
    return pd.DataFrame(rows), csv, meta


def load(snapshot, edit=lambda d: None):
    rows, csv, meta = snapshot
    edit(rows)
    rows.to_csv(csv, index=False)
    return MarketData.from_yahoo(csv, meta)


def test_volatility_and_maturity_are_recovered(snapshot):
    market = load(snapshot)
    assert set(market.df["maturity_days"]) == {30, 180}
    assert np.allclose(market.market_ivs, IV, atol=1e-4)


def test_stale_quote_is_dropped(snapshot):
    def stale(d):
        d.loc[5, ["bid", "ask"]] += 5  # dearer than the call one strike below
    clean = len(load(snapshot).strikes)
    market = load(snapshot, stale)
    assert len(market.strikes) == clean - 1
    assert np.allclose(market.market_ivs, IV, atol=1e-4)


def test_wide_quote_is_dropped(snapshot):
    def wide(d):
        d.loc[5, "bid"] -= 0.5
        d.loc[5, "ask"] += 0.5
    clean = len(load(snapshot).strikes)
    assert len(load(snapshot, wide).strikes) == clean - 1
