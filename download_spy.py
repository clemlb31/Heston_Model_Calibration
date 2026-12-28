"""Download one snapshot of SPY calls from Yahoo Finance into data/.

    pip install yfinance
    python download_spy.py

Run it while the US market is open: Yahoo returns empty quotes otherwise.
"""
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

OUT = Path("data")
MAX_DAYS = 400
DIVIDEND_YIELD = 0.013


def main():
    today = datetime.now(ZoneInfo("America/New_York")).date()
    ticker = yf.Ticker("SPY")
    spot = float(ticker.history(period="1d")["Close"].iloc[-1])
    rate = float(yf.Ticker("^TNX").history(period="1d")["Close"].iloc[-1]) / 100

    chains = []
    for expiration in ticker.options:
        days = (datetime.strptime(expiration, "%Y-%m-%d").date() - today).days
        if 7 <= days <= MAX_DAYS:
            chains.append(ticker.option_chain(expiration).calls.assign(expiration=expiration))
    calls = pd.concat(chains, ignore_index=True)

    OUT.mkdir(exist_ok=True)
    calls[["expiration", "strike", "bid", "ask", "volume"]].to_csv(
        OUT / "spy_options_market.csv", index=False)
    (OUT / "spy_options_metadata.json").write_text(json.dumps({
        "spot": round(spot, 2), "risk_free_rate": round(rate, 4),
        "dividend_yield": DIVIDEND_YIELD, "date": today.isoformat(),
        "source": "Yahoo Finance (yfinance)"}, indent=2))
    print(f"SPY {spot:.2f}, {len(calls)} calls, {len(chains)} expirations")


if __name__ == "__main__":
    main()
