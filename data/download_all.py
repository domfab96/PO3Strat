# download_all.py
# PO3Strategy — Download all instrument data
# Visionary Prime Capitals | Olufemi Dominic Fabian

import yfinance as yf
import pandas as pd
import os
from datetime import datetime, timedelta


# ── INSTRUMENT DEFINITIONS ─────────────────────────────────────────

INSTRUMENTS = {
    "GBPUSD" : {"ticker": "GBPUSD=X",  "pip": 0.0001, "category": "forex"},
    "EURUSD" : {"ticker": "EURUSD=X",  "pip": 0.0001, "category": "forex"},
    "USDJPY" : {"ticker": "USDJPY=X",  "pip": 0.01,   "category": "forex"},
    "GOLD"   : {"ticker": "GC=F",      "pip": 0.10,   "category": "commodity"},
    "SILVER" : {"ticker": "SI=F",      "pip": 0.01,   "category": "commodity"},
    "OIL"    : {"ticker": "CL=F",      "pip": 0.01,   "category": "commodity"},
    "BTC"    : {"ticker": "BTC-USD",   "pip": 1.00,   "category": "crypto"},
    "ETH"    : {"ticker": "ETH-USD",   "pip": 0.10,   "category": "crypto"},
    "NAS100" : {"ticker": "NQ=F",      "pip": 1.00,   "category": "index"},
    "SP500"  : {"ticker": "ES=F",      "pip": 0.25,   "category": "index"},
    "DJI"    : {"ticker": "YM=F",      "pip": 1.00,   "category": "index"},
}


def download_instrument(name, info, interval="1h"):
    """
    Download hourly data for one instrument.
    Uses Yahoo Finance 730-day limit for hourly data.
    """
    ticker   = info["ticker"]
    end_date = datetime.today()
    start_date = end_date - timedelta(days=700)

    print(f"  Downloading {name} ({ticker})...")

    try:
        raw = yf.download(
            ticker,
            start    = start_date.strftime("%Y-%m-%d"),
            end      = end_date.strftime("%Y-%m-%d"),
            interval = interval,
            progress = False
        )

        if len(raw) == 0:
            print(f"    ERROR: No data returned for {name}")
            return None

        # Flatten multi-level columns
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)

        # Keep OHLC only
        data = raw[["Open", "High", "Low", "Close"]].copy()
        data = data.dropna()

        # Convert to UTC+1
        if data.index.tz is None:
            data.index = data.index.tz_localize("UTC")
        data.index = data.index.tz_convert("Europe/London")

        print(f"    Downloaded {len(data):,} bars "
              f"({str(data.index[0])[:10]} to "
              f"{str(data.index[-1])[:10]})")

        return data

    except Exception as e:
        print(f"    ERROR: {e}")
        return None


def download_all(save_dir="data", interval="1h"):
    """Download all instruments and save to CSV files."""

    os.makedirs(save_dir, exist_ok=True)
    results = {}

    print(f"Downloading {len(INSTRUMENTS)} instruments...")
    print()

    for name, info in INSTRUMENTS.items():
        data = download_instrument(name, info, interval)

        if data is not None:
            # Save to CSV
            filename = f"{save_dir}/{name.lower()}_{interval}.csv"
            data.to_csv(filename)
            print(f"    Saved to {filename}")
            results[name] = {
                "bars"    : len(data),
                "file"    : filename,
                "pip"     : info["pip"],
                "category": info["category"]
            }
        print()

    print("=" * 50)
    print(f"  Download complete: {len(results)}/{len(INSTRUMENTS)} instruments")
    print("=" * 50)
    for name, r in results.items():
        print(f"  {name:<8} : {r['bars']:>6,} bars  →  {r['file']}")

    return results


if __name__ == "__main__":
    results = download_all(save_dir="data", interval="1h")