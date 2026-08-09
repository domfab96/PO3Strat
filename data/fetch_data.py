# fetch_data.py
#PO3Strategy -- Lesson 1: Fetching Hourly Fore Data
#ICT Power of 3 Strategy | Visionary Prime Capitals
#Olufemi Dominic Fabian


import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta




def fetch_hourly_data(ticker="GBPUSD=X", interval="1h"):
    
    """
    Download hourly OHLC forex data from yahoo Finance.

    For session-based analysis we need hourly data so we can 
    identify exactly which bars fall innside which sessioon
    (Asian, London, NewYork).

    Parameters 

    ----------
    ticker      : Yahoo Finance ticker (default GBPUSD=X)
    days_back   : how many days of history to fetcg (max 730 for hourly)

    Returns
    ----------
    pandas DataFrame with hourly OHLC data and UTC+1 timezone
    """
    # Date ranges per timeframe
    # 1h > Yahoo allows up to 730 days
    # 15m > Yahoo allows only last 60 days

    if interval == "1h":
        start_date = "2024-07-08"
        end_date   = "2026-06-07"
    else:
        #15min - use last 60 days only
        end_date    = datetime.today()
        start_date  = end_dt - timedelta(days=58)
        start_date  = start_dt.strftime("%Y-%m-%d")
        end_date    = end_dt.strftime("%Y-%m-%d")

    print(f"Downloadinf {ticker} {interval} data...")
    print(f"Period: {start_date} to {end_date}")
    
    raw = yf.download(
        ticker,
        start    = start_date,
        end      = end_date,
        interval = interval,
        progress = False
    )


    if len(raw) == 0:
        print(f"ERROR: No data returned for {ticker}")
        return None
    
    #Flatten multi-level columns if present
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    #Keep Only OHLC columsa
    data = raw[["Open", "High", "Low", "Close"]].copy()
    data = data.dropna()

    # Convert index to UTC+1 (London/Lagos time)
    if data.index.tz is None:
        data.index = data.index.tz_localize("UTC")
    data.index = data.index.tz_convert("Europe/London")

    print(f"Download {len(data):,} hourly bars")
    print(f"Date range: {data.index[0]} to {data.index[-1]}")
    print()
    print("First 5 rows:")
    print(data.head())
    print()
    print("Last 5 rows:")
    print(data.tail())

    return data    

def save_data(data, filepath="data/gbpusd_hourly.csv"):

    """
    Save downloaded data to CSV so we don't re-fetch every ru.
    This avoids Yahoo Finance rate limiting.
    """
    data.to_csv(filepath)
    print(f"\nData save to {filepath}")


def load_data(filepath="data/gbpusd_hourly.csv"):
    """
    Load previously saved hourly data from CSV.
    Use this instead of fetch_hourly_data() after first download.
    """    

    data = pd.read_csv(filepath, index_col=0)
    data.index = pd.to_datetime(data.index, utc=True)
    data.index = data.index.tz_convert("Europe/London")

    print(f"Loaded {len(data):,} bars from {filepath}")
    print(f"Date range: {data.index[0]} to {data.index[-1]}")
    return data


# Run directly to download and save data

if __name__ == "__main__":
    import sys

    #Default to 1h, pass "15m" as argument to get 15min data
    interval  = sys.argv[1] if len(sys.argv) > 1 else "1h"

    data = fetch_hourly_data("GBPUSD=X", interval=interval)

    if data is not None:
       filename = f"data/gbpusd_{interval.replace('m','min')}.csv"
       save_data(data, filename)
    else:
        print("\nDownload failed. Try again in a few minutes")