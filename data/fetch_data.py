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


def fetch_15min_data(ticker="GBPUSD=X"):
    """
    Download 15-minute OHLC data.
    Yahoo Finance limit: last 60 days only for 15min.
    """
    from datetime import datetime, timedelta

    end_date   = datetime.today()
    start_date = end_date - timedelta(days=58)

    print(f"Downloading {ticker} 15min data...")
    print(f"Period: {start_date.strftime('%Y-%m-%d')} to "
          f"{end_date.strftime('%Y-%m-%d')}")

    raw = yf.download(
        ticker,
        start    = start_date.strftime("%Y-%m-%d"),
        end      = end_date.strftime("%Y-%m-%d"),
        interval = "15m",
        progress = False
    )

    if len(raw) == 0:
        print(f"ERROR: No data returned for {ticker}")
        return None

    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    data = raw[["Open", "High", "Low", "Close"]].copy()
    data = data.dropna()

    if data.index.tz is None:
        data.index = data.index.tz_localize("UTC")
    data.index = data.index.tz_convert("Europe/London")

    print(f"Downloaded {len(data):,} bars")
    print(f"Date range: {data.index[0]} to {data.index[-1]}")

    return data


def load_mt5_csv(filepath, timezone="Europe/London"):
    """
    Load MT5/MT4 exported bar data CSV into a DataFrame.

    MT5 format:
        <DATE>  <TIME>  <OPEN>  <HIGH>  <LOW>  <CLOSE>
        <TICKVOL>  <VOL>  <SPREAD>
        Tab-separated, date format: 2022.05.30

    Parameters
    ----------
    filepath : path to the MT5 exported CSV file
    timezone : timezone to assign (default Europe/London = UTC+1)

    Returns
    -------
    DataFrame with Open, High, Low, Close columns
    and datetime index in the specified timezone
    """
    print(f"Loading MT5 data from {filepath}...")

    data = pd.read_csv(
        filepath,
        sep       = "\t",
        header    = 0,
        names     = ["Date", "Time", "Open", "High",
                     "Low", "Close", "TickVol", "Vol", "Spread"],
        dtype     = {
            "Open"  : float,
            "High"  : float,
            "Low"   : float,
            "Close" : float,
        }
    )

    # Combine Date and Time into datetime index
    data["Datetime"] = pd.to_datetime(
        data["Date"] + " " + data["Time"],
        format = "%Y.%m.%d %H:%M:%S"
    )
    data = data.set_index("Datetime")
    data = data[["Open", "High", "Low", "Close"]].copy()
    data = data.dropna()

    # Assign timezone
    data.index = data.index.tz_localize(timezone)

    print(f"Loaded {len(data):,} bars")
    print(f"Date range: {data.index[0]} to {data.index[-1]}")
    print()
    print("First 3 rows:")
    print(data.head(3))
    print()
    print("Last 3 rows:")
    print(data.tail(3))

    return data


# Run directly to download and save data

if __name__ == "__main__":
    import sys
    interval = sys.argv[1] if len(sys.argv) > 1 else "1h"
    ticker   = sys.argv[2] if len(sys.argv) > 2 else "GBPUSD=X"
    name     = sys.argv[3] if len(sys.argv) > 3 else "gbpusd"

    if interval == "15m":
        data = fetch_15min_data(ticker)
        if data is not None:
            filename = f"data/{name}_15m.csv"
            save_data(data, filename)
            print(f"Saved to {filename}")
    else:
        data = fetch_hourly_data(ticker, interval=interval)
        if data is not None:
            filename = f"data/{name}_{interval}.csv"
            save_data(data, filename)