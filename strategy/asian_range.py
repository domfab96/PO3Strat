# asian_range.py
# PO3Strategy — Lesson 2: Asian Session Range Detection
# ICT Power of 3 | Visionary Prime Capitals
# Olufemi Dominic Fabian

import pandas as pd
import numpy as np

ASIAN_START_HOUR   = 22
ASIAN_START_MINUTE = 30
ASIAN_END_HOUR     = 6
LONDON_START_HOUR  = 6
LONDON_END_HOUR    = 15
NY_START_HOUR      = 13
NY_END_HOUR        = 22


def label_sessions(df):
    """Add Session column to DataFrame."""
    df = df.copy()
    hours        = df.index.hour
    minutes      = df.index.minute
    time_decimal = hours + minutes / 60

    is_asian  = (time_decimal >= 22.5) | (time_decimal < 6.0)
    is_london = (time_decimal >= 6.0)  & (time_decimal < 15.0)
    is_ny     = (time_decimal >= 13.0) & (time_decimal < 22.0)

    df["Session"] = "none"
    df.loc[is_asian,            "Session"] = "asian"
    df.loc[is_london,           "Session"] = "london"
    df.loc[is_ny,               "Session"] = "new_york"
    df.loc[is_london & is_ny,   "Session"] = "london"

    return df


def get_trading_day(dt):
    """
    Define trading day starting at 10:30 PM.
    Bars after 10:30 PM belong to the NEXT calendar day.
    """
    hour   = dt.hour
    minute = dt.minute
    if hour > 22 or (hour == 22 and minute >= 30):
        next_day = dt + pd.Timedelta(days=1)
        return next_day.strftime("%Y-%m-%d")
    else:
        return dt.strftime("%Y-%m-%d")


def calculate_asian_ranges(df, pip_size=0.0001):
    """
    Calculate Asian session high and low for each trading day.

    Parameters
    ----------
    df       : DataFrame with Session and trading_day columns
    pip_size : pip size for this instrument (default 0.0001 for GBPUSD)
               Used to calculate range in pips correctly per instrument

    Returns
    -------
    DataFrame with one row per trading day
    """
    df = df.copy()
    df["trading_day"] = df.index.map(get_trading_day)

    asian_bars = df[df["Session"] == "asian"]

    if asian_bars.empty:
        print("WARNING: No Asian session bars found.")
        return pd.DataFrame()

    asian_ranges = asian_bars.groupby("trading_day").agg(
        asian_high  = ("High",  "max"),
        asian_low   = ("Low",   "min"),
        asian_open  = ("Open",  "first"),
        asian_close = ("Close", "last"),
        bar_count   = ("Close", "count")
    ).reset_index()

    asian_ranges["asian_mid"] = (
        asian_ranges["asian_high"] + asian_ranges["asian_low"]
    ) / 2

    # Use instrument-specific pip size
    asian_ranges["asian_range_pips"] = (
        (asian_ranges["asian_high"] - asian_ranges["asian_low"]) / pip_size
    ).round(1)

    asian_ranges["trading_day"] = pd.to_datetime(asian_ranges["trading_day"])
    asian_ranges = asian_ranges.set_index("trading_day")
    asian_ranges = asian_ranges.sort_index()

    return asian_ranges


def merge_ranges_with_bars(df, asian_ranges):
    """Add Asian range data to every bar."""
    df = df.copy()
    df["trading_day"] = pd.to_datetime(
        df.index.map(get_trading_day)
    )

    merged = df.merge(
        asian_ranges[["asian_high", "asian_low",
                       "asian_mid", "asian_range_pips"]],
        left_on     = "trading_day",
        right_index = True,
        how         = "left"
    )

    merged.index = df.index
    return merged


def print_asian_range_summary(asian_ranges):
    """Print summary of Asian range statistics."""
    print()
    print("=" * 55)
    print("  ASIAN SESSION RANGE ANALYSIS")
    print("=" * 55)
    print(f"  Trading days analysed : {len(asian_ranges)}")
    print(f"  Average range         : "
          f"{asian_ranges['asian_range_pips'].mean():.1f} pips")
    print(f"  Minimum range         : "
          f"{asian_ranges['asian_range_pips'].min():.1f} pips")
    print(f"  Maximum range         : "
          f"{asian_ranges['asian_range_pips'].max():.1f} pips")
    print(f"  Median range          : "
          f"{asian_ranges['asian_range_pips'].median():.1f} pips")
    print("-" * 55)
    print()
    print("  First 10 trading days:")
    print(f"  {'Date':<14} {'High':>10} {'Low':>10} "
          f"{'Range(pips)':>12}")
    print("  " + "-" * 50)
    for date, row in asian_ranges.head(10).iterrows():
        print(f"  {str(date.date()):<14} "
              f"{row['asian_high']:>10.4f} "
              f"{row['asian_low']:>10.4f} "
              f"{row['asian_range_pips']:>12.1f}")
    print("=" * 55)


if __name__ == "__main__":
    import sys
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

    from data.fetch_data import load_data

    df = load_data("data/gbpusd_1h.csv")

    print("Labelling sessions...")
    df = label_sessions(df)

    print("\nSession distribution:")
    print(df["Session"].value_counts())

    print("\nCalculating Asian ranges...")
    asian_ranges = calculate_asian_ranges(df, pip_size=0.0001)
    print_asian_range_summary(asian_ranges)