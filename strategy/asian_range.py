# Asian_range.py
# PO3Strategy - Lesson 2: Asian Session Range Detection
# ICT Power of 3 | Visionary Prime Capitals
#Olufemi Dominic Fabian
#
# SESSIONTIMES (UTC+1)
#Asian Sessiom      : 10:30 pm > 06:00am
# London session    : 06:00 am > 303:00pm
# New York session  : 01:00 pm > 10:00 pm

import pandas as pd
import numpy as np

# -------- SESSION TIME DEFINITIONS (UTC+1) --------------------

ASIAN_START_HOUR    = 22  #10:30 PM - we use 22:00 for simplicity
ASIAN_START_MINUTE  = 30
ASIAN_END_HOUR      = 6   # 06:00 AM
ASIAN_END_MINUTE    = 0

LONDON_START_HOUR   = 6   #06:00 AM
LONDON_END_HOUR     = 15  #03:00PM

NY_START_HOUR       = 13  #01:00 PM
NY_END_HOUR         = 22  #10:00 PM


def label_sessions(df):
    """
    Add a 'Session column to the DataFrame identifying
    which trading session each bar belongs to.

    Sessions (UTC+1):
        'asian'     : 10:30 PM > 06:00 AM
        'london'    : 06:00 AM > 03:00 PM
        'new_york'  : 01:00 PM > 10:00 PM
        'none'      : outside all sessions


    
    Parameters
    ----------
    df : DataFrame with datetime index in UTC+1 

    Returns
    ------
    DataFrame with added 'Session' column
    
    """
    df = df.copy()
    hours   = df.index.hour
    minutes = df.index.minute

    # Convert time to decimal hours for easier comparison
    time_decimal = hours + minutes / 60

    # Asian session spans midnight - two conditions needed
    is_asian = (
        (time_decimal >= 22.5) |  # 10:30 PM onwards
        (time_decimal < 6.0)        #until 06:00 AM
    )

    is_london = (
        (time_decimal >= 6.0) &
        (time_decimal < 15.0)
    )

    is_ny = (
        (time_decimal >= 13.0) &
        (time_decimal < 22.0)
    )

    df["Session"] = "none"
    df.loc[is_asian,     "Session"]  = "asian"
    df.loc[is_london,   "Session"]  = "london"
    df.loc[is_ny,       "Session"]  = "new_york"

    # London-NY overlap (1pm-3pm) - label as london for our purposes
    # Since London Session ends at 3pm

    df.loc[is_london & is_ny, "Session"] = "london"

    return df


def get_trading_day(dt):
    """
    Define the 'trading day' for grouping purposes.

    Because the Asian session starts at 10:00 PM the PREVIUOS 
    calendar day, we define trading day as starting at 10:00 PM

    A bar at 11 PM on Monday belongs to Tuesday's trading day.
    A bar at 5 Am on Tuesday also belongs to Tuesday's trading day.

    Parameters
    ----------
    dt : datetime wiht timezone

    Returns 
    -------
    date string "YYY-MM-DD" representing thr trading day
    """
    hour = dt.hour
    minute = dt.minute

    # If after 10:30 PM - belongs to the NEXT calendar day
    if hour > 22 or (hour == 22 and minute >= 30):
        next_day = dt + pd.Timedelta(days=1)
        return next_day.strftime("%Y-%m-%d")
    else:
        return dt.strftime("%Y-%m-%d")
def calculate_asian_ranges(df):
    """
    Calculate the Asian session high and low for each trading day.

    These become the liquidity pools that price will sweep
    durong the London or New York session.

    Parameters
    ----------
    df : DataFraem with Sessioncolumn (from label_sessions)

    Returns
    -------
    DataFrame with one row per trading day containing:
        trading_day : the date
        asian_high  : highest high dur asian session
        asian_low   : lowest low during the Asian session
        asian_mid   : midpoint of the range
        asian_range : size of the range in pips
        asian_open  : first price of Asian session
        asian_close : last price of Asian session
    """
    
    df = df.copy()
    df["trading_day"] = df.index.map(get_trading_day)

    asian_bars = df[df["Session"] == "asian"]

    if asian_bars.empty:
        print("WARNING: No Asian session bars found.")
        return pd.DataFrame()


    # Grouping by trading day and calculate range
    asian_ranges = asian_bars.groupby("trading_day").agg(
        asian_high  = ("High", "max"),
        asian_low   = ("Low", "min"),
        asian_open  = ("Open", "first"),
        asian_close = ("Close", "last"),
        bar_count   = ("Close", "count")
    ).reset_index()

    asian_ranges["asian_mid"]   = (
        asian_ranges["asian_high"] + asian_ranges["asian_low"]
    ) / 2

    # Range size in pips (1 pip = 0.0001 for GBPUSD)
    asian_ranges["asian_range_pips"] = (
        (asian_ranges["asian_high"] - asian_ranges["asian_low"]) / 0.0001
    ).round(1)

    asian_ranges["trading_day"] = pd.to_datetime(asian_ranges["trading_day"])
    asian_ranges = asian_ranges.set_index("trading_day")
    asian_ranges = asian_ranges.sort_index()

    return asian_ranges


def merge_ranges_with_bars(df, asian_ranges):
    """
    Add Asian ranage data to every bar so we can reference it
    during Lodin and Ny session analysis.

    Each bar will know what the Asian High, Low and Mid was 
    for that trading day -- regardless of which session it's in.

    Parameters
    ---------
    df              : full hourly DataFrame with Session and trading_dat
    asian_ranges    : outpur from calulate_asian_range()

    Returns
    -------
    DataFrame with asian_hogh, asian_low, asian_mid columns added
    """

    df = df.copy()
    df["trading_day"] = pd.to_datetime(df["trading_day"])

    merged = df.merge(
        asian_ranges[["asian_high", "asian_low", 
                      "asian_mid", "asian_range_pips"]],
       left_on      = "trading_day",
       right_index  = True,
       how          = "left" 
    )

    merged.index = df.index
    return merged


def print_asian_range_summary(asian_ranges):
    """Print a summary of Asian range statistics."""

    print()
    print("=" * 55)
    print(" ASIAN SESSION RANGE ANALYSIS")
    print("=" * 55)
    print(f"    Trading days analysed : {len(asian_ranges)}")
    print(f"    Average range         : "
          f"{asian_ranges['asian_range_pips'].mean():.1f} pips")
    print(f"    Minimum range         : "
          f"{asian_ranges['asian_range_pips'].min():.1f} pips")
    print(f"    Maximum range         : "
          f"{asian_ranges['asian_range_pips'].max():.1f} pips")
    print(f"    Median range         : "
          f"{asian_ranges['asian_range_pips'].median():.1f} pips")
    print("-" * 55)
    print()
    print(" first 10 trading days:")
    print(f"    {'Date':<14} {'High':>8} {'Low':>8} "
          f"{'Range(pips)':>12}")
    print(" " + "-" * 45)
    for date, row in asian_ranges.head(10).iterrows():
        print(f"    {str(date.date()):<14} "
              f"{row['asian_high']:>8.4f} "
              f"{row['asian_low']:>8.4f} "
              f"{row['asian_range_pips']:>12.1f}")
    print("=" * 55)



# Run Directly to test
if __name__ == "__main__":
    import sys
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

    from data.fetch_data import load_data

    # Load saved data
    df = load_data("data/gbpusd_1h.csv")

    # Label sessions
    print("Labelling sessions...")
    df = label_sessions(df)

    # Show session distrbution
    print("\nSession distribution:")
    print(df["Session"].value_counts())

    # Calculate Asian ranges
    print("\nCalculating Asian ranges...")
    asian_ranges = calculate_asian_ranges(df)

    #Print Summary
    print_asian_range_summary(asian_ranges)