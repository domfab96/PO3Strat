# sweep_detector.py
# PO3Strategy — Lesson 3: Liquidity Sweep Detector
# ICT Power of 3 | Visionary Prime Capitals
# Olufemi Dominic Fabian
#
# SWEEP LOGIC:
#   Bull sweep : price trades ABOVE Asian High during London/NY
#                → expect bearish reversal (CHOCH down)
#   Bear sweep : price trades BELOW Asian Low during London/NY
#                → expect bullish reversal (CHOCH up)
#
# FILTER:
#   Asian range must be 17-50 pips (valid accumulation)
#   Sweep must occur during London or NY session only

import pandas as pd
import numpy as np


# ── FILTER SETTINGS ────────────────────────────────────────────────

MIN_ASIAN_RANGE_PIPS = 17   # too tight = thin/holiday session
MAX_ASIAN_RANGE_PIPS = 50   # too wide  = trending Asian session
MIN_SWEEP_PIPS       = 2    # sweep must exceed level by at least 2 pips
                             # filters out tiny wicks that barely touch


def detect_sweeps(df):
    """
    Detect liquidity sweeps of the Asian range during
    London and New York sessions.

    A sweep is confirmed when price trades beyond the Asian
    High or Low by at least MIN_SWEEP_PIPS during London/NY.

    Parameters
    ----------
    df : DataFrame with columns:
         Session, asian_high, asian_low, asian_range_pips
         (output from asian_range.merge_ranges_with_bars)

    Returns
    -------
    df : same DataFrame with added columns:
         sweep_type     : 'bull_sweep', 'bear_sweep', or None
         sweep_bar      : True on the bar where sweep first occurred
         sweep_high     : the high of the sweep bar (bull sweep)
         sweep_low      : the low of the sweep bar (bear sweep)
         sweep_excess   : how many pips beyond the Asian level
         valid_range    : True if Asian range passed the filter
    """
    df = df.copy()

    # Initialise new columns
    df["sweep_type"]   = None
    df["sweep_bar"]    = False
    df["sweep_high"]   = np.nan
    df["sweep_low"]    = np.nan
    df["sweep_excess"] = np.nan
    df["valid_range"]  = False

    # Mark valid Asian range days
    df.loc[
        (df["asian_range_pips"] >= MIN_ASIAN_RANGE_PIPS) &
        (df["asian_range_pips"] <= MAX_ASIAN_RANGE_PIPS),
        "valid_range"
    ] = True

    # Track which days have already had a sweep detected
    # (we only want the FIRST sweep per day)
    swept_days = set()

    for i in range(len(df)):
        row     = df.iloc[i]
        session = row["Session"]
        date    = row["trading_day"]

        # Only look during London and NY sessions
        if session not in ("london", "new_york"):
            continue

        # Only look on valid range days
        if not row["valid_range"]:
            continue

        # Only detect one sweep per trading day
        if date in swept_days:
            continue

        asian_high = row["asian_high"]
        asian_low  = row["asian_low"]
        bar_high   = row["High"]
        bar_low    = row["Low"]

        # Skip if Asian range data is missing
        if pd.isna(asian_high) or pd.isna(asian_low):
            continue

        # ── Bull sweep check ──────────────────────────────────────
        # Price traded ABOVE Asian High by at least MIN_SWEEP_PIPS
        bull_excess = (bar_high - asian_high) / 0.0001

        if bull_excess >= MIN_SWEEP_PIPS:
            df.iloc[i, df.columns.get_loc("sweep_type")]   = "bull_sweep"
            df.iloc[i, df.columns.get_loc("sweep_bar")]    = True
            df.iloc[i, df.columns.get_loc("sweep_high")]   = bar_high
            df.iloc[i, df.columns.get_loc("sweep_excess")] = round(bull_excess, 1)
            swept_days.add(date)
            continue

        # ── Bear sweep check ──────────────────────────────────────
        # Price traded BELOW Asian Low by at least MIN_SWEEP_PIPS
        bear_excess = (asian_low - bar_low) / 0.0001

        if bear_excess >= MIN_SWEEP_PIPS:
            df.iloc[i, df.columns.get_loc("sweep_type")]   = "bear_sweep"
            df.iloc[i, df.columns.get_loc("sweep_bar")]    = True
            df.iloc[i, df.columns.get_loc("sweep_low")]    = bar_low
            df.iloc[i, df.columns.get_loc("sweep_excess")] = round(bear_excess, 1)
            swept_days.add(date)
            continue

    return df


def get_sweep_summary(df):
    """
    Summarise sweep detection results.
    """
    sweep_bars   = df[df["sweep_bar"] == True]
    bull_sweeps  = sweep_bars[sweep_bars["sweep_type"] == "bull_sweep"]
    bear_sweeps  = sweep_bars[sweep_bars["sweep_type"] == "bear_sweep"]

    valid_days   = df[df["valid_range"] == True]
    valid_count  = valid_days["trading_day"].nunique()
    sweep_count  = len(sweep_bars)

    print()
    print("=" * 60)
    print("  LIQUIDITY SWEEP DETECTION RESULTS")
    print("=" * 60)
    print(f"  Valid Asian range days : {valid_count}")
    print(f"  Days with a sweep      : {sweep_count}")
    print(f"  Sweep rate             : "
          f"{sweep_count/valid_count*100:.1f}% of valid days")
    print("-" * 60)
    print(f"  Bull sweeps (above Asian High) : {len(bull_sweeps)}")
    print(f"  Bear sweeps (below Asian Low)  : {len(bear_sweeps)}")
    print("-" * 60)

    if not sweep_bars.empty:
        print(f"  Average sweep excess   : "
              f"{sweep_bars['sweep_excess'].mean():.1f} pips")
        print(f"  Maximum sweep excess   : "
              f"{sweep_bars['sweep_excess'].max():.1f} pips")
        print(f"  Minimum sweep excess   : "
              f"{sweep_bars['sweep_excess'].min():.1f} pips")

    print()
    print("  First 10 sweeps detected:")
    print(f"  {'Date':<14} {'Session':<12} {'Type':<14} "
          f"{'Excess(pips)':>12}")
    print("  " + "-" * 55)

    for date, row in sweep_bars.head(10).iterrows():
        print(f"  {str(date.date()):<14} "
              f"{row['Session']:<12} "
              f"{row['sweep_type']:<14} "
              f"{row['sweep_excess']:>12.1f}")

    print("=" * 60)


# Run directly to test
if __name__ == "__main__":
    import sys
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

    from data.fetch_data import load_data
    from strategy.asian_range import (
        label_sessions,
        calculate_asian_ranges,
        merge_ranges_with_bars
    )

    # Load data
    df = load_data("data/gbpusd_1h.csv")

    # Label sessions and calculate Asian ranges
    print("Setting up Asian ranges...")
    df = label_sessions(df)
    df["trading_day"] = df.index.map(
        lambda x: (x + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        if x.hour >= 22 and x.minute >= 30
        else x.strftime("%Y-%m-%d")
    )
    asian_ranges = calculate_asian_ranges(df)

    # Merge Asian range data onto every bar
    df = merge_ranges_with_bars(df, asian_ranges)

    # Detect sweeps
    print("Detecting liquidity sweeps...")
    df = detect_sweeps(df)

    # Print summary
    get_sweep_summary(df)