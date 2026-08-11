# sweep_detector.py
# PO3Strategy — Lesson 3: Liquidity Sweep Detector
# ICT Power of 3 | Visionary Prime Capitals
# Olufemi Dominic Fabian
#
# SWEEP LOGIC:
#   Bull sweep : price trades ABOVE Asian High during London/NY
#                → only valid when 4H bias is BEARISH or NEUTRAL
#   Bear sweep : price trades BELOW Asian Low during London/NY
#                → only valid when 4H bias is BULLISH or NEUTRAL
#
# DOUBLE SWEEP:
#   resolve_double_sweeps() runs AFTER CHOCH detection
#   If first sweep had no CHOCH → invalidate it, keep second sweep

import pandas as pd
import numpy as np

MIN_ASIAN_RANGE_PIPS = 17
MAX_ASIAN_RANGE_PIPS = 50
MIN_SWEEP_PIPS       = 2


def detect_sweeps(df, pip_size=0.0001):
    """
    Detect liquidity sweeps of the Asian range during
    London and New York sessions.

    Bias rules:
    - Bullish bias  → bear sweeps only
    - Bearish bias  → bull sweeps only
    - Neutral bias  → both directions (trading range)

    Parameters
    ----------
    df       : DataFrame with Session, asian_high, asian_low,
               asian_range_pips, htf_bias columns
    pip_size : pip size for this instrument
    """
    df = df.copy()

    df["sweep_type"]   = None
    df["sweep_bar"]    = False
    df["sweep_high"]   = np.nan
    df["sweep_low"]    = np.nan
    df["sweep_excess"] = np.nan
    df["valid_range"]  = False

    if "sweep_excess" not in df.columns:
        df["sweep_excess"] = np.nan

    # Mark valid Asian range days
    df.loc[
        (df["asian_range_pips"] >= MIN_ASIAN_RANGE_PIPS) &
        (df["asian_range_pips"] <= MAX_ASIAN_RANGE_PIPS),
        "valid_range"
    ] = True

    swept_days = {}  # date → bar index of sweep

    for i in range(len(df)):
        row     = df.iloc[i]
        session = row["Session"]
        date    = row["trading_day"]

        # London and NY sessions only
        if session not in ("london", "new_york"):
            continue

        # Valid Asian range only
        if not row["valid_range"]:
            continue

        # One sweep per trading day
        if date in swept_days:
            continue

        # Bias filter
        htf_bias = row.get("htf_bias", "neutral")

        asian_high = row["asian_high"]
        asian_low  = row["asian_low"]
        bar_high   = row["High"]
        bar_low    = row["Low"]

        if pd.isna(asian_high) or pd.isna(asian_low):
            continue

        # Bull sweep — bias must be bearish or neutral
        bull_excess = (bar_high - asian_high) / pip_size
        if (bull_excess >= MIN_SWEEP_PIPS and
                htf_bias in ("bearish", "neutral")):
            df.iloc[i, df.columns.get_loc("sweep_type")]   = "bull_sweep"
            df.iloc[i, df.columns.get_loc("sweep_bar")]    = True
            df.iloc[i, df.columns.get_loc("sweep_high")]   = bar_high
            df.iloc[i, df.columns.get_loc("sweep_excess")] = round(bull_excess, 1)
            swept_days[date] = i
            continue

        # Bear sweep — bias must be bullish or neutral
        bear_excess = (asian_low - bar_low) / pip_size
        if (bear_excess >= MIN_SWEEP_PIPS and
                htf_bias in ("bullish", "neutral")):
            df.iloc[i, df.columns.get_loc("sweep_type")]   = "bear_sweep"
            df.iloc[i, df.columns.get_loc("sweep_bar")]    = True
            df.iloc[i, df.columns.get_loc("sweep_low")]    = bar_low
            df.iloc[i, df.columns.get_loc("sweep_excess")] = round(bear_excess, 1)
            swept_days[date] = i
            continue

    return df


def resolve_double_sweeps(df):
    """
    Post-processing pass to handle double sweeps.

    Runs AFTER both detect_sweeps() and detect_choch().

    If a trading day had two sweeps but the first sweep's CHOCH
    never formed, invalidate the first sweep and keep the second.

    A double sweep is a STRONGER signal — smart money swept twice
    to grab more liquidity before the real move.

    Parameters
    ----------
    df : DataFrame with sweep_bar and choch_bar columns

    Returns
    -------
    df with resolved sweep entries
    """
    if "choch_bar" not in df.columns:
        return df
    if "trading_day" not in df.columns:
        return df

    df = df.copy()

    # Find days with multiple sweeps
    sweep_bars = df[df["sweep_bar"] == True].copy()
    if sweep_bars.empty:
        return df

    day_counts        = sweep_bars.groupby("trading_day").size()
    multi_sweep_days  = day_counts[day_counts > 1].index.tolist()

    for day in multi_sweep_days:
        day_sweeps = sweep_bars[
            sweep_bars["trading_day"] == day
        ].sort_index()

        if len(day_sweeps) < 2:
            continue

        first_sweep_date = day_sweeps.index[0]
        last_sweep_date  = day_sweeps.index[-1]

        # Check if CHOCH formed between first and last sweep
        choch_between = df[
            (df.index > first_sweep_date) &
            (df.index <= last_sweep_date) &
            (df["choch_bar"] == True)
        ]

        if len(choch_between) == 0:
            # No CHOCH from first sweep — invalidate all but last
            for sweep_date in day_sweeps.index[:-1]:
                idx = df.index.get_loc(sweep_date)
                df.iloc[idx, df.columns.get_loc("sweep_bar")]    = False
                df.iloc[idx, df.columns.get_loc("sweep_type")]   = None
                df.iloc[idx, df.columns.get_loc("sweep_excess")] = np.nan
                df.iloc[idx, df.columns.get_loc("sweep_high")]   = np.nan
                df.iloc[idx, df.columns.get_loc("sweep_low")]    = np.nan
            print(f"  Double sweep: {day} → first sweep invalidated, "
                  f"kept sweep at {str(last_sweep_date)[:19]}")

    return df


def get_sweep_summary(df):
    """Print sweep detection summary."""
    sweep_bars  = df[df["sweep_bar"] == True]
    bull_sweeps = sweep_bars[sweep_bars["sweep_type"] == "bull_sweep"]
    bear_sweeps = sweep_bars[sweep_bars["sweep_type"] == "bear_sweep"]
    valid_days  = df[df["valid_range"] == True]
    valid_count = valid_days["trading_day"].nunique()
    sweep_count = len(sweep_bars)

    if "htf_bias" in df.columns:
        bias_days = df[
            df["htf_bias"] != "neutral"
        ]["trading_day"].nunique()
    else:
        bias_days = "N/A"

    print()
    print("=" * 60)
    print("  LIQUIDITY SWEEP DETECTION RESULTS")
    print("=" * 60)
    print(f"  Valid Asian range days      : {valid_count}")
    print(f"  Days with bias (non-neutral): {bias_days}")
    print(f"  Days with a sweep           : {sweep_count}")
    if valid_count > 0:
        print(f"  Sweep rate                  : "
              f"{sweep_count/valid_count*100:.1f}%")
    print("-" * 60)
    print(f"  Bull sweeps (bias=bearish/neutral) : {len(bull_sweeps)}")
    print(f"  Bear sweeps (bias=bullish/neutral) : {len(bear_sweeps)}")
    print("-" * 60)

    if not sweep_bars.empty:
        print(f"  Avg sweep excess : "
              f"{sweep_bars['sweep_excess'].mean():.1f} pips")
        print(f"  Max sweep excess : "
              f"{sweep_bars['sweep_excess'].max():.1f} pips")
        print(f"  Min sweep excess : "
              f"{sweep_bars['sweep_excess'].min():.1f} pips")

    print()
    print("  First 10 sweeps:")
    print(f"  {'Date':<22} {'Session':<12} {'Type':<14} "
          f"{'Bias':<10} {'Excess':>8}")
    print("  " + "-" * 68)

    for date, row in sweep_bars.head(10).iterrows():
        bias = row.get("htf_bias", "N/A")
        print(f"  {str(date)[:19]:<22} "
              f"{row['Session']:<12} "
              f"{row['sweep_type']:<14} "
              f"{bias:<10} "
              f"{row['sweep_excess']:>8.1f}")
    print("=" * 60)


if __name__ == "__main__":
    import sys
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

    from data.fetch_data import load_data
    from strategy.asian_range import (
        label_sessions, calculate_asian_ranges, merge_ranges_with_bars
    )
    from strategy.trend_bias.ema_bias import (
        resample_to_4h, calculate_4h_bias, map_bias_to_1h
    )

    df_1h = load_data("data/gbpusd_15m.csv")

    print("Calculating 4H bias...")
    df_4h      = resample_to_4h(df_1h)
    df_4h_bias = calculate_4h_bias(df_4h)
    df_1h      = map_bias_to_1h(df_1h, df_4h_bias)

    print("Setting up Asian ranges...")
    df = label_sessions(df_1h)
    df["trading_day"] = df.index.map(
        lambda x: (x + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        if x.hour >= 22 and x.minute >= 30
        else x.strftime("%Y-%m-%d")
    )
    asian_ranges = calculate_asian_ranges(df, pip_size=0.0001)
    df           = merge_ranges_with_bars(df, asian_ranges)

    print("Detecting sweeps...")
    df = detect_sweeps(df, pip_size=0.0001)

    get_sweep_summary(df)