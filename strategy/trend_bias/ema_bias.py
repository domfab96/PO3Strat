# ema_bias.py
# PO3Strategy — Trend Bias Detection
# Uses 4H EMA 50 + strong bar confirmation
# Visionary Prime Capitals | Olufemi Dominic Fabian
#
# BIAS LOGIC:
#   BULLISH : price > EMA50, EMA rising, recent strong bull bars
#   BEARISH : price < EMA50, EMA falling, recent strong bear bars
#   NEUTRAL : conditions not met — skip the day

import pandas as pd
import numpy as np


# ── SETTINGS ───────────────────────────────────────────────────────

EMA_PERIOD      = 50      # EMA window on 4H chart
SLOPE_LOOKBACK  = 3       # bars to measure EMA slope over
MIN_BODY_PCT    = 0.65    # strong bar minimum body ratio
MIN_STRONG_OF_5 = 3       # at least 3 of last 5 bars strong
MIN_STRONG_OF_3 = 3       # OR all 3 of last 3 bars strong


# ── HELPERS ────────────────────────────────────────────────────────

def resample_to_4h(df_1h):
    """
    Convert 1H OHLC data to 4H candles by resampling.

    4H Open  = first 1H open in the 4H window
    4H High  = highest high across all 1H bars in window
    4H Low   = lowest low across all 1H bars in window
    4H Close = last 1H close in the 4H window

    Parameters
    ----------
    df_1h : DataFrame with 1H OHLC data and datetime index

    Returns
    -------
    DataFrame with 4H OHLC data
    """
    df_4h = df_1h.resample("4h").agg({
        "Open"  : "first",
        "High"  : "max",
        "Low"   : "min",
        "Close" : "last"
    }).dropna()

    print(f"Resampled {len(df_1h):,} 1H bars → {len(df_4h):,} 4H bars")
    return df_4h


def is_strong_bull_bar(open_, high, low, close, min_body_pct=MIN_BODY_PCT):
    """
    Strong bull bar:
    - Close > Open (bullish)
    - Body >= 65% of total range
    - Close in top 35% of bar range
    """
    bar_range = high - low
    if bar_range == 0:
        return False
    body      = abs(close - open_)
    body_pct  = body / bar_range
    close_pct = (close - low) / bar_range
    return (close > open_ and
            body_pct >= min_body_pct and
            close_pct >= 0.65)


def is_strong_bear_bar(open_, high, low, close, min_body_pct=MIN_BODY_PCT):
    """
    Strong bear bar:
    - Close < Open (bearish)
    - Body >= 65% of total range
    - Close in bottom 35% of bar range
    """
    bar_range = high - low
    if bar_range == 0:
        return False
    body      = abs(close - open_)
    body_pct  = body / bar_range
    close_pct = (close - low) / bar_range
    return (close < open_ and
            body_pct >= min_body_pct and
            close_pct <= 0.35)


def check_bar_pressure(df_4h, i, direction):
    """
    Check if recent 4H bars confirm trend direction
    through strong bar pressure.

    Rule (same as Al Brooks framework):
    - At least 3 of last 5 bars are strong bars, OR
    - All 3 of last 3 bars are strong bars

    Parameters
    ----------
    df_4h     : 4H DataFrame
    i         : current bar index
    direction : 'bull' or 'bear'

    Returns
    -------
    bool : True if pressure confirmed
    """
    if i < 5:
        return False

    last5_strong = 0
    last3_strong = 0

    for j in range(i - 4, i + 1):
        o = df_4h["Open"].iloc[j]
        h = df_4h["High"].iloc[j]
        l = df_4h["Low"].iloc[j]
        c = df_4h["Close"].iloc[j]

        if direction == "bull":
            strong = is_strong_bull_bar(o, h, l, c)
        else:
            strong = is_strong_bear_bar(o, h, l, c)

        if strong:
            last5_strong += 1
            if j >= i - 2:
                last3_strong += 1

    return (last5_strong >= MIN_STRONG_OF_5 or
            last3_strong >= MIN_STRONG_OF_3)


# ── MAIN BIAS CALCULATOR ───────────────────────────────────────────

def calculate_4h_bias(df_4h):
    """
    Calculate trend bias for every 4H bar.

    Three conditions must ALL be true for a bias:
    1. Price position relative to EMA 50
    2. EMA 50 slope direction
    3. Strong bar pressure in trend direction

    Parameters
    ----------
    df_4h : 4H OHLC DataFrame

    Returns
    -------
    df_4h with added columns:
        EMA50     : 50-period EMA value
        EMA_slope : EMA change over last 3 bars
        bar_pressure_bull : True if bull bar pressure confirmed
        bar_pressure_bear : True if bear bar pressure confirmed
        bias      : 'bullish', 'bearish', or 'neutral'
    """
    df = df_4h.copy()

    # ── EMA 50 ────────────────────────────────────────────────────
    df["EMA50"] = df["Close"].ewm(span=EMA_PERIOD, adjust=False).mean()

    # ── EMA Slope ─────────────────────────────────────────────────
    df["EMA_slope"] = df["EMA50"].diff(SLOPE_LOOKBACK)

    # ── Bar Pressure ──────────────────────────────────────────────
    bull_pressure = []
    bear_pressure = []

    for i in range(len(df)):
        bull_pressure.append(check_bar_pressure(df, i, "bull"))
        bear_pressure.append(check_bar_pressure(df, i, "bear"))

    df["bar_pressure_bull"] = bull_pressure
    df["bar_pressure_bear"] = bear_pressure

    # ── Bias Classification ───────────────────────────────────────
    biases = []

    for i in range(len(df)):
        row = df.iloc[i]

        if pd.isna(row["EMA50"]) or pd.isna(row["EMA_slope"]):
            biases.append("neutral")
            continue

        price_above_ema = row["Close"] > row["EMA50"]
        price_below_ema = row["Close"] < row["EMA50"]
        slope_rising    = row["EMA_slope"] > 0
        slope_falling   = row["EMA_slope"] < 0
        bull_bars       = row["bar_pressure_bull"]
        bear_bars       = row["bar_pressure_bear"]

        if price_above_ema and slope_rising and bull_bars:
            biases.append("bullish")
        elif price_below_ema and slope_falling and bear_bars:
            biases.append("bearish")
        else:
            biases.append("neutral")

    df["bias"] = biases
    return df


def map_bias_to_1h(df_1h, df_4h_bias):
    """
    Map the 4H bias back to every 1H bar.

    Each 1H bar gets the bias of the most recent completed
    4H bar — so we never look ahead (no future leaking).

    Parameters
    ----------
    df_1h       : 1H DataFrame
    df_4h_bias  : 4H DataFrame with bias column

    Returns
    -------
    df_1h with added 'htf_bias' column
    """
    df_1h = df_1h.copy()

    # Use merge_asof to map each 1H bar to the most recent 4H bias
    # This ensures we use the LAST COMPLETED 4H bar's bias
    bias_series = df_4h_bias[["bias"]].copy()
    bias_series.index.name = "Datetime"

    df_1h_reset   = df_1h.reset_index()
    bias_reset    = bias_series.reset_index()

    merged = pd.merge_asof(
        df_1h_reset.sort_values("Datetime"),
        bias_reset.sort_values("Datetime"),
        on        = "Datetime",
        direction = "backward"
    )

    merged = merged.set_index("Datetime")
    merged.index = df_1h.index
    df_1h["htf_bias"] = merged["bias"].values

    return df_1h


def print_bias_summary(df_4h_bias, df_1h_with_bias):
    """Print bias distribution summary."""

    bias_4h = df_4h_bias["bias"].value_counts()
    bias_1h = df_1h_with_bias["htf_bias"].value_counts()

    print()
    print("=" * 55)
    print("  4H EMA TREND BIAS RESULTS")
    print("=" * 55)
    print(f"\n  4H Bar Bias Distribution:")
    for bias, count in bias_4h.items():
        pct = count / len(df_4h_bias) * 100
        print(f"    {bias:<12} : {count:>5} bars ({pct:.1f}%)")

    print(f"\n  1H Bar Bias Distribution (mapped from 4H):")
    for bias, count in bias_1h.items():
        pct = count / len(df_1h_with_bias) * 100
        print(f"    {bias:<12} : {count:>5} bars ({pct:.1f}%)")

    print()
    print("  Sample — last 10 4H bars:")
    print(f"  {'Date':<22} {'Close':>8} {'EMA50':>8} "
          f"{'Slope':>8} {'Bias':<12}")
    print("  " + "-" * 60)
    for date, row in df_4h_bias.tail(10).iterrows():
        print(f"  {str(date)[:19]:<22} "
              f"{row['Close']:>8.4f} "
              f"{row['EMA50']:>8.4f} "
              f"{row['EMA_slope']:>8.4f} "
              f"{row['bias']:<12}")
    print("=" * 55)


# ── STANDALONE TEST ────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

    from data.fetch_data import load_data

    # Load 1H data
    df_1h = load_data("data/gbpusd_1h.csv")

    # Resample to 4H
    df_4h = resample_to_4h(df_1h)

    # Calculate bias
    print("Calculating 4H trend bias...")
    df_4h_bias = calculate_4h_bias(df_4h)

    # Map bias back to 1H
    print("Mapping bias to 1H bars...")
    df_1h = map_bias_to_1h(df_1h, df_4h_bias)

    # Print summary
    print_bias_summary(df_4h_bias, df_1h)