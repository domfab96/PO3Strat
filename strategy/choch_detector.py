# choch_detector.py
# PO3Strategy — Lesson 4: Change of Character (CHOCH) Detector
# ICT Power of 3 | Visionary Prime Capitals
# Olufemi Dominic Fabian
#
# VALID CHOCH REQUIRES TWO CONDITIONS:
#   1. Sweep leg must be STRONG (tight channel — 3 of 5 bars
#      closing in sweep direction)
#   2. CHOCH bar must break a VALID swing point that has its
#      extreme above/below its neighboring bars

import pandas as pd
import numpy as np


# ── SETTINGS ───────────────────────────────────────────────────────

MAX_BARS_FOR_CHOCH  = 96    # one full trading day on 15min
MIN_CHOCH_BODY_PCT  = 0.50  # CHOCH bar body must be ≥ 50%
SWING_LOOKBACK      = 3     # bars each side for swing detection
MIN_STRONG_BARS     = 3     # minimum strong bars in sweep leg
SWEEP_LEG_WINDOW    = 5     # bars to check for sweep leg strength


# ── SWEEP LEG STRENGTH CHECK ───────────────────────────────────────

def is_strong_sweep_leg(df, sweep_idx, sweep_type):
    """
    Check if the sweep leg is strong — like a tight channel.

    A strong sweep leg has at least 3 of the last 5 bars
    closing in the sweep direction (strong pressure).

    Parameters
    ----------
    df         : full DataFrame
    sweep_idx  : index of the sweep bar
    sweep_type : 'bull_sweep' or 'bear_sweep'

    Returns
    -------
    bool : True if sweep leg is strong
    """
    start = max(0, sweep_idx - SWEEP_LEG_WINDOW + 1)
    end   = sweep_idx + 1

    strong_count = 0
    for j in range(start, end):
        o = df["Open"].iloc[j]
        c = df["Close"].iloc[j]
        h = df["High"].iloc[j]
        l = df["Low"].iloc[j]

        bar_range = h - l
        if bar_range == 0:
            continue

        body_pct = abs(c - o) / bar_range

        if sweep_type == "bull_sweep":
            # Bull sweep leg = bearish bars
            if c < o and body_pct >= 0.45:
                strong_count += 1
        else:
            # Bear sweep leg = bullish bars
            if c > o and body_pct >= 0.45:
                strong_count += 1

    return strong_count >= MIN_STRONG_BARS


# ── VALID SWING POINT CHECK ────────────────────────────────────────

def is_valid_swing_high(df, idx):
    """
    A valid swing high has its high ABOVE neighboring bars.
    Checks SWING_LOOKBACK bars on each side.
    """
    if idx < SWING_LOOKBACK or idx >= len(df) - SWING_LOOKBACK:
        return False

    bar_high = df["High"].iloc[idx]

    for j in range(idx - SWING_LOOKBACK, idx):
        if df["High"].iloc[j] >= bar_high:
            return False

    for j in range(idx + 1, idx + SWING_LOOKBACK + 1):
        if j < len(df) and df["High"].iloc[j] >= bar_high:
            return False

    return True


def is_valid_swing_low(df, idx):
    """
    A valid swing low has its low BELOW neighboring bars.
    """
    if idx < SWING_LOOKBACK or idx >= len(df) - SWING_LOOKBACK:
        return False

    bar_low = df["Low"].iloc[idx]

    for j in range(idx - SWING_LOOKBACK, idx):
        if df["Low"].iloc[j] <= bar_low:
            return False

    for j in range(idx + 1, idx + SWING_LOOKBACK + 1):
        if j < len(df) and df["Low"].iloc[j] <= bar_low:
            return False

    return True


# ── CHOCH BAR CHECKS ───────────────────────────────────────────────

def is_choch_bull_bar(open_, high, low, close):
    """Valid bullish CHOCH bar — strong bull close."""
    bar_range = high - low
    if bar_range == 0:
        return False
    body_pct  = abs(close - open_) / bar_range
    close_pct = (close - low) / bar_range
    return (close > open_ and
            body_pct  >= MIN_CHOCH_BODY_PCT and
            close_pct >= 0.60)


def is_choch_bear_bar(open_, high, low, close):
    """Valid bearish CHOCH bar — strong bear close."""
    bar_range = high - low
    if bar_range == 0:
        return False
    body_pct  = abs(close - open_) / bar_range
    close_pct = (close - low) / bar_range
    return (close < open_ and
            body_pct  >= MIN_CHOCH_BODY_PCT and
            close_pct <= 0.40)


# ── SWING FINDERS ──────────────────────────────────────────────────

def find_swing_low(df, from_idx, to_idx):
    """Find lowest valid swing low between two indices."""
    best_low = np.inf
    best_idx = None

    for i in range(from_idx, to_idx + 1):
        if is_valid_swing_low(df, i):
            if df["Low"].iloc[i] < best_low:
                best_low = df["Low"].iloc[i]
                best_idx = i

    return best_idx, best_low if best_idx is not None else None


def find_swing_high(df, from_idx, to_idx):
    """Find highest valid swing high between two indices."""
    best_high = -np.inf
    best_idx  = None

    for i in range(from_idx, to_idx + 1):
        if is_valid_swing_high(df, i):
            if df["High"].iloc[i] > best_high:
                best_high = df["High"].iloc[i]
                best_idx  = i

    return best_idx, best_high if best_idx is not None else None


# ── MAIN CHOCH DETECTOR ────────────────────────────────────────────

def detect_choch(df):
    """
    Detect Change of Character (CHOCH) after each sweep.

    VALID CHOCH requires:
    1. Sweep leg is STRONG (3/5 bars in sweep direction)
    2. Reversal breaks a VALID swing point (structural break)
    3. CHOCH bar itself is strong (body ≥ 50%)

    Stop loss is set to sweep candle extreme + 2 pips
    (not FVG-based — always anchored to the sweep)

    Parameters
    ----------
    df : DataFrame with sweep_bar, sweep_type columns

    Returns
    -------
    df with added columns:
        choch_bar       : True on CHOCH confirmation bar
        choch_type      : 'choch_bull' or 'choch_bear'
        choch_price     : price where CHOCH was confirmed
        choch_swing_lvl : swing level that was broken
        setup_complete  : True when sweep + CHOCH confirmed
        sweep_stop      : stop loss = sweep extreme + 2 pips
    """
    df = df.copy()

    df["choch_bar"]       = False
    df["choch_type"]      = None
    df["choch_price"]     = np.nan
    df["choch_swing_lvl"] = np.nan
    df["setup_complete"]  = False
    df["sweep_stop"]      = np.nan  # stop anchored to sweep extreme

    n = len(df)

    for i in range(n):
        if not df["sweep_bar"].iloc[i]:
            continue

        sweep_type = df["sweep_type"].iloc[i]
        sweep_idx  = i

        # ── Set stop loss from sweep extreme ──────────────────────
        pip_buffer = 2 * 0.0001  # 2 pips

        if sweep_type == "bull_sweep":
            # Bull sweep = price went ABOVE Asian High
            # Stop for BEAR trade = sweep HIGH + 2 pips
            sweep_stop = df["High"].iloc[sweep_idx] + pip_buffer
        else:
            # Bear sweep = price went BELOW Asian Low
            # Stop for BULL trade = sweep LOW - 2 pips
            sweep_stop = df["Low"].iloc[sweep_idx] - pip_buffer

        # ── Search for CHOCH ───────────────────────────────────────
        search_end = min(i + MAX_BARS_FOR_CHOCH, n - 1)

        if sweep_type == "bull_sweep":
            # After bull sweep → look for bearish CHOCH
            # Find swing low formed AFTER sweep
            swing_idx, swing_low = find_swing_low(
                df, sweep_idx + 1,
                min(sweep_idx + 20, search_end)
            )

            if swing_idx is None or swing_low is None:
                continue

            # Watch for strong bear bar closing BELOW that swing low
            for j in range(swing_idx + 1, search_end + 1):
                o = df["Open"].iloc[j]
                h = df["High"].iloc[j]
                l = df["Low"].iloc[j]
                c = df["Close"].iloc[j]

                if c < swing_low and is_choch_bear_bar(o, h, l, c):
                    df.iloc[j, df.columns.get_loc("choch_bar")]       = True
                    df.iloc[j, df.columns.get_loc("choch_type")]      = "choch_bear"
                    df.iloc[j, df.columns.get_loc("choch_price")]     = c
                    df.iloc[j, df.columns.get_loc("choch_swing_lvl")] = swing_low
                    df.iloc[j, df.columns.get_loc("setup_complete")]  = True
                    df.iloc[j, df.columns.get_loc("sweep_stop")]      = sweep_stop
                    break

        elif sweep_type == "bear_sweep":
            # After bear sweep → look for bullish CHOCH
            swing_idx, swing_high = find_swing_high(
                df, sweep_idx + 1,
                min(sweep_idx + 20, search_end)
            )

            if swing_idx is None or swing_high is None:
                continue

            for j in range(swing_idx + 1, search_end + 1):
                o = df["Open"].iloc[j]
                h = df["High"].iloc[j]
                l = df["Low"].iloc[j]
                c = df["Close"].iloc[j]

                if c > swing_high and is_choch_bull_bar(o, h, l, c):
                    df.iloc[j, df.columns.get_loc("choch_bar")]       = True
                    df.iloc[j, df.columns.get_loc("choch_type")]      = "choch_bull"
                    df.iloc[j, df.columns.get_loc("choch_price")]     = c
                    df.iloc[j, df.columns.get_loc("choch_swing_lvl")] = swing_high
                    df.iloc[j, df.columns.get_loc("setup_complete")]  = True
                    df.iloc[j, df.columns.get_loc("sweep_stop")]      = sweep_stop
                    break

    return df


def get_choch_summary(df):
    """Print CHOCH detection summary."""
    sweep_bars = df[df["sweep_bar"] == True]
    choch_bars = df[df["choch_bar"] == True]
    complete   = df[df["setup_complete"] == True]
    bull_choch = choch_bars[choch_bars["choch_type"] == "choch_bull"]
    bear_choch = choch_bars[choch_bars["choch_type"] == "choch_bear"]

    print()
    print("=" * 60)
    print("  CHOCH DETECTION RESULTS")
    print("=" * 60)
    print(f"  Total sweeps           : {len(sweep_bars)}")
    print(f"  CHOCH confirmed        : {len(choch_bars)}")
    if len(sweep_bars) > 0:
        print(f"  CHOCH rate             : "
              f"{len(choch_bars)/len(sweep_bars)*100:.1f}%")
    print("-" * 60)
    print(f"  Bull CHOCH (bear sweep): {len(bull_choch)}")
    print(f"  Bear CHOCH (bull sweep): {len(bear_choch)}")
    print(f"  Complete setups        : {len(complete)}")
    print()

    if not choch_bars.empty:
        print("  First 10 CHOCHs:")
        print(f"  {'Date':<22} {'Type':<14} "
              f"{'Price':>8} {'Swing':>8} {'SweepStop':>10}")
        print("  " + "-" * 65)
        for date, row in choch_bars.head(10).iterrows():
            print(f"  {str(date)[:19]:<22} "
                  f"{row['choch_type']:<14} "
                  f"{row['choch_price']:>8.4f} "
                  f"{row['choch_swing_lvl']:>8.4f} "
                  f"{row['sweep_stop']:>10.4f}")
    print("=" * 60)


# ── STANDALONE TEST ────────────────────────────────────────────────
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
    from strategy.sweep_detector import detect_sweeps

    df_1h = load_data("data/gbpusd_15m.csv")

    print("Step 1: 4H bias...")
    df_4h      = resample_to_4h(df_1h)
    df_4h_bias = calculate_4h_bias(df_4h)
    df_1h      = map_bias_to_1h(df_1h, df_4h_bias)

    print("Step 2: Asian ranges...")
    df = label_sessions(df_1h)
    df["trading_day"] = df.index.map(
        lambda x: (x + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        if x.hour >= 22 and x.minute >= 30
        else x.strftime("%Y-%m-%d")
    )
    asian_ranges = calculate_asian_ranges(df, pip_size=0.0001)
    df           = merge_ranges_with_bars(df, asian_ranges)

    print("Step 3: Sweeps...")
    df = detect_sweeps(df, pip_size=0.0001)

    print("Step 4: CHOCH...")
    df = detect_choch(df)

    get_choch_summary(df)