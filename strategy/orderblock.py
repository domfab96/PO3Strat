# orderblock.py
# PO3Strategy — Lesson 5: FVG (Fair Value Gap) Detector
# ICT Power of 3 | Visionary Prime Capitals
# Olufemi Dominic Fabian
#
# STOP LOSS: Always sweep candle extreme + 2 pips
# ENTRY:     Price retraces into FVG zone
# FVG:       Most recent FVG before the CHOCH level

import pandas as pd
import numpy as np


# ── SETTINGS ───────────────────────────────────────────────────────

FVG_RETEST_BARS  = 96
MIN_RISK_PIPS    = 10
MAX_RISK_PIPS    = 20
MIN_FVG_PIPS     = 5
STOP_BUFFER_PIPS = 2


# ── FVG DETECTION ──────────────────────────────────────────────────

def find_bear_fvg(df, sweep_idx, min_gap_pips=None):
    """
    Find Bear FVG after a bull sweep.
    FVG High = High of candle BEFORE displacement
    FVG Low  = Low of candle AFTER displacement
    """
    threshold  = min_gap_pips if min_gap_pips is not None else MIN_FVG_PIPS
    search_end = min(sweep_idx + 30, len(df) - 2)

    for i in range(sweep_idx, search_end):
        if i < 1 or i >= len(df) - 1:
            continue

        prev_high  = df["High"].iloc[i - 1]
        prev_low   = df["Low"].iloc[i - 1]
        curr_open  = df["Open"].iloc[i]
        curr_close = df["Close"].iloc[i]
        curr_high  = df["High"].iloc[i]
        curr_low   = df["Low"].iloc[i]
        next_low   = df["Low"].iloc[i + 1]

        curr_range = curr_high - curr_low
        if curr_range == 0:
            continue
        body_pct = abs(curr_close - curr_open) / curr_range
        if not (curr_close < curr_open and body_pct >= 0.50):
            continue

        fvg_high = prev_high
        fvg_low  = next_low

        if fvg_low > fvg_high:
            continue

        gap_pips = (fvg_high - fvg_low) / 0.0001
        if gap_pips < threshold:
            continue

        return {
            "fvg_type"         : "bear_fvg",
            "fvg_high"         : fvg_high,
            "fvg_low"          : fvg_low,
            "fvg_mid"          : (fvg_high + fvg_low) / 2,
            "gap_pips"         : round(gap_pips, 1),
            "first_candle_high": prev_high,
            "first_candle_low" : prev_low,
            "fvg_idx"          : i,
            "fvg_date"         : df.index[i]
        }

    return None


def find_bull_fvg(df, sweep_idx, min_gap_pips=None):
    """
    Find Bull FVG after a bear sweep.
    FVG High = High of candle AFTER displacement
    FVG Low  = Low of candle BEFORE displacement
    """
    threshold  = min_gap_pips if min_gap_pips is not None else MIN_FVG_PIPS
    search_end = min(sweep_idx + 30, len(df) - 2)

    for i in range(sweep_idx, search_end):
        if i < 1 or i >= len(df) - 1:
            continue

        prev_high  = df["High"].iloc[i - 1]
        prev_low   = df["Low"].iloc[i - 1]
        curr_open  = df["Open"].iloc[i]
        curr_close = df["Close"].iloc[i]
        curr_high  = df["High"].iloc[i]
        curr_low   = df["Low"].iloc[i]
        next_high  = df["High"].iloc[i + 1]

        curr_range = curr_high - curr_low
        if curr_range == 0:
            continue
        body_pct = abs(curr_close - curr_open) / curr_range
        if not (curr_close > curr_open and body_pct >= 0.50):
            continue

        fvg_high = next_high
        fvg_low  = prev_low

        if fvg_low > fvg_high:
            continue

        gap_pips = (fvg_high - fvg_low) / 0.0001
        if gap_pips < threshold:
            continue

        return {
            "fvg_type"         : "bull_fvg",
            "fvg_high"         : fvg_high,
            "fvg_low"          : fvg_low,
            "fvg_mid"          : (fvg_high + fvg_low) / 2,
            "gap_pips"         : round(gap_pips, 1),
            "first_candle_high": prev_high,
            "first_candle_low" : prev_low,
            "fvg_idx"          : i,
            "fvg_date"         : df.index[i]
        }

    return None


def check_fvg_retest(df, fvg, choch_idx, sweep_stop,
                     min_risk=None, max_risk=None):
    """
    Check if price retests the FVG zone after CHOCH.
    Stop loss comes from sweep_stop (sweep extreme + 2 pips).
    Risk limits passed as parameters to avoid module constant issues.
    """
    if fvg is None:
        return None

    # Use passed values or fall back to module constants
    _min_risk  = min_risk if min_risk is not None else MIN_RISK_PIPS
    _max_risk  = max_risk if max_risk is not None else MAX_RISK_PIPS

    fvg_high   = fvg["fvg_high"]
    fvg_low    = fvg["fvg_low"]
    fvg_type   = fvg["fvg_type"]
    search_end = min(choch_idx + FVG_RETEST_BARS, len(df) - 1)

    for i in range(choch_idx + 1, search_end + 1):
        bar_high = df["High"].iloc[i]
        bar_low  = df["Low"].iloc[i]

        if fvg_type == "bull_fvg":
            if bar_low <= fvg_high and bar_high >= fvg_low:
                entry_price = fvg_high
                stop_price  = sweep_stop
                risk_pips   = abs(entry_price - stop_price) / 0.0001

                if risk_pips < _min_risk:
                    continue
                if risk_pips > _max_risk:
                    continue

                return {
                    "retest_idx"  : i,
                    "retest_date" : df.index[i],
                    "entry_price" : entry_price,
                    "stop_price"  : stop_price,
                    "fvg_high"    : fvg_high,
                    "fvg_low"     : fvg_low,
                    "risk_pips"   : round(risk_pips, 1)
                }

        elif fvg_type == "bear_fvg":
            if bar_high >= fvg_low and bar_low <= fvg_high:
                entry_price = fvg_low
                stop_price  = sweep_stop
                risk_pips   = abs(entry_price - stop_price) / 0.0001

                if risk_pips < _min_risk:
                    continue
                if risk_pips > _max_risk:
                    continue

                return {
                    "retest_idx"  : i,
                    "retest_date" : df.index[i],
                    "entry_price" : entry_price,
                    "stop_price"  : stop_price,
                    "fvg_high"    : fvg_high,
                    "fvg_low"     : fvg_low,
                    "risk_pips"   : round(risk_pips, 1)
                }

    return None


# ── MAIN DETECTOR ──────────────────────────────────────────────────

def detect_orderblocks(df, min_fvg_pips=None,
                       min_risk=None, max_risk=None):
    """
    Detect FVG order blocks and retests for all CHOCH setups.

    Parameters passed explicitly to override module constants.
    Stop loss = sweep candle extreme + 2 pips (from sweep_stop).
    One setup per CHOCH only.
    """
    # Use passed values or module constants
    _min_fvg  = min_fvg_pips if min_fvg_pips is not None else MIN_FVG_PIPS
    _min_risk = min_risk      if min_risk      is not None else MIN_RISK_PIPS
    _max_risk = max_risk      if max_risk      is not None else MAX_RISK_PIPS

    df = df.copy()

    df["ob_high"]     = np.nan
    df["ob_low"]      = np.nan
    df["ob_type"]     = None
    df["ob_retest"]   = False
    df["entry_price"] = np.nan
    df["stop_price"]  = np.nan
    df["risk_pips"]   = np.nan
    df["setup_valid"] = False

    if "sweep_excess" not in df.columns:
        df["sweep_excess"] = np.nan

    sweep_indices    = df[df["sweep_bar"] == True].index.tolist()
    used_choch_dates = set()

    for sweep_date in sweep_indices:
        sweep_idx  = df.index.get_loc(sweep_date)
        sweep_type = df.loc[sweep_date, "sweep_type"]

        # Find corresponding CHOCH
        choch_mask = (
            (df.index > sweep_date) &
            (df["choch_bar"] == True)
        )
        choch_rows = df[choch_mask]

        if choch_rows.empty:
            continue

        choch_date = choch_rows.index[0]
        choch_idx  = df.index.get_loc(choch_date)

        if choch_date in used_choch_dates:
            continue

        # Get sweep_stop from CHOCH bar
        sweep_stop = df.loc[choch_date, "sweep_stop"]
        if pd.isna(sweep_stop):
            continue

        # Find FVG
        if sweep_type == "bull_sweep":
            fvg = find_bear_fvg(df, sweep_idx, min_gap_pips=_min_fvg)
        else:
            fvg = find_bull_fvg(df, sweep_idx, min_gap_pips=_min_fvg)

        if fvg is None:
            continue

        # Check retest — pass risk limits explicitly
        retest = check_fvg_retest(
            df, fvg, choch_idx, sweep_stop,
            min_risk=_min_risk,
            max_risk=_max_risk
        )

        if retest is None:
            continue

        retest_idx = retest["retest_idx"]

        df.iloc[retest_idx, df.columns.get_loc("ob_high")]     = retest["fvg_high"]
        df.iloc[retest_idx, df.columns.get_loc("ob_low")]      = retest["fvg_low"]
        df.iloc[retest_idx, df.columns.get_loc("ob_type")]     = fvg["fvg_type"]
        df.iloc[retest_idx, df.columns.get_loc("ob_retest")]   = True
        df.iloc[retest_idx, df.columns.get_loc("entry_price")] = retest["entry_price"]
        df.iloc[retest_idx, df.columns.get_loc("stop_price")]  = retest["stop_price"]
        df.iloc[retest_idx, df.columns.get_loc("risk_pips")]   = retest["risk_pips"]
        df.iloc[retest_idx, df.columns.get_loc("setup_valid")] = True

        # Carry sweep excess forward
        sweep_excess_val = df.loc[sweep_date, "sweep_excess"]
        df.iloc[retest_idx, df.columns.get_loc("sweep_excess")] = sweep_excess_val

        used_choch_dates.add(choch_date)

    return df


def get_ob_summary(df):
    """Print FVG detection summary."""
    choch_bars   = df[df["choch_bar"]   == True]
    valid_setups = df[df["setup_valid"] == True]
    bull_setups  = valid_setups[valid_setups["ob_type"] == "bull_fvg"]
    bear_setups  = valid_setups[valid_setups["ob_type"] == "bear_fvg"]

    print()
    print("=" * 60)
    print("  FVG ORDER BLOCK DETECTION RESULTS")
    print("=" * 60)
    print(f"  CHOCH confirmations    : {len(choch_bars)}")
    print(f"  FVG retests found      : {len(valid_setups)}")
    if len(choch_bars) > 0:
        print(f"  Retest rate            : "
              f"{len(valid_setups)/len(choch_bars)*100:.1f}%")
    print("-" * 60)
    print(f"  Bull FVG setups (BUY)  : {len(bull_setups)}")
    print(f"  Bear FVG setups (SELL) : {len(bear_setups)}")
    print(f"  COMPLETE SETUPS        : {len(valid_setups)}")
    print()

    if not valid_setups.empty:
        print(f"  {'Date':<14} {'Type':<12} {'Entry':>8} "
              f"{'Stop':>8} {'Risk(pips)':>12}")
        print("  " + "-" * 58)
        for date, row in valid_setups.iterrows():
            print(f"  {str(date.date()):<14} "
                  f"{row['ob_type']:<12} "
                  f"{row['entry_price']:>8.4f} "
                  f"{row['stop_price']:>8.4f} "
                  f"{row['risk_pips']:>12.1f}")
    print("=" * 60)


# ── STANDALONE TEST ────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

    from data.fetch_data import load_mt5_csv
    from strategy.asian_range import (
        label_sessions, calculate_asian_ranges, merge_ranges_with_bars
    )
    from strategy.trend_bias.ema_bias import (
        resample_to_4h, calculate_4h_bias, map_bias_to_1h
    )
    from strategy.sweep_detector import detect_sweeps
    from strategy.choch_detector import detect_choch

    df_1h = load_mt5_csv("data/gbpusd_15m.csv")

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

    print("Step 5: FVG order blocks...")
    df = detect_orderblocks(df,
                            min_fvg_pips=5,
                            min_risk=10,
                            max_risk=20)

    get_ob_summary(df)