# multi_backtest.py
# PO3Strategy — Multi-Timeframe Backtest
# ICT Power of 3 | Visionary Prime Capitals
# Olufemi Dominic Fabian

import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from data.fetch_data import load_data, load_mt5_csv
from strategy.asian_range import (
    label_sessions, calculate_asian_ranges, merge_ranges_with_bars
)
from strategy.trend_bias.ema_bias import (
    resample_to_4h, calculate_4h_bias, map_bias_to_1h
)
from strategy.sweep_detector import detect_sweeps, resolve_double_sweeps
from strategy.choch_detector  import detect_choch
from strategy.orderblock      import detect_orderblocks
from strategy.signal_engine   import (
    generate_signals, run_single_target, calculate_metrics
)
import strategy.sweep_detector as sd
import strategy.choch_detector as cd
import strategy.signal_engine  as se


# ── INSTRUMENTS ────────────────────────────────────────────────────

INSTRUMENTS = {
    "GBPUSD_15m": {"file": "data/gbpusd_15m.csv", "pip": 0.0001,
                   "category": "Forex", "asian_min": 17, "asian_max": 50},
    "GBPUSD_10m": {"file": "data/gbpusd_10m.csv", "pip": 0.0001,
                   "category": "Forex", "asian_min": 17, "asian_max": 50},
    "GBPUSD_5m" : {"file": "data/gbpusd_5m.csv",  "pip": 0.0001,
                   "category": "Forex", "asian_min": 17, "asian_max": 50},
}

TARGET_R        = 1.5
INITIAL_CAPITAL = 10000

# ── STRATEGY SETTINGS ──────────────────────────────────────────────
# All risk parameters defined here — passed explicitly to functions

STRATEGY = {
    "min_risk"    : 10,
    "max_risk"    : 20,
    "min_fvg"     : 5,
    "stop_buffer" : 2,
    "min_sweep"   : 6,
}


# ── PIPELINE ───────────────────────────────────────────────────────

def run_instrument(name, info):
    """
    Run complete PO3 pipeline on one instrument.
    All settings passed explicitly — no module-level globals relied upon.
    """
    pip_size  = info["pip"]
    min_risk  = STRATEGY["min_risk"]
    max_risk  = STRATEGY["max_risk"]
    min_fvg   = STRATEGY["min_fvg"]
    min_sweep = STRATEGY["min_sweep"]

    # ── Timeframe-specific window sizes ───────────────────────────
    if "5m.csv" in info["file"]:
        choch_window = 288    # 24h × 12 bars/h on 5min
        retest_bars  = 288
        tf_label     = "5min"
    elif "10m.csv" in info["file"]:
        choch_window = 144    # 24h × 6 bars/h on 10min
        retest_bars  = 144
        tf_label     = "10min"
    else:
        choch_window = 96     # 24h × 4 bars/h on 15min
        retest_bars  = 96
        tf_label     = "15min"

    # Set module-level settings
    cd.MAX_BARS_FOR_CHOCH = choch_window
    se.MIN_SWEEP_EXCESS   = min_sweep
    se.INITIAL_CAPITAL    = INITIAL_CAPITAL
    sd.MIN_ASIAN_RANGE_PIPS = info["asian_min"]
    sd.MAX_ASIAN_RANGE_PIPS = info["asian_max"]

    print(f"  [{tf_label}] max_risk={max_risk}  "
          f"min_fvg={min_fvg}  "
          f"min_sweep={min_sweep}  "
          f"choch_window={choch_window}")

    try:
        # ── Load data ─────────────────────────────────────────────
        mt5_files = ["gbpusd_5m", "gbpusd_10m", "gbpusd_15m",
                     "eurusd_15m", "usdjpy_15m"]
        if any(x in info["file"] for x in mt5_files):
            df_1h = load_mt5_csv(info["file"])
        else:
            df_1h = load_data(info["file"])

        if df_1h is None or len(df_1h) < 100:
            print(f"  {name}: insufficient data")
            return None

        # ── Step 1: 4H bias ───────────────────────────────────────
        df_4h      = resample_to_4h(df_1h)
        df_4h_bias = calculate_4h_bias(df_4h)
        df_1h      = map_bias_to_1h(df_1h, df_4h_bias)

        # ── Step 2: Asian ranges ──────────────────────────────────
        df = label_sessions(df_1h)
        df["trading_day"] = df.index.map(
            lambda x: (x + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            if x.hour >= 22 and x.minute >= 30
            else x.strftime("%Y-%m-%d")
        )

        asian_ranges = calculate_asian_ranges(df, pip_size=pip_size)
        df           = merge_ranges_with_bars(df, asian_ranges)

        # ── Step 3: Sweeps ────────────────────────────────────────
        df = detect_sweeps(df, pip_size=pip_size)

        # ── Step 4: CHOCH (first pass) ────────────────────────────
        df = detect_choch(df)

        # ── Step 4b: Resolve double sweeps ────────────────────────
        df = resolve_double_sweeps(df)

        # ── Step 4c: Reset and re-run CHOCH ───────────────────────
        df["choch_bar"]       = False
        df["choch_type"]      = None
        df["choch_price"]     = np.nan
        df["choch_swing_lvl"] = np.nan
        df["setup_complete"]  = False
        df["sweep_stop"]      = np.nan
        df = detect_choch(df)

        # ── Step 5: Order blocks ──────────────────────────────────
        # Pass all risk params explicitly — avoids module constant issues
        df = detect_orderblocks(
            df,
            min_fvg_pips = min_fvg,
            min_risk     = min_risk,
            max_risk     = max_risk
        )

        # Also set FVG_RETEST_BARS on the module for retest window
        import strategy.orderblock as ob_mod
        ob_mod.FVG_RETEST_BARS = retest_bars

        # ── Step 6: Signals ───────────────────────────────────────
        signals = generate_signals(df)

        # Summary line
        sweeps = df[df["sweep_bar"]  == True]
        chochs = df[df["choch_bar"]  == True]
        setups = df[df["setup_valid"]== True]

        print(f"  {name:<14}: "
              f"sweeps={len(sweeps):>5}  "
              f"chochs={len(chochs):>4}  "
              f"setups={len(setups):>4}  "
              f"signals={len(signals):>4}")

        if len(signals) == 0:
            return {
                "name"         : name,
                "category"     : info["category"],
                "total_trades" : 0,
                "win_rate"     : 0,
                "total_return" : 0,
                "ann_return"   : 0,
                "sharpe"       : 0,
                "max_drawdown" : 0,
                "profit_factor": 0,
                "exp_value"    : 0,
                "final_capital": INITIAL_CAPITAL,
                "signals"      : 0,
            }

        # ── Step 7: Backtest ──────────────────────────────────────
        trade_log = run_single_target(df, signals, target_r=TARGET_R)

        # Print trade details
        if len(trade_log) > 0:
            print(f"\n  Trade details ({name}):")
            print(f"  {'#':<4} {'Entry':<12} {'Exit':<12} "
                  f"{'Dir':<6} {'Risk':>6} {'P&L':>9} "
                  f"{'Reason':<18} {'Sweep':>6}")
            print("  " + "-" * 72)
            for i, t in enumerate(trade_log, 1):
                sweep = t.get("sweep_excess", 0) or 0
                print(f"  {i:<4} "
                      f"{str(t['entry_date'])[:10]:<12} "
                      f"{str(t['exit_date'])[:10]:<12} "
                      f"{t['direction']:<6} "
                      f"{t['risk_pips']:>6.1f} "
                      f"£{t['pnl']:>+8.2f} "
                      f"{t['exit_reason']:<18} "
                      f"{float(sweep):>6.1f}")
            print()

        metrics            = calculate_metrics(trade_log, label=name)
        metrics["name"]    = name
        metrics["category"]= info["category"]
        metrics["signals"] = len(signals)

        return metrics

    except Exception as e:
        print(f"  {name}: ERROR — {e}")
        import traceback
        traceback.print_exc()
        return None


# ── RUN ALL ────────────────────────────────────────────────────────

def run_all():
    print()
    print("=" * 70)
    print("  PO3 STRATEGY — MULTI-TIMEFRAME BACKTEST")
    print("  ICT Power of 3 | Visionary Prime Capitals")
    print(f"  Target: {TARGET_R}R  |  London session only")
    print(f"  Max risk: {STRATEGY['max_risk']}pips  "
          f"Min sweep: {STRATEGY['min_sweep']}pips  "
          f"Min FVG: {STRATEGY['min_fvg']}pips")
    print("=" * 70)
    print()

    results = []
    for name, info in INSTRUMENTS.items():
        print(f"\n── {name} ──")
        m = run_instrument(name, info)
        if m:
            results.append(m)

    return results


# ── RESULTS TABLE ──────────────────────────────────────────────────

def print_table(results):
    if not results:
        print("No results.")
        return

    results_sorted = sorted(
        results,
        key=lambda x: x.get("total_return", -999),
        reverse=True
    )

    print()
    print("=" * 95)
    print("  MULTI-TIMEFRAME RESULTS — PO3 Strategy")
    print("=" * 95)
    print(f"  {'Instrument':<14} {'Category':<10} {'Trades':>6} "
          f"{'Win%':>6} {'Return%':>8} {'Ann%':>7} "
          f"{'Sharpe':>8} {'MaxDD%':>7} {'PF':>6} {'EV£':>8}")
    print("  " + "-" * 90)

    for m in results_sorted:
        t = m.get("total_trades", 0)
        if t == 0:
            print(f"  {m['name']:<14} {m['category']:<10} "
                  f"{'0':>6} {'—':>6} {'—':>8} {'—':>7} "
                  f"{'—':>8} {'—':>7} {'—':>6} {'—':>8}")
            continue
        print(f"  {m['name']:<14} "
              f"{m['category']:<10} "
              f"{t:>6} "
              f"{m['win_rate']:>6.1f}% "
              f"{m['total_return']:>+7.2f}% "
              f"{m['ann_return']:>+6.2f}% "
              f"{m['sharpe']:>8.3f} "
              f"{m['max_drawdown']:>6.2f}% "
              f"{m['profit_factor']:>6.2f}x "
              f"£{m['exp_value']:>+7.2f}")

    print("=" * 95)


# ── MAIN ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    results = run_all()
    print_table(results)

    os.makedirs("results", exist_ok=True)
    rows = [{k: v for k, v in m.items() if k != "session_perf"}
            for m in results]
    pd.DataFrame(rows).to_csv(
        "results/multi_timeframe_results.csv", index=False
    )
    print("\n  Saved to results/multi_timeframe_results.csv")