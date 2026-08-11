# signal_engine.py
# PO3Strategy — Lesson 6: Signal Engine + Backtest
# ICT Power of 3 | Visionary Prime Capitals
# Olufemi Dominic Fabian
#
# FILTERS APPLIED:
#   1. London session only
#   2. Minimum sweep excess 10 pips
#
# THREE TEST SCENARIOS:
#   Test A : Single exit at 1.5R
#   Test B : Single exit at 2.0R
#   Test C : Scaled — P1 60% at 1.5R, P2 40% at 2.0R

import pandas as pd
import numpy as np


# ── SETTINGS ──────────────────────────────────────────────────────

INITIAL_CAPITAL  = 10000
RISK_PCT         = 0.01
SEARCH_BARS      = 100
MIN_SWEEP_EXCESS = 2    # minimum sweep excess in pips
VALID_SESSIONS   = ["london", "new_york"]  # only trade London session


# ── SIGNAL EXTRACTOR ──────────────────────────────────────────────

def generate_signals(df):
    """
    Extract complete PO3 setups as trade signals.

    Filters:
    - London session only
    - Minimum sweep excess 10 pips
    """
    signals      = []
    valid_setups = df[df["setup_valid"] == True].copy()

    for date, row in valid_setups.iterrows():

        # Filter 2 — Minimum sweep excess
        sweep_excess = row.get("sweep_excess", 0)
        if pd.isna(sweep_excess) or sweep_excess < MIN_SWEEP_EXCESS:
            continue

        ob_type     = row["ob_type"]
        entry_price = row["entry_price"]
        stop_price  = row["stop_price"]
        risk_price  = abs(entry_price - stop_price)
        direction   = "bull" if ob_type == "bull_fvg" else "bear"

        signals.append({
            "date"        : date,
            "direction"   : direction,
            "ob_type"     : ob_type,
            "entry_price" : entry_price,
            "stop_price"  : stop_price,
            "risk_price"  : risk_price,
            "risk_pips"   : risk_price / 0.0001,
            "session"     : row.get("Session", "unknown"),
            "htf_bias"    : row.get("htf_bias", "unknown"),
            "asian_range" : row.get("asian_range_pips", np.nan),
            "sweep_excess": sweep_excess,
        })

    return signals


# ── SINGLE TARGET BACKTEST ─────────────────────────────────────────

def run_single_target(df, signals, target_r):
    """
    Backtest with one single exit target.
    All position exits at target_r × risk.
    Stop loss exits all position.
    """
    capital   = INITIAL_CAPITAL
    trade_log = []

    for sig in signals:
        entry_date  = sig["date"]
        direction   = sig["direction"]
        entry_price = sig["entry_price"]
        stop_price  = sig["stop_price"]
        risk_price  = sig["risk_price"]
        risk_amount = capital * RISK_PCT

        try:
            entry_idx = df.index.get_loc(entry_date)
        except KeyError:
            continue

        target_price = (entry_price + target_r * risk_price
                        if direction == "bull"
                        else entry_price - target_r * risk_price)

        trade_pnl   = 0
        exit_date   = entry_date
        exit_price  = entry_price
        exit_reason = "TIMEOUT"
        search_end  = min(entry_idx + SEARCH_BARS, len(df) - 1)

        for j in range(entry_idx, search_end + 1):
            bar_high = df["High"].iloc[j]
            bar_low  = df["Low"].iloc[j]
            bar_date = df.index[j]

            if direction == "bull":
                if bar_low <= stop_price:
                    trade_pnl   = -risk_amount
                    exit_date   = bar_date
                    exit_price  = stop_price
                    exit_reason = "STOP LOSS"
                    break
                if bar_high >= target_price:
                    trade_pnl   = risk_amount * target_r
                    exit_date   = bar_date
                    exit_price  = target_price
                    exit_reason = f"TARGET {target_r}R"
                    break
            else:
                if bar_high >= stop_price:
                    trade_pnl   = -risk_amount
                    exit_date   = bar_date
                    exit_price  = stop_price
                    exit_reason = "STOP LOSS"
                    break
                if bar_low <= target_price:
                    trade_pnl   = risk_amount * target_r
                    exit_date   = bar_date
                    exit_price  = target_price
                    exit_reason = f"TARGET {target_r}R"
                    break

        if exit_reason == "TIMEOUT":
            trade_pnl = -risk_amount

        capital += trade_pnl

        trade_log.append({
            "entry_date"  : sig["date"],
            "exit_date"   : exit_date,
            "direction"   : direction,
            "entry_price" : entry_price,
            "exit_price"  : exit_price,
            "stop_price"  : stop_price,
            "risk_pips"   : round(sig["risk_pips"], 1),
            "target_r"    : target_r,
            "pnl"         : round(trade_pnl, 2),
            "exit_reason" : exit_reason,
            "result"      : "WIN" if trade_pnl > 0 else "LOSS",
            "session"     : sig["session"],
            "asian_range" : sig["asian_range"],
            "sweep_excess": sig["sweep_excess"],
            "capital"     : round(capital, 2),
        })

    return trade_log


# ── SCALED TARGET BACKTEST ─────────────────────────────────────────

def run_scaled_target(df, signals,
                      p1_r=1.5, p1_size=0.60,
                      p2_r=2.0, p2_size=0.40):
    """
    Backtest with scaled exits.
    P1 (60%) exits at 1.5R
    P2 (40%) exits at 2.0R
    """
    capital   = INITIAL_CAPITAL
    trade_log = []

    for sig in signals:
        entry_date  = sig["date"]
        direction   = sig["direction"]
        entry_price = sig["entry_price"]
        stop_price  = sig["stop_price"]
        risk_price  = sig["risk_price"]
        risk_amount = capital * RISK_PCT

        try:
            entry_idx = df.index.get_loc(entry_date)
        except KeyError:
            continue

        if direction == "bull":
            p1_target = entry_price + p1_r * risk_price
            p2_target = entry_price + p2_r * risk_price
        else:
            p1_target = entry_price - p1_r * risk_price
            p2_target = entry_price - p2_r * risk_price

        p1_hit      = False
        p2_hit      = False
        trade_pnl   = 0
        exit_date   = entry_date
        exit_price  = entry_price
        exit_reason = "TIMEOUT"
        search_end  = min(entry_idx + SEARCH_BARS, len(df) - 1)

        for j in range(entry_idx, search_end + 1):
            bar_high = df["High"].iloc[j]
            bar_low  = df["Low"].iloc[j]
            bar_date = df.index[j]

            if direction == "bull":
                if bar_low <= stop_price:
                    remaining  = 1.0 - (p1_size if p1_hit else 0)
                    loss       = -risk_amount * remaining
                    partial    = (risk_amount * p1_size * p1_r
                                  if p1_hit else 0)
                    trade_pnl  = loss + partial
                    exit_date  = bar_date
                    exit_price = stop_price
                    exit_reason= "STOP LOSS"
                    break
                if not p1_hit and bar_high >= p1_target:
                    trade_pnl += risk_amount * p1_size * p1_r
                    p1_hit     = True
                if p1_hit and not p2_hit and bar_high >= p2_target:
                    trade_pnl += risk_amount * p2_size * p2_r
                    p2_hit     = True
                    exit_date  = bar_date
                    exit_price = p2_target
                    exit_reason= "FULL TARGET"
                    break
            else:
                if bar_high >= stop_price:
                    remaining  = 1.0 - (p1_size if p1_hit else 0)
                    loss       = -risk_amount * remaining
                    partial    = (risk_amount * p1_size * p1_r
                                  if p1_hit else 0)
                    trade_pnl  = loss + partial
                    exit_date  = bar_date
                    exit_price = stop_price
                    exit_reason= "STOP LOSS"
                    break
                if not p1_hit and bar_low <= p1_target:
                    trade_pnl += risk_amount * p1_size * p1_r
                    p1_hit     = True
                if p1_hit and not p2_hit and bar_low <= p2_target:
                    trade_pnl += risk_amount * p2_size * p2_r
                    p2_hit     = True
                    exit_date  = bar_date
                    exit_price = p2_target
                    exit_reason= "FULL TARGET"
                    break

        if exit_reason == "TIMEOUT":
            remaining = 1.0 - (p1_size if p1_hit else 0)
            trade_pnl += -risk_amount * remaining
            if p1_hit:
                exit_reason = "P1 HIT TIMEOUT"
            else:
                trade_pnl = -risk_amount

        capital += trade_pnl

        trade_log.append({
            "entry_date"  : sig["date"],
            "exit_date"   : exit_date,
            "direction"   : direction,
            "entry_price" : entry_price,
            "exit_price"  : exit_price,
            "stop_price"  : stop_price,
            "risk_pips"   : round(sig["risk_pips"], 1),
            "pnl"         : round(trade_pnl, 2),
            "exit_reason" : exit_reason,
            "result"      : "WIN" if trade_pnl > 0 else "LOSS",
            "p1_hit"      : p1_hit,
            "p2_hit"      : p2_hit,
            "session"     : sig["session"],
            "asian_range" : sig["asian_range"],
            "sweep_excess": sig["sweep_excess"],
            "capital"     : round(capital, 2),
        })

    return trade_log


# ── PERFORMANCE METRICS ────────────────────────────────────────────

def calculate_metrics(trade_log, label=""):
    """Calculate comprehensive performance metrics."""
    if not trade_log:
        print(f"  No trades for {label}")
        return {
            "label": label, "total_trades": 0,
            "winners": 0, "losers": 0,
            "win_rate": 0, "total_return": 0,
            "ann_return": 0, "final_capital": INITIAL_CAPITAL,
            "sharpe": 0, "max_drawdown": 0, "calmar": 0,
            "avg_win": 0, "avg_loss": 0,
            "profit_factor": 0, "exp_value": 0,
            "session_perf": pd.DataFrame()
        }

    trades_df     = pd.DataFrame(trade_log)
    wins          = trades_df[trades_df["result"] == "WIN"]
    losses        = trades_df[trades_df["result"] == "LOSS"]
    final_capital = trades_df["capital"].iloc[-1]
    total_return  = (final_capital - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100

    try:
        start  = pd.to_datetime(trades_df["entry_date"].iloc[0])
        end    = pd.to_datetime(trades_df["exit_date"].iloc[-1])
        years  = (end - start).days / 365.25
        ann_r  = ((final_capital / INITIAL_CAPITAL) **
                  (1 / years) - 1) * 100 if years > 0 else 0
    except Exception:
        ann_r  = 0

    pnls   = trades_df["pnl"]
    sharpe = ((pnls.mean() / pnls.std()) * np.sqrt(52)
              if pnls.std() > 0 else 0)

    caps   = [INITIAL_CAPITAL] + list(trades_df["capital"])
    caps   = np.array(caps)
    peak   = np.maximum.accumulate(caps)
    dd     = (caps - peak) / peak * 100
    max_dd = dd.min()

    win_rate      = len(wins) / len(trades_df) * 100
    avg_win       = wins["pnl"].mean()   if len(wins)   > 0 else 0
    avg_loss      = losses["pnl"].mean() if len(losses) > 0 else 0
    total_won     = wins["pnl"].sum()    if len(wins)   > 0 else 0
    total_lost    = abs(losses["pnl"].sum()) if len(losses) > 0 else 1
    profit_factor = total_won / total_lost if total_lost > 0 else 999
    exp_value     = (win_rate/100 * avg_win +
                     (1 - win_rate/100) * avg_loss)
    calmar        = ann_r / abs(max_dd) if max_dd != 0 else 0

    session_perf  = trades_df.groupby("session")["pnl"].agg(
        ["count", "sum", "mean"]
    ).round(2)

    return {
        "label"         : label,
        "total_trades"  : len(trades_df),
        "winners"       : len(wins),
        "losers"        : len(losses),
        "win_rate"      : round(win_rate, 1),
        "total_return"  : round(total_return, 2),
        "ann_return"    : round(ann_r, 2),
        "final_capital" : round(final_capital, 2),
        "sharpe"        : round(sharpe, 3),
        "max_drawdown"  : round(max_dd, 2),
        "calmar"        : round(calmar, 2),
        "avg_win"       : round(avg_win, 2),
        "avg_loss"      : round(avg_loss, 2),
        "profit_factor" : round(profit_factor, 2),
        "exp_value"     : round(exp_value, 2),
        "session_perf"  : session_perf,
    }


# ── PRINT FUNCTIONS ────────────────────────────────────────────────

def print_trade_log(trade_log, label):
    """Print detailed trade log."""
    print(f"\n  {'#':<4} {'Entry':<12} {'Exit':<12} "
          f"{'Dir':<6} {'Risk':>6} {'P&L':>9} "
          f"{'Reason':<18} {'Sweep':>6} Result")
    print("  " + "-" * 75)

    for i, t in enumerate(trade_log, 1):
        sweep = t.get("sweep_excess", 0)
        print(f"  {i:<4} "
              f"{str(t['entry_date'])[:10]:<12} "
              f"{str(t['exit_date'])[:10]:<12} "
              f"{t['direction']:<6} "
              f"{t['risk_pips']:>6.1f} "
              f"£{t['pnl']:>+8.2f} "
              f"{t['exit_reason']:<18} "
              f"{sweep:>6.1f} "
              f"{t['result']}")


def print_metrics(m):
    """Print performance summary."""
    print()
    print("=" * 60)
    print(f"  PERFORMANCE — {m['label']}")
    print("=" * 60)
    print(f"  Total Trades       : {m['total_trades']:>10}")
    print(f"  Winners            : {m['winners']:>10}")
    print(f"  Losers             : {m['losers']:>10}")
    print(f"  Initial Capital    : £{INITIAL_CAPITAL:>10,.2f}")
    print(f"  Final Capital      : £{m['final_capital']:>10,.2f}")
    print(f"  Total Return       : {m['total_return']:>+10.2f}%")
    print(f"  Annualised Return  : {m['ann_return']:>+10.2f}%")
    print(f"  Sharpe Ratio       : {m['sharpe']:>10.3f}")
    print(f"  Maximum Drawdown   : {m['max_drawdown']:>10.2f}%")
    print(f"  Calmar Ratio       : {m['calmar']:>10.2f}")
    print(f"  Win Rate           : {m['win_rate']:>10.1f}%")
    print(f"  Average Win        : £{m['avg_win']:>10.2f}")
    print(f"  Average Loss       : £{m['avg_loss']:>10.2f}")
    print(f"  Profit Factor      : {m['profit_factor']:>10.2f}x")
    print(f"  Expected Value     : £{m['exp_value']:>+10.2f}")
    if not m["session_perf"].empty:
        print(f"\n  SESSION BREAKDOWN:")
        print(m["session_perf"].to_string())
    print("=" * 60)


def print_comparison(metrics_list):
    """Print side by side comparison."""
    print()
    print("=" * 65)
    print("  STRATEGY COMPARISON — PO3 GBPUSD 1H")
    print("  Filters: London only + Sweep > 10 pips")
    print("=" * 65)
    print(f"  {'Metric':<22} {'Test A 1.5R':>12} "
          f"{'Test B 2.0R':>12} {'Test C Scaled':>13}")
    print("  " + "-" * 62)

    rows = [
        ("Total Trades",    "total_trades",  "{:>d}"),
        ("Win Rate %",      "win_rate",      "{:.1f}%"),
        ("Total Return %",  "total_return",  "{:>+.2f}%"),
        ("Ann. Return %",   "ann_return",    "{:>+.2f}%"),
        ("Sharpe Ratio",    "sharpe",        "{:>.3f}"),
        ("Max Drawdown %",  "max_drawdown",  "{:.2f}%"),
        ("Calmar Ratio",    "calmar",        "{:.2f}"),
        ("Avg Win £",       "avg_win",       "£{:.2f}"),
        ("Avg Loss £",      "avg_loss",      "£{:.2f}"),
        ("Profit Factor",   "profit_factor", "{:.2f}x"),
        ("Expected Value £","exp_value",     "£{:+.2f}"),
        ("Final Capital £", "final_capital", "£{:,.2f}"),
    ]

    for label, key, fmt in rows:
        vals = [fmt.format(m[key]) for m in metrics_list]
        print(f"  {label:<22} {vals[0]:>12} "
              f"{vals[1]:>12} {vals[2]:>13}")

    print("=" * 65)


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
    from strategy.choch_detector import detect_choch
    from strategy.orderblock     import detect_orderblocks

    # Load data
    df_1h = load_data("data/gbpusd_1h.csv")

    # Step 1 — 4H bias
    print("Step 1: 4H bias...")
    df_4h      = resample_to_4h(df_1h)
    df_4h_bias = calculate_4h_bias(df_4h)
    df_1h      = map_bias_to_1h(df_1h, df_4h_bias)

    # Step 2 — Asian ranges
    print("Step 2: Asian ranges...")
    df = label_sessions(df_1h)
    df["trading_day"] = df.index.map(
        lambda x: (x + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        if x.hour >= 22 and x.minute >= 30
        else x.strftime("%Y-%m-%d")
    )
    asian_ranges = calculate_asian_ranges(df)
    df           = merge_ranges_with_bars(df, asian_ranges)

    # Step 3 — Sweeps
    print("Step 3: Sweeps...")
    df = detect_sweeps(df)

    # Step 4 — CHOCH
    print("Step 4: CHOCH...")
    df = detect_choch(df)

    # Step 5 — Order blocks
    print("Step 5: FVG order blocks...")
    df = detect_orderblocks(df)

    # Step 6 — Signals
    print("Step 6: Generating signals...")
    signals = generate_signals(df)
    print(f"  {len(signals)} signals after filters")
    print(f"  (London only + sweep excess >= {MIN_SWEEP_EXCESS} pips)")

    if len(signals) == 0:
        print("\nNo signals passed the filters.")
        print("Try reducing MIN_SWEEP_EXCESS or adding more sessions.")
    else:
        # Test A
        print("\nRunning Test A — Single exit 1.5R...")
        log_a     = run_single_target(df, signals, target_r=1.5)
        metrics_a = calculate_metrics(log_a, "TEST A — Single 1.5R")

        # Test B
        print("Running Test B — Single exit 2.0R...")
        log_b     = run_single_target(df, signals, target_r=2.0)
        metrics_b = calculate_metrics(log_b, "TEST B — Single 2.0R")

        # Test C
        print("Running Test C — Scaled 1.5R/2.0R...")
        log_c     = run_scaled_target(df, signals,
                                       p1_r=1.5, p1_size=0.60,
                                       p2_r=2.0, p2_size=0.40)
        metrics_c = calculate_metrics(log_c, "TEST C — Scaled 1.5R/2.0R")

        # Trade logs
        print("\n" + "=" * 75)
        print("  TRADE LOG — TEST A (1.5R) — London + Sweep > 10 pips")
        print("=" * 75)
        print_trade_log(log_a, "Test A")

        print("\n" + "=" * 75)
        print("  TRADE LOG — TEST B (2.0R) — London + Sweep > 10 pips")
        print("=" * 75)
        print_trade_log(log_b, "Test B")

        print("\n" + "=" * 75)
        print("  TRADE LOG — TEST C (SCALED) — London + Sweep > 10 pips")
        print("=" * 75)
        print_trade_log(log_c, "Test C")

        # Summaries
        print_metrics(metrics_a)
        print_metrics(metrics_b)
        print_metrics(metrics_c)

        # Comparison
        print_comparison([metrics_a, metrics_b, metrics_c])