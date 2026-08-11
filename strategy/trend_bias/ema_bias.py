# ema_bias.py
# PO3Strategy — 4H Trend Bias Detection
# Visionary Prime Capitals | Olufemi Dominic Fabian
#
# BIAS LOGIC:
#   BULLISH : price > EMA50, slope up, bull bars + gap bars, no invalidation
#   BEARISH : price < EMA50, slope down, bear bars + gap bars, no invalidation
#   NEUTRAL : EMA cross + weak resumption + 3+ EMA crosses in 20-30 bars

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


# ── SETTINGS ───────────────────────────────────────────────────────

EMA_PERIOD         = 50    # EMA window on 4H
SLOPE_LOOKBACK     = 3     # bars to measure EMA slope
MIN_BODY_PCT       = 0.45  # relaxed body ratio for 4H
MIN_BULL_OF_5      = 3     # min strong bull bars in last 5
MIN_BEAR_OF_5      = 3     # min strong bear bars in last 5
MIN_GAP_PIPS       = 2     # minimum gap size to count (pips)
RESUMPTION_BARS    = 5     # bars to check after EMA cross
RANGE_WATCH_BARS   = 25    # bars to watch for trading range
MIN_EMA_CROSSES    = 3     # crosses needed to confirm range


# ── RESAMPLE ───────────────────────────────────────────────────────

def resample_to_4h(df_1h):
    """Convert 1H OHLC data to 4H candles."""
    df_4h = df_1h.resample("4h").agg({
        "Open"  : "first",
        "High"  : "max",
        "Low"   : "min",
        "Close" : "last"
    }).dropna()
    print(f"Resampled {len(df_1h):,} 1H bars → {len(df_4h):,} 4H bars")
    return df_4h


# ── BAR QUALITY CHECKS ─────────────────────────────────────────────

def is_strong_bull_bar(open_, high, low, close):
    """Body ≥ 45%, close in top 35% of bar."""
    bar_range = high - low
    if bar_range == 0:
        return False
    body      = abs(close - open_)
    body_pct  = body / bar_range
    close_pct = (close - low) / bar_range
    return (close > open_ and
            body_pct >= MIN_BODY_PCT and
            close_pct >= 0.65)


def is_strong_bear_bar(open_, high, low, close):
    """Body ≥ 45%, close in bottom 35% of bar."""
    bar_range = high - low
    if bar_range == 0:
        return False
    body      = abs(close - open_)
    body_pct  = body / bar_range
    close_pct = (close - low) / bar_range
    return (close < open_ and
            body_pct >= MIN_BODY_PCT and
            close_pct <= 0.35)


def has_bull_gap(open_current, close_prior):
    """Current open > prior close by ≥ MIN_GAP_PIPS."""
    gap_pips = (open_current - close_prior) / 0.0001
    return gap_pips >= MIN_GAP_PIPS


def has_bear_gap(open_current, close_prior):
    """Current open < prior close by ≥ MIN_GAP_PIPS."""
    gap_pips = (close_prior - open_current) / 0.0001
    return gap_pips >= MIN_GAP_PIPS


def check_bull_pressure(df, i):
    """
    Check bullish bar pressure in last 5 bars.
    Need ≥ 3 strong bull bars AND last close > prior close.
    No gap requirement — forex is continuous 24/5.
    """
    if i < 5:
        return False

    strong_count = 0
    for j in range(i - 4, i + 1):
        o = df["Open"].iloc[j]
        h = df["High"].iloc[j]
        l = df["Low"].iloc[j]
        c = df["Close"].iloc[j]
        if is_strong_bull_bar(o, h, l, c):
            strong_count += 1

    # Last close must be higher than 3 bars ago (momentum check)
    momentum_ok = (df["Close"].iloc[i] >
                   df["Close"].iloc[i - 3])

    return strong_count >= MIN_BULL_OF_5 and momentum_ok


def check_bear_pressure(df, i):
    """
    Check bearish bar pressure in last 5 bars.
    Need ≥ 3 strong bear bars AND last close < prior close.
    """
    if i < 5:
        return False

    strong_count = 0
    for j in range(i - 4, i + 1):
        o = df["Open"].iloc[j]
        h = df["High"].iloc[j]
        l = df["Low"].iloc[j]
        c = df["Close"].iloc[j]
        if is_strong_bear_bar(o, h, l, c):
            strong_count += 1

    # Last close must be lower than 3 bars ago (momentum check)
    momentum_ok = df["Close"].iloc[i] < df["Close"].iloc[i - 3]
    
    return strong_count >= MIN_BEAR_OF_5 and momentum_ok


def count_ema_crosses(df, start_i, end_i):
    """
    Count how many times price crosses EMA 50 between
    start_i and end_i bars.

    A cross occurs when consecutive closes switch from
    above to below EMA (or vice versa).
    """
    if start_i < 1:
        return 0

    crosses = 0
    for j in range(start_i, min(end_i + 1, len(df))):
        prev_above = df["Close"].iloc[j - 1] > df["EMA50"].iloc[j - 1]
        curr_above = df["Close"].iloc[j]     > df["EMA50"].iloc[j]
        if prev_above != curr_above:
            crosses += 1

    return crosses

# ── SIGNIFICANT SWING DETECTION ────────────────────────────────────

MIN_LEG_PIPS  = 35   # minimum pip move to qualify as real leg
MIN_LEG_BARS  = 5    # minimum bars in the leg
MIN_LEG_STRONG = 3   # minimum strong bars in the leg


def measure_leg(df, from_idx, to_idx, direction):
    """
    Measure a price leg between two bar indices.

    Returns dict with:
        pips     : total pip move of the leg
        bars     : number of bars in the leg
        strong   : count of strong bars in the leg
        is_valid : True if all three thresholds met
    """
    if to_idx <= from_idx:
        return {"pips": 0, "bars": 0, "strong": 0, "is_valid": False}

    bars = to_idx - from_idx

    if direction == "bull":
        pips = (df["High"].iloc[to_idx] -
                df["Low"].iloc[from_idx]) / 0.0001
    else:
        pips = (df["High"].iloc[from_idx] -
                df["Low"].iloc[to_idx]) / 0.0001

    strong = sum(
        is_strong_bull_bar(
            df["Open"].iloc[j], df["High"].iloc[j],
            df["Low"].iloc[j],  df["Close"].iloc[j]
        ) if direction == "bull" else
        is_strong_bear_bar(
            df["Open"].iloc[j], df["High"].iloc[j],
            df["Low"].iloc[j],  df["Close"].iloc[j]
        )
        for j in range(from_idx, to_idx + 1)
    )

    is_valid = (pips  >= MIN_LEG_PIPS and
                bars  >= MIN_LEG_BARS and
                strong >= MIN_LEG_STRONG)

    return {"pips": pips, "bars": bars,
            "strong": strong, "is_valid": is_valid}


def find_significant_swings(df):
    """
    Find significant swing highs and lows on the 4H chart.

    A swing is significant if the leg FROM it meets:
    - Distance ≥ 35 pips
    - Duration ≥ 5 bars
    - Pressure ≥ 3 strong bars

    Returns two Series:
        sig_highs : True at bars that are significant swing highs
        sig_lows  : True at bars that are significant swing lows
    """
    n = len(df)
    sig_highs = pd.Series(False, index=df.index)
    sig_lows  = pd.Series(False, index=df.index)

    # Find local swing highs and lows (5 bars each side)
    lookback = 5
    for i in range(lookback, n - lookback):
        high_i = df["High"].iloc[i]
        low_i  = df["Low"].iloc[i]

        # Local swing high — highest in surrounding 5 bars
        window_highs = df["High"].iloc[i - lookback: i + lookback + 1]
        if high_i == window_highs.max():
            # Measure the leg FROM this swing high downward
            # Find the next local low after this point
            next_low_idx = None
            next_low_val = high_i
            for j in range(i + 1, min(i + 60, n)):
                if df["Low"].iloc[j] < next_low_val:
                    next_low_val = df["Low"].iloc[j]
                    next_low_idx = j

            if next_low_idx is not None:
                leg = measure_leg(df, i, next_low_idx, "bear")
                if leg["is_valid"]:
                    sig_highs.iloc[i] = True

        # Local swing low — lowest in surrounding 5 bars
        window_lows = df["Low"].iloc[i - lookback: i + lookback + 1]
        if low_i == window_lows.min():
            # Measure the leg FROM this swing low upward
            next_high_idx = None
            next_high_val = low_i
            for j in range(i + 1, min(i + 60, n)):
                if df["High"].iloc[j] > next_high_val:
                    next_high_val = df["High"].iloc[j]
                    next_high_idx = j

            if next_high_idx is not None:
                leg = measure_leg(df, i, next_high_idx, "bull")
                if leg["is_valid"]:
                    sig_lows.iloc[i] = True

    return sig_highs, sig_lows


def get_last_significant_swing(sig_mask, prices, i, lookback=100):
    """
    Get the most recent significant swing level before bar i.

    Returns the price level or None if not found.
    """
    start = max(0, i - lookback)
    window = sig_mask.iloc[start:i]

    if not window.any():
        return None

    last_idx = window[window].index[-1]
    pos      = prices.index.get_loc(last_idx)
    return prices.iloc[pos]

# ── MAIN BIAS CALCULATOR ───────────────────────────────────────────

def calculate_4h_bias(df_4h):
    
    """
    Calculate trend bias for every 4H bar using:
    1. Price vs EMA 50 position
    2. EMA 50 slope direction
    3. Strong bar pressure (body ≥ 45%) + gap bars
    4. EMA cross invalidation + resumption check
    5. Trading range detection (3+ crosses in 20-30 bars)

    Returns df_4h with 'bias' column added.
    """
    
    df = df_4h.copy()

    # ── Indicators ────────────────────────────────────────────────
    df["EMA50"]     = df["Close"].ewm(span=EMA_PERIOD, adjust=False).mean()
    df["EMA_slope"] = df["EMA50"].diff(SLOPE_LOOKBACK)

    # Precompute significant swings
    print("  Finding significant swings...")
    sig_highs, sig_lows = find_significant_swings(df)
    df["sig_high"] = sig_highs
    df["sig_low"]  = sig_lows

    biases              = ["neutral"] * len(df)
    invalidated_at      = None   # bar index where EMA cross happened
    in_resumption_check = False  # watching for strong resumption
    resumption_start    = None   # bar where resumption check began
    in_range_watch      = False  # watching for trading range
    range_watch_start   = None   # bar where range watch began
    last_confirmed_bias = "neutral"

    for i in range(SLOPE_LOOKBACK + 1, len(df)):
        row   = df.iloc[i]
        close = row["Close"]
        ema   = row["EMA50"]
        slope = row["EMA_slope"]

        if pd.isna(ema) or pd.isna(slope):
            biases[i] = "neutral"
            continue

        # ── RANGE OVERRIDE CHECK ──────────────────────────────────
        # Detect ranging by flat EMA + small recent price range
        ema_flat = abs(slope) < 0.0003
        recent_high = df["High"].iloc[max(0, i-10): i+1].max()
        recent_low  = df["Low"].iloc[max(0, i-10): i+1].min()
        recent_range_pips = (recent_high - recent_low) / 0.0001
        price_compressed = recent_range_pips < 80

        if ema_flat and price_compressed and last_confirmed_bias != "neutral":
            biases[i]           = "neutral"
            last_confirmed_bias = "neutral"
            in_resumption_check = False
            in_range_watch      = False
            continue

        price_above = close > ema
        price_below = close < ema
        slope_up    = slope > 0
        slope_down  = slope < 0

        # ── RESUMPTION CHECK ──────────────────────────────────────
        if in_resumption_check:
            bars_since = i - resumption_start

            if bars_since <= RESUMPTION_BARS:
                # Still in resumption window
                if last_confirmed_bias == "bullish":
                    if check_bull_pressure(df, i) and price_above:
                        # Strong resumption — restore bias
                        biases[i]           = "bullish"
                        in_resumption_check = False
                        invalidated_at      = None
                        continue
                elif last_confirmed_bias == "bearish":
                    if check_bear_pressure(df, i) and price_below:
                        biases[i]           = "bearish"
                        in_resumption_check = False
                        invalidated_at      = None
                        continue

                biases[i] = "neutral"
                continue

            else:
                # Resumption window expired — start range watch
                in_resumption_check = False
                in_range_watch      = True
                range_watch_start   = i

        # ── RANGE WATCH ───────────────────────────────────────────
        if in_range_watch:
            bars_in_watch = i - range_watch_start

            if bars_in_watch <= RANGE_WATCH_BARS:
                crosses = count_ema_crosses(
                    df, range_watch_start, i
                )
                if crosses >= MIN_EMA_CROSSES:
                    # Confirmed trading range — neutral
                    biases[i]             = "neutral"
                    last_confirmed_bias   = "neutral"
                    in_range_watch        = False
                    continue
                else:
                    biases[i] = "neutral"
                    continue
            else:
                # Range watch expired without confirming range
                in_range_watch = False

# ── MAIN BIAS CHECK ───────────────────────────────────────
        bull_pressure = check_bull_pressure(df, i)
        bear_pressure = check_bear_pressure(df, i)

        if price_above and slope_up and bull_pressure:
            biases[i]           = "bullish"
            last_confirmed_bias = "bullish"

        elif price_below and slope_down and bear_pressure:
            biases[i]           = "bearish"
            last_confirmed_bias = "bearish"

        elif last_confirmed_bias == "bullish" and price_above:
            biases[i] = "bullish"

        elif last_confirmed_bias == "bearish" and price_below:
            biases[i] = "bearish"

        elif last_confirmed_bias == "bullish" and price_below:
            # Price crossed below EMA
            # Only invalidate if it ALSO broke a significant swing low
            last_sig_low = get_last_significant_swing(
                sig_lows, df["Low"], i
            )
            if last_sig_low is not None and df["Low"].iloc[i] < last_sig_low:
                # Structural break confirmed — start invalidation
                biases[i]           = "neutral"
                in_resumption_check = True
                resumption_start    = i
            else:
                # Just a pullback — stay bullish
                biases[i] = "bullish"

        elif last_confirmed_bias == "bearish" and price_above:
            # Price crossed above EMA
            # Only invalidate if it ALSO broke a significant swing high
            last_sig_high = get_last_significant_swing(
                sig_highs, df["High"], i
            )
            if last_sig_high is not None and df["High"].iloc[i] > last_sig_high:
                # Structural break confirmed — start invalidation
                biases[i]           = "neutral"
                in_resumption_check = True
                resumption_start    = i
            else:
                # Just a pullback — stay bearish
                biases[i] = "bearish"

        else:
            biases[i] = "neutral"

    df["bias"] = biases
    return df


# ── MAP TO 1H ──────────────────────────────────────────────────────

def map_bias_to_1h(df_1h, df_4h_bias):
    """Map 4H bias to every 1H bar using most recent completed 4H bar."""
    df_1h = df_1h.copy()

    bias_series   = df_4h_bias[["bias"]].copy()
    df_1h_reset   = df_1h.reset_index()
    bias_reset    = bias_series.reset_index()

    # Rename index column for merge
    time_col = bias_reset.columns[0]
    bias_reset = bias_reset.rename(columns={time_col: "Datetime"})
    df_1h_reset = df_1h_reset.rename(
        columns={df_1h_reset.columns[0]: "Datetime"}
    )

    merged = pd.merge_asof(
        df_1h_reset.sort_values("Datetime"),
        bias_reset.sort_values("Datetime"),
        on        = "Datetime",
        direction = "backward"
    )

    merged        = merged.set_index("Datetime")
    merged.index  = df_1h.index
    df_1h["htf_bias"] = merged["bias"].values
    return df_1h


# ── CHART ──────────────────────────────────────────────────────────

def plot_bias_chart(df_4h_bias, save_path="results/4h_bias_chart.png"):
    """
    Plot 4H price chart with EMA 50 and bias shading.

    Green shading = bullish bias
    Red shading   = bearish bias
    Grey shading  = neutral
    """
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(20, 10),
        gridspec_kw={"height_ratios": [4, 1]},
        sharex=True
    )

    df = df_4h_bias.copy()

    # ── Price and EMA ──────────────────────────────────────────────
    ax1.plot(df.index, df["Close"],
             color="#90A4AE", linewidth=0.8,
             label="Close", alpha=0.9)
    ax1.plot(df.index, df["EMA50"],
             color="#FF9800", linewidth=1.8,
             label="EMA 50", alpha=0.9)

    # ── Bias shading ───────────────────────────────────────────────
    prev_bias  = None
    bias_start = df.index[0]

    bias_colors = {
        "bullish" : ("#E8F5E9", 0.6),
        "bearish" : ("#FFEBEE", 0.6),
        "neutral" : ("#F5F5F5", 0.3),
    }

    for i in range(len(df)):
        bias = df["bias"].iloc[i]
        date = df.index[i]

        if bias != prev_bias:
            if prev_bias is not None and prev_bias in bias_colors:
                color, alpha = bias_colors[prev_bias]
                ax1.axvspan(bias_start, date,
                            facecolor=color, alpha=alpha, zorder=1)
            bias_start = date
            prev_bias  = bias

    # Final section
    if prev_bias in bias_colors:
        color, alpha = bias_colors[prev_bias]
        ax1.axvspan(bias_start, df.index[-1],
                    facecolor=color, alpha=alpha, zorder=1)

    ax1.set_title("GBPUSD 4H — EMA 50 Trend Bias\n"
                  "Green = Bullish | Red = Bearish | Grey = Neutral",
                  fontsize=13, fontweight="bold", pad=10)
    ax1.set_ylabel("Price (GBPUSD)", fontsize=11)
    ax1.grid(True, alpha=0.2, linestyle="--")
    ax1.legend(fontsize=10, loc="upper left")

    # ── Bias panel ─────────────────────────────────────────────────
    bias_map  = {"bullish": 1, "neutral": 0, "bearish": -1}
    bias_vals = df["bias"].map(bias_map).fillna(0)

    ax2.fill_between(df.index, bias_vals,
                     where=bias_vals > 0,
                     color="#4CAF50", alpha=0.7,
                     label="Bullish")
    ax2.fill_between(df.index, bias_vals,
                     where=bias_vals < 0,
                     color="#F44336", alpha=0.7,
                     label="Bearish")
    ax2.fill_between(df.index, bias_vals,
                     where=bias_vals == 0,
                     color="#9E9E9E", alpha=0.3,
                     label="Neutral")

    ax2.set_ylabel("Bias", fontsize=10)
    ax2.set_yticks([-1, 0, 1])
    ax2.set_yticklabels(["Bear", "Neutral", "Bull"], fontsize=9)
    ax2.axhline(0, color="#666666", linewidth=0.8, linestyle="--")
    ax2.grid(True, alpha=0.2, linestyle="--")
    ax2.legend(fontsize=9, loc="upper right")

    ax2.xaxis.set_major_locator(mdates.MonthLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.xticks(rotation=45, fontsize=8)
    ax2.set_xlabel("Date", fontsize=11)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Chart saved to: {save_path}")
    plt.close()


# ── SUMMARY ────────────────────────────────────────────────────────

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

    # Map to 1H
    print("Mapping bias to 1H bars...")
    df_1h = map_bias_to_1h(df_1h, df_4h_bias)

    # Print summary
    print_bias_summary(df_4h_bias, df_1h)

    # Generate chart
    print("Generating bias chart...")
    plot_bias_chart(df_4h_bias, save_path="results/4h_bias_chart.png")