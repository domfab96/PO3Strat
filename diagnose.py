# diagnose.py — USDJPY FVG diagnostic
import sys
sys.path.insert(0, '.')
import pandas as pd
import strategy.sweep_detector as sd
import strategy.orderblock as ob

from data.fetch_data import load_data
from strategy.asian_range import (
    label_sessions, calculate_asian_ranges, merge_ranges_with_bars
)
from strategy.trend_bias.ema_bias import (
    resample_to_4h, calculate_4h_bias, map_bias_to_1h
)
from strategy.sweep_detector import detect_sweeps
from strategy.choch_detector import detect_choch
from strategy.orderblock import (
    detect_orderblocks, find_bear_fvg, find_bull_fvg, check_fvg_retest
)

pip_size = 0.01

df_1h      = load_data("data/usdjpy_1h.csv")
df_4h      = resample_to_4h(df_1h)
df_4h_bias = calculate_4h_bias(df_4h)
df_1h      = map_bias_to_1h(df_1h, df_4h_bias)

df = label_sessions(df_1h)
df["trading_day"] = df.index.map(
    lambda x: (x + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    if x.hour >= 22 and x.minute >= 30
    else x.strftime("%Y-%m-%d")
)

sd.MIN_ASIAN_RANGE_PIPS = 17
sd.MAX_ASIAN_RANGE_PIPS = 60

asian_ranges = calculate_asian_ranges(df, pip_size=pip_size)
df           = merge_ranges_with_bars(df, asian_ranges)
df           = detect_sweeps(df, pip_size=pip_size)
df           = detect_choch(df)

# Set risk settings
ob.MIN_RISK_PIPS    = 10
ob.MAX_RISK_PIPS    = 60
ob.MIN_FVG_PIPS     = 0
ob.STOP_BUFFER_PIPS = 3

sweep_bars = df[df["sweep_bar"] == True]
choch_bars = df[df["choch_bar"] == True]

print(f"USDJPY — pip={pip_size}")
print(f"Sweeps: {len(sweep_bars)}")
print(f"CHOCHs: {len(choch_bars)}")
print(f"ob settings: min_risk={ob.MIN_RISK_PIPS} "
      f"max_risk={ob.MAX_RISK_PIPS} "
      f"min_fvg={ob.MIN_FVG_PIPS}")
print()

# Check first 10 sweeps in detail
print("Checking first 10 sweeps for FVGs...")
print("-" * 60)

for idx, sweep_date in enumerate(sweep_bars.index[:10]):
    sweep_idx  = df.index.get_loc(sweep_date)
    sweep_type = df.loc[sweep_date, "sweep_type"]

    print(f"\nSweep {idx+1}: {str(sweep_date)[:19]} "
          f"type={sweep_type}")

    if sweep_type == "bull_sweep":
        fvg = find_bear_fvg(df, sweep_idx)
    else:
        fvg = find_bull_fvg(df, sweep_idx)

    if fvg is None:
        print(f"  FVG: NOT FOUND")
        # Show the bars around the sweep to understand why
        start = max(0, sweep_idx - 2)
        end   = min(len(df), sweep_idx + 5)
        sample = df[["Open","High","Low","Close"]].iloc[start:end]
        print(f"  Bars around sweep:")
        print(sample.to_string())
        continue

    print(f"  FVG: FOUND")
    print(f"    fvg_type  = {fvg['fvg_type']}")
    print(f"    fvg_high  = {fvg['fvg_high']:.3f}")
    print(f"    fvg_low   = {fvg['fvg_low']:.3f}")
    print(f"    gap_pips  = {fvg['gap_pips']:.1f}")
    print(f"    stop      = {fvg['stop_price']:.3f}")

    # Find CHOCH for this sweep
    choch_mask = (
        (df.index > sweep_date) &
        (df["choch_bar"] == True)
    )
    choch_rows = df[choch_mask]

    if choch_rows.empty:
        print(f"  CHOCH: NOT FOUND for this sweep")
        continue

    choch_date = choch_rows.index[0]
    choch_idx  = df.index.get_loc(choch_date)
    print(f"  CHOCH: {str(choch_date)[:19]}")

    # Check retest
    retest = check_fvg_retest(df, fvg, choch_idx)

    if retest is None:
        print(f"  RETEST: NOT FOUND")
        # Show bars after CHOCH to understand
        end = min(len(df), choch_idx + 20)
        sample = df[["High","Low","Close"]].iloc[choch_idx:end]
        print(f"  Bars after CHOCH (looking for retest):")
        print(sample.head(10).to_string())
    else:
        risk = retest["risk_pips"]
        print(f"  RETEST: FOUND at {str(retest['retest_date'])[:19]}")
        print(f"    entry={retest['entry_price']:.3f}  "
              f"stop={retest['stop_price']:.3f}  "
              f"risk={risk:.1f}pips")
        if risk < ob.MIN_RISK_PIPS:
            print(f"    FILTERED: risk {risk:.1f} < min {ob.MIN_RISK_PIPS}")
        elif risk > ob.MAX_RISK_PIPS:
            print(f"    FILTERED: risk {risk:.1f} > max {ob.MAX_RISK_PIPS}")
        else:
            print(f"    STATUS: should pass risk filter")
# Check what happens AFTER each CHOCH for USDJPY
print("\n\nCHOCH ANALYSIS — What happens after each CHOCH")
print("=" * 60)

for choch_date in choch_bars.index[:5]:
    choch_idx  = df.index.get_loc(choch_date)
    choch_type = df.loc[choch_date, "choch_type"]

    # Find the corresponding sweep
    sweep_mask = (
        (df.index < choch_date) &
        (df["sweep_bar"] == True)
    )
    prior_sweeps = df[sweep_mask]
    if prior_sweeps.empty:
        continue

    sweep_date = prior_sweeps.index[-1]
    sweep_idx  = df.index.get_loc(sweep_date)
    sweep_type = df.loc[sweep_date, "sweep_type"]

    print(f"\nCHOCH: {str(choch_date)[:19]} type={choch_type}")
    print(f"Sweep: {str(sweep_date)[:19]} type={sweep_type}")

    # Get FVG
    if sweep_type == "bull_sweep":
        fvg = find_bear_fvg(df, sweep_idx)
    else:
        fvg = find_bull_fvg(df, sweep_idx)

    if fvg is None:
        print(f"  FVG: NOT FOUND — no setup possible")
        continue

    print(f"  FVG: high={fvg['fvg_high']:.3f}  "
          f"low={fvg['fvg_low']:.3f}  "
          f"gap={fvg['gap_pips']:.1f}pips")

    # Show 30 bars after CHOCH — what does price do?
    end_idx = min(choch_idx + 30, len(df) - 1)
    after   = df[["High", "Low", "Close"]].iloc[choch_idx:end_idx]

    fvg_high = fvg["fvg_high"]
    fvg_low  = fvg["fvg_low"]

    print(f"  FVG zone: {fvg_low:.3f} to {fvg_high:.3f}")
    print(f"  Price after CHOCH (did it retest the FVG?):")

    touched = False
    for bar_date, bar in after.iterrows():
        in_zone = False
        if choch_type == "choch_bear":
            # Bear CHOCH — looking for bear FVG retest
            # Price should rally back UP into FVG zone
            if bar["High"] >= fvg_low and bar["Low"] <= fvg_high:
                in_zone = True
                touched = True
        else:
            # Bull CHOCH — looking for bull FVG retest
            # Price should dip back DOWN into FVG zone
            if bar["Low"] <= fvg_high and bar["High"] >= fvg_low:
                in_zone = True
                touched = True

        marker = " ← IN FVG ZONE" if in_zone else ""
        print(f"    {str(bar_date)[:19]}  "
              f"H:{bar['High']:.3f}  "
              f"L:{bar['Low']:.3f}  "
              f"C:{bar['Close']:.3f}{marker}")

    if not touched:
        print(f"  RESULT: Price NEVER returned to FVG zone in 30 bars")
    else:
        print(f"  RESULT: Price DID touch FVG zone")