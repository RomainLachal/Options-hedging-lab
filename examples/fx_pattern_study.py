"""Study 2: do fair value gaps get 'respected', by timeframe? Do liquidity sweeps reverse?

    python examples/fx_pattern_study.py data/raw/EURUSD_*.csv

Input: 1-minute EURUSD files exported from Dukascopy (GMT time). Output: results/fx_fvg_by_timeframe.csv,
results/fx_sweeps.csv and figures/fx_fvg_respect_by_timeframe.png.

Every statistic on real data is printed next to the SAME statistic on simulated random-walk bars
(same length, same volatility): a pattern only means something if it beats that baseline.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # allow running without installing

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from volab.econ_calendar import load_events
from volab.fx_data import PIP, TIMEFRAMES, load_fx_csv, resample_ohlc, simulate_minute_bars, to_ny_naive
from volab.patterns import find_fvgs, find_sweeps, fvg_outcomes, summarize_fvg, summarize_moves, sweep_forward_moves

ROOT = Path(__file__).resolve().parent.parent


def fvg_table(minute: pd.DataFrame, min_pips: float, k: float) -> pd.DataFrame:
    rows = []
    for tf in TIMEFRAMES:
        bars = resample_ohlc(minute, tf)
        fv = find_fvgs(bars, min_size=min_pips * PIP)
        s = summarize_fvg(fvg_outcomes(bars, fv, k_reaction=k)) if len(fv) else {}
        rows.append({"timeframe": tf, "n_bars": len(bars), **s})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--min-pips", type=float, default=1.0, help="ignore gaps smaller than this (pips)")
    ap.add_argument("--k", type=float, default=1.0, help="bounce = move of k x gap size away from the zone")
    ap.add_argument("--sweep-tf", default="H1")
    ap.add_argument("--lookback", type=int, default=20)
    args = ap.parse_args()

    minute = to_ny_naive(load_fx_csv(args.files))
    print(f"{len(minute):,} one-minute bars, {minute.index[0]} -> {minute.index[-1]} (New York time)")

    real = fvg_table(minute, args.min_pips, args.k)
    sigma = float(np.log(minute["close"]).diff().std())
    base = fvg_table(simulate_minute_bars(len(minute), sigma_minute=sigma, start_price=float(minute["close"].iloc[0]), seed=1), args.min_pips, args.k)
    real["baseline_rate"] = base["respect_rate"].to_numpy()
    real["baseline_n_resolved"] = base["n_resolved"].to_numpy()
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    real.round(4).to_csv(out / "fx_fvg_by_timeframe.csv", index=False)
    print("\nFVG respect rate by timeframe (bounce / (bounce + broken)), with 95% CI and random-walk baseline")
    print(real[["timeframe", "n_fvg", "n_resolved", "respect_rate", "ci_lo", "ci_hi", "baseline_rate"]].round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ok = real.dropna(subset=["respect_rate"])
    x = np.arange(len(ok))
    ax.errorbar(x, ok["respect_rate"], yerr=[ok["respect_rate"] - ok["ci_lo"], ok["ci_hi"] - ok["respect_rate"]], fmt="o", capsize=3, label="EURUSD (95% CI)")
    ax.plot(x, ok["baseline_rate"], "s--", color="grey", label="random-walk baseline")
    ax.set_xticks(x, ok["timeframe"])
    ax.set_ylabel("share of retests that bounce")
    ax.set_title(f"Fair value gaps: respect rate by timeframe (k={args.k})")
    ax.legend()
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "fx_fvg_respect_by_timeframe.png", dpi=150)

    # ---- liquidity sweeps, split by whether they occur within 4 hours after a CPI/NFP release
    bars = resample_ohlc(minute, args.sweep_tf)
    sweeps = find_sweeps(bars, lookback=args.lookback)
    moves = sweep_forward_moves(bars, sweeps)
    try:
        ev = load_events()["time_ny"]
        after = pd.Series(False, index=moves.index)
        for t in ev:
            after |= (moves["time"] >= t) & (moves["time"] < t + pd.Timedelta(hours=4))
    except FileNotFoundError:
        after = pd.Series(False, index=moves.index)
    tables = []
    for label, sel in (("all sweeps", moves.index == moves.index), ("within 4h after CPI/NFP", after), ("other sweeps", ~after)):
        t = summarize_moves(moves[sel])
        t.insert(0, "sample", label)
        tables.append(t)
    sw = pd.concat(tables, ignore_index=True)
    sw.round(4).to_csv(out / "fx_sweeps.csv", index=False)
    print(f"\nLiquidity sweeps on {args.sweep_tf} (lookback {args.lookback}): forward move in the expected reversal direction, in ATR units")
    print(sw.round(3).to_string(index=False))
    print("\nA positive mean with a small p-value would mean the reversal tends to happen. Overlapping signals are not independent: read p-values as optimistic.")


if __name__ == "__main__":
    main()
