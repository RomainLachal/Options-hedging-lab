"""Download an option chain snapshot from Yahoo Finance (via yfinance) and save it as CSV.

    python examples/download_chain.py                 # QQQ, ~6 expiries between 7 and 120 days
    python examples/download_chain.py --ticker SPY

Output: data/<TICKER>_chain_<date>_<time>.csv

Best run during US market hours (9:30-16:00 New York time): outside them, bid/ask quotes are
often empty and the script falls back on last traded prices, which are stale and not synchronous.
"""
import argparse
import time
from datetime import date, datetime, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

NY = ZoneInfo("America/New_York")
COLUMNS = {
    "strike": "strike", "bid": "bid", "ask": "ask", "lastPrice": "last",
    "volume": "volume", "openInterest": "open_interest", "impliedVolatility": "yf_iv",
}


def pick_expiries(all_expiries, today, min_days, max_days, n):
    """Choose up to n expiries between min_days and max_days, evenly spread."""
    candidates = [e for e in all_expiries if min_days <= (date.fromisoformat(e) - today).days <= max_days]
    if len(candidates) <= n:
        return candidates
    idx = np.unique(np.linspace(0, len(candidates) - 1, n).round().astype(int))
    return [candidates[i] for i in idx]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ticker", default="QQQ")
    ap.add_argument("--min-days", type=int, default=7)
    ap.add_argument("--max-days", type=int, default=120)
    ap.add_argument("--n-expiries", type=int, default=6)
    args = ap.parse_args()

    now = datetime.now(NY)
    tk = yf.Ticker(args.ticker)
    spot = float(tk.history(period="5d")["Close"].iloc[-1])
    expiries = pick_expiries(tk.options, now.date(), args.min_days, args.max_days, args.n_expiries)
    if not expiries:
        raise SystemExit("no expiry in the requested window")
    print(f"{args.ticker}: spot {spot:.2f}, expiries {expiries}")

    frames = []
    for exp in expiries:
        chain = tk.option_chain(exp)
        # options stop trading at 16:00 New York time on expiry day
        exp_dt = datetime.combine(date.fromisoformat(exp), dtime(16, 0), tzinfo=NY)
        T = (exp_dt - now).total_seconds() / (365.0 * 24 * 3600)
        for kind, frame in (("call", chain.calls), ("put", chain.puts)):
            part = frame[list(COLUMNS)].rename(columns=COLUMNS).copy()
            part["kind"] = kind
            part["expiry"] = exp
            part["T"] = T
            frames.append(part)
        time.sleep(0.5)  # be gentle with the free data source

    df = pd.concat(frames, ignore_index=True)
    df["spot"] = spot
    df["snapshot_time"] = now.isoformat(timespec="seconds")
    df["ticker"] = args.ticker

    out_dir = Path(__file__).resolve().parent.parent / "data"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"{args.ticker}_chain_{now:%Y-%m-%d_%H%M}.csv"
    df.to_csv(path, index=False)

    quoted = ((df["bid"] > 0) & (df["ask"] > 0)).mean()
    print(f"{len(df)} options saved to {path}")
    print(f"share with a usable bid/ask quote: {quoted:.0%}")
    if quoted < 0.5:
        print("warning: few live quotes (market closed?). Last prices will be used, so expect noisier smiles.")


if __name__ == "__main__":
    main()
