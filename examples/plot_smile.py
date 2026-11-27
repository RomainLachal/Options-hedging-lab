"""Compute and plot the implied-vol smile from a saved chain snapshot.

    python examples/plot_smile.py                       # latest file in data/
    python examples/plot_smile.py data/QQQ_chain_....csv --rate 0.04

Saves figures/smile_<TICKER>.png and prints a summary per expiry.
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

from volab.smile import build_smile

ROOT = Path(__file__).resolve().parent.parent


def latest_file():
    files = sorted((ROOT / "data").glob("*_chain_*.csv"))
    if not files:
        raise SystemExit("no file in data/: run examples/download_chain.py first")
    return files[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", default=None)
    ap.add_argument("--rate", type=float, default=0.04, help="risk-free rate (annual, continuous), default 4%%")
    args = ap.parse_args()

    path = Path(args.path) if args.path else latest_file()
    df = pd.read_csv(path)
    ticker = df["ticker"].iloc[0] if "ticker" in df else path.stem.split("_")[0]
    smile = build_smile(df, r=args.rate)

    fig, ax = plt.subplots(figsize=(8, 5))
    for exp, g in smile.groupby("expiry"):
        days = round(g["T"].iloc[0] * 365)
        ax.plot(g["log_moneyness"], g["iv"] * 100, "o-", ms=3, lw=1, label=f"{exp} ({days}d)")
    ax.axvline(0, color="grey", lw=0.8, ls=":")
    ax.set_xlabel("log(K / F)  (negative = puts / downside)")
    ax.set_ylabel("implied vol (%)")
    ax.set_title(f"{ticker} implied-vol smile, snapshot {df['snapshot_time'].iloc[0][:16]}")
    ax.legend(title="expiry")
    ax.set_xlim(-0.25, 0.15)
    fig.tight_layout()
    out = ROOT / "figures" / f"smile_{ticker}.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)

    print(f"file: {path.name}   spot: {df['spot'].iloc[0]:.2f}   rate: {args.rate:.2%}")
    rows = []
    for exp, g in smile.groupby("expiry"):
        atm = g.iloc[(g["log_moneyness"].abs()).argmin()]
        down = g[g["log_moneyness"] <= -0.05]
        up = g[g["log_moneyness"] >= 0.03]
        rows.append({
            "expiry": exp, "n_options": len(g), "forward": round(g["forward"].iloc[0], 2),
            "atm_iv_%": round(atm["iv"] * 100, 1),
            "put_wing_iv_%": round(down["iv"].mean() * 100, 1) if len(down) else np.nan,
            "call_wing_iv_%": round(up["iv"].mean() * 100, 1) if len(up) else np.nan,
        })
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"figure saved to {out}")


if __name__ == "__main__":
    main()
