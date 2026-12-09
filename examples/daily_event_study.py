"""Study 1a: daily moves of QQQ and EURUSD on CPI / NFP days vs other days (Yahoo Finance daily closes).

    python examples/daily_event_study.py --since 2015-01-01

Needs the calendar history: python examples/fetch_calendar.py. Output: results/daily_event_effect.csv
Note: Yahoo daily FX closes are taken at a different time than the 17:00 New York convention; this is a coarse study.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # allow running without installing

import pandas as pd
import yfinance as yf

from volab.econ_calendar import load_events
from volab.events import daily_event_effect

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", default="2015-01-01")
    args = ap.parse_args()

    events = load_events()
    events = events[(events["time_ny"] >= args.since) & (events["time_ny"] < pd.Timestamp.today())]
    rows = []
    for name, ticker in (("QQQ", "QQQ"), ("EURUSD", "EURUSD=X")):
        close = yf.download(ticker, start=args.since, progress=False, auto_adjust=True)["Close"].squeeze()
        close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
        t = daily_event_effect(close, events)
        t.insert(0, "instrument", name)
        rows.append(t)
    res = pd.concat(rows, ignore_index=True)
    (ROOT / "results").mkdir(exist_ok=True)
    res.round(4).to_csv(ROOT / "results" / "daily_event_effect.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
