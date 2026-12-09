"""Download the historical release dates of NFP and CPI from FRED (free API key) into volab/resources/.

    1. Create a free key at https://fred.stlouisfed.org/docs/api/api_key.html
    2. export FRED_API_KEY="your_key"        (in the Terminal, same session)
    3. python examples/fetch_calendar.py --since 2015-01-01

The script checks the NAME of each FRED release before trusting its id, and refuses to continue if it is not
the expected one. All releases happen at 08:30 New York time.
"""
import argparse
import json
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # allow running without installing

import pandas as pd

from volab.econ_calendar import RESOURCES, parse_fred_release_dates

RELEASES = {"NFP": (50, "Employment Situation"), "CPI": (10, "Consumer Price Index")}
API = "https://api.stlouisfed.org/fred"


def call(endpoint: str, **params) -> dict:
    params["file_type"] = "json"
    with urllib.request.urlopen(f"{API}/{endpoint}?{urllib.parse.urlencode(params)}", timeout=30) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", default="2015-01-01")
    ap.add_argument("--key", default=os.environ.get("FRED_API_KEY"))
    args = ap.parse_args()
    if not args.key:
        raise SystemExit("no API key: export FRED_API_KEY=... or pass --key")

    frames = []
    for event, (rid, expected) in RELEASES.items():
        name = call("release", release_id=rid, api_key=args.key)["releases"][0]["name"]
        if expected.lower() not in name.lower():
            raise SystemExit(f"release {rid} is '{name}', expected '{expected}': stop, do not trust this id")
        payload = call("release/dates", release_id=rid, api_key=args.key, sort_order="asc", limit=10000,
                       include_release_dates_with_no_data="false", realtime_start="1776-07-04", realtime_end="9999-12-31")
        df = parse_fred_release_dates(payload, event)
        df = df[df["date"] >= args.since]
        print(f"{event}: {len(df)} release dates since {args.since} (FRED release '{name}')")
        frames.append(df)

    out = RESOURCES / "us_events_fred.csv"
    pd.concat(frames).to_csv(out, index=False)
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
