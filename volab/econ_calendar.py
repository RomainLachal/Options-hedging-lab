"""US macro event calendar (NFP = Employment Situation, CPI) and time-zone handling.

All study code works in *New York wall-clock time* (naive timestamps). The releases happen at
08:30 New York time all year round, whereas the offset to UTC changes with daylight saving:

    2026-12-04 08:30 New York = 13:30 UTC   (EST, UTC-5)
    2027-06-04 08:30 New York = 12:30 UTC   (EDT, UTC-4)

Getting this wrong by one hour silently ruins an event study, hence the explicit helpers and tests.

Sources of dates:
    resources/us_events_upcoming.csv   official BLS schedule pages (future releases)
    resources/us_events_fred.csv       history, produced by examples/fetch_calendar.py (FRED release dates)
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

NY = "America/New_York"
RESOURCES = Path(__file__).resolve().parent / "resources"
DEFAULT_FILES = ("us_events_upcoming.csv", "us_events_fred.csv")


def load_events(paths=None, kinds=None) -> pd.DataFrame:
    """Return a DataFrame with columns event ('NFP'/'CPI'), date, time_ny (naive, New York wall clock)."""
    if paths is None:
        paths = [RESOURCES / f for f in DEFAULT_FILES if (RESOURCES / f).exists()]
    if isinstance(paths, (str, Path)):
        paths = [paths]
    if not paths:
        raise FileNotFoundError("no calendar file found: run examples/fetch_calendar.py or pass paths=")
    df = pd.concat([pd.read_csv(p, dtype=str) for p in paths], ignore_index=True)
    if "time_ny" not in df:
        df["time_ny"] = "08:30"
    df["time_ny"] = df["time_ny"].fillna("08:30")
    df["time_ny"] = pd.to_datetime(df["date"] + " " + df["time_ny"])
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates(["event", "date"]).sort_values("time_ny")
    if kinds:
        df = df[df["event"].isin(kinds)]
    return df[["event", "date", "time_ny"]].reset_index(drop=True)


def events_to_utc(events: pd.DataFrame) -> pd.Series:
    """UTC timestamps of the events (daylight saving handled by the tz database)."""
    return events["time_ny"].dt.tz_localize(NY).dt.tz_convert("UTC")


def parse_fred_release_dates(payload: dict, event: str, time_ny: str = "08:30") -> pd.DataFrame:
    """Turn the JSON answer of FRED's `release/dates` endpoint into calendar rows."""
    dates = sorted({d["date"] for d in payload.get("release_dates", [])})
    return pd.DataFrame({"event": event, "date": dates, "time_ny": time_ny, "source": "FRED release dates"})
