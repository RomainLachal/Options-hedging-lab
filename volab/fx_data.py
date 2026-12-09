"""FX price data: loading Dukascopy exports, New York time, and timeframe resampling.

Conventions used everywhere in the study code
---------------------------------------------
* Timestamps are converted to NEW YORK wall-clock time and made naive. This is safe for FX: the market
  is closed during the ambiguous hour when daylight saving ends (Sunday 01:00-02:00 local), so no bar
  is duplicated.
* FX "days" (and 4-hour bars, weeks, months) are anchored at 17:00 New York, the usual FX rollover.
  A D1 bar therefore covers 17:00 -> 17:00, and the H4 bars start at 17:00, 21:00, 01:00, 05:00, ...
* One pip = 0.0001 for EURUSD.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

NY = "America/New_York"
PIP = 1e-4
ANCHOR = pd.Timedelta(hours=17)
TIMEFRAMES = ("M15", "M30", "H1", "H4", "D1", "W1", "MN")
_RULES = {"M15": "15min", "M30": "30min", "H1": "1h", "H4": "4h", "D1": "1D", "MN": "MS"}
_TIME_COLUMNS = ("gmt time", "gmt_time", "time", "timestamp", "date", "datetime")


def _parse_time(col: pd.Series) -> pd.DatetimeIndex:
    if pd.api.types.is_numeric_dtype(col):
        unit = "ms" if col.abs().max() > 1e11 else "s"
        return pd.DatetimeIndex(pd.to_datetime(col, unit=unit, utc=True))
    try:  # Dukascopy web export: 01.03.2024 00:00:00.000
        return pd.DatetimeIndex(pd.to_datetime(col, format="%d.%m.%Y %H:%M:%S.%f", utc=True))
    except (ValueError, TypeError):
        return pd.DatetimeIndex(pd.to_datetime(col, utc=True))


def load_fx_csv(paths) -> pd.DataFrame:
    """Load one or several OHLC CSV files (Dukascopy export, or epoch-timestamp variants).

    The time column must be GMT/UTC. A file that only has a 'Local time' column is refused, because
    its offset is ambiguous. Returns a DataFrame indexed by UTC time with open/high/low/close[/volume].
    """
    if isinstance(paths, (str, Path)):
        paths = [paths]
    frames = []
    for p in paths:
        raw = pd.read_csv(p)
        raw.columns = [c.strip().lower() for c in raw.columns]
        tcol = next((c for c in _TIME_COLUMNS if c in raw.columns), None)
        if tcol is None:
            raise ValueError(f"{p}: no GMT/UTC time column found (columns: {list(raw.columns)})")
        df = raw[["open", "high", "low", "close"] + (["volume"] if "volume" in raw else [])].copy()
        df.index = _parse_time(raw[tcol])
        frames.append(df)
    out = pd.concat(frames).sort_index()
    return out[~out.index.duplicated(keep="first")]


def to_ny_naive(df: pd.DataFrame) -> pd.DataFrame:
    """UTC-indexed bars -> naive New York wall-clock index."""
    out = df.copy()
    out.index = out.index.tz_convert(NY).tz_localize(None)
    return out[~out.index.duplicated(keep="first")]


def resample_ohlc(df_ny: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Aggregate bars (naive New York index) to a timeframe, anchored at 17:00 New York."""
    if tf not in TIMEFRAMES:
        raise ValueError(f"timeframe must be one of {TIMEFRAMES}")
    shifted = df_ny.copy()
    shifted.index = shifted.index - ANCHOR
    if tf == "W1":
        r = shifted.resample("W-SUN", closed="left", label="left")
    else:
        r = shifted.resample(_RULES[tf])
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    if "volume" in shifted:
        agg["volume"] = "sum"
    out = r.agg(agg).dropna(subset=["open"])
    out.index = out.index + ANCHOR
    return out


def simulate_minute_bars(n_minutes: int, sigma_minute: float = 1.2e-4, start_price: float = 1.10, seed: int = 0) -> pd.DataFrame:
    """Random-walk 1-minute bars on the FX weekly schedule (naive New York time).

    Used as a NULL BASELINE: any pattern statistic computed on real data must be compared with the
    same statistic on a market where, by construction, patterns carry no information.
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2018-01-07 17:00", periods=int(n_minutes * 1.6) + 5000, freq="1min")
    dow, minute_of_day = idx.dayofweek, idx.hour * 60 + idx.minute
    closed = ((dow == 4) & (minute_of_day >= 17 * 60)) | (dow == 5) | ((dow == 6) & (minute_of_day < 17 * 60))
    idx = idx[~closed][:n_minutes]
    ret = rng.standard_normal(len(idx)) * sigma_minute
    close = start_price * np.exp(np.cumsum(ret))
    open_ = np.concatenate([[start_price], close[:-1]])
    wiggle = np.abs(rng.standard_normal(len(idx))) * sigma_minute * start_price * 0.5
    return pd.DataFrame(
        {"open": open_, "high": np.maximum(open_, close) + wiggle, "low": np.minimum(open_, close) - wiggle, "close": close},
        index=idx,
    )
