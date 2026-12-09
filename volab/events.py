"""Event study: how much do prices move around scheduled releases (CPI, NFP) compared with ordinary days?

Design choices (documented in docs/methodology.md)
    * Minute bars in naive New York time. Releases are at 08:30.
    * Reference price = close of the last bar BEFORE the release (the 08:29 bar); end price = close of the bar
      ending `h` minutes later. A price older than `max_stale_min` is treated as missing, never carried forward.
    * Control sample = the same clock time (08:30) on ordinary weekdays, i.e. days with NO CPI/NFP release.
    * Statistic = absolute move in pips (direction is a different question): means, medians, ratio event/control
      with a bootstrap confidence interval, and a one-sided Mann-Whitney test.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .fx_data import PIP

MIN = pd.Timedelta(minutes=1)


def event_move_table(df: pd.DataFrame, times, horizons=(5, 15, 60, 240), pip: float = PIP, max_stale_min: int = 5) -> pd.DataFrame:
    """Signed move, absolute move and high-low range (all in pips) after each timestamp, for each horizon (minutes)."""
    idx = df.index.values
    close, high, low = (df[c].to_numpy(float) for c in ("close", "high", "low"))
    stale = np.timedelta64(max_stale_min, "m")

    def last_close_at_or_before(ts):
        j = np.searchsorted(idx, np.datetime64(ts), side="right") - 1
        if j < 0 or np.datetime64(ts) - idx[j] > stale:
            return np.nan
        return close[j]

    rows = []
    for t in pd.DatetimeIndex(times):
        p0 = last_close_at_or_before(t - MIN)
        for hz in horizons:
            p1 = last_close_at_or_before(t + pd.Timedelta(minutes=hz) - MIN)
            i0 = np.searchsorted(idx, np.datetime64(t), side="left")
            i1 = np.searchsorted(idx, np.datetime64(t + pd.Timedelta(minutes=hz) - MIN), side="right")
            rng = (high[i0:i1].max() - low[i0:i1].min()) / pip if i1 > i0 else np.nan
            move = (p1 - p0) / pip
            rows.append({"time": t, "horizon_min": hz, "move_pips": move, "abs_pips": abs(move), "range_pips": rng})
    return pd.DataFrame(rows)


def control_times(df: pd.DataFrame, events: pd.DataFrame, clock: str = "08:30") -> pd.DatetimeIndex:
    """`clock` on every weekday present in the data that has no CPI/NFP release."""
    days = pd.DatetimeIndex(df.index.normalize().unique())
    days = days[days.dayofweek < 5]
    days = days.difference(pd.DatetimeIndex(events["time_ny"].dt.normalize().unique()))
    return days + pd.Timedelta(hours=int(clock[:2]), minutes=int(clock[3:]))


def _boot_ratio(a: np.ndarray, b: np.ndarray, n_boot: int, rng) -> tuple[float, float]:
    ra = rng.choice(a, size=(n_boot, len(a))).mean(axis=1)
    rb = rng.choice(b, size=(n_boot, len(b))).mean(axis=1)
    r = ra / rb
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def event_study(df: pd.DataFrame, events: pd.DataFrame, horizons=(5, 15, 60, 240), clock: str = "08:30", n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Event vs control comparison, one row per (event type, horizon)."""
    rng = np.random.default_rng(seed)
    ctrl = event_move_table(df, control_times(df, events, clock), horizons)
    rows = []
    for kind, g in events.groupby("event"):
        ev = event_move_table(df, g["time_ny"], horizons)
        for hz in horizons:
            a = ev[ev["horizon_min"] == hz]["abs_pips"].dropna().to_numpy()
            b = ctrl[ctrl["horizon_min"] == hz]["abs_pips"].dropna().to_numpy()
            row = {"event": kind, "horizon_min": hz, "n_events": len(a), "n_controls": len(b)}
            if len(a) >= 3 and len(b) >= 3:
                lo, hi = _boot_ratio(a, b, n_boot, rng)
                row.update({
                    "mean_abs_event": a.mean(), "mean_abs_control": b.mean(),
                    "median_abs_event": float(np.median(a)), "median_abs_control": float(np.median(b)),
                    "ratio": a.mean() / b.mean(), "ratio_ci_lo": lo, "ratio_ci_hi": hi,
                    "p_mannwhitney": stats.mannwhitneyu(a, b, alternative="greater").pvalue,
                })
            rows.append(row)
    return pd.DataFrame(rows)


def daily_event_effect(close: pd.Series, events: pd.DataFrame) -> pd.DataFrame:
    """Absolute close-to-close daily return on release days vs other days (any instrument, naive date index)."""
    ret = close.pct_change().abs().dropna() * 100
    event_days = pd.DatetimeIndex(events["time_ny"].dt.normalize().unique())
    rows = []
    for kind, g in events.groupby("event"):
        days = pd.DatetimeIndex(g["time_ny"].dt.normalize())
        a = ret[ret.index.isin(days)].to_numpy()
        b = ret[~ret.index.isin(event_days)].to_numpy()
        row = {"event": kind, "n_event_days": len(a), "n_other_days": len(b)}
        if len(a) >= 3:
            row.update({"mean_abs_event_%": a.mean(), "mean_abs_other_%": b.mean(), "ratio": a.mean() / b.mean(),
                        "p_mannwhitney": stats.mannwhitneyu(a, b, alternative="greater").pvalue})
        rows.append(row)
    return pd.DataFrame(rows)
