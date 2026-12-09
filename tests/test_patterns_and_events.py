import numpy as np
import pandas as pd
import pytest

from volab.events import control_times, daily_event_effect, event_move_table, event_study
from volab.fx_data import resample_ohlc, simulate_minute_bars
from volab.patterns import (
    find_fvgs, find_sweeps, fvg_outcomes, summarize_fvg, summarize_moves, sweep_forward_moves, wilson_interval,
)


def bars(rows):
    """rows: (open, high, low, close)"""
    idx = pd.date_range("2024-01-02 09:00", periods=len(rows), freq="1h")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)


# ---------------------------------------------------------------- FVG detection
def test_bullish_fvg_is_detected_with_its_zone():
    df = bars([(1.1000, 1.1010, 1.0995, 1.1008), (1.1008, 1.1040, 1.1006, 1.1038), (1.1038, 1.1050, 1.1030, 1.1045)])
    fvg = find_fvgs(df)
    assert len(fvg) == 1 and fvg.iloc[0]["direction"] == 1
    assert fvg.iloc[0]["zone_low"] == pytest.approx(1.1010) and fvg.iloc[0]["zone_high"] == pytest.approx(1.1030)
    assert fvg.iloc[0]["size"] == pytest.approx(0.0020)


def test_bearish_fvg_is_detected_with_its_zone():
    df = bars([(1.1050, 1.1055, 1.1040, 1.1042), (1.1042, 1.1044, 1.1010, 1.1012), (1.1012, 1.1030, 1.1000, 1.1005)])
    fvg = find_fvgs(df)
    assert len(fvg) == 1 and fvg.iloc[0]["direction"] == -1
    assert fvg.iloc[0]["zone_low"] == pytest.approx(1.1030) and fvg.iloc[0]["zone_high"] == pytest.approx(1.1040)


def test_overlapping_candles_make_no_fvg_and_min_size_filters():
    overlap = bars([(1.10, 1.1010, 1.0990, 1.1005), (1.1005, 1.1020, 1.1000, 1.1015), (1.1015, 1.1025, 1.1005, 1.1020)])
    assert find_fvgs(overlap).empty
    gap = bars([(1.1000, 1.1010, 1.0995, 1.1008), (1.1008, 1.1040, 1.1006, 1.1038), (1.1038, 1.1050, 1.1030, 1.1045)])
    assert find_fvgs(gap, min_size=0.0025).empty


# ---------------------------------------------------------------- FVG outcomes (hand-built stories)
BULL = [(1.1000, 1.1010, 1.0995, 1.1008), (1.1008, 1.1040, 1.1006, 1.1038), (1.1038, 1.1050, 1.1030, 1.1045)]  # zone 1.1010-1.1030


def test_bounce_when_price_retests_then_moves_away():
    df = bars(BULL + [(1.1045, 1.1046, 1.1028, 1.1035), (1.1035, 1.1070, 1.1034, 1.1060)])  # touch, then close >= 1.1050
    out = fvg_outcomes(df, find_fvgs(df))
    assert out.iloc[0]["status"] == "bounce"


def test_broken_when_price_closes_through_the_far_edge():
    df = bars(BULL + [(1.1045, 1.1046, 1.1005, 1.1008)])  # touch and close below 1.1010
    assert fvg_outcomes(df, find_fvgs(df)).iloc[0]["status"] == "broken"


def test_untouched_and_unresolved():
    away = bars(BULL + [(1.1045, 1.1070, 1.1040, 1.1065), (1.1065, 1.1090, 1.1060, 1.1085)])
    assert fvg_outcomes(away, find_fvgs(away)).iloc[0]["status"] == "untouched"
    stuck = bars(BULL + [(1.1045, 1.1046, 1.1028, 1.1040), (1.1040, 1.1045, 1.1030, 1.1035)])
    assert fvg_outcomes(stuck, find_fvgs(stuck)).iloc[0]["status"] == "unresolved"


def test_bearish_mirror_bounce():
    bear = [(1.1050, 1.1055, 1.1040, 1.1042), (1.1042, 1.1044, 1.1010, 1.1012), (1.1012, 1.1030, 1.1000, 1.1005)]  # zone 1.1030-1.1040
    df = bars(bear + [(1.1005, 1.1032, 1.1004, 1.1020), (1.1020, 1.1021, 1.0990, 1.1000)])  # touch from below, then close <= 1.1010
    assert fvg_outcomes(df, find_fvgs(df)).iloc[0]["status"] == "bounce"


def test_wilson_interval():
    lo, hi = wilson_interval(50, 100)
    assert lo < 0.5 < hi and hi - lo == pytest.approx(0.19, abs=0.02)
    assert np.isnan(wilson_interval(0, 0)[0])


def test_respect_rate_is_about_one_half_in_a_random_market():
    """Null baseline: with k=1 and no memory in prices, bounce and break are close to equally likely."""
    h1 = resample_ohlc(simulate_minute_bars(400_000, seed=11), "H1")
    s = summarize_fvg(fvg_outcomes(h1, find_fvgs(h1, min_size=1e-4)))
    assert s["n_resolved"] > 500
    assert 0.40 < s["respect_rate"] < 0.60


# ---------------------------------------------------------------- sweeps
def flat_then(last):
    rows = [(1.1000, 1.1005, 1.0995, 1.1000)] * 25 + [last]
    return bars(rows)


def test_sweep_of_highs_with_rejection_is_detected():
    df = flat_then((1.1002, 1.1030, 1.0998, 1.1001))   # spikes above 1.1005, long upper wick, closes back inside
    sw = find_sweeps(df)
    assert len(sw) == 1 and sw.iloc[0]["direction"] == -1 and sw.iloc[0]["wick_ratio"] > 0.5


def test_breakout_that_holds_is_not_a_sweep():
    df = flat_then((1.1002, 1.1030, 1.1000, 1.1028))   # closes beyond the old high: a breakout, not a sweep
    assert find_sweeps(df).empty


def test_sweep_of_lows_and_forward_move_sign():
    rows = [(1.1000, 1.1005, 1.0995, 1.1000)] * 25 + [(1.0998, 1.1002, 1.0970, 1.0999)] + [(1.0999, 1.1020, 1.0998, 1.1018)] * 5
    df = bars(rows)
    sw = find_sweeps(df)
    assert len(sw) == 1 and sw.iloc[0]["direction"] == 1
    mv = sweep_forward_moves(df, sw, horizons=(3,))
    assert mv.iloc[0]["move_3"] > 0   # price did reverse up


def test_sweeps_have_no_edge_in_a_random_market():
    h1 = resample_ohlc(simulate_minute_bars(400_000, seed=5), "H1")
    sw = find_sweeps(h1)
    table = summarize_moves(sweep_forward_moves(h1, sw, horizons=(6,)), horizons=(6,))
    assert table.iloc[0]["n"] > 100 and abs(table.iloc[0]["t_stat"]) < 3.5


# ---------------------------------------------------------------- event study
def synthetic_with_events(shock_pips, seed=0, n_days=400):
    df = simulate_minute_bars(n_days * 24 * 60, seed=seed)
    days = pd.DatetimeIndex(df.index.normalize().unique())
    days = days[days.dayofweek < 5]
    rng = np.random.default_rng(seed + 1)
    ev_days = pd.DatetimeIndex(sorted(rng.choice(days[10:-10], size=30, replace=False)))
    events = pd.DataFrame({"event": "NFP", "time_ny": ev_days + pd.Timedelta(hours=8, minutes=30)})
    if shock_pips:
        df = df.copy()
        for t in events["time_ny"]:
            i = df.index.searchsorted(t)
            jump = rng.choice([-1, 1]) * shock_pips * 1e-4
            df.iloc[i:, :] = df.iloc[i:, :] + jump   # permanent price jump at 08:30 (OHLC shifted together)
    return df, events


def test_event_study_detects_an_injected_shock():
    df, events = synthetic_with_events(shock_pips=25)
    res = event_study(df, events, horizons=(15, 60), n_boot=300)
    r = res[res["horizon_min"] == 15].iloc[0]
    assert r["ratio"] > 2 and r["ratio_ci_lo"] > 1.5 and r["p_mannwhitney"] < 0.001


def test_event_study_finds_nothing_when_nothing_is_injected():
    df, events = synthetic_with_events(shock_pips=0)
    r = event_study(df, events, horizons=(15,), n_boot=300).iloc[0]
    assert 0.6 < r["ratio"] < 1.6 and r["p_mannwhitney"] > 0.01


def test_controls_exclude_event_days_and_stale_prices_are_missing():
    df, events = synthetic_with_events(shock_pips=0, n_days=60)
    ctrl = control_times(df, events)
    assert not set(ctrl.normalize()) & set(events["time_ny"].dt.normalize())
    far = event_move_table(df, [df.index[-1] + pd.Timedelta(days=3)], horizons=(15,))
    assert far["move_pips"].isna().all()


def test_daily_event_effect():
    idx = pd.bdate_range("2023-01-02", periods=500)
    rng = np.random.default_rng(0)
    r = rng.normal(0, 0.005, len(idx))
    ev_days = idx[::20]
    r[::20] *= 4
    close = pd.Series(100 * np.cumprod(1 + r), index=idx)
    events = pd.DataFrame({"event": "CPI", "time_ny": ev_days + pd.Timedelta(hours=8, minutes=30)})
    out = daily_event_effect(close, events).iloc[0]
    assert out["ratio"] > 2 and out["p_mannwhitney"] < 0.01
