import numpy as np
import pandas as pd
import pytest

from volab.econ_calendar import events_to_utc, load_events, parse_fred_release_dates
from volab.fx_data import PIP, load_fx_csv, resample_ohlc, simulate_minute_bars, to_ny_naive


def test_upcoming_calendar_contains_the_confirmed_dates():
    ev = load_events(paths=[__import__("volab.econ_calendar", fromlist=["x"]).RESOURCES / "us_events_upcoming.csv"])
    nfp = ev[ev["event"] == "NFP"]["date"].dt.strftime("%Y-%m-%d").tolist()
    cpi = ev[ev["event"] == "CPI"]["date"].dt.strftime("%Y-%m-%d").tolist()
    assert "2026-12-04" in nfp and "2026-12-10" in cpi
    assert (ev["time_ny"].dt.strftime("%H:%M") == "08:30").all()


def test_daylight_saving_is_handled_in_utc_conversion():
    ev = pd.DataFrame({"event": ["NFP", "NFP"], "time_ny": pd.to_datetime(["2026-12-04 08:30", "2027-06-04 08:30"])})
    utc = events_to_utc(ev)
    assert utc.iloc[0].strftime("%H:%M") == "13:30"   # winter, UTC-5
    assert utc.iloc[1].strftime("%H:%M") == "12:30"   # summer, UTC-4


def test_parse_fred_release_dates():
    payload = {"release_dates": [{"release_id": 50, "date": "2024-02-02"}, {"release_id": 50, "date": "2024-01-05"}]}
    out = parse_fred_release_dates(payload, "NFP")
    assert out["date"].tolist() == ["2024-01-05", "2024-02-02"]
    assert (out["event"] == "NFP").all()


def test_loader_reads_dukascopy_format_and_converts_to_new_york(tmp_path):
    f = tmp_path / "EURUSD.csv"
    f.write_text(
        "Gmt time,Open,High,Low,Close,Volume\n"
        "04.12.2026 13:29:00.000,1.1000,1.1002,1.0999,1.1001,10\n"
        "04.12.2026 13:30:00.000,1.1001,1.1010,1.1000,1.1008,20\n"
    )
    ny = to_ny_naive(load_fx_csv(f))
    assert ny.index[0] == pd.Timestamp("2026-12-04 08:29")   # 13:29 GMT = 08:29 New York (winter)
    assert ny.index[1] == pd.Timestamp("2026-12-04 08:30")


def test_loader_reads_epoch_milliseconds(tmp_path):
    f = tmp_path / "x.csv"
    ts = int(pd.Timestamp("2026-06-04 12:30", tz="UTC").timestamp() * 1000)
    f.write_text(f"timestamp,open,high,low,close,volume\n{ts},1.1,1.2,1.0,1.15,5\n")
    ny = to_ny_naive(load_fx_csv(f))
    assert ny.index[0] == pd.Timestamp("2026-06-04 08:30")   # summer


def test_loader_refuses_local_time_only(tmp_path):
    f = tmp_path / "x.csv"
    f.write_text("Local time,Open,High,Low,Close\n04.12.2026 08:30:00.000 GMT-0500,1,1,1,1\n")
    with pytest.raises(ValueError):
        load_fx_csv(f)


def test_daily_bars_are_anchored_at_1700_new_york():
    sim = simulate_minute_bars(5 * 24 * 60, seed=1)
    d1 = resample_ohlc(sim, "D1")
    assert (d1.index.hour == 17).all() and (d1.index.minute == 0).all()
    first = d1.iloc[0]
    day = sim.loc[d1.index[0]: d1.index[0] + pd.Timedelta(hours=24) - pd.Timedelta(minutes=1)]
    assert first["high"] == day["high"].max() and first["low"] == day["low"].min()
    assert first["open"] == day["open"].iloc[0] and first["close"] == day["close"].iloc[-1]


def test_h4_bars_start_at_the_fx_anchors():
    sim = simulate_minute_bars(3 * 24 * 60, seed=2)
    h4 = resample_ohlc(sim, "H4")
    assert set(h4.index.hour) <= {1, 5, 9, 13, 17, 21}


def test_simulated_market_has_no_weekend_bars():
    sim = simulate_minute_bars(20000, seed=3)
    assert not ((sim.index.dayofweek == 5)).any()
    assert not ((sim.index.dayofweek == 4) & (sim.index.hour >= 17)).any()
    assert PIP == 1e-4
