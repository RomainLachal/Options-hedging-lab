import numpy as np
import pandas as pd
import pytest

from volab.bs import bs_price
from volab.smile import build_smile, clean_chain, implied_forward, pick_price, smile_metrics

SPOT, R, Q, T = 100.0, 0.04, 0.01, 0.25
F_TRUE = SPOT * np.exp((R - Q) * T)


def true_vol(strike):
    k = np.log(strike / F_TRUE)
    return 0.20 - 0.25 * k + 0.6 * k**2  # skewed smile: higher vol for low strikes


def synthetic_chain(noise=0.003):
    rows = []
    for strike in np.arange(80, 121, 2.5):
        for kind in ("call", "put"):
            px = float(bs_price(SPOT, strike, T, R, true_vol(strike), Q, kind))
            rows.append({
                "expiry": "2027-01-15", "T": T, "kind": kind, "strike": strike,
                "bid": px * (1 - noise), "ask": px * (1 + noise), "last": px, "spot": SPOT,
            })
    return pd.DataFrame(rows)


def test_forward_from_put_call_parity():
    df = pick_price(synthetic_chain())
    assert implied_forward(df, R) == pytest.approx(F_TRUE, rel=1e-3)


def test_smile_recovers_the_true_vols():
    smile = build_smile(synthetic_chain(), r=R)
    expected = true_vol(smile["strike"].to_numpy())
    assert np.abs(smile["iv"].to_numpy() - expected).max() < 0.005
    # skew: implied vol falls as strike rises through the money
    low = smile[smile["strike"] < 90]["iv"].mean()
    high = smile[smile["strike"] > 110]["iv"].mean()
    assert low > high


def test_only_otm_options_are_used():
    smile = build_smile(synthetic_chain(), r=R)
    assert ((smile["kind"] == "put") == (smile["strike"] < smile["forward"])).all()


def test_clean_chain_drops_junk():
    df = synthetic_chain()
    df.loc[0, ["bid", "ask", "last"]] = [0.0, 0.0, 0.0]   # no price at all
    df.loc[1, ["bid", "ask"]] = [0.01, 5.0]                # absurdly wide quote
    cleaned = clean_chain(df, min_price=0.05)   # isolate the two junk rows from the penny floor
    assert len(cleaned) == len(df) - 2


def test_falls_back_to_last_price_when_no_quote():
    df = synthetic_chain()
    df["bid"] = 0.0
    df["ask"] = 0.0
    out = pick_price(df)
    assert (out["price_source"] == "last").all()
    assert out["price"].equals(df["last"])


def test_outlier_quote_is_removed():
    df = synthetic_chain()
    bad = (df["kind"] == "call") & (df["strike"] == 110.0)
    df.loc[bad, ["bid", "ask", "last"]] *= 2.5          # a quote 150% too high (about +15 vol points)
    smile = build_smile(df, r=R)
    kept = smile[smile["strike"] == 110.0]
    assert kept.empty or abs(float(kept["iv"].iloc[0]) - true_vol(110.0)) < 0.01
    # and the rest of the smile is unaffected
    expected = true_vol(smile["strike"].to_numpy())
    assert np.abs(smile["iv"].to_numpy() - expected).max() < 0.01


def test_penny_options_are_dropped():
    df = synthetic_chain()
    cleaned = clean_chain(df)
    assert (cleaned["price"] >= 0.10).all()


def test_metrics_read_the_smile_at_fixed_moneyness():
    metrics = smile_metrics(build_smile(synthetic_chain(), r=R))
    row = metrics.iloc[0]
    assert row["atm_iv_%"] == pytest.approx(true_vol(F_TRUE) * 100, abs=0.3)
    assert row["iv_low_%"] == pytest.approx((0.20 + 0.25 * 0.10 + 0.6 * 0.10**2) * 100, abs=0.5)
    assert row["skew_pts"] > 0                                   # downside costs more
    assert row["exp_move_%"] == pytest.approx(row["atm_iv_%"] * np.sqrt(T), abs=0.1)
    assert row["days"] == round(T * 365)


def test_metrics_are_nan_outside_listed_strikes():
    df = synthetic_chain()
    df = df[df["strike"] >= 95]                                  # no strike below ~-6%
    row = smile_metrics(build_smile(df, r=R)).iloc[0]
    assert np.isnan(row["iv_low_%"])
