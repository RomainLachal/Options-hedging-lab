import numpy as np
import pandas as pd
import pytest

from volab.bs import bs_price
from volab.smile import build_smile, clean_chain, implied_forward, pick_price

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
    cleaned = clean_chain(df)
    assert len(cleaned) == len(df) - 2


def test_falls_back_to_last_price_when_no_quote():
    df = synthetic_chain()
    df["bid"] = 0.0
    df["ask"] = 0.0
    out = pick_price(df)
    assert (out["price_source"] == "last").all()
    assert out["price"].equals(df["last"])
