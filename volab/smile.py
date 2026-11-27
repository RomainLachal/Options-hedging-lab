"""Implied-volatility smile from a real option chain.

Pipeline (one expiry at a time):
    1. pick one price per option: mid of bid/ask when the quote is usable, else last trade
    2. drop illiquid / junk quotes
    3. estimate the forward F from put-call parity near the money
    4. keep only out-of-the-money options (puts below F, calls above F)
    5. invert Black-Scholes with the existing solver -> implied vol per strike

Why the forward? Parity gives F = K + e^{rT} (C - P) directly from market prices, so we
do not need to guess the dividend yield: we set q so that S e^{(r-q)T} = F.

Limitation: listed ETF options are American-style. For out-of-the-money options the
early-exercise premium is small, but it is not zero, so BS implied vols are approximations.

Expected input columns:
    expiry (str), T (years), kind ('call'/'put'), strike, bid, ask, last, spot
Optional: volume, open_interest, yf_iv (kept for comparison).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .iv import implied_vol


def pick_price(df: pd.DataFrame) -> pd.DataFrame:
    """Add `price` and `price_source` ('mid' or 'last') columns."""
    out = df.copy()
    good_quote = (out["bid"] > 0) & (out["ask"] > 0) & (out["ask"] >= out["bid"])
    out["price"] = np.where(good_quote, 0.5 * (out["bid"] + out["ask"]), out["last"])
    out["price_source"] = np.where(good_quote, "mid", "last")
    return out


def clean_chain(df: pd.DataFrame, min_price: float = 0.05, max_rel_spread: float = 0.5) -> pd.DataFrame:
    """Keep options with a usable price. Wide quotes (spread > max_rel_spread x mid) are dropped."""
    out = pick_price(df)
    out = out[out["price"] >= min_price]
    rel_spread = (out["ask"] - out["bid"]) / out["price"]
    wide = (out["price_source"] == "mid") & (rel_spread > max_rel_spread)
    return out[~wide].reset_index(drop=True)


def implied_forward(df_exp: pd.DataFrame, r: float, n_strikes: int = 5) -> float:
    """Forward from put-call parity, using the strikes closest to spot that have both a call and a put.

    F = K + e^{rT} (C - P); the median over several strikes reduces noise.
    """
    T = float(df_exp["T"].iloc[0])
    spot = float(df_exp["spot"].iloc[0])
    calls = df_exp[df_exp["kind"] == "call"].set_index("strike")["price"]
    puts = df_exp[df_exp["kind"] == "put"].set_index("strike")["price"]
    common = calls.index.intersection(puts.index)
    if len(common) == 0:
        raise ValueError("no strike with both a call and a put: cannot estimate the forward")
    nearest = sorted(common, key=lambda k: abs(k - spot))[:n_strikes]
    forwards = [k + np.exp(r * T) * (calls[k] - puts[k]) for k in nearest]
    return float(np.median(forwards))


def smile_one_expiry(df_exp: pd.DataFrame, r: float) -> pd.DataFrame:
    """Implied vols of the out-of-the-money options of a single expiry."""
    T = float(df_exp["T"].iloc[0])
    spot = float(df_exp["spot"].iloc[0])
    F = implied_forward(df_exp, r)
    q = r - np.log(F / spot) / T  # dividend yield consistent with the forward

    otm = df_exp[
        ((df_exp["kind"] == "put") & (df_exp["strike"] < F))
        | ((df_exp["kind"] == "call") & (df_exp["strike"] >= F))
    ].copy()
    otm["iv"] = [
        implied_vol(p, spot, k, T, r, q, kind)
        for p, k, kind in zip(otm["price"], otm["strike"], otm["kind"])
    ]
    otm["forward"] = F
    otm["log_moneyness"] = np.log(otm["strike"] / F)
    return otm.dropna(subset=["iv"]).sort_values("strike").reset_index(drop=True)


def build_smile(df: pd.DataFrame, r: float = 0.04, min_price: float = 0.05, max_rel_spread: float = 0.5) -> pd.DataFrame:
    """Clean a full chain (several expiries) and return the OTM implied-vol smile for each expiry."""
    clean = clean_chain(df, min_price=min_price, max_rel_spread=max_rel_spread)
    pieces = []
    for _, df_exp in clean.groupby("expiry"):
        try:
            pieces.append(smile_one_expiry(df_exp, r))
        except ValueError:
            continue  # expiry without a usable call/put pair
    if not pieces:
        raise ValueError("no expiry could be processed: check the data")
    return pd.concat(pieces, ignore_index=True)
