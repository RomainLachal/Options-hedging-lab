"""Implied-volatility smile from a real option chain.

Pipeline (one expiry at a time):
    1. pick one price per option: mid of bid/ask when the quote is usable, else last trade
    2. drop illiquid / junk quotes
    3. estimate the forward F from put-call parity near the money
    4. keep only out-of-the-money options (puts below F, calls above F)
    5. invert Black-Scholes with the existing solver -> implied vol per strike
    6. remove isolated outliers (a point far from the median of its neighbours)
    7. summarise each expiry at FIXED moneyness (ATM, -10%, +5%) so expiries are comparable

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


def clean_chain(df: pd.DataFrame, min_price: float = 0.10, max_rel_spread: float = 0.5) -> pd.DataFrame:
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


def remove_outliers(smile: pd.DataFrame, window: int = 7, max_dev: float = 0.05) -> pd.DataFrame:
    """Drop points whose vol is more than `max_dev` (5 vol points) away from the rolling median
    of their neighbours, in strike order. A smooth smile never jumps like that: such a point is
    a bad quote, not information."""
    smile = smile.sort_values("strike").reset_index(drop=True)
    med = smile["iv"].rolling(window, center=True, min_periods=3).median()
    return smile[(smile["iv"] - med).abs() <= max_dev].reset_index(drop=True)


def smile_one_expiry(df_exp: pd.DataFrame, r: float, max_dev: float = 0.05) -> pd.DataFrame:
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
    otm = otm.dropna(subset=["iv"])
    return remove_outliers(otm, max_dev=max_dev)


def build_smile(
    df: pd.DataFrame, r: float = 0.04, min_price: float = 0.10, max_rel_spread: float = 0.5, max_dev: float = 0.05
) -> pd.DataFrame:
    """Clean a full chain (several expiries) and return the OTM implied-vol smile for each expiry.

    min_price=0.10: below ~10 cents one tick of price moves the implied vol by many points,
    so those options carry no information about volatility.
    """
    clean = clean_chain(df, min_price=min_price, max_rel_spread=max_rel_spread)
    pieces = []
    for _, df_exp in clean.groupby("expiry"):
        try:
            pieces.append(smile_one_expiry(df_exp, r, max_dev=max_dev))
        except ValueError:
            continue  # expiry without a usable call/put pair
    if not pieces:
        raise ValueError("no expiry could be processed: check the data")
    return pd.concat(pieces, ignore_index=True)


def smile_metrics(smile: pd.DataFrame, low: float = -0.10, high: float = 0.05) -> pd.DataFrame:
    """One row per expiry, read at FIXED log-moneyness so that expiries can be compared.

    atm_iv_%        implied vol at log(K/F) = 0 (linear interpolation between neighbouring strikes)
    iv_low_%        implied vol at `low`  (default -10%: a put 10% below the forward)
    iv_high_%       implied vol at `high` (default +5%)
    skew_pts        iv_low - atm_iv, in vol points: the price of downside protection
    exp_move_%      one-standard-deviation move implied by the ATM vol over the life: atm_iv * sqrt(T)
    A point outside the range of listed strikes is returned as NaN (no extrapolation).
    """
    rows = []
    for expiry, g in smile.groupby("expiry"):
        g = g.sort_values("log_moneyness")
        k, iv = g["log_moneyness"].to_numpy(), g["iv"].to_numpy()

        def at(x):
            return float(np.interp(x, k, iv)) if k.min() <= x <= k.max() else np.nan

        T = float(g["T"].iloc[0])
        atm, v_low, v_high = at(0.0), at(low), at(high)
        rows.append({
            "expiry": expiry,
            "days": int(round(T * 365)),
            "n_options": len(g),
            "forward": round(float(g["forward"].iloc[0]), 2),
            "atm_iv_%": round(atm * 100, 1),
            "iv_low_%": round(v_low * 100, 1),
            "iv_high_%": round(v_high * 100, 1),
            "skew_pts": round((v_low - atm) * 100, 1),
            "exp_move_%": round(atm * np.sqrt(T) * 100, 1),
        })
    return pd.DataFrame(rows)
