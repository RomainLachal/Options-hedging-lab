"""Implied volatility: inversion of Black-Scholes-Merton.

Strategy: Newton-Raphson (fast, uses vega) safeguarded by a bisection bracket,
with Brent's method as a fallback when vega is tiny (deep ITM/OTM, short expiry).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from .bs import bs_price, bs_vega

SIGMA_LO, SIGMA_HI = 1e-6, 10.0


def _no_arb_bounds(S, K, T, r, q, kind):
    disc_r, disc_q = np.exp(-r * T), np.exp(-q * T)
    if kind == "call":
        return max(S * disc_q - K * disc_r, 0.0), S * disc_q
    return max(K * disc_r - S * disc_q, 0.0), K * disc_r


def implied_vol(price, S, K, T, r, q=0.0, kind: str = "call", tol: float = 1e-10, max_iter: int = 50) -> float:
    """Implied volatility of a single European option. Returns nan if no solution exists."""
    kind = kind.lower()
    if T <= 0 or price <= 0:
        return float("nan")
    lower, upper = _no_arb_bounds(S, K, T, r, q, kind)
    if not (lower < price < upper):
        return float("nan")  # violates no-arbitrage bounds: no vol reproduces this price

    # Brenner-Subrahmanyam style starting point, clipped to a sane range
    sigma = float(np.clip(np.sqrt(2.0 * np.pi / T) * price / S, 0.05, 3.0))
    lo, hi = SIGMA_LO, SIGMA_HI
    for _ in range(max_iter):
        diff = float(bs_price(S, K, T, r, sigma, q, kind)) - price
        if abs(diff) < tol * price:  # relative tolerance: deep OTM options have tiny prices
            return sigma
        # maintain the bracket: price is increasing in sigma
        if diff > 0:
            hi = sigma
        else:
            lo = sigma
        vega = float(bs_vega(S, K, T, r, sigma, q))
        step = diff / vega if vega > 1e-10 else None
        nxt = sigma - step if step is not None else None
        if nxt is None or not (lo < nxt < hi):
            nxt = 0.5 * (lo + hi)  # bisection safeguard
        sigma = nxt

    f = lambda s: float(bs_price(S, K, T, r, s, q, kind)) - price
    try:
        return float(brentq(f, SIGMA_LO, SIGMA_HI, xtol=tol))
    except ValueError:
        return float("nan")


def implied_vol_chain(prices, S, strikes, T, r, q=0.0, kinds="call"):
    """Vectorised helper for an option chain (one expiry or per-strike maturities)."""
    prices = np.asarray(prices, dtype=float)
    strikes = np.broadcast_to(np.asarray(strikes, dtype=float), prices.shape)
    Ts = np.broadcast_to(np.asarray(T, dtype=float), prices.shape)
    kinds = np.broadcast_to(np.asarray(kinds), prices.shape)
    out = np.empty(prices.shape, dtype=float)
    for i in np.ndindex(prices.shape):
        out[i] = implied_vol(prices[i], S, strikes[i], Ts[i], r, q, str(kinds[i]))
    return out
