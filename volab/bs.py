"""Black-Scholes-Merton pricing and analytical Greeks (continuous dividend yield q).

All functions are vectorised with numpy. Conventions:
    - vega is per 1.00 change in volatility (divide by 100 for "per vol point")
    - theta is per year (divide by 365 for per calendar day)
    - rho is per 1.00 change in the rate
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

SQRT_2PI = np.sqrt(2.0 * np.pi)


def norm_cdf(x):
    return ndtr(x)


def norm_pdf(x):
    return np.exp(-0.5 * np.square(x)) / SQRT_2PI


def _check_kind(kind: str) -> str:
    kind = kind.lower()
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    return kind


def d1_d2(S, K, T, r, sigma, q=0.0):
    S, K, T, sigma = (np.asarray(x, dtype=float) for x in (S, K, T, sigma))
    vol_sqrt_t = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / vol_sqrt_t
    return d1, d1 - vol_sqrt_t


def bs_price(S, K, T, r, sigma, q=0.0, kind: str = "call"):
    """European option price. For T <= 0 returns intrinsic value."""
    kind = _check_kind(kind)
    S, K, T, sigma = (np.asarray(x, dtype=float) for x in (S, K, T, sigma))
    live = T > 0
    T_safe = np.where(live, T, 1.0)
    sigma_safe = np.where(sigma > 0, sigma, 1e-12)
    d1, d2 = d1_d2(S, K, T_safe, r, sigma_safe, q)
    disc_r, disc_q = np.exp(-r * T_safe), np.exp(-q * T_safe)
    if kind == "call":
        px = S * disc_q * norm_cdf(d1) - K * disc_r * norm_cdf(d2)
        intrinsic = np.maximum(S - K, 0.0)
    else:
        px = K * disc_r * norm_cdf(-d2) - S * disc_q * norm_cdf(-d1)
        intrinsic = np.maximum(K - S, 0.0)
    return np.where(live, px, intrinsic)


def bs_delta(S, K, T, r, sigma, q=0.0, kind: str = "call"):
    kind = _check_kind(kind)
    S, K, T = (np.asarray(x, dtype=float) for x in (S, K, T))
    live = T > 0
    T_safe = np.where(live, T, 1.0)
    d1, _ = d1_d2(S, K, T_safe, r, sigma, q)
    disc_q = np.exp(-q * T_safe)
    live_delta = disc_q * norm_cdf(d1) if kind == "call" else disc_q * (norm_cdf(d1) - 1.0)
    if kind == "call":
        expired = np.where(S > K, 1.0, 0.0)
    else:
        expired = np.where(S < K, -1.0, 0.0)
    return np.where(live, live_delta, expired)


def bs_gamma(S, K, T, r, sigma, q=0.0):
    S, T = np.asarray(S, dtype=float), np.asarray(T, dtype=float)
    d1, _ = d1_d2(S, K, T, r, sigma, q)
    return np.exp(-q * T) * norm_pdf(d1) / (S * np.asarray(sigma) * np.sqrt(T))


def bs_vega(S, K, T, r, sigma, q=0.0):
    S, T = np.asarray(S, dtype=float), np.asarray(T, dtype=float)
    d1, _ = d1_d2(S, K, T, r, sigma, q)
    return S * np.exp(-q * T) * norm_pdf(d1) * np.sqrt(T)


def bs_theta(S, K, T, r, sigma, q=0.0, kind: str = "call"):
    kind = _check_kind(kind)
    S, K, T, sigma = (np.asarray(x, dtype=float) for x in (S, K, T, sigma))
    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    decay = -S * np.exp(-q * T) * norm_pdf(d1) * sigma / (2.0 * np.sqrt(T))
    if kind == "call":
        return decay - r * K * np.exp(-r * T) * norm_cdf(d2) + q * S * np.exp(-q * T) * norm_cdf(d1)
    return decay + r * K * np.exp(-r * T) * norm_cdf(-d2) - q * S * np.exp(-q * T) * norm_cdf(-d1)


def bs_rho(S, K, T, r, sigma, q=0.0, kind: str = "call"):
    kind = _check_kind(kind)
    K, T = np.asarray(K, dtype=float), np.asarray(T, dtype=float)
    _, d2 = d1_d2(S, K, T, r, sigma, q)
    if kind == "call":
        return K * T * np.exp(-r * T) * norm_cdf(d2)
    return -K * T * np.exp(-r * T) * norm_cdf(-d2)


def greeks(S, K, T, r, sigma, q=0.0, kind: str = "call") -> dict:
    """All first-order Greeks plus gamma in one dict."""
    return {
        "price": bs_price(S, K, T, r, sigma, q, kind),
        "delta": bs_delta(S, K, T, r, sigma, q, kind),
        "gamma": bs_gamma(S, K, T, r, sigma, q),
        "vega": bs_vega(S, K, T, r, sigma, q),
        "theta": bs_theta(S, K, T, r, sigma, q, kind),
        "rho": bs_rho(S, K, T, r, sigma, q, kind),
    }
