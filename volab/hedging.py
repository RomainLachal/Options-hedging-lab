"""Discrete delta-hedging simulator.

Scenario: sell one European call at its Black-Scholes price computed with
``sigma_hedge`` (the implied vol you sold at), then hedge by holding delta shares
and rebalancing ``n_steps`` times until expiry. Cash earns the risk-free rate.

Final P&L (at expiry, undiscounted) = cash + shares * S_T - payoff.

Key results this lets you show:
    * With continuous hedging and realised vol == sigma_hedge, P&L -> 0.
    * With discrete hedging the P&L is a random variable with std ~ 1/sqrt(n_steps).
    * If realised vol != sigma_hedge, expected P&L ~ 0.5 * Gamma * S^2 * (sigma_hedge^2 - sigma_real^2)
      integrated over time (the "gamma / theta" P&L of a hedged option).
    * Proportional transaction costs add a drag that grows with rebalancing frequency.
"""
from __future__ import annotations

import numpy as np

from .bs import bs_delta, bs_price


def simulate_gbm(S0: float, mu: float, sigma: float, T: float, n_steps: int, n_paths: int, seed: int | None = None):
    """Geometric Brownian motion paths, shape (n_paths, n_steps + 1). mu is the real-world drift."""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    z = rng.standard_normal((n_paths, n_steps))
    log_inc = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    log_paths = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(log_inc, axis=1)], axis=1)
    return S0 * np.exp(log_paths)


def delta_hedge_short_call(
    paths: np.ndarray,
    K: float,
    T: float,
    r: float,
    sigma_hedge: float,
    q: float = 0.0,
    cost_bps: float = 0.0,
) -> dict:
    """Hedge a short call along ``paths`` (n_paths, n_steps + 1).

    cost_bps: proportional transaction cost, in basis points of traded notional.
    Returns a dict with the P&L per path and summary statistics.
    """
    n_paths, n_cols = paths.shape
    n_steps = n_cols - 1
    dt = T / n_steps
    times_left = T - np.arange(n_steps) * dt  # time to expiry at each rebalance date
    cost = cost_bps * 1e-4

    S0 = paths[:, 0]
    premium = bs_price(S0, K, T, r, sigma_hedge, q, "call")
    delta = bs_delta(S0, K, T, r, sigma_hedge, q, "call")

    # t = 0: receive premium, buy delta shares (pay costs)
    cash = premium - delta * S0 - cost * np.abs(delta) * S0
    total_cost = cost * np.abs(delta) * S0

    growth = np.exp(r * dt)
    div_growth = np.exp(q * dt) - 1.0
    for i in range(1, n_steps):
        S = paths[:, i]
        cash = cash * growth + delta * S * div_growth  # interest + dividends on held shares
        new_delta = bs_delta(S, K, times_left[i], r, sigma_hedge, q, "call")
        trade = new_delta - delta
        trade_cost = cost * np.abs(trade) * S
        cash = cash - trade * S - trade_cost
        total_cost = total_cost + trade_cost
        delta = new_delta

    S_T = paths[:, -1]
    cash = cash * growth + delta * S_T * div_growth
    payoff = np.maximum(S_T - K, 0.0)
    pnl = cash + delta * S_T - payoff

    return {
        "pnl": pnl,
        "mean": float(pnl.mean()),
        "std": float(pnl.std(ddof=1)),
        "premium": float(premium[0]),
        "mean_cost": float(total_cost.mean()),
        "n_steps": n_steps,
    }
