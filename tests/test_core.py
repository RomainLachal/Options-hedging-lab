import numpy as np
import pytest

from volab import (
    bs_delta, bs_gamma, bs_price, bs_rho, bs_theta, bs_vega,
    delta_hedge_short_call, implied_vol, implied_vol_chain, simulate_gbm,
)

S, K, T, R, SIG, Q = 100.0, 105.0, 0.75, 0.04, 0.25, 0.01


def test_textbook_value():
    # Hull-style reference: S=K=100, T=1, r=5%, sigma=20% -> call = 10.4506
    assert bs_price(100, 100, 1, 0.05, 0.2) == pytest.approx(10.4506, abs=1e-4)


def test_put_call_parity():
    c = bs_price(S, K, T, R, SIG, Q, "call")
    p = bs_price(S, K, T, R, SIG, Q, "put")
    assert c - p == pytest.approx(S * np.exp(-Q * T) - K * np.exp(-R * T), abs=1e-10)


def test_expiry_is_intrinsic():
    assert bs_price(110, 100, 0.0, R, SIG) == pytest.approx(10.0)
    assert bs_price(90, 100, 0.0, R, SIG, kind="put") == pytest.approx(10.0)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_greeks_match_finite_differences(kind):
    h = 1e-4
    f = lambda s=S, t=T, r=R, sig=SIG: float(bs_price(s, K, t, r, sig, Q, kind))
    assert float(bs_delta(S, K, T, R, SIG, Q, kind)) == pytest.approx((f(s=S + h) - f(s=S - h)) / (2 * h), rel=1e-6)
    assert float(bs_gamma(S, K, T, R, SIG, Q)) == pytest.approx((f(s=S + h) - 2 * f() + f(s=S - h)) / h**2, rel=1e-4)
    assert float(bs_vega(S, K, T, R, SIG, Q)) == pytest.approx((f(sig=SIG + h) - f(sig=SIG - h)) / (2 * h), rel=1e-6)
    assert float(bs_rho(S, K, T, R, SIG, Q, kind)) == pytest.approx((f(r=R + h) - f(r=R - h)) / (2 * h), rel=1e-6)
    # theta is the derivative wrt calendar time = -d/dT
    assert float(bs_theta(S, K, T, R, SIG, Q, kind)) == pytest.approx(-(f(t=T + h) - f(t=T - h)) / (2 * h), rel=1e-5)


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("strike", [70, 100, 105, 140])
@pytest.mark.parametrize("sigma", [0.08, 0.25, 0.9])
def test_iv_roundtrip(kind, strike, sigma):
    px = float(bs_price(S, strike, T, R, sigma, Q, kind))
    iv = implied_vol(px, S, strike, T, R, Q, kind)
    # the recovered vol must always reprice the option
    assert float(bs_price(S, strike, T, R, iv, Q, kind)) == pytest.approx(px, rel=1e-8, abs=1e-12)
    # ...and match the input vol whenever vol is identifiable (not ~zero time value / vega)
    if float(bs_vega(S, strike, T, R, sigma, Q)) > 1e-2:
        assert iv == pytest.approx(sigma, abs=1e-6)


def test_iv_rejects_arbitrage_prices():
    assert np.isnan(implied_vol(0.0, S, K, T, R))
    assert np.isnan(implied_vol(S + 5, S, K, T, R))  # call above spot


def test_iv_chain():
    strikes = np.array([90.0, 100.0, 110.0])
    sigmas = np.array([0.30, 0.25, 0.22])
    prices = bs_price(S, strikes, T, R, sigmas, 0.0, "call")
    out = implied_vol_chain(prices, S, strikes, T, R)
    assert out == pytest.approx(sigmas, abs=1e-6)


def test_hedging_error_shrinks_with_frequency():
    stds = []
    for n in (13, 52, 208):
        paths = simulate_gbm(100, 0.05, 0.2, 0.5, n, 4000, seed=42)
        stds.append(delta_hedge_short_call(paths, 100, 0.5, 0.02, 0.2)["std"])
    assert stds[0] > stds[1] > stds[2]
    # std should scale roughly like 1/sqrt(n): x16 in n -> about /4
    assert stds[0] / stds[2] == pytest.approx(4.0, rel=0.25)


def test_hedge_is_unbiased_when_realised_equals_implied():
    paths = simulate_gbm(100, 0.02, 0.2, 0.5, 250, 6000, seed=7)
    res = delta_hedge_short_call(paths, 100, 0.5, 0.02, 0.2)
    assert abs(res["mean"]) < 3 * res["std"] / np.sqrt(6000)


def test_selling_rich_vol_makes_money_and_costs_hurt():
    paths = simulate_gbm(100, 0.02, 0.15, 0.5, 125, 4000, seed=3)  # realised 15%
    rich = delta_hedge_short_call(paths, 100, 0.5, 0.02, 0.22)      # sold at 22%
    assert rich["mean"] > 0
    costly = delta_hedge_short_call(paths, 100, 0.5, 0.02, 0.22, cost_bps=10)
    assert costly["mean"] < rich["mean"]
    assert costly["mean_cost"] > 0
