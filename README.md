# volab: Black-Scholes, implied volatility and delta-hedging lab

A small, tested Python library and set of experiments on option pricing and hedging.
Everything is vectorised with numpy/scipy and covered by unit tests.

## What's inside

| Module | Content |
|---|---|
| `volab/bs.py` | Black-Scholes-Merton price (continuous dividend yield) and analytical Greeks: delta, gamma, vega, theta, rho |
| `volab/iv.py` | Implied volatility inversion: Newton-Raphson safeguarded by a bisection bracket, Brent fallback, no-arbitrage bound checks, option-chain helper |
| `volab/hedging.py` | GBM path simulator and a discrete delta-hedging engine for a short call (cash account, interest, proportional transaction costs) |
| `examples/hedging_experiments.py` | Three experiments with figures (below) |
| `examples/scenario_grid.py` | 75-scenario grid: 5 strikes x 5 maturities x 3 realised-vol assumptions -> `results/scenario_grid.csv` |
| `tests/` | Put-call parity, textbook value, Greeks vs finite differences, IV round-trips, hedging properties |

## Run it

```bash
pip install numpy scipy pandas matplotlib pytest
python -m pytest
python examples/hedging_experiments.py
python examples/scenario_grid.py
```

## Results

**1. Discrete hedging error.** With realised vol equal to the vol sold at, the mean hedge P&L is about zero and its
standard deviation shrinks like 1/sqrt(n) in the number of rebalances (std x sqrt(n) stays roughly constant, 4.6 to 5.0
across 5 to 504 rebalances on a 6-month ATM call).

**2. Realised vs implied vol.** A call sold at 22% vol and delta-hedged daily earns money when realised vol is lower
and loses when it is higher, roughly linearly in the vol gap (about +2.8 at 12% realised, about -2.8 at 32%, per 100 notional of spot).
This is the gamma/theta P&L of a hedged option.

**3. Risk vs cost.** With 5 bps proportional costs, hedging more often lowers the P&L standard deviation but increases
expected costs roughly 6x between 5 and 504 rebalances, so there is a cost-minimising frequency.

![hedge error](figures/hedge_error_vs_frequency.png)
![pnl vs realised vol](figures/pnl_vs_realised_vol.png)
![risk vs cost](figures/risk_vs_cost.png)

## Assumptions and limits

- Constant volatility GBM, no jumps, no stochastic vol: realised paths do not exhibit a smile.
- Hedging uses a single flat vol (the vol sold at), not a surface.
- Costs are proportional to traded notional; no bid-ask or market impact model.

## Roadmap

- Implied vol smile / surface from a real option chain
- Heston and jump-diffusion paths
- Gamma / vega P&L attribution
