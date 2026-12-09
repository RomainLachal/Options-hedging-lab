# volab: option pricing, volatility smile and event-driven market studies

A tested Python library and a set of reproducible studies on option pricing, implied volatility,
delta-hedging and the behaviour of prices around US macro releases (CPI, NFP).

Principles: code that is small and tested, results next to a null baseline, assumptions and limits written down
(`docs/`), hypotheses fixed before looking at results (`docs/hypotheses.md`).

## Status

| Area | Status |
|---|---|
| Black-Scholes pricing, Greeks, implied-vol solver | Done, tested |
| Discrete delta-hedging simulator (costs included) | Done, tested, results below |
| 75-scenario grid (strikes x maturities x realised vol) | Done, `results/scenario_grid.csv` |
| Implied-vol smile on a QQQ option chain | Done, tested; in-session snapshot below, daily snapshots around NFP / CPI in progress |
| CPI / NFP calendar and time-zone handling | Done, tested |
| Event study (EURUSD around 08:30 releases) and fair-value-gap / liquidity-sweep studies | Code done and tested on simulated data; **real-data results to be added** |

## Results so far

### Discrete delta hedging
- With realised vol equal to the vol sold, the mean hedge P&L is about zero and its standard deviation shrinks like 1/sqrt(n) in the number of rebalances.
- A call sold at 22% implied vol and hedged daily earns money when realised vol is lower and loses when it is higher, roughly linearly in the vol gap.
- With 5 bps proportional costs, hedging more often lowers the P&L standard deviation but raises costs: there is a cost-minimising frequency.

![hedge error](figures/hedge_error_vs_frequency.png)
![pnl vs realised vol](figures/pnl_vs_realised_vol.png)
![risk vs cost](figures/risk_vs_cost.png)

### QQQ implied-vol smile (snapshot 2026-11-30, 12:38 New York, during the session; spot 658.24; 1,866 options, 97% with a live bid/ask)

| Expiry | Days | Options kept | ATM vol | Vol at -10% | Skew (pts) | 1-sigma move |
|---|---|---|---|---|---|---|
| 2026-12-07 | 7 | 116 | 27.4% | 41.0% | 13.6 | 3.8% |
| 2026-12-10 | 10 | 30 | 29.5% | 41.8% | 12.2 | 4.9% |
| 2026-12-18 | 18 | 230 | 28.6% | 38.5% | 9.9 | 6.4% |
| 2027-01-08 | 39 | 96 | 26.5% | 33.4% | 6.9 | 8.7% |
| 2027-01-29 | 60 | 191 | 26.0% | 31.8% | 5.8 | 10.6% |
| 2027-03-19 | 109 | 142 | 25.7% | 29.9% | 4.2 | 14.1% |

Puts below the forward are priced at a clearly higher vol than at-the-money options (negative skew), and the skew is steeper for short
expiries. The 10-day expiry, which contains the 10 December CPI release, trades at a higher ATM vol than the 7-day one: a possible
event premium, to be confirmed with the daily snapshots taken around the NFP (4 December) and CPI (10 December) releases. A first snapshot taken three
days earlier (after the close, spot 650.99) showed the same skew profile (13.0 points at 7 days) with a higher level of vol (front ATM about 33% against 27% now).
Caveats: risk-free rate assumed at 4%, American-style options priced with a European model, the 10-day expiry rests on only 30 options,
and for it no vol is available on the call side (+5%). See `docs/methodology.md`.

![QQQ smile](figures/smile_QQQ.png)

## Repository layout

```
volab/                    library
  bs.py  iv.py  hedging.py  smile.py          pricing, implied vol, hedging, smile
  econ_calendar.py  fx_data.py                CPI/NFP dates, FX data and time zones
  events.py  patterns.py                      event study, FVG and liquidity-sweep detectors
examples/                 scripts that produce the results
tests/                    unit tests (pricing, smile, time zones, detectors, event study)
docs/                     methodology.md, hypotheses.md
figures/  results/        published outputs
data/                     raw data, NOT published (vendor terms)
```

## Run it

```bash
pip install numpy scipy pandas matplotlib pytest yfinance
python -m pytest

# options
python examples/hedging_experiments.py
python examples/scenario_grid.py
python examples/download_chain.py            # QQQ chain snapshot -> data/ (best during market hours)
python examples/plot_smile.py                # smile + summary table

# event and pattern studies (EURUSD 1-minute files from Dukascopy, GMT)
export FRED_API_KEY=...                      # free key, for the calendar history
python examples/fetch_calendar.py --since 2015-01-01
python examples/fx_event_study.py data/raw/EURUSD_*.csv
python examples/fx_pattern_study.py data/raw/EURUSD_*.csv
python examples/daily_event_study.py
```

## Limits

- The hedging simulator assumes constant-volatility GBM: no jumps, no smile, one flat vol.
- Option data come from a free delayed source; they are good enough to see the shape of the smile, not to trade on.
- The pattern studies test mechanical versions of discretionary concepts. A negative result does not say the discretionary version has no value, only that this definition shows no detectable effect.

This is research code, not investment advice.
