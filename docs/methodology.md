# Methodology

## 1. Black-Scholes, Greeks, implied volatility
- European Black-Scholes-Merton with continuous dividend yield. Analytical Greeks, checked against finite differences.
- Implied vol: Newton-Raphson safeguarded by a bisection bracket, Brent as a fallback. Prices outside the no-arbitrage
  bounds return `nan`. Convergence is relative to the option price, because deep out-of-the-money prices are tiny.

## 2. Delta-hedging simulation
- Short one call at its Black-Scholes price (vol sold), hedged discretely with Black-Scholes delta along GBM paths. Cash earns the
  risk-free rate; proportional transaction costs in bps of traded notional.
- Reported: distribution of the final hedging P&L. Tests check that the error shrinks with the number of rebalances and that the
  mean is about zero when realised vol equals the vol sold.

## 3. Implied-volatility smile from a real option chain (`volab/smile.py`)
1. Price per option: mid of bid/ask when the quote is usable, otherwise the last trade.
2. Drop prices below 0.10 (one tick moves the implied vol by many points) and quotes whose spread exceeds 50% of the mid.
3. Forward from put-call parity near the money (median over 5 strikes); the dividend yield is set so that spot x exp((r - q) T) = forward.
4. Keep out-of-the-money options only (puts below the forward, calls above).
5. Invert Black-Scholes. Remove isolated outliers (more than 5 vol points from the median of the 7 neighbouring strikes).
6. Summarise each expiry at fixed log-moneyness (ATM, -10%, +5%) so that expiries are comparable, with the one-standard-deviation
   move implied by the ATM vol, ATM vol x sqrt(T).

Limits: listed ETF options are American-style (small effect for out-of-the-money options); the risk-free rate is an input (4% by default);
Yahoo quotes are delayed and noisy; skew at a fixed log-moneyness is partly mechanical across maturities (-10% is a 2-sigma move at 7 days
and a 0.7-sigma move at 112 days).

## 4. Event study (`volab/events.py`)
- Calendar: official BLS schedule for upcoming dates, FRED release dates for history. All releases at 08:30 New York.
- Time zones: all data converted to naive New York wall-clock time. The daylight-saving shift between New York and UTC is handled by the tz
  database and covered by tests.
- Reference price: close of the last bar before 08:30. End price: close of the bar ending h minutes later (h = 5, 15, 60, 240).
  Stale prices (older than 5 minutes) are missing, never carried forward.
- Control sample: the same clock time on weekdays without CPI/NFP release.
- Statistic: absolute move in pips. Ratio of means with a bootstrap 95% CI and a one-sided Mann-Whitney test.
- Tests inject a known shock into simulated data and check that the study finds it, and finds nothing when nothing is injected.

## 5. Pattern studies (`volab/patterns.py`)
See `docs/hypotheses.md` for definitions. The null baseline is a random walk on the FX weekly schedule with the same number of
1-minute bars and the same per-minute volatility as the real data; the same pipeline is run on both.

## 6. Data
- QQQ option chains: Yahoo Finance via yfinance, snapshots saved to `data/` (not published: vendor terms).
- EURUSD: 1-minute data exported from Dukascopy (GMT), kept in `data/raw/` (not published).
- Calendar: BLS schedule and FRED release dates (public).
