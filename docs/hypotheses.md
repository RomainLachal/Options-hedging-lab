# Hypotheses (written before running any study on real data)

The definitions below come from discretionary price-action trading experience and were turned into
mechanical rules (`volab/patterns.py`). The point of this document is to fix the questions, the
definitions and the parameters **before** looking at results, so that the studies cannot be tuned until
they "work". Results are reported whatever they are, including "no detectable effect".

## Definitions

**Fair value gap (FVG)** on three consecutive candles 1, 2, 3.
- Bullish: the high of candle 1 is below the low of candle 3. Zone = [high 1, low 3]. Expected to act as support.
- Bearish: the low of candle 1 is above the high of candle 3. Zone = [high 3, low 1]. Expected to act as resistance.
- Gaps smaller than 1 pip are ignored.

**FVG "respected"** (measurable version): after formation, wait up to 100 bars for the first retest of the zone,
then see which comes first, using closes only:
- *bounce*: price closes at least `k x gap size` away from the zone in the expected direction (k = 1);
- *broken*: price closes beyond the far edge of the zone.
Respect rate = bounce / (bounce + broken). Untouched and unresolved gaps are counted separately, not dropped silently.

**Liquidity sweep**: a candle trades beyond the extreme of the previous 20 candles but closes back inside the old
range, with a wick beyond the old extreme of at least 50% of the candle range. Expected: price then reverses.
Measured as the move over the next 3, 6 and 12 bars in the expected direction, divided by the 14-bar ATR.

**Timeframes**: M15, M30, H1, H4, D1, W1, MN, anchored at 17:00 New York (FX rollover).

## Hypotheses

| # | Hypothesis | Measured by | Null |
|---|---|---|---|
| H1 | FVGs are respected more often on higher timeframes than on lower ones | respect rate by timeframe, 95% CI | rates indistinguishable from the random-walk baseline (about 50%), no trend across timeframes |
| H2 | After a liquidity sweep, price moves the other way | mean forward move in ATR units, t-test and sign test | mean = 0, hit rate = 50% |
| H3 | EURUSD moves more after CPI and NFP releases (08:30 New York) than at 08:30 on ordinary days | ratio of mean absolute moves, bootstrap CI, Mann-Whitney | ratio = 1 |
| H4 (exploratory) | Sweeps behave differently within 4 hours after a release | same as H2, split by sample | no prediction on the direction of the difference |

H3 is almost certainly true and serves as a check that the data pipeline (time zones, calendar) is correct.

## Rules fixed in advance

- Parameters above are fixed (lookback 20, wick 0.5, k = 1, minimum gap 1 pip, horizons 3/6/12 bars). They are not
  tuned on the results.
- Every real-data statistic is shown next to the same statistic on simulated random-walk bars of the same length and volatility.
- Sample sizes are always reported. Monthly and weekly samples are small and are interpreted accordingly.
- Several hypotheses and many horizons are tested: isolated p-values near 0.05 are not evidence.
- Overlapping signals are not independent, so p-values are optimistic.

## Not covered yet

- **SMT divergence** (one instrument makes a new extreme, a correlated one does not): needs a second instrument (GBPUSD, DXY).
- **Order blocks**: too subjective to codify without arbitrary choices; to be defined separately if wanted.
- **Multi-timeframe workflow** (H4 for direction, M30/H1 for execution): a trading rule to backtest, not a statistic. Planned as a
  separate backtest with explicit costs.
