"""Rule-based detectors for two price-action concepts, and statistical tests of what follows them.

The definitions follow docs/hypotheses.md (written before looking at any result):

Fair value gap (FVG), on three consecutive candles 1, 2, 3
    bullish: high of candle 1 < low of candle 3   -> zone [high1, low3], expected to act as SUPPORT
    bearish: low of candle 1  > high of candle 3  -> zone [high3, low1], expected to act as RESISTANCE
    The pattern is complete when candle 3 closes.

"Respected" is turned into a measurable race. After formation we wait for the FIRST RETEST of the zone, then
see which comes first (on CLOSES, so the two outcomes can never occur on the same bar):
    bounce : price closes at least k x (zone size) away from the zone, in the expected direction
    broken : price closes beyond the far edge of the zone
    respect rate = bounce / (bounce + broken).  For a market with no memory this is about 1/(1+k) = 50% for k=1,
    which is why every result is compared with the same statistic on simulated random-walk bars.

Liquidity sweep
    A candle trades beyond the extreme of the previous `lookback` candles (takes the liquidity), but CLOSES back
    inside the old range, leaving a long wick beyond it (wick >= wick_min of the candle range).
    Expected: price then moves the other way. Measured as a forward move over the next bars, in ATR units.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

FVG_COLUMNS = ["pos", "time", "direction", "zone_low", "zone_high", "size"]


# ----------------------------------------------------------------------------------------------
# Fair value gaps
# ----------------------------------------------------------------------------------------------
def find_fvgs(df: pd.DataFrame, min_size: float = 0.0) -> pd.DataFrame:
    """All FVGs of a bar series. `min_size` (price units) ignores tiny gaps. direction: +1 bullish, -1 bearish."""
    n = len(df)
    if n < 3:
        return pd.DataFrame(columns=FVG_COLUMNS)
    h, l = df["high"].to_numpy(float), df["low"].to_numpy(float)
    h1, l1, h3, l3 = h[:-2], l[:-2], h[2:], l[2:]
    pos = np.arange(2, n)
    bull = (l3 - h1) > min_size
    bear = (l1 - h3) > min_size
    parts = []
    if bull.any():
        parts.append(pd.DataFrame({"pos": pos[bull], "direction": 1, "zone_low": h1[bull], "zone_high": l3[bull]}))
    if bear.any():
        parts.append(pd.DataFrame({"pos": pos[bear], "direction": -1, "zone_low": h3[bear], "zone_high": l1[bear]}))
    if not parts:
        return pd.DataFrame(columns=FVG_COLUMNS)
    out = pd.concat(parts).sort_values("pos").reset_index(drop=True)
    out["size"] = out["zone_high"] - out["zone_low"]
    out["time"] = df.index[out["pos"].to_numpy()]
    return out[FVG_COLUMNS]


def fvg_outcomes(df: pd.DataFrame, fvgs: pd.DataFrame, k_reaction: float = 1.0, max_wait: int = 100, max_resolve: int = 100) -> pd.DataFrame:
    """Classify each FVG: 'untouched' (no retest within max_wait bars), 'bounce', 'broken' or 'unresolved'."""
    close, high, low = (df[c].to_numpy(float) for c in ("close", "high", "low"))
    n = len(df)
    status, bars_to_touch, bars_to_resolve = [], [], []
    for pos0, d, zl, zh, size in zip(fvgs["pos"], fvgs["direction"], fvgs["zone_low"], fvgs["zone_high"], fvgs["size"]):
        start, end = int(pos0) + 1, min(n, int(pos0) + 1 + max_wait)
        touched = (low[start:end] <= zh) if d == 1 else (high[start:end] >= zl)
        if start >= end or not touched.any():
            status.append("untouched"); bars_to_touch.append(np.nan); bars_to_resolve.append(np.nan)
            continue
        j = start + int(touched.argmax())
        c = close[j: min(n, j + max_resolve + 1)]
        if d == 1:
            broken, bounce = c < zl, c >= zh + k_reaction * size
        else:
            broken, bounce = c > zh, c <= zl - k_reaction * size
        hit = np.flatnonzero(broken | bounce)
        bars_to_touch.append(j - int(pos0))
        if hit.size == 0:
            status.append("unresolved"); bars_to_resolve.append(np.nan)
        else:
            status.append("broken" if broken[hit[0]] else "bounce"); bars_to_resolve.append(int(hit[0]))
    out = fvgs.copy()
    out["status"], out["bars_to_touch"], out["bars_to_resolve"] = status, bars_to_touch, bars_to_resolve
    return out


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson confidence interval for a proportion k/n."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (centre - half, centre + half)


def summarize_fvg(outcomes: pd.DataFrame) -> dict:
    s = outcomes["status"]
    bounce, broken = int((s == "bounce").sum()), int((s == "broken").sum())
    n_res = bounce + broken
    lo, hi = wilson_interval(bounce, n_res)
    return {
        "n_fvg": len(outcomes), "n_touched": int((s != "untouched").sum()), "n_resolved": n_res,
        "bounce": bounce, "broken": broken,
        "respect_rate": bounce / n_res if n_res else np.nan, "ci_lo": lo, "ci_hi": hi,
    }


# ----------------------------------------------------------------------------------------------
# Liquidity sweeps
# ----------------------------------------------------------------------------------------------
def find_sweeps(df: pd.DataFrame, lookback: int = 20, wick_min: float = 0.5) -> pd.DataFrame:
    """Sweeps of the previous `lookback` highs (direction -1: reversal down expected) or lows (+1: up expected)."""
    o, h, l, c = (df[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    prior_high = pd.Series(h).shift(1).rolling(lookback).max().to_numpy()
    prior_low = pd.Series(l).shift(1).rolling(lookback).min().to_numpy()
    rng = np.where(h - l > 0, h - l, np.nan)
    upper = (h - np.maximum(o, c)) / rng
    lower = (np.minimum(o, c) - l) / rng
    with np.errstate(invalid="ignore"):
        bear = (h > prior_high) & (c < prior_high) & (upper >= wick_min)
        bull = (l < prior_low) & (c > prior_low) & (lower >= wick_min)
    both = bear & bull  # outside bar sweeping both sides: ambiguous, dropped
    bear, bull = bear & ~both, bull & ~both
    pos = np.flatnonzero(bear | bull)
    direction = np.where(bear[pos], -1, 1)
    level = np.where(bear[pos], prior_high[pos], prior_low[pos])
    wick = np.where(bear[pos], upper[pos], lower[pos])
    return pd.DataFrame({"pos": pos, "time": df.index[pos], "direction": direction, "level": level, "wick_ratio": wick})


def sweep_forward_moves(df: pd.DataFrame, sweeps: pd.DataFrame, horizons=(3, 6, 12), atr_n: int = 14) -> pd.DataFrame:
    """Move after each sweep in the EXPECTED direction (positive = the reversal happened), in ATR units."""
    h, l, c = (df[x].to_numpy(float) for x in ("high", "low", "close"))
    prev_c = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    atr = pd.Series(tr).rolling(atr_n).mean().to_numpy()
    out = sweeps[["pos", "time", "direction"]].copy()
    p = out["pos"].to_numpy()
    for hz in horizons:
        ok = p + hz < len(c)
        move = np.full(len(p), np.nan)
        move[ok] = out["direction"].to_numpy()[ok] * (c[p[ok] + hz] - c[p[ok]]) / atr[p[ok]]
        out[f"move_{hz}"] = move
    return out


def summarize_moves(moves: pd.DataFrame, horizons=(3, 6, 12)) -> pd.DataFrame:
    """Mean forward move (ATR units), hit rate, t-test and sign test against 'no predictive power'."""
    rows = []
    for hz in horizons:
        x = moves[f"move_{hz}"].dropna()
        x = x[np.isfinite(x)]
        n = len(x)
        row = {"horizon_bars": hz, "n": n}
        if n >= 3:
            nz = int((x != 0).sum())
            row.update({
                "mean_atr": x.mean(), "median_atr": x.median(), "hit_rate": float((x > 0).mean()),
                "t_stat": stats.ttest_1samp(x, 0.0).statistic, "p_ttest": stats.ttest_1samp(x, 0.0).pvalue,
                "p_sign": stats.binomtest(int((x > 0).sum()), nz, 0.5).pvalue if nz else np.nan,
            })
        rows.append(row)
    return pd.DataFrame(rows)
