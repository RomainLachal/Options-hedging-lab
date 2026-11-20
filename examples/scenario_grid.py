"""75-scenario grid: 5 strikes x 5 maturities x 3 realised-vol assumptions.

For each scenario: price the call with BS, compute Greeks, recover the implied vol
from the BS price (sanity check of the inverter), then run a daily delta-hedge of a
short call sold at 20% vol under the given realised vol.

    python examples/scenario_grid.py   ->  results/scenario_grid.csv
"""
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from volab import bs_price, delta_hedge_short_call, greeks, implied_vol, simulate_gbm

S0, R, SIGMA_SOLD = 100.0, 0.03, 0.20
STRIKES = [90, 95, 100, 105, 110]
MATURITIES = [1 / 12, 3 / 12, 6 / 12, 9 / 12, 1.0]
REALISED = [0.15, 0.20, 0.25]
N_PATHS = 5_000

rows = []
for K, T, real in itertools.product(STRIKES, MATURITIES, REALISED):
    n_steps = max(int(round(252 * T)), 1)  # daily rebalancing
    g = greeks(S0, K, T, R, SIGMA_SOLD)
    iv = implied_vol(float(bs_price(S0, K, T, R, SIGMA_SOLD)), S0, K, T, R)
    paths = simulate_gbm(S0, R, real, T, n_steps, N_PATHS, seed=hash((K, round(T, 4), real)) % 2**32)
    res = delta_hedge_short_call(paths, K, T, R, SIGMA_SOLD)
    rows.append({
        "strike": K, "maturity_y": round(T, 4), "realised_vol": real,
        "bs_price": float(g["price"]), "delta": float(g["delta"]), "gamma": float(g["gamma"]),
        "vega": float(g["vega"]), "iv_check": iv,
        "hedge_mean_pnl": res["mean"], "hedge_std_pnl": res["std"],
    })

df = pd.DataFrame(rows)
out = Path(__file__).resolve().parent.parent / "results"
out.mkdir(exist_ok=True)
df.to_csv(out / "scenario_grid.csv", index=False)
print(f"{len(df)} scenarios written to {out / 'scenario_grid.csv'}")
print(df.groupby("realised_vol")[["hedge_mean_pnl", "hedge_std_pnl"]].mean().round(3))
print("max |IV roundtrip error|:", float((df["iv_check"] - SIGMA_SOLD).abs().max()))
