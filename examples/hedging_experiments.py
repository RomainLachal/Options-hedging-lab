"""Three experiments on discrete delta hedging. Run from the repo root:

    python examples/hedging_experiments.py

Saves figures to ./figures and prints a summary table.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # allow running without installing

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from volab import delta_hedge_short_call, simulate_gbm

S0, K, T, R = 100.0, 100.0, 0.5, 0.03
N_PATHS = 20_000
OUT = Path(__file__).resolve().parent.parent / "figures"
OUT.mkdir(exist_ok=True)

# 1) Hedging error vs rebalancing frequency (realised vol == implied vol)
freqs = [5, 10, 21, 63, 126, 252, 504]
rows = []
for n in freqs:
    paths = simulate_gbm(S0, 0.05, 0.20, T, n, N_PATHS, seed=1)
    res = delta_hedge_short_call(paths, K, T, R, sigma_hedge=0.20)
    rows.append({"rebalances": n, "mean_pnl": res["mean"], "std_pnl": res["std"]})
df1 = pd.DataFrame(rows)
df1["std_x_sqrt_n"] = df1["std_pnl"] * np.sqrt(df1["rebalances"])  # ~ constant if std ~ 1/sqrt(n)
print("\n[1] Hedge error vs frequency (realised = implied = 20%)")
print(df1.round(4).to_string(index=False))

fig, ax = plt.subplots(figsize=(6, 4))
ax.loglog(df1["rebalances"], df1["std_pnl"], "o-", label="simulated std of P&L")
ref = df1["std_pnl"].iloc[0] * np.sqrt(df1["rebalances"].iloc[0] / df1["rebalances"])
ax.loglog(df1["rebalances"], ref, "--", label=r"$\propto 1/\sqrt{n}$")
ax.set_xlabel("number of rebalances")
ax.set_ylabel("std of hedging P&L")
ax.legend()
ax.set_title("Discrete hedging error")
fig.tight_layout()
fig.savefig(OUT / "hedge_error_vs_frequency.png", dpi=150)
plt.close(fig)

# 2) Realised vol vs the vol you sold at: P&L of a delta-hedged short call
sold_at = 0.22
rows = []
for real in [0.12, 0.17, 0.22, 0.27, 0.32]:
    paths = simulate_gbm(S0, 0.03, real, T, 252, N_PATHS, seed=2)
    res = delta_hedge_short_call(paths, K, T, R, sigma_hedge=sold_at)
    rows.append({"realised_vol": real, "mean_pnl": res["mean"], "std_pnl": res["std"]})
df2 = pd.DataFrame(rows)
print(f"\n[2] Short call sold at {sold_at:.0%} implied vol, daily hedging")
print(df2.round(4).to_string(index=False))

fig, ax = plt.subplots(figsize=(6, 4))
ax.errorbar(df2["realised_vol"] * 100, df2["mean_pnl"], yerr=df2["std_pnl"] / np.sqrt(N_PATHS) * 1.96, fmt="o-")
ax.axhline(0, color="grey", lw=0.8)
ax.axvline(sold_at * 100, color="grey", ls=":", lw=0.8)
ax.set_xlabel("realised vol (%)")
ax.set_ylabel("mean P&L (95% CI)")
ax.set_title(f"Short vol: sold at {sold_at:.0%}")
fig.tight_layout()
fig.savefig(OUT / "pnl_vs_realised_vol.png", dpi=150)
plt.close(fig)

# 3) Transaction costs: hedge error falls with frequency, costs rise
rows = []
for n in [5, 21, 63, 126, 252, 504]:
    paths = simulate_gbm(S0, 0.03, 0.20, T, n, N_PATHS, seed=3)
    res = delta_hedge_short_call(paths, K, T, R, sigma_hedge=0.20, cost_bps=5)
    rows.append({"rebalances": n, "mean_pnl": res["mean"], "std_pnl": res["std"], "mean_cost": res["mean_cost"]})
df3 = pd.DataFrame(rows)
print("\n[3] Same hedge with 5 bps proportional costs")
print(df3.round(4).to_string(index=False))

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(df3["rebalances"], df3["std_pnl"], "o-", label="std of P&L")
ax.plot(df3["rebalances"], df3["mean_cost"], "s-", label="mean transaction costs")
ax.set_xscale("log")
ax.set_xlabel("number of rebalances")
ax.legend()
ax.set_title("Risk vs cost trade-off (5 bps)")
fig.tight_layout()
fig.savefig(OUT / "risk_vs_cost.png", dpi=150)
plt.close(fig)

print(f"\nFigures saved to {OUT}")
