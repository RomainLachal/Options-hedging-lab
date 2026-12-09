"""Study 1b: how much does EURUSD move after CPI and NFP releases, compared with ordinary days at 08:30?

    python examples/fx_event_study.py data/raw/EURUSD_*.csv

Needs the calendar: python examples/fetch_calendar.py (history) - the upcoming dates ship with the repo.
Output: results/fx_event_moves.csv and figures/fx_event_moves.png
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # allow running without installing

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from volab.econ_calendar import load_events
from volab.events import event_study
from volab.fx_data import load_fx_csv, to_ny_naive

ROOT = Path(__file__).resolve().parent.parent
HORIZONS = (5, 15, 60, 240)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--events", default=None, help="alternative calendar CSV (event,date,time_ny)")
    args = ap.parse_args()

    minute = to_ny_naive(load_fx_csv(args.files))
    events = load_events(paths=args.events)
    events = events[(events["time_ny"] >= minute.index[0]) & (events["time_ny"] <= minute.index[-1])]
    print(f"{len(minute):,} bars; {events.groupby('event').size().to_dict()} releases inside the data range")

    res = event_study(minute, events, horizons=HORIZONS)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    res.round(4).to_csv(out / "fx_event_moves.csv", index=False)
    cols = ["event", "horizon_min", "n_events", "mean_abs_event", "mean_abs_control", "ratio", "ratio_ci_lo", "ratio_ci_hi", "p_mannwhitney"]
    print("\nAbsolute move in pips after 08:30, release days vs ordinary days (ratio of means, bootstrap 95% CI)")
    print(res[cols].round(3).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, (kind, g) in zip(axes, res.groupby("event")):
        x = np.arange(len(g))
        ax.bar(x - 0.2, g["mean_abs_event"], 0.4, label="release day")
        ax.bar(x + 0.2, g["mean_abs_control"], 0.4, label="ordinary day", color="grey")
        ax.set_xticks(x, [f"{h} min" for h in g["horizon_min"]])
        ax.set_title(f"{kind}: mean |move| after 08:30 (pips)")
    axes[0].legend()
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "fx_event_moves.png", dpi=150)


if __name__ == "__main__":
    main()
