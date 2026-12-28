"""Generate synthetic daily order counts by sales channel.

The series has a weekday pattern, yearly seasonality, slow growth, holiday effects that
differ by holiday (some close the site, some are normal days), a mid-series drop in one
channel and a few one-day batch spikes, so the forecaster has realistic patterns to handle.
No real data is used.

Usage: python scripts/generate_synthetic_data.py [--start 2023-01-01] [--end 2026-11-17] [--seed 11]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

OUT = Path(__file__).resolve().parents[1] / "data" / "daily_orders.csv"

# Weekday multipliers, Monday first. Weekends are light.
DOW = [1.25, 1.10, 1.05, 1.00, 0.95, 0.25, 0.15]
# How much each holiday moves volume. Unlisted holidays run at 0.3x.
HOLIDAY_EFFECT = {
    "Columbus Day": 1.0,
    "Veterans Day": 1.0,
    "Birthday of Martin Luther King, Jr.": 0.95,
    "Washington's Birthday": 0.9,
}
CHANNEL_SHARE = {"ch_subscription": 0.38, "ch_refill": 0.30, "ch_direct": 0.17, "ch_partner": 0.10, "ch_other": 0.05}


def generate(start: str, end: str, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, end, freq="D")
    n = len(days)
    t = np.arange(n)

    level = 900 * (1 + 0.12 * t / 365)  # slow growth
    season = 1 + 0.08 * np.sin(2 * np.pi * (days.dayofyear.to_numpy() - 30) / 365.25)
    dow = np.array([DOW[d] for d in days.dayofweek])
    hol = USFederalHolidayCalendar().holidays(start=start, end=end, return_name=True)
    hol_mult = np.ones(n)
    for d, name in hol.items():
        i = days.get_loc(d)
        hol_mult[i] = HOLIDAY_EFFECT.get(name, 0.3)
        nxt = i + 1
        while nxt < n and days[nxt].dayofweek >= 5:
            nxt += 1
        if nxt < n and HOLIDAY_EFFECT.get(name, 0.3) < 0.5:
            hol_mult[nxt] = 1.35  # catch-up the next business day

    expected = np.asarray(level * season * dow * hol_mult, dtype=float)
    channel_mult = {c: np.ones(n) for c in CHANNEL_SHARE}

    # One channel loses about half its volume from a date onward (a level shift)
    shift_at = int(n * 0.85)
    channel_mult["ch_subscription"][shift_at:] = 0.55

    out = {"order_day": days}
    total = np.zeros(n, dtype=int)
    for c, share in CHANNEL_SHARE.items():
        lam = np.clip(expected * share * channel_mult[c] * rng.lognormal(0, 0.06, n), 0, None)
        counts = rng.poisson(lam)
        out[c] = counts
        total += counts

    # A few one-day batch spikes in the direct channel
    for i in rng.choice(np.where(days.dayofweek < 5)[0][60:], size=4, replace=False):
        bump = int(rng.integers(500, 900))
        out["ch_direct"][i] += bump
        total[i] += bump

    out["orders"] = total
    cols = ["order_day", "orders", *CHANNEL_SHARE]
    return pd.DataFrame(out)[cols]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default="2026-11-17")
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    df = generate(args.start, args.end, args.seed)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Wrote {len(df):,} days ({df.order_day.min().date()} to {df.order_day.max().date()}) to {OUT}")


if __name__ == "__main__":
    main()
