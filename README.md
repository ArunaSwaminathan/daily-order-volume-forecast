# Daily order-volume forecast

Forecasts tomorrow through the same weekday next week (1 to 8 days ahead). Each day gets a **calibrated P10–P90 range** so operations can staff to demand. It also flags days likely to be outliers, using rules a supervisor can read.

The whole project runs locally on synthetic data: one command generates the data, and one more command produces the forecast.

## The decision it supports

> Each morning, the operations lead sets staffing for the coming week. Staffing to **P90** avoids being short when volume runs high, and P50 shows what an average day costs. A flagged day (a holiday, or a recent shift in volume) gets a second look before the schedule is final.

That makes the **band** the product, not the point forecast. Models are chosen by how well their calibrated range covers what actually happened, not by P50 error alone.

## How it works

For each horizon *h* from 1 to 8:

1. **Leakage-safe features.** Every lag is at least *h* days old. Same-weekday lags use the most recent weekday known at forecast time (`same_dow_lag`). Calendar features (weekday, holidays, month start and end) are known in advance.
2. **A level-corrected baseline.** The baseline is the median of the last four same weekdays. It's adjusted by half of any recent level shift, which is measured on weekday-normalized medians so one-off spikes don't move it.
3. **Two challengers.**
   - **LightGBM quantile models** (P10, P50 and P90) predict the ratio to the baseline. They use channel-mix, deviation and volatility features, and weight recent data more (90-day half-life).
   - **The baseline**, with a P10–P90 band taken from its own errors on normal weekdays over the last 13 weeks.
4. **Per-holiday multipliers** learned from earlier years. Some holidays nearly close the site and others are normal days, so one pooled holiday effect would be badly wrong.
5. **Weekly rolling-origin backtest** over 26 weeks at the true horizon, retraining at every cutoff.
6. **Calibration.** Each side of the band is stretched until about 10% of days fall above P90 and about 10% fall below P10. For each test week, only the errors known at forecast time are used.
7. **Model choice by interval score.** The score is band width plus a penalty for every order outside the band. The lower-scoring model wins for that horizon.
8. **Guardrails.** An implausible model output (outside 0.5–2× the baseline on a normal day) falls back to the baseline ± 20%, and the run flags it with `used_fallback`.

### Outlier risk: rules, not a classifier

An outlier is a day more than 20% away from its same-weekday baseline. Outliers are rare and driven by events, so a classifier for them is close to noise. Two explainable rules set the risk tier instead:

| Rule | Fires when |
| --- | --- |
| `calendar` | A holiday, or the day after one, that historically moves volume more than 20%, or a holiday the history hasn't seen yet |
| `level` | Recent weekday-normalized volume has shifted more than 15% from the baseline window |

One rule makes a day **ELEVATED**. Both rules make it **HIGH**. Each flag says whether it expects a **DIP** or a **SPIKE**. A volatility signal is computed too, but it doesn't count toward the tier because it didn't catch outliers in backtests.

## Run it

```bash
pip install -e ".[dev]"                     # or: uv sync --extra dev

python scripts/generate_synthetic_data.py   # writes data/daily_orders.csv
pytest                                      # leakage rule, calibration, scoring
python -m volume_forecast.forecast          # forecasts the 8 days after the latest data
python -m volume_forecast.forecast --as-of 2026-11-18
```

A full run takes a few minutes, because each horizon runs its own 26-week backtest with three quantile models per cutoff. Example output:

```
prediction_date day  horizon_days          model  p10  p50  p90_staff_to outlier_tier
     2026-11-18 Wed             1 Baseline model  975 1043          1087       NORMAL
     2026-11-21 Sat             4 Baseline model  243  260           271       NORMAL
     2026-11-23 Mon             6 Baseline model 1192 1261          1314       NORMAL
     2026-11-25 Wed             8 Baseline model  977 1045          1074       NORMAL
```

## Outputs

Each run appends one row per horizon to `artifacts/forecasts.duckdb` → `predicted_volume`. The table has an explicit schema: site, target date, P10/P50/P90, outlier tier, direction, rules fired, model used, fallback flag, horizon, data as-of date and a UTC run timestamp. Because rows are appended, the forecast history can later be scored against actual volume.

## Project layout

```
src/volume_forecast/config.py     channels, horizons, schema, paths
src/volume_forecast/forecast.py   features, models, backtest, calibration, forecast
scripts/                          synthetic data generator
tests/                            leakage rule, calibration, interval score
```

## Taking it to production

- Replace the CSV read with one warehouse query (Snowflake, Databricks or BigQuery) that returns daily totals and channel counts.
- Schedule it daily before the operations shift with GitHub Actions, Airflow or a warehouse task. Use short-lived cloud credentials, such as OIDC, instead of stored keys.
- Write the forecasts to a governed table and point the staffing dashboard at a view over the latest run.
- Run it alongside the existing process, compare forecasts for the same `data_as_of`, and cut over only after sign-off.

## Data

`scripts/generate_synthetic_data.py` creates about four years of fictional daily orders across five channels. The data has a weekday pattern, seasonality, growth, holiday effects that differ by holiday, a mid-series drop in one channel and a few one-day batch spikes. No real data is included.
