"""Daily order-volume forecast, 1 to 8 days ahead, with a calibrated P10-P90 staffing range.

For each horizon the job builds leakage-safe features, backtests two challengers on a weekly
rolling origin, calibrates each one's P10-P90 band to its target coverage, picks the model with
the better interval score, and forecasts the target day. Explainable rules flag days at risk of
being outliers.

Usage:
    python -m volume_forecast.forecast [--as-of 2026-11-18] [--source data/daily_orders.csv]
"""

from __future__ import annotations

import argparse
from datetime import date

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from volume_forecast import config

QS = {"p10": 0.1, "p50": 0.5, "p90": 0.9}
LGBM_PARAMS = dict(
    n_estimators=400,
    learning_rate=0.03,
    num_leaves=15,
    min_child_samples=10,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    random_state=42,
    verbose=-1,
)
N_WEEKS = 26  # backtest length
RESID_WEEKS = 13  # error window for the baseline's band
OUTLIER_THR = 0.20  # outlier: > 20% away from the same-weekday baseline
LEVEL_THR = 0.15  # level-shift rule threshold
# Rules that count toward the risk tier. Volatility is reported but not counted,
# because in backtests it did not catch outliers.
TIER_RULES = ["flag_calendar", "flag_level"]
CALENDAR_DROP = {"year", "doy", "woy", "dom", "month"}
MODEL_NAMES = {"base": "Baseline model", "lgbm": "LightGBM"}


def same_dow_lag(h: int) -> int:
    """Most recent same-weekday lag that is known when forecasting h days ahead."""
    return 7 * -(-h // 7)


def fit_side(d: pd.DataFrame, side: str, miss_target: float = 0.10) -> float:
    """Smallest stretch of one side of the band that leaves at most ``miss_target`` of days outside."""
    for k in np.arange(1, 6.01, 0.05):
        miss = (
            (d.orders > d.p50 + k * (d.p90 - d.p50))
            if side == "hi"
            else (d.orders < d.p50 - k * (d.p50 - d.p10))
        )
        if miss.mean() <= miss_target:
            return float(k)
    return 6.0


def interval_score(r: pd.DataFrame, alpha: float = 0.2) -> float:
    """Band width plus a penalty for every order outside it, as a share of actual (lower is better)."""
    s = (r.hi_r - r.lo_r) + 2 / alpha * (
        (r.lo_r - r.orders).clip(lower=0) + (r.orders - r.hi_r).clip(lower=0)
    )
    return float((s / r.orders.where(r.orders > 0)).mean())


def forecast(daily: pd.DataFrame, as_of_date: str) -> pd.DataFrame:
    """Forecast each horizon in ``config.HORIZONS`` from daily orders before ``as_of_date``.

    ``daily`` has columns ``order_day``, ``orders`` and one column per channel in ``config.CHANNELS``.
    """
    channels = config.CHANNELS
    horizons = list(config.HORIZONS)

    raw = daily[["order_day", "orders"]].copy()
    raw["order_day"] = pd.to_datetime(raw["order_day"])
    raw = raw[raw["order_day"] < pd.Timestamp(as_of_date)]

    last_day = pd.Timestamp(as_of_date) - pd.Timedelta(days=1)
    data_max = raw["order_day"].max()
    if data_max < last_day - pd.Timedelta(days=2):
        raise ValueError(
            f"Source data looks stale: latest order_day is {data_max.date()}, expected about {last_day.date()}"
        )

    # Continuous daily index (missing days = 0 orders), extended to the furthest target
    idx = pd.date_range(raw["order_day"].min(), last_day + pd.Timedelta(days=max(horizons)), freq="D")
    ts = raw.set_index("order_day")["orders"].reindex(idx)
    ts.loc[:last_day] = ts.loc[:last_day].fillna(0)

    base = pd.DataFrame({"orders": ts})
    base.index.name = "order_day"

    # Calendar features are known in advance, so every horizon shares them
    cal = USFederalHolidayCalendar()
    us_hol = set(cal.holidays(start=idx.min(), end=idx.max()))
    base["dow"] = base.index.dayofweek
    base["month"] = base.index.month
    base["dom"] = base.index.day
    base["doy"] = base.index.dayofyear
    base["woy"] = base.index.isocalendar().week.astype(int).values
    base["year"] = base.index.year
    for name, period, col in [("dow", 7, "dow"), ("doy", 365.25, "doy"), ("dom", 31, "dom")]:
        base[f"{name}_sin"] = np.sin(2 * np.pi * base[col] / period)
        base[f"{name}_cos"] = np.cos(2 * np.pi * base[col] / period)
    base["is_holiday"] = base.index.isin(us_hol).astype(int)
    base["month_start"] = (base["dom"] <= 3).astype(int)
    base["month_end"] = (base.index.days_in_month - base["dom"] < 3).astype(int)
    bd = base.index.dayofweek < 5
    prev_bd_hol = pd.Series(base["is_holiday"].where(bd), index=base.index).ffill().shift(1)
    base["day_after_holiday"] = (bd & (prev_bd_hol == 1) & (base["is_holiday"] == 0)).astype(int)

    # Which holiday each day belongs to (not a model input): used for per-holiday multipliers
    hol_names = cal.holidays(start=idx.min(), end=idx.max(), return_name=True)
    cal_event = pd.Series(index=base.index, dtype=object)
    for d, name in hol_names.items():
        cal_event[d] = name
        nxt = d + pd.offsets.BDay(1)
        while nxt in hol_names.index:
            nxt += pd.offsets.BDay(1)
        if nxt in cal_event.index:
            cal_event[nxt] = f"after {name}"

    def add_lag_features(frame, h):
        """Lag features for forecasting h days ahead (all at least h days old, so no leakage)."""
        df, s, sd = frame.copy(), frame["orders"], same_dow_lag(h)
        df["lag_recent"] = s.shift(h)
        df["lag_dow1"] = s.shift(sd)
        df["lag_dow2"] = s.shift(sd + 7)
        df["lag_dow3"] = s.shift(sd + 14)
        df["same_dow_median_4"] = pd.concat([s.shift(sd + k) for k in (0, 7, 14, 21)], axis=1).median(axis=1)
        df["roll7_mean"] = s.shift(h).rolling(7).mean()
        df["roll28_mean"] = s.shift(h).rolling(28).mean()
        df["roll91_mean"] = s.shift(h).rolling(91).mean()
        df["trend_ratio"] = df["roll28_mean"] / df["roll91_mean"]
        return df

    # Short horizons lean on yesterday, so warn if yesterday looks partially loaded
    y_orders = base.loc[last_day, "orders"]
    y_base = add_lag_features(base, 1).loc[last_day, "same_dow_median_4"]
    if last_day.dayofweek < 5 and y_base > 0 and y_orders < 0.5 * y_base:
        print(
            f"WARNING: yesterday ({last_day.date()}) has {y_orders:.0f} orders vs ~{y_base:.0f} typical; "
            "data may be partially loaded"
        )

    mix = daily.copy()
    mix["order_day"] = pd.to_datetime(mix["order_day"])
    mix = mix.set_index("order_day")[channels].reindex(idx)
    mix.loc[:last_day] = mix.loc[:last_day].fillna(0)

    def add_mix_features(frame, h):
        """Channel-mix, deviation and level-shift features (all lagged at least h days)."""
        df, s, sd = frame.copy(), frame["orders"], same_dow_lag(h)
        for c in channels:
            df[f"{c}_lag"] = mix[c].shift(h)
            df[f"{c}_roll7"] = mix[c].shift(h).rolling(7).mean()
            df[f"{c}_share28"] = mix[c].shift(h).rolling(28).sum() / s.shift(h).rolling(28).sum()

        dev = (s / df["same_dow_median_4"] - 1).replace([np.inf, -np.inf], np.nan)
        df["roll7_vs_28"] = df["roll7_mean"] / df["roll28_mean"]
        df["dev_recent"] = dev.shift(h)
        df["dev_mean7"] = dev.shift(h).rolling(7, min_periods=4).mean()
        df["dev_absmean28"] = dev.abs().shift(h).rolling(28, min_periods=10).mean()
        df["dev_std28"] = dev.shift(h).rolling(28, min_periods=10).std()
        # Latest known week vs the window the baseline is built from; weekday-normalized medians resist one-off spikes
        clean = s.where((df["dow"] < 5) & (df["is_holiday"] == 0))
        prof = pd.concat(
            {d: clean.where(df["dow"] == d).shift(h).rolling(91, min_periods=5).mean() for d in range(5)},
            axis=1,
        )
        dow_prof = pd.Series(
            prof.to_numpy()[np.arange(len(prof)), df["dow"].clip(upper=4).to_numpy()], index=df.index
        )
        norm = clean / dow_prof
        level = norm.shift(h).rolling(7, min_periods=3).median() / norm.shift(sd).rolling(22, min_periods=8).median()
        df["level_shift"] = (level.clip(0.5, 1.5) - 1).fillna(0)  # full measured shift, used by the risk rules
        df["level_adj"] = 1 + 0.5 * df["level_shift"]  # apply half the measured shift
        df["baseline_lc"] = df["same_dow_median_4"] * df["level_adj"]  # level-corrected baseline
        df["is_outlier"] = (dev.abs() > OUTLIER_THR).astype(float).where(dev.notna())
        return df

    def build_features(h):
        return add_mix_features(add_lag_features(base, h), h)

    features = [
        c
        for c in build_features(max(horizons)).columns
        if c not in ("orders", "is_outlier") and c not in CALENDAR_DROP
    ]

    def training_rows(df):
        return df.loc[:last_day].dropna(subset=features + ["orders", "is_outlier"])

    # Per-holiday multipliers vs the baseline, learned from earlier years of the same holiday.
    # Some holidays nearly close the site and others are normal days, so one pooled ratio would be wrong.
    def calendar_ratios(d):
        d = d[(d["dow"] < 5) & (d["baseline_lc"] > 0)]
        ev = cal_event.reindex(d.index).dropna()
        return (d.loc[ev.index, "orders"] / d.loc[ev.index, "baseline_lc"]).groupby(ev).median().to_dict()

    def holiday_adjust(pred, feats, ratios):
        pred = pred.copy()
        cols = ["p10", "p50", "p90"]
        r = cal_event.reindex(feats.index).map(ratios)
        hmask = r.notna() & (feats["dow"] < 5)
        if hmask.any():
            shape = pred.loc[hmask, cols].div(pred.loc[hmask, "p50"].replace(0, np.nan), axis=0).fillna(1)
            pred.loc[hmask, cols] = shape.mul(feats.loc[hmask, "baseline_lc"] * r[hmask], axis=0)
        return pred

    # Model A: LightGBM quantiles on the ratio to the baseline, with a 90-day half-life weight
    def fit_lgbm(tr):
        tr = tr[tr["baseline_lc"] > 0]
        w = (0.5 ** ((tr.index.max() - tr.index).days / 90)).to_numpy()
        X, y = tr[features], tr["orders"] / tr["baseline_lc"]
        return {
            k: lgb.LGBMRegressor(objective="quantile", alpha=a, **LGBM_PARAMS).fit(X, y, sample_weight=w)
            for k, a in QS.items()
        }

    def predict_lgbm(m, X):
        ratios = np.sort(np.column_stack([m[k].predict(X[features]) for k in QS]), axis=1)
        return pd.DataFrame(ratios * X[["baseline_lc"]].values, index=X.index, columns=list(QS)).clip(lower=0)

    # Model B: the baseline as P50, with P10/P90 from its own errors on normal weekdays
    def fit_baseline(tr):
        r = tr.loc[tr.index > tr.index.max() - pd.Timedelta(weeks=RESID_WEEKS)]
        r = r[(r["dow"] < 5) & (r["is_holiday"] == 0) & (r["day_after_holiday"] == 0) & (r["baseline_lc"] > 0)]
        err = r["orders"] / r["baseline_lc"] - 1
        return {"q10": min(float(err.quantile(0.10)), 0.0), "q90": max(float(err.quantile(0.90)), 0.0)}

    def predict_baseline(m, X):
        b = X["baseline_lc"]
        return pd.DataFrame(
            {"p10": b * (1 + m["q10"]), "p50": b, "p90": b * (1 + m["q90"])}, index=X.index
        ).clip(lower=0)

    # Explainable risk rules instead of an outlier classifier
    def risk_flags(f, ratios, vol_thr):
        wd = f["dow"] < 5
        ev = cal_event.reindex(f.index)
        r = ev.map(ratios)
        out = pd.DataFrame(
            {
                # a holiday (or day after) that historically moves volume > 20%, or one never seen
                "flag_calendar": wd & ev.notna() & ((r - 1).abs().gt(OUTLIER_THR) | r.isna()),
                "flag_level": wd & (f["level_shift"].abs() > LEVEL_THR),
                "flag_vol": wd & (f["dev_std28"] > vol_thr),
            },
            index=f.index,
        )
        n = out[TIER_RULES].sum(axis=1)
        out["risk_score"] = n / len(TIER_RULES)
        out["tier"] = np.select([n >= 2, n == 1], ["HIGH", "ELEVATED"], default="NORMAL")
        out["direction"] = np.select(
            [
                out["flag_calendar"] & (r < 1),
                out["flag_calendar"] & (r > 1),
                out["flag_level"] & (f["level_shift"] < 0),
                out["flag_level"] & (f["level_shift"] > 0),
            ],
            ["DIP", "SPIKE", "DIP", "SPIKE"],
            default="UNCERTAIN",
        )
        return out

    ctx = ["orders", "dow", "same_dow_median_4", "baseline_lc", "is_outlier", "is_holiday", "day_after_holiday"]

    def backtest(model_df, h):
        """Weekly rolling-origin backtest at horizon h, scoring days h to h+6 after each cutoff."""
        origins = pd.date_range(
            last_day - pd.Timedelta(weeks=N_WEEKS + 1), last_day - pd.Timedelta(days=h + 6), freq="7D"
        )
        hist = model_df.loc[: origins[0]]
        vol_thr = float(hist.loc[hist["dow"] < 5, "dev_std28"].quantile(0.90))
        rows = []
        for o in origins:
            tr = model_df.loc[:o]
            te = model_df.loc[o + pd.Timedelta(days=h) : o + pd.Timedelta(days=h + 6)]
            ratios = calendar_ratios(tr)
            lg = holiday_adjust(predict_lgbm(fit_lgbm(tr), te), te, ratios).add_prefix("lgbm_")
            bl = holiday_adjust(predict_baseline(fit_baseline(tr), te), te, ratios).add_prefix("base_")
            rows.append(pd.concat([lg, bl, risk_flags(te, ratios, vol_thr), te[ctx]], axis=1))
        bt = pd.concat(rows)
        return bt[bt["dow"] < 5].copy(), vol_thr  # weekends are small and don't drive staffing

    def roll_calibrate(wk, m, h):
        """Each test week is calibrated only on the 13 weeks of errors known when it was forecast."""
        evl_idx = wk.index[wk.index > wk.index[len(wk) // 2]]
        d = wk.assign(p10=wk[f"{m}_p10"], p50=wk[f"{m}_p50"], p90=wk[f"{m}_p90"])
        out = []
        for wstart in pd.date_range(evl_idx.min(), evl_idx.max(), freq="7D"):
            known = wstart - pd.Timedelta(days=h)
            prior = d.loc[known - pd.Timedelta(weeks=13) : known]
            k_hi, k_lo = fit_side(prior, "hi"), fit_side(prior, "lo")
            w = d.loc[wstart : wstart + pd.Timedelta(days=6)]
            out.append(
                w.assign(lo_r=(w.p50 - k_lo * (w.p50 - w.p10)).clip(lower=0), hi_r=w.p50 + k_hi * (w.p90 - w.p50))
            )
        return pd.concat(out)

    def select_model(wk, h):
        """Pick on the calibrated band, not P50 alone, because operations staff to the band."""
        scores = {m: interval_score(roll_calibrate(wk, m, h)) for m in ("base", "lgbm")}
        model = min(scores, key=scores.get)
        wk = wk.assign(**{c: wk[f"{model}_{c}"] for c in ("p10", "p50", "p90")})
        recent = wk.loc[wk.index.max() - pd.Timedelta(weeks=13) :]
        return {"model": model, "scores": scores, "k_hi": fit_side(recent, "hi"), "k_lo": fit_side(recent, "lo")}

    run_at = pd.Timestamp.now(tz="UTC").tz_localize(None).floor("s")

    def forecast_horizon(h):
        df_h = build_features(h)
        train_h = training_rows(df_h)
        wk_h, vol_thr = backtest(train_h, h)
        sel = select_model(wk_h, h)
        ratios = calendar_ratios(train_h)
        target = last_day + pd.Timedelta(days=h)
        x_next = df_h.loc[[target]]
        if not x_next[features].notna().all(axis=1).iloc[0]:
            raise ValueError(f"Missing features for {target.date()}")

        model = sel["model"]
        raw_fc = (
            predict_lgbm(fit_lgbm(train_h), x_next)
            if model == "lgbm"
            else predict_baseline(fit_baseline(train_h), x_next)
        )
        fc = holiday_adjust(raw_fc, x_next, ratios).iloc[0]
        pred = float(fc.p50)
        lo = -sel["k_lo"] * (fc.p50 - fc.p10)  # calibrated 80% interval, as offsets from P50
        hi = sel["k_hi"] * (fc.p90 - fc.p50)
        baseline = float(x_next["baseline_lc"].iloc[0])
        used_fallback = False
        if not bool(x_next["is_holiday"].iloc[0]) and not (0.5 * baseline <= pred <= 2 * baseline):
            pred, lo, hi = baseline, -0.2 * baseline, 0.2 * baseline
            used_fallback = True
        flags = risk_flags(x_next, ratios, vol_thr).iloc[0]
        tier, direction = flags["tier"], flags["direction"]
        if direction == "UNCERTAIN":
            direction = "SPIKE" if (pred + hi) - baseline > baseline - (pred + lo) else "DIP"
        fired = [r.replace("flag_", "") for r in TIER_RULES if flags[r]]
        return {
            "site": config.SITE,
            "prediction_date": target.date(),
            "predicted_lower_threshold": int(round(max(pred + lo, 0))),
            "predicted_upper_threshold": int(round(pred + hi)),
            "predicted_volume": int(round(pred)),
            "outlier_probability": round(float(flags["risk_score"]), 4),
            "outlier_alert": bool(tier != "NORMAL"),
            "outlier_tier": tier,
            "outlier_direction": direction if tier != "NORMAL" else None,
            "risk_rules": ",".join(fired) or None,
            "used_fallback": used_fallback,
            "model": MODEL_NAMES[model],
            "horizon_days": h,
            "data_as_of": last_day.date(),
            "prediction_created_at": run_at,
        }

    rows = []
    for h in horizons:
        rows.append(forecast_horizon(h))
        print(f"  {h} days ahead ({rows[-1]['prediction_date']}) done")
    return pd.DataFrame(rows)


def append_predictions(df: pd.DataFrame) -> int:
    """Append forecasts to the local DuckDB warehouse with an explicit schema. Returns total rows."""
    config.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(config.WAREHOUSE_PATH.as_posix())
    cols = ", ".join(f"{c} {t}" for c, t in config.PREDICTION_SCHEMA.items())
    con.execute(f"CREATE TABLE IF NOT EXISTS {config.PREDICTIONS_TABLE} ({cols})")
    con.register("_df", df[list(config.PREDICTION_SCHEMA)])
    con.execute(f"INSERT INTO {config.PREDICTIONS_TABLE} SELECT * FROM _df")
    total = con.execute(f"SELECT COUNT(*) FROM {config.PREDICTIONS_TABLE}").fetchone()[0]
    con.close()
    return int(total)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", default=None, help="Run date (YYYY-MM-DD). Defaults to the day after the latest data.")
    parser.add_argument("--source", default=str(config.SOURCE_PATH))
    args = parser.parse_args()

    daily = pd.read_csv(args.source, parse_dates=["order_day"])
    as_of = args.as_of or (daily["order_day"].max() + pd.Timedelta(days=1)).date().isoformat()
    date.fromisoformat(as_of)
    print(f"Forecasting {config.SITE}, as of {as_of}, from {len(daily):,} days of history")

    forecasts = forecast(daily, as_of)
    show = forecasts.assign(day=pd.to_datetime(forecasts.prediction_date).dt.day_name().str[:3]).rename(
        columns={"predicted_lower_threshold": "p10", "predicted_volume": "p50", "predicted_upper_threshold": "p90_staff_to"}
    )
    print("\nDaily orders (staff to P90 to avoid understaffing):")
    print(
        show[
            ["prediction_date", "day", "horizon_days", "model", "p10", "p50", "p90_staff_to", "outlier_tier", "risk_rules", "used_fallback"]
        ].to_string(index=False)
    )
    if forecasts.used_fallback.any():
        print("NOTE: model output was implausible on used_fallback rows; baseline +/- 20% used instead")
    total = append_predictions(forecasts)
    print(f"\nAppended {len(forecasts)} rows to {config.PREDICTIONS_TABLE} ({total} total)")


if __name__ == "__main__":
    main()
