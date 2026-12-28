"""Checks on the leakage rule, band calibration and interval score."""

import numpy as np
import pandas as pd

from volume_forecast.forecast import fit_side, interval_score, same_dow_lag


def test_same_dow_lag_is_never_newer_than_horizon():
    for h in range(1, 15):
        lag = same_dow_lag(h)
        assert lag >= h
        assert lag % 7 == 0
        assert lag - h < 7


def test_fit_side_hits_target_coverage():
    rng = np.random.default_rng(0)
    orders = rng.normal(100, 10, 2000)
    d = pd.DataFrame({"orders": orders, "p10": 95.0, "p50": 100.0, "p90": 105.0})
    k_hi = fit_side(d, "hi")
    k_lo = fit_side(d, "lo")
    assert ((d.orders > 100 + k_hi * 5).mean()) <= 0.10
    assert ((d.orders < 100 - k_lo * 5).mean()) <= 0.10
    assert k_hi > 1 and k_lo > 1  # a too-narrow band gets stretched


def test_interval_score_penalizes_misses():
    inside = pd.DataFrame({"orders": [100.0], "lo_r": [90.0], "hi_r": [110.0]})
    outside = pd.DataFrame({"orders": [130.0], "lo_r": [90.0], "hi_r": [110.0]})
    assert interval_score(outside) > interval_score(inside)
