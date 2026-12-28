"""Configuration for the daily order-volume forecast."""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_DIR / "data"
SOURCE_PATH = DATA_DIR / "daily_orders.csv"

# Order counts by sales channel. The channels sum to the daily total.
CHANNELS = ["ch_subscription", "ch_refill", "ch_direct", "ch_partner", "ch_other"]

SITE = "Fulfillment Center A"

# Forecast every day from 1 to 8 days ahead of the latest data (yesterday).
# Horizon 8 is the weekly staffing forecast: the same weekday next week.
HORIZONS = range(1, 9)

ARTIFACT_DIR = PROJECT_DIR / "artifacts"
WAREHOUSE_PATH = ARTIFACT_DIR / "forecasts.duckdb"
PREDICTIONS_TABLE = "predicted_volume"

# Written with explicit types: columns such as outlier_direction are often
# entirely empty, and an untyped empty column would be stored as an integer.
PREDICTION_SCHEMA = {
    "site": "VARCHAR",
    "prediction_date": "DATE",
    "predicted_lower_threshold": "BIGINT",
    "predicted_upper_threshold": "BIGINT",
    "predicted_volume": "BIGINT",
    "outlier_probability": "DOUBLE",
    "outlier_alert": "BOOLEAN",
    "outlier_tier": "VARCHAR",
    "outlier_direction": "VARCHAR",
    "risk_rules": "VARCHAR",
    "used_fallback": "BOOLEAN",
    "model": "VARCHAR",
    "horizon_days": "BIGINT",
    "data_as_of": "DATE",
    "prediction_created_at": "TIMESTAMP",
}
