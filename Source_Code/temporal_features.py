"""Step 10 - Causal temporal feature engineering (used by configuration C5).

Run directly to write Data/temporal_features.csv and Data/temporal_feature_manifest.json.
Imported by common.py to build the same features inside the experiments.

Rules followed (workflow Step 10):
- hour_sin/hour_cos and doy_sin/doy_cos use only the row's own timestamp.
- lag/diff/rolling features use ONLY PAST rows (shift(1) before rolling) and never the target.
- Lags are computed on the GLOBAL chronological series (one reading every 30 min), not per sensor:
  a given sensor_node_id reports only every ~15 h on average and jumps between zones and coordinates,
  so per-sensor lags would link unrelated, far-apart readings (see spatial_group_decision.md).
- The first row has no history: its lag/diff are NaN (trees handle NaN; linear models impute the median
  learned on the training fold).
"""
import json

import numpy as np
import pandas as pd

LAG_VARS = ["air_temperature_c", "relative_humidity_pct", "soil_moisture_pct",
            "solar_radiation_w_m2", "leaf_wetness_pct"]
CALENDAR = ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]
ROLL = 6  # 6 past steps = 3 hours


def add_temporal_features(df, ts="timestamp"):
    """df must be sorted by time. Returns (df_with_features, list_of_new_columns)."""
    df = df.copy()
    h = df[ts].dt.hour + df[ts].dt.minute / 60
    doy = df[ts].dt.dayofyear
    df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
    df["doy_sin"], df["doy_cos"] = np.sin(2 * np.pi * doy / 366), np.cos(2 * np.pi * doy / 366)
    cols = list(CALENDAR)
    for v in LAG_VARS:
        df[f"{v}_lag1"] = df[v].shift(1)
        df[f"{v}_diff1"] = df[v] - df[v].shift(1)
        df[f"{v}_roll{ROLL}_mean"] = df[v].shift(1).rolling(ROLL, min_periods=1).mean()
        cols += [f"{v}_lag1", f"{v}_diff1", f"{v}_roll{ROLL}_mean"]
    return df, cols


if __name__ == "__main__":
    from config import DATA, TIMESTAMP
    df = pd.read_csv(DATA / "data_clean.csv", parse_dates=[TIMESTAMP]).sort_values(TIMESTAMP)
    feat, cols = add_temporal_features(df)
    feat[["row_id", TIMESTAMP] + cols].to_csv(DATA / "temporal_features.csv", index=False)
    manifest = {
        "script": "Source_Code/temporal_features.py",
        "features": {
            "hour_sin, hour_cos": "sin/cos(2*pi*hour/24) of the row's own timestamp (daily cycle)",
            "doy_sin, doy_cos": "sin/cos(2*pi*day_of_year/366) of the row's own timestamp (season)",
            "<var>_lag1": "value of <var> at the previous observation (t-30 min)",
            "<var>_diff1": "<var>(t) - <var>(t-1)",
            f"<var>_roll{ROLL}_mean": f"mean of the {ROLL} previous observations (3 h), current row excluded",
        },
        "source_columns": LAG_VARS,
        "lag_direction": "past only (shift(1)); no future value and no target value is used",
        "grouping": "global chronological series; not per sensor (sensor IDs are not stable locations "
                    "and each one reports only every ~15 h)",
        "boundary_handling": "first row: lag/diff = NaN; rolling mean uses min_periods=1",
        "availability_assumption": "real-time prediction: at time t the previous 30-min readings are known",
        "justification": "ACF lag-1 = 0.84 (air temperature) and clear daily cycle in Exploratory_temporal.csv",
        "n_rows": len(feat), "n_features": len(cols),
    }
    (DATA / "temporal_feature_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("temporal features written:", len(cols))
