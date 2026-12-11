"""Phase 2 - Temporal and spatial analysis (diagnostics only, no model fitting).

Outputs (Results/B09-10): Exploratory_temporal.csv (instructor format)
Outputs (Results/Tables): timestamp_checks.csv, spatial_diagnostics.csv,
                          sensor_zone_cross_tab.csv, lead_lag_analysis.csv
Outputs (Results/Figures): timestamp_checks.png, acf_pacf.png, seasonality_mesure.png,
                           target_drift_mesure.png, date_per_hour.png, lead_lag_plot.png
Outputs (Data/): spatial_group_decision.md
"""
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.tsa.stattools import acf, adfuller, kpss
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from config import *

warnings.filterwarnings("ignore")
df = pd.read_csv(DATA / "data_clean.csv", parse_dates=[TIMESTAMP])
meta = pd.read_csv(DATA / "data_metadata.csv")
df = df.merge(meta[["row_id"] + METADATA_COLS], on="row_id").sort_values(TIMESTAMP)
y = df[TARGET]

# ------------------------------------------------------------ Step 1: time axis
dt = df[TIMESTAMP].diff().dt.total_seconds().dropna()
expected = pd.date_range(df[TIMESTAMP].min(), df[TIMESTAMP].max(), freq="30min")
missing_intervals = len(expected.difference(df[TIMESTAMP]))
ts_rows = [
    ("n_timestamps", len(df)), ("t_min", df[TIMESTAMP].min()), ("t_max", df[TIMESTAMP].max()),
    ("duplicated_timestamps", int(df[TIMESTAMP].duplicated().sum())),
    ("chronologically_sorted_in_raw_file", bool(pd.read_csv(RAW_CSV, usecols=[TIMESTAMP])[TIMESTAMP]
                                               .pipe(pd.to_datetime).is_monotonic_increasing)),
    ("interval_median_sec", dt.median()), ("interval_std_sec", dt.std()),
    ("interval_min_sec", dt.min()), ("interval_max_sec", dt.max()),
    ("expected_30min_slots", len(expected)), ("missing_30min_slots", missing_intervals),
    ("pct_missing_slots", round(100 * missing_intervals / len(expected), 3)),
    ("regular_30min_grid", bool(dt.nunique() == 1 and dt.iloc[0] == 1800)),
]
pd.DataFrame(ts_rows, columns=["check", "value"]).to_csv(TAB / "timestamp_checks.csv", index=False)

fig, axes = plt.subplots(2, 1, figsize=(12, 6))
axes[0].plot(df[TIMESTAMP].iloc[1:], dt / 60, lw=0.6)
axes[0].set_ylabel("Δt (minutes)"); axes[0].set_title("Interval between consecutive observations")
node_dt = df.groupby("sensor_node_id")[TIMESTAMP].diff().dt.total_seconds().dropna() / 3600
axes[1].hist(node_dt, bins=80); axes[1].set_xlabel("hours between two readings of the SAME sensor")
axes[1].set_title("Per-sensor sampling interval (irregular)")
fig.tight_layout(); fig.savefig(FIG / "timestamp_checks.png", dpi=120); plt.close(fig)

# ------------------------------------------------------------ Step 2: sensors & spatial groups
spatial = []
for sid, g in df.groupby("sensor_node_id"):
    spatial.append({"candidate_group": "sensor_node_id", "group_id": sid, "n_obs": len(g),
                    "n_zones": g["field_zone"].nunique(),
                    "lat_std": g["latitude"].std(), "lon_std": g["longitude"].std(),
                    "lat_range": g["latitude"].max() - g["latitude"].min(),
                    "lon_range": g["longitude"].max() - g["longitude"].min(),
                    "coordinates_stable": bool(g["latitude"].std() < 1e-4)})
for z, g in df.groupby("field_zone"):
    spatial.append({"candidate_group": "field_zone", "group_id": z, "n_obs": len(g),
                    "n_zones": 1, "n_sensors": g["sensor_node_id"].nunique(),
                    "lat_std": g["latitude"].std(), "lon_std": g["longitude"].std(),
                    "lat_range": g["latitude"].max() - g["latitude"].min(),
                    "lon_range": g["longitude"].max() - g["longitude"].min(),
                    "coordinates_stable": bool(g["latitude"].std() < 1e-4)})
spatial = pd.DataFrame(spatial)
spatial.to_csv(TAB / "spatial_diagnostics.csv", index=False)
xt = pd.crosstab(df["sensor_node_id"], df["field_zone"])
xt.to_csv(TAB / "sensor_zone_cross_tab.csv")
zone_chi2 = stats.chi2_contingency(pd.crosstab(df["field_zone"], y))
sensor_chi2 = stats.chi2_contingency(pd.crosstab(df["sensor_node_id"], y))
sens = spatial[spatial.candidate_group == "sensor_node_id"]
zone_box = df.groupby("field_zone")[["latitude", "longitude"]].agg(["min", "max"])

decision = f"""# Spatial group decision

## Evidence
- {df['sensor_node_id'].nunique()} sensor IDs, {df['field_zone'].nunique()} field zones, one observation per timestamp.
- Each sensor ID appears in **{sens['n_zones'].min()}-{sens['n_zones'].max()} different zones** (see sensor_zone_cross_tab.csv):
  a sensor ID is **not** attached to one zone.
- Coordinates of a single sensor vary by up to {sens['lat_range'].max():.2f}° latitude and {sens['lon_range'].max():.2f}° longitude
  (median std = {sens['lat_std'].median():.3f}°): a sensor ID does **not** map to a stable physical location.
- Zones overlap geographically: every zone spans almost the full lat/lon box
  (lat {df.latitude.min():.2f}-{df.latitude.max():.2f}, lon {df.longitude.min():.2f}-{df.longitude.max():.2f}).
- Class distribution vs zone: chi² p = {zone_chi2[1]:.3g}; vs sensor: chi² p = {sensor_chi2[1]:.3g}.

## Decision
- `sensor_node_id` and `field_zone` are **labels, not reliable independent physical groups**.
- GroupKFold by sensor_node_id and by field_zone is still **run as requested by the workflow (Step 11.1)**
  but interpreted only as "unseen ID / unseen zone label" validation, **not** as true generalization to
  new physical locations. This limitation is stated in the report.
- Rounded coordinates are not used to build groups (they vary randomly within a sensor).
"""
(DATA / "spatial_group_decision.md").write_text(decision, encoding="utf-8")

# ------------------------------------------------------------ Step 3: temporal dependence
series = df.set_index(TIMESTAMP)
key_vars = ["air_temperature_c", "relative_humidity_pct", "soil_moisture_pct",
            "soil_temperature_c", "solar_radiation_w_m2", "nitrogen_mg_kg", "rainfall_mm",
            "leaf_wetness_pct"]
month = df[TIMESTAMP].dt.month
drift_p = stats.chi2_contingency(pd.crosstab(month, y))[1]
temporal_rows = []
for v in key_vars:
    s = series[v].astype(float)
    # global series (one observation every 30 min, all sensors mixed)
    a = acf(s, nlags=48, fft=True)
    lb = acorr_ljungbox(s, lags=[24], return_df=True)["lb_pvalue"].iloc[0]
    adf_p = adfuller(s.values[:5000], autolag="AIC")[1]
    kpss_p = kpss(s.values, regression="c", nlags="auto")[1]
    days = (s.index - s.index.min()).total_seconds() / 86400
    slope, _, _, trend_p, _ = stats.linregress(days, s.values)
    hourly = s.groupby(s.index.hour).mean()
    monthly = s.groupby(s.index.month).mean()
    note = []
    note.append("strong persistence" if a[1] > 0.5 else ("weak autocorrelation" if a[1] > 0.1
                                                          else "no lag-1 persistence"))
    if hourly.max() - hourly.min() > 0.2 * s.std():
        note.append("daily cycle")
    temporal_rows.append({
        "variable": v, "node_id": "ALL (global series)", "n_records": len(s),
        "t_min": s.index.min(), "t_max": s.index.max(),
        "sampling_interval_median_sec": dt.median(), "sampling_interval_std_sec": dt.std(),
        "pct_missing_intervals": round(100 * missing_intervals / len(expected), 3),
        "acf_lag1": a[1], "acf_lag24": a[24], "acf_lag48": a[48], "ljung_box_p": lb,
        "adf_p": adf_p, "kpss_p": kpss_p, "trend_slope_per_day": slope, "trend_pval": trend_p,
        "diurnal_amplitude": hourly.max() - hourly.min(),
        "seasonal_amplitude": monthly.max() - monthly.min(),
        "class_drift_pval": drift_p, "notes": "; ".join(note)})
    # per-sensor series (irregular: a sensor reports every ~15 h on average)
    for sid, g in series.groupby("sensor_node_id"):
        gs = g[v].astype(float)
        a1 = gs.autocorr(1)
        temporal_rows.append({
            "variable": v, "node_id": sid, "n_records": len(gs), "t_min": gs.index.min(),
            "t_max": gs.index.max(),
            "sampling_interval_median_sec": pd.Series(gs.index).diff().dt.total_seconds().median(),
            "sampling_interval_std_sec": pd.Series(gs.index).diff().dt.total_seconds().std(),
            "pct_missing_intervals": round(100 * (1 - len(gs) / len(expected)), 2),
            "acf_lag1": a1, "acf_lag24": gs.autocorr(24) if len(gs) > 30 else np.nan,
            "acf_lag48": np.nan,
            "ljung_box_p": acorr_ljungbox(gs, lags=[10], return_df=True)["lb_pvalue"].iloc[0],
            "adf_p": np.nan, "kpss_p": np.nan, "trend_slope_per_day": np.nan, "trend_pval": np.nan,
            "diurnal_amplitude": np.nan, "seasonal_amplitude": np.nan,
            "class_drift_pval": stats.chi2_contingency(pd.crosstab(g.index.month, g[TARGET]))[1],
            "notes": "irregular per-sensor series"})
temporal = pd.DataFrame(temporal_rows)
temporal.to_csv(STD / "Exploratory_temporal.csv", index=False)
print(temporal[temporal.node_id.str.startswith("ALL")][
    ["variable", "acf_lag1", "acf_lag24", "ljung_box_p", "adf_p", "kpss_p", "diurnal_amplitude",
     "seasonal_amplitude"]].round(4).to_string())
print("target drift by month chi2 p =", drift_p)

fig, axes = plt.subplots(4, 2, figsize=(13, 12))
for i, v in enumerate(["air_temperature_c", "soil_moisture_pct", "relative_humidity_pct",
                       "solar_radiation_w_m2"]):
    plot_acf(series[v], lags=96, ax=axes[i, 0], title=f"ACF {v}")
    plot_pacf(series[v], lags=48, ax=axes[i, 1], title=f"PACF {v}", method="ywm")
fig.tight_layout(); fig.savefig(FIG / "acf_pacf.png", dpi=110); plt.close(fig)

fig, axes = plt.subplots(2, 4, figsize=(18, 7))
for ax, v in zip(axes.ravel(), key_vars):
    series[v].groupby(series.index.hour).mean().plot(ax=ax, marker="o", label="hour")
    ax.set_title(f"{v}: mean by hour of day", fontsize=9); ax.set_xlabel("hour")
fig.tight_layout(); fig.savefig(FIG / "seasonality_mesure.png", dpi=110); plt.close(fig)

drift = pd.crosstab(month, y, normalize="index")
ax = drift.plot.bar(stacked=True, figsize=(10, 5))
ax.set_title(f"Target distribution by month (chi² p = {drift_p:.3g})")
ax.set_xlabel("month (2024)"); ax.legend(bbox_to_anchor=(1.01, 1), fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "target_drift_mesure.png", dpi=120); plt.close()

hour = df[TIMESTAMP].dt.hour
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
hour.value_counts().sort_index().plot.bar(ax=axes[0], title="Observations per hour of day")
pd.crosstab(hour, y, normalize="index").plot(ax=axes[1], title="Class share by hour of day")
axes[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "date_per_hour.png", dpi=110); plt.close(fig)

# ------------------------------------------------------------ Step 4: lead-lag (±6 h = ±12 steps)
pairs = [("solar_radiation_w_m2", "air_temperature_c"), ("air_temperature_c", "relative_humidity_pct"),
         ("rainfall_mm", "soil_moisture_pct"), ("air_temperature_c", "soil_temperature_c"),
         ("soil_moisture_pct", "target_DryStress")]
series["target_DryStress"] = (series[TARGET] == "Dry_Stress").astype(float)
ll_rows, curves = [], {}
for a_, b_ in pairs:
    xs, ys = series[a_], series[b_]
    lags = range(-12, 13)
    cc = [xs.corr(ys.shift(-k)) for k in lags]   # k>0: a at t vs b at t+k (a leads b)
    curves[f"{a_} -> {b_}"] = cc
    best = int(np.nanargmax(np.abs(cc))); best_lag = list(lags)[best]
    for k, c in zip(lags, cc):
        ll_rows.append({"variable_a": a_, "variable_b": b_, "lag_steps": k, "lag_hours": k / 2,
                        "correlation": c, "selected_lag": k == best_lag,
                        "future_directed": k < 0,
                        "interpretation": ("a(t) vs b(t+k): a precedes b" if k > 0 else
                                           ("same time" if k == 0 else
                                            "FUTURE of a vs present b - not usable as predictor"))})
pd.DataFrame(ll_rows).to_csv(TAB / "lead_lag_analysis.csv", index=False)
fig, ax = plt.subplots(figsize=(10, 5))
for k, cc in curves.items():
    ax.plot(np.arange(-12, 13) / 2, cc, marker=".", label=k)
ax.axvline(0, color="k", lw=0.5); ax.set_xlabel("lag (hours), >0 = first variable leads")
ax.set_ylabel("correlation"); ax.set_title("Cross-correlation within ±6 h (global series)")
ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(FIG / "lead_lag_plot.png", dpi=120)
print("Phase 2 done")
