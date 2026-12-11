"""Phase 1 - Initial data preparation and descriptive exploration (before any split).

Outputs (Data/): data_clean.csv, data_metadata.csv, cleaning_decisions.csv, dataset_manifest.json
Outputs (Results/B09-10): Exploratory_Data.csv (instructor format)
Outputs (Results/Tables): class_distribution.csv, data_quality_report.csv, leakage_check.csv
Outputs (Results/Figures): histograms, boxplots, class distribution, correlation heatmap
Nothing here is fitted for modelling: these are global descriptive statistics only.
"""
import json
import hashlib

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from statsmodels.stats.outliers_influence import variance_inflation_factor

from config import *

raw = pd.read_csv(RAW_CSV)   # step 1: Data/raw/ keeps the original file unchanged; we only read it
df = raw.copy()
df.insert(0, "row_id", np.arange(len(df)))                          # step 2: permanent row_id
df[TIMESTAMP] = pd.to_datetime(df[TIMESTAMP], errors="coerce")

# ---------------------------------------------------------------- data quality (step 4)
quality = []
for c in raw.columns:
    s = raw[c]
    quality.append({"check": "missing", "column": c, "value": int(s.isna().sum()),
                    "detail": f"{100*s.isna().mean():.2f}%"})
    quality.append({"check": "dtype", "column": c, "value": str(s.dtype), "detail": ""})
quality.append({"check": "duplicated_rows_all_columns", "column": "ALL",
                "value": int(raw.duplicated().sum()), "detail": ""})
quality.append({"check": "duplicated_rows_excluding_timestamp", "column": "ALL",
                "value": int(raw.drop(columns=[TIMESTAMP]).duplicated().sum()), "detail": ""})
key = [TIMESTAMP, "sensor_node_id", "field_zone"]
quality.append({"check": "duplicated_key(timestamp,node,zone)", "column": ",".join(key),
                "value": int(raw.duplicated(subset=key).sum()), "detail": ""})
quality.append({"check": "duplicated_timestamps", "column": TIMESTAMP,
                "value": int(raw[TIMESTAMP].duplicated().sum()), "detail": ""})
quality.append({"check": "unparseable_timestamps", "column": TIMESTAMP,
                "value": int(df[TIMESTAMP].isna().sum()), "detail": ""})
quality.append({"check": "timestamps_sorted", "column": TIMESTAMP,
                "value": bool(df[TIMESTAMP].is_monotonic_increasing), "detail": ""})

# Physical plausibility limits (fixed, domain-based, not learned from data)
PHYS = {"air_temperature_c": (-40, 60), "relative_humidity_pct": (0, 100),
        "soil_temperature_c": (-20, 60), "soil_moisture_pct": (0, 100), "soil_ph": (0, 14),
        "soil_ec_ds_m": (0, 20), "nitrogen_mg_kg": (0, None), "phosphorus_mg_kg": (0, None),
        "potassium_mg_kg": (0, None), "atmospheric_pressure_hpa": (850, 1090),
        "solar_radiation_w_m2": (0, 1400), "light_intensity_lux": (0, 130000),
        "wind_speed_m_s": (0, 60), "wind_direction_deg": (0, 360), "rainfall_mm": (0, None),
        "leaf_wetness_pct": (0, 100), "co2_ppm": (250, 5000), "evapotranspiration_mm": (0, None),
        "irrigation_amount_l": (0, None), "water_flow_rate_l_min": (0, None),
        "battery_level_pct": (0, 100), "signal_strength_dbm": (-130, 0)}
n_invalid_total = 0
for c, (lo, hi) in PHYS.items():
    bad = ((df[c] < lo) if lo is not None else False) | ((df[c] > hi) if hi is not None else False)
    n_invalid_total += int(bad.sum())
    quality.append({"check": "physically_impossible_values", "column": c, "value": int(bad.sum()),
                    "detail": f"limits=[{lo},{hi}]"})
# Night-time consistency: light/solar should be ~0 at night
night = df[TIMESTAMP].dt.hour.isin([0, 1, 2, 3, 22, 23])
quality.append({"check": "solar_radiation>0_at_night(22h-3h)", "column": "solar_radiation_w_m2",
                "value": int((df.loc[night, "solar_radiation_w_m2"] > 0).sum()), "detail": ""})
pd.DataFrame(quality).to_csv(TAB / "data_quality_report.csv", index=False)

# ---------------------------------------------------------------- leakage review (step 5)
y = df[TARGET]
leak_rows = []
for c in ["irrigation_status", "sensor_status", "crop_type", "growth_stage", "field_zone"]:
    ct = pd.crosstab(df[c], y)
    chi2, p, _, _ = stats.chi2_contingency(ct)
    cramer = np.sqrt(chi2 / (len(df) * (min(ct.shape) - 1)))
    leak_rows.append({"variable": c, "test": "chi2 / Cramer's V", "statistic": round(cramer, 4),
                      "p_value": p, "detail": ct.to_dict()})
# Single-variable decision-tree accuracy: a near-perfect score means the column reveals the target
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
num_all = NUMERIC + ["irrigation_amount_l", "water_flow_rate_l_min", "battery_level_pct",
                     "signal_strength_dbm"]
for c in num_all + ["irrigation_status"]:
    X1 = df[[c]] if c != "irrigation_status" else (df[[c]] == "On").astype(int)
    acc = cross_val_score(DecisionTreeClassifier(max_depth=4, random_state=SEED), X1, y,
                          cv=cv, scoring="balanced_accuracy").mean()
    leak_rows.append({"variable": c, "test": "single-feature tree balanced_accuracy (5-fold)",
                      "statistic": round(acc, 4), "p_value": np.nan, "detail": ""})
leak = pd.DataFrame(leak_rows)
leak.to_csv(TAB / "leakage_check.csv", index=False)
print(leak[["variable", "test", "statistic"]].to_string())
print(pd.crosstab(df["irrigation_status"], y))

# ---------------------------------------------------------------- Exploratory_Data.csv (step 6)
num_cols = [c for c in raw.columns if pd.api.types.is_numeric_dtype(raw[c])]
cat_cols = [c for c in raw.columns if c not in num_cols and c != TIMESTAMP]
Z = StandardScaler().fit_transform(df[num_cols])                    # descriptive only
iso_flag = IsolationForest(contamination="auto", random_state=SEED).fit_predict(Z) == -1
lof_flag = LocalOutlierFactor(n_neighbors=20).fit_predict(Z) == -1
corr = df[num_cols].corr(method="pearson")
vif_cols = [c for c in num_cols if c not in ("latitude", "longitude")]
Xv = np.column_stack([np.ones(len(df)), StandardScaler().fit_transform(df[vif_cols])])
vif = {c: variance_inflation_factor(Xv, i + 1) for i, c in enumerate(vif_cols)}

rows = []
for c in [TIMESTAMP] + num_cols + cat_cols:
    s = df[c]
    r = {"variable": c, "family": FAMILY.get(c, ""),
         "type": "datetime" if c == TIMESTAMP else ("numeric" if c in num_cols else
                 ("id" if c == "sensor_node_id" else "categorical")),
         "n_total": len(s), "n_missing": int(s.isna().sum()),
         "pct_missing": round(100 * s.isna().mean(), 3), "n_unique": int(s.nunique()),
         "n_duplicates_key": int(raw.duplicated(subset=key).sum())}
    notes = []
    if c in num_cols:
        q1, q3 = s.quantile([.25, .75])
        iqr = q3 - q1
        out_iqr = ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()
        out_z = (np.abs(stats.zscore(s)) > 3).sum()
        partner = corr[c].drop(c).abs().idxmax()
        r.update(min=s.min(), q1=q1, median=s.median(), q3=q3, max=s.max(), mean=s.mean(),
                 std=s.std(), skewness=stats.skew(s), kurtosis=stats.kurtosis(s), iqr=iqr,
                 n_out_iqr=int(out_iqr), pct_out_iqr=round(100 * out_iqr / len(s), 3),
                 n_out_z=int(out_z), pct_out_z=round(100 * out_z / len(s), 3),
                 n_out_if=int(iso_flag.sum()), pct_out_if=round(100 * iso_flag.mean(), 3),
                 n_out_lof=int(lof_flag.sum()), pct_out_lof=round(100 * lof_flag.mean(), 3),
                 max_abs_corr=round(abs(corr.loc[c, partner]), 4), corr_partner=partner,
                 vif=round(vif.get(c, np.nan), 3), modalities=np.nan)
        groups = [s[y == k] for k in y.unique()]
        F, p = stats.f_oneway(*groups)
        r.update(target_assoc=f"anova_F={F:.2f}", target_pval=p)
        if abs(corr.loc[c, partner]) > 0.9:
            notes.append(f"collinear with {partner}")
    else:
        r.update(modalities=int(s.nunique()))
        if c not in (TIMESTAMP, TARGET):
            ct = pd.crosstab(s, y)
            chi2, p, _, _ = stats.chi2_contingency(ct)
            r.update(target_assoc=f"chi2={chi2:.2f}", target_pval=p)
    if c in LEAKAGE_COLS:
        notes.append("LEAKAGE: removed from predictors")
    if c in METADATA_COLS:
        notes.append("metadata only (not a predictor)")
    r["notes"] = "; ".join(notes)
    rows.append(r)
eda_cols = ["variable", "family", "type", "n_total", "n_missing", "pct_missing", "n_unique",
            "n_duplicates_key", "min", "q1", "median", "q3", "max", "mean", "std", "skewness",
            "kurtosis", "iqr", "n_out_iqr", "pct_out_iqr", "n_out_z", "pct_out_z", "n_out_if",
            "pct_out_if", "n_out_lof", "pct_out_lof", "max_abs_corr", "corr_partner", "vif",
            "modalities", "target_assoc", "target_pval", "notes"]
pd.DataFrame(rows).reindex(columns=eda_cols).to_csv(STD / "Exploratory_Data.csv", index=False)

cd = y.value_counts().rename_axis("class").reset_index(name="count")
cd["percentage"] = (100 * cd["count"] / len(y)).round(2)
cd.to_csv(TAB / "class_distribution.csv", index=False)
print(cd)

# ---------------------------------------------------------------- figures
fig, ax = plt.subplots(figsize=(7, 4))
sns.barplot(data=cd, x="class", y="count", ax=ax, color="#4C72B0")
ax.set_title("Target class distribution"); fig.tight_layout()
fig.savefig(FIG / "class_distribution.png", dpi=130); plt.close(fig)

fig, axes = plt.subplots(5, 4, figsize=(16, 16))
for ax, c in zip(axes.ravel(), NUMERIC):
    ax.hist(df[c], bins=40, color="#4C72B0"); ax.set_title(c, fontsize=9)
for ax in axes.ravel()[len(NUMERIC):]:
    ax.axis("off")
fig.tight_layout(); fig.savefig(FIG / "histograms.png", dpi=110); plt.close(fig)

fig, axes = plt.subplots(5, 4, figsize=(16, 18))
for ax, c in zip(axes.ravel(), NUMERIC):
    sns.boxplot(data=df, x=TARGET, y=c, ax=ax, fliersize=1)
    ax.set_title(c, fontsize=9); ax.set_xlabel(""); ax.tick_params(axis="x", labelsize=6, rotation=30)
for ax in axes.ravel()[len(NUMERIC):]:
    ax.axis("off")
fig.tight_layout(); fig.savefig(FIG / "boxplots_by_class.png", dpi=110); plt.close(fig)

fig, ax = plt.subplots(figsize=(13, 11))
sns.heatmap(df[num_cols].corr(method="spearman"), cmap="coolwarm", center=0, ax=ax,
            annot=True, fmt=".1f", annot_kws={"size": 6})
ax.set_title("Spearman correlation"); fig.tight_layout()
fig.savefig(FIG / "correlation_heatmap.png", dpi=120); plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, c in zip(axes, ["crop_type", "growth_stage", "sensor_status"]):
    pd.crosstab(df[c], y, normalize="index").plot.bar(stacked=True, ax=ax, legend=False)
    ax.set_title(f"Class share by {c}"); ax.tick_params(axis="x", rotation=30)
axes[-1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "categorical_vs_target.png", dpi=120); plt.close(fig)

# ---------------------------------------------------------------- clean dataset (step 8)
decisions = [
    ("row", "keep all rows", "no missing values, no duplicated rows, no duplicated timestamps, "
     f"{n_invalid_total} physically impossible values", "data_quality_report.csv", "fixed"),
    ("column", "add row_id = original row index (0..N-1)", "traceability across all files",
     "-", "fixed"),
    ("irrigation_status", "remove from predictors (LEAKAGE)",
     "irrigation is switched On exactly for Dry_Stress rows; it is a consequence of the target, "
     "not a cause available before the label", "leakage_check.csv (crosstab)", "fixed"),
    ("irrigation_amount_l", "remove from predictors (LEAKAGE)",
     "non-zero only when irrigation is On -> encodes Dry_Stress", "leakage_check.csv", "fixed"),
    ("water_flow_rate_l_min", "remove from predictors (LEAKAGE)",
     "non-zero only when irrigation is On -> encodes Dry_Stress", "leakage_check.csv", "fixed"),
    ("sensor_node_id, field_zone, latitude, longitude", "move to data_metadata.csv",
     "spatial identifiers are audit metadata; used only for GroupKFold diagnostics",
     "spatial_diagnostics.csv", "fixed"),
    ("battery_level_pct, signal_strength_dbm, sensor_status", "remove from predictors",
     "device-health variables describe the IoT node, not the field condition",
     "leakage_check.csv (near-chance single-feature score)", "fixed"),
    ("numeric outliers", "keep (no removal, no clipping)",
     "all values within physical limits; extremes may be genuine drought/heat events. "
     "Clipping is tested inside CV as configuration C4 (thresholds learned on train folds)",
     "Exploratory_Data.csv", "learned-in-CV"),
    ("crop_type, growth_stage", "keep raw; one-hot encoded inside the pipeline",
     "low cardinality (5 levels)", "Exploratory_Data.csv", "learned-in-CV"),
]
pd.DataFrame(decisions, columns=["column_or_row_rule", "action", "reason", "evidence",
                                 "fixed_or_learned"]).to_csv(DATA / "cleaning_decisions.csv",
                                                             index=False)

predictors = NUMERIC + CATEGORICAL
clean = df[["row_id", TIMESTAMP] + predictors + [TARGET]]
clean.to_csv(DATA / "data_clean.csv", index=False)
df[["row_id"] + METADATA_COLS + DEVICE_COLS + LEAKAGE_COLS].to_csv(DATA / "data_metadata.csv",
                                                                   index=False)
manifest = {
    "source_file": RAW_CSV.name,
    "source": "Kaggle - colabsss/precision-agriculture-monitoring-dataset",
    "source_sha256": hashlib.sha256(RAW_CSV.read_bytes()).hexdigest(),
    "n_rows_raw": len(raw), "n_rows_clean": len(clean),
    "columns_clean": list(clean.columns), "target": TARGET,
    "predictors_numeric": NUMERIC, "predictors_categorical": CATEGORICAL,
    "removed_leakage": LEAKAGE_COLS, "removed_device": DEVICE_COLS,
    "metadata_only": METADATA_COLS,
    "row_id_definition": "0-based index of the row in the original CSV file",
    "timestamp_frequency": "30 min (one observation per timestamp, see Exploratory_temporal.csv)",
    "script": "Source_Code/01_clean_eda.py", "script_version": "1.0", "random_state": SEED,
}
(DATA / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2))
print("Phase 1 done:", clean.shape)
