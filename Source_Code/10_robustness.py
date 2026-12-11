"""Part 2 - Step C: robustness analysis (development set; the ablation itself is 05_ablation.py).

1. Partition robustness: dispersion of macro-F1 over the 30 folds and the 3 repetitions
   (mean, std, coefficient of variation, 95% CI, min, max).
2. Validation-scheme robustness: tuned models under stratified, temporal, sensor and zone splits.
3. Sensor-noise robustness: Gaussian noise added to the validation inputs only
   (sigma = 0 ... 0.3 x the training-fold standard deviation of each sensor).
4. Period robustness: out-of-fold macro-F1 per month (development) and per month on the test set.
5. Group robustness (exploratory only, metadata unreliable): per-zone out-of-fold scores with bootstrap CI.
6. Boundary analysis: error rate as a function of the distance to the nearest label threshold.
Training-size sensitivity (assignment 6.4.2) is reserved to binome 11-12 and is not done here.

Outputs (Results/Tables): robustness_partition.csv, robustness_schemes.csv, robustness_noise.csv,
    robustness_month.csv, robustness_zone.csv, robustness_boundary.csv
Outputs (Results/Figures): robustness_folds.png, robustness_noise.png, robustness_boundary.png
"""
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight

from config import *
from common import *

df, extra = load_data()
CLASSES = sorted(df[TARGET].unique())
y_all = df[TARGET].map({c: i for i, c in enumerate(CLASSES)})
final = json.loads((DATA / "final_model_config.json").read_text())
FEATS = NUMERIC + CATEGORICAL
rng = np.random.RandomState(SEED)

base = pd.read_csv(TAB / "fold_metrics.csv")
tuned = pd.read_csv(TAB / "tuned_fold_metrics.csv")
chosen = {f"{n}_tuned": ("CW" if c["class_weight"] else "C1") for n, c in final["models"].items()}
tuned = tuned[tuned.apply(lambda r: r.preprocessing_config == chosen[r.model_name]
                          if r.validation_strategy == "stratified_10x3" else True, axis=1)]
allf = pd.concat([base[base.preprocessing_config == "C1"], tuned])

# ------------------------------------------------ 1. partition robustness
s = allf[allf.validation_strategy == "stratified_10x3"]
prow = []
for mname, g in s.groupby("model_name"):
    v = g.f1_macro.values
    reps = g.groupby("repeat_id").f1_macro.mean().values
    ci = stats.t.interval(0.95, len(v) - 1, loc=v.mean(), scale=stats.sem(v))
    prow.append({"model_id": mname, "n_folds": len(v), "f1_macro_mean": v.mean(), "f1_macro_std": v.std(ddof=1),
                 "cv_percent": 100 * v.std(ddof=1) / v.mean() if v.mean() else np.nan,
                 "ci95_lower_30folds": ci[0], "ci95_upper_30folds": ci[1], "min": v.min(), "max": v.max(),
                 "rep0_mean": reps[0], "rep1_mean": reps[1], "rep2_mean": reps[2],
                 "std_between_repetitions": reps.std(ddof=1)})
part = pd.DataFrame(prow).sort_values("f1_macro_mean")
part.to_csv(TAB / "robustness_partition.csv", index=False)
print(part.round(4).to_string())
order = [m for m in part.model_id if not m.startswith("dummy")]
fig, ax = plt.subplots(figsize=(10, 5))
ax.boxplot([s[s.model_name == m].f1_macro for m in order], vert=False, tick_labels=order)
ax.set_xlabel("macro-F1 on each of the 30 validation folds"); ax.set_title("Partition robustness (stratified 10x3)")
fig.tight_layout(); fig.savefig(FIG / "robustness_folds.png", dpi=120); plt.close(fig)

# ------------------------------------------------ 2. validation-scheme robustness
sch = allf.groupby(["model_name", "validation_strategy"]).f1_macro.agg(["mean", "std", "count"]).reset_index()
sch.to_csv(TAB / "robustness_schemes.csv", index=False)

# ------------------------------------------------ 3. sensor-noise robustness (repetition 0, 10 folds)
folds = [f for f in json.loads((DATA / "splits_stratified.json").read_text()) if f["repeat_id"] == 0]
LEVELS = [0, 0.02, 0.05, 0.1, 0.2, 0.3]
models = [("logreg", {}, None)] + [(n, c["params"], c["class_weight"]) for n, c in final["models"].items()]
nrows = []
for name, params, cw in models:
    mid = name if name == "logreg" else f"{name}_tuned"
    for f in folds:
        tr, va = f["train_row_ids"], f["validation_row_ids"]
        ytr, yva = y_all.loc[tr].values, y_all.loc[va].values
        pipe = make_pipeline(name, "C1", NUMERIC, params)
        sw = compute_sample_weight("balanced", ytr) if cw else None
        if sw is not None:
            pipe.fit(df.loc[tr, FEATS], ytr, model__sample_weight=sw)
        else:
            pipe.fit(df.loc[tr, FEATS], ytr)
        sd = df.loc[tr, NUMERIC].std().values
        for lvl in LEVELS:
            Xv = df.loc[va, FEATS].copy()
            Xv[NUMERIC] = Xv[NUMERIC].values + rng.normal(0, 1, (len(va), len(NUMERIC))) * sd * lvl
            nrows.append({"model_id": mid, "noise_sigma_x_std": lvl, "fold_id": f["fold_id"],
                          "f1_macro": f1_score(yva, pipe.predict(Xv), average="macro")})
noise = pd.DataFrame(nrows).groupby(["model_id", "noise_sigma_x_std"]).f1_macro.agg(["mean", "std"]).reset_index()
noise.to_csv(TAB / "robustness_noise.csv", index=False)
print(noise.round(4).to_string())
fig, ax = plt.subplots(figsize=(8, 5))
for mid, g in noise.groupby("model_id"):
    ax.errorbar(g.noise_sigma_x_std, g["mean"], yerr=g["std"], marker="o", label=mid, capsize=3)
ax.set_xlabel("Gaussian noise added to every sensor (x its standard deviation)")
ax.set_ylabel("macro-F1 (10 folds, repetition 0)"); ax.set_title("Robustness to sensor noise"); ax.legend()
fig.tight_layout(); fig.savefig(FIG / "robustness_noise.png", dpi=120); plt.close(fig)

# ------------------------------------------------ 4/5/6 on out-of-fold predictions (repetition 0)
oof = pd.read_csv(TAB / "tuned_fold_predictions.csv")
oof = oof[oof.apply(lambda r: r.preprocessing_config == chosen[r.model_name], axis=1) & (oof.repeat_id == 0)]
meta = pd.read_csv(DATA / "data_metadata.csv")[["row_id", "field_zone"]]
oof = oof.merge(df[["row_id", TIMESTAMP, "soil_moisture_pct", "air_temperature_c", "relative_humidity_pct"]]
                .reset_index(drop=True), on="row_id").merge(meta, on="row_id")
oof["month"] = pd.to_datetime(oof[TIMESTAMP]).dt.to_period("M").astype(str)
mrows, zrows = [], []
for mid, g in oof.groupby("model_name"):
    for mo, h in g.groupby("month"):
        mrows.append({"model_id": mid, "partition": "development (OOF)", "month": mo, "n": len(h),
                      "f1_macro": f1_score(h.y_true, h.y_pred, average="macro")})
    for z, h in g.groupby("field_zone"):
        bs = [f1_score(h.y_true.values[i], h.y_pred.values[i], average="macro")
              for i in (rng.randint(0, len(h), len(h)) for _ in range(500))]
        zrows.append({"model_id": mid, "field_zone": z, "n": len(h),
                      "f1_macro": f1_score(h.y_true, h.y_pred, average="macro"),
                      "ci95_lower": np.percentile(bs, 2.5), "ci95_upper": np.percentile(bs, 97.5),
                      "note": "zone labels are not stable locations: exploratory only"})
tm = pd.read_csv(TAB / "test_by_month.csv").assign(partition="final test")
month = pd.concat([pd.DataFrame(mrows), tm[["model_id", "partition", "month", "n", "f1_macro"]]])
month.to_csv(TAB / "robustness_month.csv", index=False)
pd.DataFrame(zrows).to_csv(TAB / "robustness_zone.csv", index=False)

d = pd.concat([(oof.soil_moisture_pct - 35).abs(), (oof.air_temperature_c - 32).abs(),
               (oof.air_temperature_c - 34).abs(), (oof.relative_humidity_pct - 80).abs(),
               (oof.relative_humidity_pct - 85).abs(),
               # three further thresholds of the Adverse class, recovered in 06_target_rule_check.py
               (oof.air_temperature_c - 20).abs(), (oof.relative_humidity_pct - 45).abs(),
               (oof.soil_moisture_pct - 70).abs()], axis=1).min(1)
oof["dist"] = d.values
edges = [0, 0.1, 0.25, 0.5, 1, 2, 5, np.inf]
oof["dist_bin"] = pd.cut(oof.dist, edges, right=False).astype(str)
oof["error"] = (oof.y_true != oof.y_pred).astype(int)
bnd = oof.groupby(["model_name", "dist_bin"], sort=False).agg(n=("error", "size"), errors=("error", "sum"),
                                                             error_rate=("error", "mean")).reset_index()
bnd.to_csv(TAB / "robustness_boundary.csv", index=False)
print(bnd.to_string())
fig, ax = plt.subplots(figsize=(9, 5))
for mid, g in bnd.groupby("model_name"):
    g = g.set_index("dist_bin").reindex(pd.cut(pd.Series([.05, .2, .3, .7, 1.5, 3, 9]), edges, right=False).astype(str))
    ax.plot(range(len(g)), 100 * g.error_rate, marker="o", label=mid)
    ax.set_xticks(range(len(g))); ax.set_xticklabels(g.index, rotation=20)
ax.set_xlabel("distance to the nearest label threshold (sensor units)")
ax.set_ylabel("error rate (%)"); ax.set_title("Errors happen almost only next to a threshold"); ax.legend()
fig.tight_layout(); fig.savefig(FIG / "robustness_boundary.png", dpi=120); plt.close(fig)
print("Step C robustness done")
