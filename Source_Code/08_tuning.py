"""Part 2 - Step A: hyperparameter tuning and optimization of XGBoost and LightGBM (development set only).

1. RandomizedSearchCV (30 candidates, macro-F1) on the saved 5-fold stratified split of the development
   set. The test set is never used.
2. The best candidate of each library is then re-evaluated on the common 10 folds x 3 repetitions
   (with and without balanced class weights), so it can be compared with every other model on the
   same folds. Note: the same development data served for tuning, so these CV scores are slightly
   optimistic; the unbiased estimate is the locked test set (Step B, 09_final_test.py).
3. Boosting-round curves (train vs validation log-loss) to check under/over-fitting.
4. Computational cost analysis: fit time, inference time, model size vs macro-F1.

Outputs (Results/Tables): tuning_search_xgboost.csv, tuning_search_lightgbm.csv, tuned_fold_metrics.csv,
    tuned_fold_predictions.csv, tuned_hyperparameters.csv, cost_analysis.csv, max_bin_diagnostic.csv
Outputs (Data): final_model_config.json
Outputs (Results/Figures): tuning_search.png, boosting_rounds_curve.png, cost_vs_performance.png
"""
import json
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import loguniform, randint, uniform
from sklearn.model_selection import RandomizedSearchCV
from sklearn.utils.class_weight import compute_sample_weight

from config import *
from common import *

start = datetime.now()
df, extra = load_data()
CLASSES = sorted(df[TARGET].unique())
y_all = df[TARGET].map({c: i for i, c in enumerate(CLASSES)})
dev_ids = pd.read_csv(DATA / "dev_index.csv").row_id.values
X_dev = df.loc[dev_ids, NUMERIC + CATEGORICAL]
y_dev = y_all.loc[dev_ids].values
pos = {r: i for i, r in enumerate(dev_ids)}
cv5 = [(np.array([pos[r] for r in f["train_row_ids"]]), np.array([pos[r] for r in f["validation_row_ids"]]))
       for f in json.loads((DATA / "splits_stratified_5fold.json").read_text())]

SPACES = {
    "xgboost": {
        "model__n_estimators": randint(50, 601),
        "model__learning_rate": loguniform(0.01, 0.3),
        "model__max_depth": randint(3, 11),
        "model__min_child_weight": [1, 3, 5, 10],
        "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.6, 0.4),
        "model__reg_lambda": loguniform(1e-3, 10),
        "model__reg_alpha": loguniform(1e-4, 1),
        "model__max_bin": [63, 255, 1023, 4095],   # histogram resolution: precision of split thresholds
    },
    "lightgbm": {
        "model__n_estimators": randint(50, 601),
        "model__learning_rate": loguniform(0.01, 0.3),
        "model__num_leaves": randint(8, 128),
        "model__min_child_samples": [5, 10, 20, 40, 80],
        "model__subsample": uniform(0.6, 0.4),
        "model__subsample_freq": [0, 1],
        "model__colsample_bytree": uniform(0.6, 0.4),
        "model__reg_lambda": loguniform(1e-3, 10),
        "model__reg_alpha": loguniform(1e-4, 1),
        "model__max_bin": [63, 255, 1023, 4095],
    },
}
N_ITER = 30

best = {}
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, (name, space) in zip(axes, SPACES.items()):
    search = RandomizedSearchCV(make_pipeline(name, "C1", NUMERIC), space, n_iter=N_ITER,
                                scoring="f1_macro", cv=cv5, random_state=SEED, n_jobs=1,
                                refit=False, return_train_score=True)
    search.fit(X_dev, y_dev)
    cvr = pd.DataFrame(search.cv_results_)
    keep = [c for c in cvr.columns if c.startswith("param_") or c in (
        "mean_test_score", "std_test_score", "mean_train_score", "rank_test_score", "mean_fit_time")]
    cvr = cvr[keep].sort_values("rank_test_score")
    cvr.columns = [c.replace("param_model__", "") for c in cvr.columns]
    cvr.to_csv(TAB / f"tuning_search_{name}.csv", index=False)
    params = {k.replace("model__", ""): (v.item() if hasattr(v, "item") else v)
              for k, v in search.best_params_.items()}
    best[name] = params
    print(name, "best inner-CV macro-F1 = %.4f" % search.best_score_, params, flush=True)
    ax.errorbar(cvr.mean_fit_time, cvr.mean_test_score, yerr=cvr.std_test_score, fmt="o", alpha=.7,
                color="#2c5f2d")
    ax.axhline(cvr.mean_test_score.max(), ls="--", c="#d9962b", lw=1)
    ax.set_xlabel("mean fit time per fold (s)"); ax.set_ylabel("macro-F1 (5-fold, dev)")
    ax.set_title(f"{name}: {N_ITER} random candidates")
fig.tight_layout(); fig.savefig(FIG / "tuning_search.png", dpi=120); plt.close(fig)

# ------------------------------------------------ re-evaluate tuned models on the common folds
schemes = {"stratified_10x3": json.loads((DATA / "splits_stratified.json").read_text()),
           "temporal_5": json.loads((DATA / "splits_temporal.json").read_text()),
           "group_sensor_5": json.loads((DATA / "splits_spatial_sensor.json").read_text()),
           "group_zone_5": json.loads((DATA / "splits_spatial_zone.json").read_text())}
rows, preds, hp_rows = [], [], []
for scheme, folds in schemes.items():
    for name in best:
        for weight in (["C1", "CW"] if scheme == "stratified_10x3" else ["C1"]):
            for f in folds:
                rep, fold = f.get("repeat_id", 0), f["fold_id"]
                tr, va = f["train_row_ids"], f["validation_row_ids"]
                ytr, yva = y_all.loc[tr].values, y_all.loc[va].values
                pipe = make_pipeline(name, "C1", NUMERIC, best[name])
                sw = compute_sample_weight("balanced", ytr) if weight == "CW" else None
                m, cm, pred, proba = fit_eval(pipe, df.loc[tr, NUMERIC + CATEGORICAL], ytr,
                                              df.loc[va, NUMERIC + CATEGORICAL], yva, CLASSES, sw)
                rows.append({"validation_strategy": scheme, "repeat_id": rep, "fold_id": fold,
                             "model_name": f"{name}_tuned", "preprocessing_config": weight,
                             "n_train": len(tr), "n_validation": len(va),
                             "n_features": len(NUMERIC) + len(CATEGORICAL), **m})
                if scheme == "stratified_10x3":
                    pf = pd.DataFrame(proba.round(5), columns=[f"proba_{c}" for c in CLASSES])
                    pf.insert(0, "row_id", va)
                    pf.insert(1, "y_true", [CLASSES[i] for i in yva])
                    pf.insert(2, "y_pred", [CLASSES[i] for i in pred])
                    pf["validation_strategy"], pf["repeat_id"], pf["fold_id"] = scheme, rep, fold
                    pf["model_name"], pf["preprocessing_config"] = f"{name}_tuned", weight
                    preds.append(pf)
                    for k, v in best[name].items():
                        if weight == "C1":
                            hp_rows.append({"binome_id": BINOME_ID, "model_id": f"{name}_tuned",
                                            "cv_repetition": rep, "cv_fold": fold,
                                            "hyperparameter": k, "value": str(v)})
            last = pd.DataFrame(rows[-len(folds):])
            print(f"{scheme:16s} {name}_tuned {weight}  macroF1={last.f1_macro.mean():.4f} "
                  f"±{last.f1_macro.std():.4f}", flush=True)
tf = pd.DataFrame(rows)
tf.to_csv(TAB / "tuned_fold_metrics.csv", index=False)
pd.concat(preds).to_csv(TAB / "tuned_fold_predictions.csv", index=False)
pd.DataFrame(hp_rows).to_csv(TAB / "tuned_hyperparameters.csv", index=False)

# ------------------------------------------------ final configuration (chosen on development CV only)
s = tf[tf.validation_strategy == "stratified_10x3"].groupby(["model_name", "preprocessing_config"]) \
    .f1_macro.mean()
final = {"selection_rule": "per library, keep class weighting (CW) only if it beats C1 on the 10x3 "
                           "development CV; the overall final model is the best library on that CV",
         "tuning": {"method": "RandomizedSearchCV", "n_iter": N_ITER, "scoring": "f1_macro",
                    "cv": "splits_stratified_5fold.json (development set)", "random_state": SEED},
         "models": {}}
for name in best:
    c1, cw = s[(f"{name}_tuned", "C1")], s[(f"{name}_tuned", "CW")]
    final["models"][name] = {"params": best[name], "class_weight": "balanced" if cw > c1 else None,
                             "cv_f1_macro_C1": round(c1, 5), "cv_f1_macro_CW": round(cw, 5)}
final["best_model"] = max(final["models"], key=lambda k: max(final["models"][k]["cv_f1_macro_C1"],
                                                             final["models"][k]["cv_f1_macro_CW"]))
(DATA / "final_model_config.json").write_text(json.dumps(final, indent=2))
print(json.dumps(final, indent=2))

# ------------------------------------------------ boosting-round curves (fold 0 of repetition 0)
f0 = json.loads((DATA / "splits_stratified.json").read_text())[0]
tr, va = f0["train_row_ids"], f0["validation_row_ids"]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, name in zip(axes, best):
    p = dict(best[name]); p["n_estimators"] = max(600, p["n_estimators"])
    pipe = make_pipeline(name, "C1", NUMERIC, p)
    pre = pipe.named_steps["pre"].fit(df.loc[tr, NUMERIC + CATEGORICAL])
    Xt, Xv = pre.transform(df.loc[tr, NUMERIC + CATEGORICAL]), pre.transform(df.loc[va, NUMERIC + CATEGORICAL])
    mdl = pipe.named_steps["model"]
    if name == "xgboost":
        mdl.fit(Xt, y_all.loc[tr].values, eval_set=[(Xt, y_all.loc[tr].values), (Xv, y_all.loc[va].values)],
                verbose=False)
        ev = mdl.evals_result(); trc, vac = ev["validation_0"]["mlogloss"], ev["validation_1"]["mlogloss"]
    else:
        mdl.fit(Xt, y_all.loc[tr].values, eval_set=[(Xt, y_all.loc[tr].values), (Xv, y_all.loc[va].values)],
                eval_metric="multi_logloss")
        ev = mdl.evals_result_; k = list(ev)
        trc, vac = ev[k[0]]["multi_logloss"], ev[k[1]]["multi_logloss"]
    ax.plot(trc, label="training", color="#2c5f2d"); ax.plot(vac, label="validation", color="#d9962b")
    ax.axvline(best[name]["n_estimators"], ls="--", c="grey", lw=1, label="chosen n_estimators")
    ax.set_yscale("log"); ax.set_xlabel("boosting round (number of trees)"); ax.set_ylabel("log-loss")
    ax.set_title(f"{name} (tuned): learning over boosting rounds"); ax.legend()
fig.tight_layout(); fig.savefig(FIG / "boosting_rounds_curve.png", dpi=120); plt.close(fig)

# ------------------------------------------------ computational cost analysis
base = pd.read_csv(TAB / "fold_metrics.csv")
base = base[(base.validation_strategy == "stratified_10x3") & (base.preprocessing_config == "C1")]
allm = pd.concat([base, tf[(tf.validation_strategy == "stratified_10x3") & (tf.preprocessing_config == "C1")]])
cost = allm.groupby("model_name").agg(
    f1_macro_mean=("f1_macro", "mean"), f1_macro_std=("f1_macro", "std"),
    fit_time_sec_mean=("fit_time_sec", "mean"), inference_time_sec_mean=("inference_time_sec", "mean"),
    model_size_mb=("model_size_mb", "mean"), n_validation=("n_validation", "mean")).reset_index()
cost["inference_ms_per_1000_rows"] = 1000 * cost.inference_time_sec_mean / cost.n_validation * 1000
cost = cost.drop(columns="n_validation").sort_values("f1_macro_mean")
cost.to_csv(TAB / "cost_analysis.csv", index=False)
print(cost.round(4).to_string())
fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(cost.fit_time_sec_mean, cost.f1_macro_mean, s=40 + 400 * cost.model_size_mb / cost.model_size_mb.max(),
           color="#2c5f2d", alpha=.7)
OFFSETS = {"lightgbm": (-30, -20), "xgboost": (12, -3), "lightgbm_tuned": (-75, -26), "xgboost_tuned": (6, -18)}
for _, r in cost.iterrows():
    ax.annotate(r.model_name, (r.fit_time_sec_mean, r.f1_macro_mean), textcoords="offset points",
                xytext=OFFSETS.get(r.model_name, (6, 4)), fontsize=9)
ax.set_xscale("log"); ax.set_xlabel("mean fit time per fold (s, log scale)")
ax.set_ylabel("macro-F1 (stratified 10x3)"); ax.set_title("Cost vs performance (bubble size = model size)")
fig.tight_layout(); fig.savefig(FIG / "cost_vs_performance.png", dpi=120); plt.close(fig)
# ------------------------------------------------ diagnostic: histogram resolution (max_bin), defaults otherwise
# Both libraries bin each feature into <= max_bin histogram buckets before searching splits. The labels are
# sharp thresholds (06_target_rule_check.py), so coarse bins cannot place a split exactly at e.g. 35.0 %.
diag = []
for name in ("xgboost", "lightgbm"):
    for mb in (63, 255, 1023, 4095):
        for f in [f for f in json.loads((DATA / "splits_stratified.json").read_text()) if f["repeat_id"] == 0]:
            tr, va = f["train_row_ids"], f["validation_row_ids"]
            m, _, _, _ = fit_eval(make_pipeline(name, "C1", NUMERIC, {"max_bin": mb}),
                                  df.loc[tr, NUMERIC + CATEGORICAL], y_all.loc[tr].values,
                                  df.loc[va, NUMERIC + CATEGORICAL], y_all.loc[va].values, CLASSES)
            diag.append({"model_name": name, "max_bin": mb, "fold_id": f["fold_id"], "f1_macro": m["f1_macro"],
                         "fit_time_sec": m["fit_time_sec"]})
diag = pd.DataFrame(diag).groupby(["model_name", "max_bin"]).agg(
    f1_macro_mean=("f1_macro", "mean"), f1_macro_std=("f1_macro", "std"),
    fit_time_sec_mean=("fit_time_sec", "mean")).reset_index()
diag.to_csv(TAB / "max_bin_diagnostic.csv", index=False)
print(diag.round(4).to_string())
print("Step A done in", datetime.now() - start)
