"""Phase 4 / Step 11 - Train and compare models with cross-validation (development set only).

Models : B1 dummy_most_frequent, B2 dummy_stratified, B3 naive_bayes, B4 decision_tree,
         logreg (reference), xgboost, lightgbm
Configs: C1 basic | C3 scaling (boosting, to show trees don't need it) | C4 outlier clipping
         | C5 temporal feature engineering | CW class weighting (C1 + balanced sample weights)
Schemes: stratified 10x3 (main), stratified 5 (Step 11 reference), temporal TimeSeriesSplit 5 (gap 48),
         GroupKFold 5 by sensor_node_id, GroupKFold 5 by field_zone
The final test set is NOT touched here.
"""
import json
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.utils.class_weight import compute_sample_weight

from config import *
from common import *

start = datetime.now()
df, extra = load_data()
dev_ids = pd.read_csv(DATA / "dev_index.csv").row_id.values
dev = df.loc[dev_ids]
CLASSES = sorted(df[TARGET].unique())
y_all = df[TARGET].map({c: i for i, c in enumerate(CLASSES)})

schemes = {"stratified_10x3": json.loads((DATA / "splits_stratified.json").read_text()),
           "stratified_5": json.loads((DATA / "splits_stratified_5fold.json").read_text()),
           "temporal_5": json.loads((DATA / "splits_temporal.json").read_text()),
           "group_sensor_5": json.loads((DATA / "splits_spatial_sensor.json").read_text()),
           "group_zone_5": json.loads((DATA / "splits_spatial_zone.json").read_text())}

# (model, config) experiments per scheme
MAIN = [("dummy_most_frequent", "C1"), ("dummy_stratified", "C1"), ("naive_bayes", "C1"),
        ("decision_tree", "C1"), ("logreg", "C1"), ("logreg", "C5")]
for m in ("xgboost", "lightgbm"):
    MAIN += [(m, "C1"), (m, "C3"), (m, "C4"), (m, "C5"), (m, "CW")]
OTHER = [("dummy_most_frequent", "C1"), ("decision_tree", "C1"), ("logreg", "C1"), ("xgboost", "C1"), ("xgboost", "C5"),
         ("lightgbm", "C1"), ("lightgbm", "C5")]

fold_rows, pred_frames, hp_rows, cms = [], [], [], {}
for scheme, folds in schemes.items():
    exps = MAIN if scheme == "stratified_10x3" else OTHER
    for model_name, config in exps:
        feats = features_for(config, extra)
        cm_sum = np.zeros((len(CLASSES),) * 2, dtype=int)
        for f in folds:
            rep, fold = f.get("repeat_id", 0), f["fold_id"]
            tr, va = f["train_row_ids"], f["validation_row_ids"]
            Xtr, Xva = df.loc[tr, feats + CATEGORICAL], df.loc[va, feats + CATEGORICAL]
            ytr, yva = y_all.loc[tr].values, y_all.loc[va].values
            pipe = make_pipeline(model_name, "C1" if config == "CW" else config, feats)
            sw = compute_sample_weight("balanced", ytr) if config == "CW" else None
            m, cm, pred, proba = fit_eval(pipe, Xtr, ytr, Xva, yva, CLASSES, sw)
            cm_sum += cm
            fold_rows.append({"validation_strategy": scheme, "repeat_id": rep, "fold_id": fold,
                              "model_name": model_name, "preprocessing_config": config,
                              "n_train": len(tr), "n_validation": len(va),
                              "n_features": len(feats) + len(CATEGORICAL), **m})
            if model_name in ("xgboost", "lightgbm", "logreg", "decision_tree"):
                pf = pd.DataFrame(proba.round(4), columns=[f"proba_{c}" for c in CLASSES])
                pf.insert(0, "row_id", va)
                pf.insert(1, "y_true", [CLASSES[i] for i in yva])
                pf.insert(2, "y_pred", [CLASSES[i] for i in pred])
                pf["validation_strategy"], pf["repeat_id"], pf["fold_id"] = scheme, rep, fold
                pf["model_name"], pf["preprocessing_config"] = model_name, config
                pred_frames.append(pf)
            for k, v in pipe.named_steps["model"].get_params().items():
                if model_name in ("xgboost", "lightgbm", "logreg") and v is not None and \
                        k in ("n_estimators", "learning_rate", "max_depth", "num_leaves",
                              "reg_alpha", "reg_lambda", "subsample", "colsample_bytree", "C",
                              "penalty", "solver", "max_iter", "random_state", "tree_method"):
                    hp_rows.append({"binome_id": BINOME_ID, "model_id": model_name,
                                    "config": config, "cv_scheme": scheme, "cv_repetition": rep,
                                    "cv_fold": fold, "hyperparameter": k, "value": str(v)})
        cms[(scheme, model_name, config)] = cm_sum
        last = pd.DataFrame(fold_rows[-len(folds):])
        print(f"{scheme:16s} {model_name:20s} {config}  macroF1={last.f1_macro.mean():.4f}"
              f" ±{last.f1_macro.std():.4f}  balAcc={last.balanced_accuracy.mean():.4f}"
              f"  fit={last.fit_time_sec.mean():.2f}s", flush=True)

fm = pd.DataFrame(fold_rows)
fm.to_csv(TAB / "fold_metrics.csv", index=False)
pd.concat(pred_frames).to_csv(TAB / "fold_predictions.csv", index=False)
pd.DataFrame(hp_rows).to_csv(TAB / "part_hyperparameters_cv.csv", index=False)

agg_metrics = ["accuracy", "f1_macro", "f1_weighted", "balanced_accuracy", "auc_roc", "pr_auc",
               "fit_time_sec", "inference_time_sec"]
comp = fm.groupby(["validation_strategy", "model_name", "preprocessing_config"])[agg_metrics] \
    .agg(["mean", "std"])
comp.columns = [f"{a}_{b}" for a, b in comp.columns]
comp["n_folds"] = fm.groupby(["validation_strategy", "model_name", "preprocessing_config"]).size()
comp = comp.reset_index().sort_values(["validation_strategy", "f1_macro_mean"],
                                      ascending=[True, False])
comp.to_csv(TAB / "compare_cv_results.csv", index=False)

# ---------------- results.csv in the instructor's standardized format (fold level)
std_metrics = ["f1_macro", "balanced_accuracy", "auc_roc", "pr_auc", "accuracy",
               "precision_macro", "recall_macro", "specificity", "f1_weighted"]
res = []
for _, r in fm.iterrows():
    for met in std_metrics:
        res.append({"binome_id": BINOME_ID,
                    "model_id": f"{r.model_name}_{r.preprocessing_config}",
                    "model_family": model_family(r.model_name), "dataset_split": "validation",
                    "cv_scheme": r.validation_strategy, "cv_repetition": r.repeat_id,
                    "cv_fold": r.fold_id, "niveau": "fold", "metric": met, "value": r[met],
                    "std": np.nan, "ci_lower": np.nan, "ci_upper": np.nan,
                    "n_samples": r.n_validation, "train_size": 1.0, "random_state": SEED,
                    "fit_time_sec": r.fit_time_sec, "inference_time_sec": r.inference_time_sec,
                    "model_size_mb": r.model_size_mb, "n_features": r.n_features,
                    "notes": f"config={r.preprocessing_config}"})
pd.DataFrame(res).to_csv(TAB / "part_results_cv.csv", index=False)

end = datetime.now()
exp = [{"binome_id": BINOME_ID, "model_id": f"{m}_{c}",
        "description": f"{m} with preprocessing {c}, default hyperparameters",
        "pipeline_hash": pipeline_hash(make_pipeline(m, "C1" if c == "CW" else c, features_for(c, extra))),
        "library_versions": library_versions(),
        "start_time": start.isoformat(timespec="seconds"),
        "end_time": end.isoformat(timespec="seconds"), "git_commit": git_commit(), "notes": "04_train_cv.py"}
       for m, c in MAIN]
pd.DataFrame(exp).to_csv(TAB / "part_experiments_cv.csv", index=False)

# ---------------- figures
for key in [("stratified_10x3", "xgboost", "C1"), ("stratified_10x3", "lightgbm", "C1"),
            ("stratified_10x3", "logreg", "C1"), ("temporal_5", "xgboost", "C1")]:
    cm = cms[key]
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cmn, annot=cm, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES,
                ax=ax, cbar_kws={"label": "row-normalized recall"})
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(f"Confusion matrix (summed over folds)\n{key[1]} {key[2]} - {key[0]}")
    fig.tight_layout(); fig.savefig(FIG / f"confusion_matrix_{key[1]}_{key[2]}_{key[0]}.png", dpi=120)
    plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
s = fm[fm.validation_strategy == "stratified_10x3"].copy()
s["experiment"] = s.model_name + " " + s.preprocessing_config
order = s.groupby("experiment").f1_macro.mean().sort_values().index
sns.boxplot(data=s, y="experiment", x="f1_macro", order=order, ax=axes[0])
axes[0].set_title("Macro-F1 over 30 folds (stratified 10x3)")
o = fm[fm.preprocessing_config == "C1"]
sns.barplot(data=o, x="model_name", y="f1_macro", hue="validation_strategy", ax=axes[1],
            errorbar="sd")
axes[1].set_title("Macro-F1 by validation strategy (C1)"); axes[1].tick_params(axis="x", rotation=20)
fig.tight_layout(); fig.savefig(FIG / "cv_results_comparison.png", dpi=120); plt.close(fig)
print(comp[["validation_strategy", "model_name", "preprocessing_config", "f1_macro_mean",
            "f1_macro_std", "balanced_accuracy_mean", "fit_time_sec_mean"]].round(4).to_string())
print("Step 11 done in", end - start)
