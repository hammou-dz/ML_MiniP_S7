"""Consolidation: write the instructor's 7 standardized CSV files into Results/B09-10/.

  Exploratory_Data.csv      (written by 01_clean_eda.py)
  Exploratory_temporal.csv  (written by 02_temporal_spatial.py)
  results.csv               fold rows (04 + 08) + repetition/global aggregates + final test rows (09)
  hyperparameters.csv       per model and per fold (+ final fit on the whole development set: -1/-1)
  feature_importance.csv    permutation / shap / gain per fold (12)
  comparisons.csv           (written by 11_statistical_tests.py)
  experiments.csv           metadata of every experiment (pipeline hash, versions, times, git commit)
Format: UTF-8, comma separator, decimal point. Aggregates are marked in `notes` as computed by B09-10
for its own report (binome 15 recomputes them in results/consolidated/).
"""
import json

import numpy as np
import pandas as pd
from scipy import stats

from config import *
from common import NUMERIC, make_pipeline, pipeline_hash, library_versions, git_commit, model_family

SCHEMA = {
    "results.csv": ["binome_id", "model_id", "model_family", "dataset_split", "cv_scheme", "cv_repetition",
                    "cv_fold", "niveau", "metric", "value", "std", "ci_lower", "ci_upper", "n_samples",
                    "train_size", "random_state", "fit_time_sec", "inference_time_sec", "model_size_mb",
                    "n_features", "notes"],
    "hyperparameters.csv": ["binome_id", "model_id", "cv_repetition", "cv_fold", "hyperparameter", "value"],
    "feature_importance.csv": ["binome_id", "model_id", "cv_repetition", "cv_fold", "method", "feature",
                               "importance", "rank"],
    "comparisons.csv": ["comparison_id", "binome_id", "model_a", "model_b", "metric", "mean_a", "mean_b", "delta",
                        "delta_ci_lower", "delta_ci_upper", "effect_size", "p_value", "p_value_corrected",
                        "test_used", "significant", "practically_relevant", "notes"],
    "experiments.csv": ["binome_id", "model_id", "description", "pipeline_hash", "library_versions", "start_time",
                        "end_time", "git_commit", "notes"],
}
METRICS = ["f1_macro", "balanced_accuracy", "auc_roc", "pr_auc", "accuracy", "precision_macro", "recall_macro",
           "specificity", "f1_weighted"]
final = json.loads((DATA / "final_model_config.json").read_text())

# ------------------------------------------------ results.csv
fold = pd.read_csv(TAB / "part_results_cv.csv")
tf = pd.read_csv(TAB / "tuned_fold_metrics.csv")
trows = []
for _, r in tf.iterrows():
    for met in METRICS:
        trows.append({"binome_id": BINOME_ID, "model_id": f"{r.model_name}_{r.preprocessing_config}",
                      "model_family": "boosting", "dataset_split": "validation", "cv_scheme": r.validation_strategy,
                      "cv_repetition": r.repeat_id, "cv_fold": r.fold_id, "niveau": "fold", "metric": met,
                      "value": r[met], "std": np.nan, "ci_lower": np.nan, "ci_upper": np.nan,
                      "n_samples": r.n_validation, "train_size": 1.0, "random_state": SEED,
                      "fit_time_sec": r.fit_time_sec, "inference_time_sec": r.inference_time_sec,
                      "model_size_mb": r.model_size_mb, "n_features": r.n_features,
                      "notes": f"tuned hyperparameters (08_tuning.py); config={r.preprocessing_config}"})
fold = pd.concat([fold, pd.DataFrame(trows)], ignore_index=True)

agg = []
note = "aggregate computed by B09-10 for its own report"
for (mid, scheme, met), g in fold.groupby(["model_id", "cv_scheme", "metric"]):
    first = g.iloc[0]
    common_cols = {"binome_id": BINOME_ID, "model_id": mid, "model_family": first.model_family,
                   "dataset_split": "validation", "cv_scheme": scheme, "metric": met, "train_size": 1.0,
                   "random_state": SEED, "n_features": first.n_features}
    if scheme == "stratified_10x3":
        reps = []
        for rep, h in g.groupby("cv_repetition"):
            v = h.value.values
            ci = stats.t.interval(0.95, len(v) - 1, loc=v.mean(), scale=stats.sem(v)) if v.std() > 0 else (v.mean(),) * 2
            reps.append(v.mean())
            agg.append({**common_cols, "cv_repetition": rep, "cv_fold": -1, "niveau": "repetition",
                        "value": v.mean(), "std": v.std(ddof=1), "ci_lower": ci[0], "ci_upper": ci[1],
                        "n_samples": h.n_samples.sum(), "fit_time_sec": h.fit_time_sec.mean(),
                        "inference_time_sec": h.inference_time_sec.mean(), "model_size_mb": h.model_size_mb.mean(),
                        "notes": f"{note}: mean of 10 folds; std and Student-t CI over the 10 folds"})
        v = np.array(reps)
        note_g = f"{note}: mean of the 3 repetition scores; std and Student-t CI (df=2) over repetitions"
    else:
        v = g.value.values
        note_g = f"{note}: mean of {len(v)} folds; std and Student-t CI over folds"
    ci = stats.t.interval(0.95, len(v) - 1, loc=v.mean(), scale=stats.sem(v)) if np.std(v) > 0 else (v.mean(),) * 2
    agg.append({**common_cols, "cv_repetition": -1, "cv_fold": -1, "niveau": "global", "value": v.mean(),
                "std": v.std(ddof=1), "ci_lower": ci[0], "ci_upper": ci[1], "n_samples": g.n_samples.sum(),
                "fit_time_sec": g.fit_time_sec.mean(), "inference_time_sec": g.inference_time_sec.mean(),
                "model_size_mb": g.model_size_mb.mean(), "notes": note_g})

test = pd.read_csv(TAB / "test_results.csv")
for _, r in test.iterrows():
    for met in METRICS + ["brier_score", "ece"]:
        lo = r.get(f"{met}_ci_lower", np.nan)
        hi = r.get(f"{met}_ci_upper", np.nan)
        agg.append({"binome_id": BINOME_ID, "model_id": r.model_id, "model_family": r.model_family,
                    "dataset_split": "test", "cv_scheme": "holdout_final_test", "cv_repetition": -1, "cv_fold": -1,
                    "niveau": "global", "metric": met, "value": r[met], "std": np.nan, "ci_lower": lo,
                    "ci_upper": hi, "n_samples": r.n_test, "train_size": 1.0, "random_state": SEED,
                    "fit_time_sec": r.fit_time_sec, "inference_time_sec": r.inference_time_sec,
                    "model_size_mb": r.model_size_mb, "n_features": len(NUMERIC) + 2,
                    "notes": "trained once on the whole development set, evaluated once on the locked test set; "
                             "CI = bootstrap 1000 resamples" + (f"; class_weight={r.class_weight}" if r.class_weight != "none" else "")})
results = pd.concat([fold, pd.DataFrame(agg)], ignore_index=True)[SCHEMA["results.csv"]]
results.to_csv(STD / "results.csv", index=False)

# ------------------------------------------------ hyperparameters.csv
hp = pd.read_csv(TAB / "part_hyperparameters_cv.csv")
hp = hp[hp.cv_scheme == "stratified_10x3"].assign(model_id=lambda d: d.model_id + "_" + d.config)
th = pd.read_csv(TAB / "tuned_hyperparameters.csv")
extra = []
for name, cfg in final["models"].items():
    for k, v in {**cfg["params"], "class_weight": cfg["class_weight"] or "none", "random_state": SEED}.items():
        extra.append({"binome_id": BINOME_ID, "model_id": f"{name}_tuned", "cv_repetition": -1, "cv_fold": -1,
                      "hyperparameter": k, "value": str(v)})
pd.concat([hp, th, pd.DataFrame(extra)], ignore_index=True)[SCHEMA["hyperparameters.csv"]] \
    .to_csv(STD / "hyperparameters.csv", index=False)

# ------------------------------------------------ feature_importance.csv
pd.read_csv(TAB / "feature_importance_folds.csv")[SCHEMA["feature_importance.csv"]] \
    .to_csv(STD / "feature_importance.csv", index=False)

# ------------------------------------------------ experiments.csv
runs = pd.read_csv(TAB / "script_runs.csv").set_index("script") if (TAB / "script_runs.csv").exists() else None


def when(script):
    if runs is None or script not in runs.index:
        return "", ""
    return runs.loc[script, "start_time"], runs.loc[script, "end_time"]


exp = pd.read_csv(TAB / "part_experiments_cv.csv")
commit, versions = git_commit(), library_versions()
rows = []
for name, cfg in final["models"].items():
    h = pipeline_hash(make_pipeline(name, "C1", NUMERIC, cfg["params"]))
    for script, mid, desc in [
            ("08_tuning.py", f"{name}_tuned", f"RandomizedSearchCV (30 candidates, macro-F1, 5-fold dev) then 10x3 CV; "
                                              f"params={json.dumps(cfg['params'])}"),
            ("09_final_test.py", f"{name}_tuned_final_test", "refit on whole development set, single evaluation on "
                                                             "the locked test set; bootstrap CI; calibration extension"),
            ("10_robustness.py", f"{name}_tuned_robustness", "fold dispersion, schemes, sensor noise, month, zone, "
                                                             "distance-to-threshold analysis"),
            ("12_explainability.py", f"{name}_tuned_explainability", "permutation importance (10 repeats) + TreeSHAP + "
                                                                     "gain on 30 folds; ranking stability; local explanations")]:
        s, e = when(script)
        rows.append({"binome_id": BINOME_ID, "model_id": mid, "description": desc, "pipeline_hash": h,
                     "library_versions": versions, "start_time": s, "end_time": e, "git_commit": commit,
                     "notes": script})
for script, mid, desc in [("05_ablation.py", "ablation_xgboost_lightgbm",
                           "n_estimators x learning_rate and max_depth / num_leaves, stratified 10x3, C1"),
                          ("11_statistical_tests.py", "statistical_tests",
                           "Wilcoxon (3 repetitions) + permutation/bootstrap (30 folds) + Friedman + McNemar, Holm")]:
    s, e = when(script)
    rows.append({"binome_id": BINOME_ID, "model_id": mid, "description": desc, "pipeline_hash": "",
                 "library_versions": versions, "start_time": s, "end_time": e, "git_commit": commit, "notes": script})
s, e = when("04_train_cv.py")
if s:
    exp["start_time"], exp["end_time"] = s, e
exp["git_commit"] = commit
pd.concat([exp, pd.DataFrame(rows)], ignore_index=True)[SCHEMA["experiments.csv"]] \
    .to_csv(STD / "experiments.csv", index=False)

# ------------------------------------------------ schema check
for fname, cols in SCHEMA.items():
    got = list(pd.read_csv(STD / fname, nrows=1).columns)
    assert got == cols, (fname, got)
for fname in ("Exploratory_Data.csv", "Exploratory_temporal.csv"):
    assert (STD / fname).exists(), fname
print("Results/B09-10:", sorted(p.name for p in STD.glob("*.csv")))
print("results.csv rows:", len(results))
