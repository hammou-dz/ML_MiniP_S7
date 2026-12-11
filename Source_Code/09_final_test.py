"""Part 2 - Step B: train on the WHOLE development set with the chosen hyperparameters and evaluate
ONCE on the untouched final test set (2,952 rows, Sep 8 -> Nov 8 2024, after a 24 h gap).

Every choice (features, preprocessing, hyperparameters, class weighting) was fixed before this script
on the development set only (Data/final_model_config.json). Nothing here feeds back into a choice.

Also produced: bootstrap 95% CIs on the test set, per-class report, misclassified examples with their
distance to the label thresholds, per-month scores, McNemar tests, and the optional calibration
extension (Brier score, ECE, reliability curves, Platt vs isotonic).

Outputs (Results/Tables): test_results.csv, test_per_class.csv, test_predictions.csv,
    test_misclassified.csv, test_by_month.csv, test_mcnemar.csv, calibration_results.csv
Outputs (Results/Figures): confusion_matrix_test_<model>.png, calibration_curves.png
"""
import json
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import binomtest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight

from config import *
from common import *

start = datetime.now()
df, extra = load_data()
CLASSES = sorted(df[TARGET].unique())
y_all = df[TARGET].map({c: i for i, c in enumerate(CLASSES)})
dev_ids = pd.read_csv(DATA / "dev_index.csv").row_id.values
test_ids = pd.read_csv(DATA / "test_index.csv").row_id.values
assert not set(dev_ids) & set(test_ids)
FEATS = NUMERIC + CATEGORICAL
Xd, yd = df.loc[dev_ids, FEATS], y_all.loc[dev_ids].values
Xt, yt = df.loc[test_ids, FEATS], y_all.loc[test_ids].values
final = json.loads((DATA / "final_model_config.json").read_text())

MODELS = [("dummy_most_frequent", {}, None), ("dummy_stratified", {}, None), ("naive_bayes", {}, None),
          ("decision_tree", {}, None), ("logreg", {}, None), ("xgboost", {}, None), ("lightgbm", {}, None)]
for name, cfg in final["models"].items():
    MODELS.append((f"{name}_tuned", cfg["params"], cfg["class_weight"]))

rng = np.random.RandomState(SEED)
B = 1000
boot_idx = [rng.randint(0, len(yt), len(yt)) for _ in range(B)]
rows, per_class, preds, fitted = [], [], {}, {}
for model_id, params, cw in MODELS:
    pipe = make_pipeline(model_id.replace("_tuned", ""), "C1", NUMERIC, params)
    sw = compute_sample_weight("balanced", yd) if cw == "balanced" else None
    m, cm, pred, proba = fit_eval(pipe, Xd, yd, Xt, yt, CLASSES, sw)
    fitted[model_id], preds[model_id] = pipe, (pred, proba)
    bf = [f1_score(yt[i], pred[i], average="macro") for i in boot_idx]
    bb = [balanced_accuracy_score(yt[i], pred[i]) for i in boot_idx]
    m["f1_macro_ci_lower"], m["f1_macro_ci_upper"] = np.percentile(bf, [2.5, 97.5])
    m["balanced_accuracy_ci_lower"], m["balanced_accuracy_ci_upper"] = np.percentile(bb, [2.5, 97.5])
    onehot = np.eye(len(CLASSES))[yt]
    m["brier_score"] = float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))
    conf, correct = proba.max(1), (pred == yt)
    bins = np.linspace(0, 1, 16)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (conf > lo) & (conf <= hi)
        if sel.any():
            ece += sel.mean() * abs(correct[sel].mean() - conf[sel].mean())
    m["ece"] = ece
    rows.append({"model_id": model_id, "model_family": model_family(model_id),
                 "class_weight": cw or "none", "n_train": len(yd), "n_test": len(yt), **m})
    for i, c in enumerate(CLASSES):
        per_class.append({"model_id": model_id, "class": c, "support": int((yt == i).sum()),
                          "precision": m[f"precision_{c}"], "recall": m[f"recall_{c}"], "f1": m[f"f1_{c}"]})
    print(f"TEST {model_id:20s} macroF1={m['f1_macro']:.4f} [{m['f1_macro_ci_lower']:.4f}, "
          f"{m['f1_macro_ci_upper']:.4f}]  balAcc={m['balanced_accuracy']:.4f}", flush=True)
res = pd.DataFrame(rows)
res.to_csv(TAB / "test_results.csv", index=False)
pd.DataFrame(per_class).to_csv(TAB / "test_per_class.csv", index=False)

# ------------------------------------------------ predictions, confusion matrices, errors
best = final["best_model"] + "_tuned"
tdf = df.loc[test_ids]
out = []
for mid in ("xgboost_tuned", "lightgbm_tuned", "decision_tree", "xgboost", "lightgbm", "logreg"):
    pred, proba = preds[mid]
    pf = pd.DataFrame(proba.round(5), columns=[f"proba_{c}" for c in CLASSES])
    pf.insert(0, "row_id", test_ids); pf.insert(1, TIMESTAMP, tdf[TIMESTAMP].values)
    pf.insert(2, "y_true", [CLASSES[i] for i in yt]); pf.insert(3, "y_pred", [CLASSES[i] for i in pred])
    pf["model_id"] = mid
    out.append(pf)
    cm = pd.crosstab(pd.Categorical(pf.y_true, CLASSES), pd.Categorical(pf.y_pred, CLASSES), dropna=False).values
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm / cm.sum(1, keepdims=True), annot=cm, fmt="d", cmap="Greens", xticklabels=CLASSES,
                yticklabels=CLASSES, ax=ax, cbar_kws={"label": "row-normalized recall"})
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(f"Final TEST set (n={len(yt)}): {mid}")
    fig.tight_layout(); fig.savefig(FIG / f"confusion_matrix_test_{mid}.png", dpi=120); plt.close(fig)
pd.concat(out).to_csv(TAB / "test_predictions.csv", index=False)

# distance of each row to the nearest label threshold (see 06_target_rule_check.py)
def threshold_distance(d):
    return pd.DataFrame({
        "dist_soil_moisture_35": (d.soil_moisture_pct - 35).abs(),
        "dist_temp_32": (d.air_temperature_c - 32).abs(), "dist_temp_34": (d.air_temperature_c - 34).abs(),
        "dist_humidity_80": (d.relative_humidity_pct - 80).abs(),
        "dist_humidity_85": (d.relative_humidity_pct - 85).abs(),
        # three further thresholds of the Adverse class, recovered in 06_target_rule_check.py
        "dist_temp_20": (d.air_temperature_c - 20).abs(), "dist_humidity_45": (d.relative_humidity_pct - 45).abs(),
        "dist_soil_moisture_70": (d.soil_moisture_pct - 70).abs()}, index=d.index)

# errors of the final model and, because it may make none, of the other tree models and the reference
dist = threshold_distance(tdf)
mis_all = []
for mid in (best, "lightgbm_tuned", "decision_tree", "xgboost", "lightgbm", "logreg"):
    pred, proba = preds[mid]
    wrong = pred != yt
    mis = tdf.loc[wrong, ["row_id", TIMESTAMP, "air_temperature_c", "relative_humidity_pct", "soil_moisture_pct",
                          "crop_type", "growth_stage"]].copy()
    mis["y_true"] = [CLASSES[i] for i in yt[wrong]]
    mis["y_pred"] = [CLASSES[i] for i in pred[wrong]]
    mis["confidence"] = proba[wrong].max(1).round(4)
    mis["nearest_threshold_distance"] = dist.loc[wrong].min(1).round(3).values
    mis["model_id"] = mid
    mis_all.append(mis)
    print(f"{mid}: {wrong.sum()} test errors; median distance to nearest threshold = "
          f"{mis.nearest_threshold_distance.median() if wrong.any() else float('nan'):.3f} "
          f"(all rows: {dist.min(1).median():.3f})")
pd.concat(mis_all).drop_duplicates(["row_id", "model_id"]).to_csv(TAB / "test_misclassified.csv", index=False)

# ------------------------------------------------ per-month scores on the test set
month = tdf[TIMESTAMP].dt.to_period("M").astype(str).values
mrows = []
for mid in ("xgboost_tuned", "lightgbm_tuned", "logreg"):
    p = preds[mid][0]
    for mo in sorted(set(month)):
        s = month == mo
        mrows.append({"model_id": mid, "month": mo, "n": int(s.sum()),
                      "f1_macro": f1_score(yt[s], p[s], average="macro"),
                      "balanced_accuracy": balanced_accuracy_score(yt[s], p[s])})
pd.DataFrame(mrows).to_csv(TAB / "test_by_month.csv", index=False)

# ------------------------------------------------ McNemar (exact) on the same test rows
mc = []
pairs = [("xgboost_tuned", "lightgbm_tuned"), ("xgboost_tuned", "logreg"), ("lightgbm_tuned", "logreg"),
         ("xgboost_tuned", "decision_tree"), ("lightgbm_tuned", "decision_tree"),
         ("xgboost_tuned", "xgboost"), ("lightgbm_tuned", "lightgbm")]
for a, b in pairs:
    ca, cb = preds[a][0] == yt, preds[b][0] == yt
    n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    mc.append({"model_a": a, "model_b": b, "a_right_b_wrong": n01, "a_wrong_b_right": n10,
               "p_value": p, "test_used": "mcnemar_exact"})
pd.DataFrame(mc).to_csv(TAB / "test_mcnemar.csv", index=False)

# ------------------------------------------------ optional extension: calibration (Platt vs isotonic)
cal_rows = []
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, name in zip(axes, final["models"]):
    cfg = final["models"][name]
    variants = {"uncalibrated": fitted[f"{name}_tuned"]}
    for method in ("sigmoid", "isotonic"):
        cal = CalibratedClassifierCV(make_pipeline(name, "C1", NUMERIC, cfg["params"]), method=method, cv=5)
        cal.fit(Xd, yd)
        variants[{"sigmoid": "platt", "isotonic": "isotonic"}[method]] = cal
    for vname, mdl in variants.items():
        pr = mdl.predict_proba(Xt)
        conf, correct = pr.max(1), pr.argmax(1) == yt
        bins = np.linspace(0, 1, 16)
        ece, xs, ys = 0.0, [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            sel = (conf > lo) & (conf <= hi)
            if sel.any():
                ece += sel.mean() * abs(correct[sel].mean() - conf[sel].mean())
                xs.append(conf[sel].mean()); ys.append(correct[sel].mean())
        brier = float(np.mean(np.sum((pr - np.eye(len(CLASSES))[yt]) ** 2, axis=1)))
        cal_rows.append({"model_id": f"{name}_tuned", "calibration": vname, "brier_score": brier,
                         "ece": ece, "f1_macro": f1_score(yt, pr.argmax(1), average="macro")})
        ax.plot(xs, ys, marker="o", label=f"{vname} (ECE={ece:.4f})")
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1)
    ax.set_xlim(0.3, 1.01); ax.set_ylim(0.3, 1.01)
    ax.set_xlabel("predicted confidence (top class)"); ax.set_ylabel("observed accuracy")
    ax.set_title(f"Reliability on the test set: {name} (tuned)"); ax.legend()
fig.tight_layout(); fig.savefig(FIG / "calibration_curves.png", dpi=120); plt.close(fig)
pd.DataFrame(cal_rows).to_csv(TAB / "calibration_results.csv", index=False)
print(pd.DataFrame(cal_rows).round(5).to_string())
print(res[["model_id", "f1_macro", "f1_macro_ci_lower", "f1_macro_ci_upper", "balanced_accuracy",
           "auc_roc", "brier_score", "ece"]].round(4).to_string())
print("Step B done in", datetime.now() - start)
