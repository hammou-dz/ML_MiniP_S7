"""Part 2 - Step E: explainability and explanation stability (assignment 6.5), development set only.

Global importance on every validation fold of the 10x3 protocol (30 folds):
  - permutation importance (scikit-learn, 10 repeats, macro-F1) for tuned XGBoost, tuned LightGBM and the
    logistic-regression reference;
  - TreeSHAP (exact Shapley values computed by XGBoost / LightGBM themselves: pred_contribs) for the two
    boosting models, mean |SHAP| per original feature (one-hot columns summed back);
  - gain importance of the boosting models (total split gain, normalised to sum 1).
Ranking stability: Spearman rho and top-k overlap / Jaccard between folds, between repetitions and between
models/methods (thresholds from the assignment: rho > 0.8, top-10 overlap > 70%).
Local explanations: three categories of out-of-fold examples (confident & correct, confident & wrong,
uncertain), mean SHAP values per category.
Top-k check: tuned model retrained on the k most important features only.

Outputs (Results/Tables): feature_importance_folds.csv, feature_importance_global.csv,
    explanation_stability.csv, local_explanations.csv, local_examples.csv, topk_features_check.csv
Outputs (Results/Figures): permutation_importance.png, shap_global.png, shap_dependence.png,
    explanation_agreement.png, local_explanations.png
"""
import json
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.class_weight import compute_sample_weight

from config import *
from common import *

df, extra = load_data()
CLASSES = sorted(df[TARGET].unique())
y_all = df[TARGET].map({c: i for i, c in enumerate(CLASSES)})
final = json.loads((DATA / "final_model_config.json").read_text())
FEATS = NUMERIC + CATEGORICAL
folds = json.loads((DATA / "splits_stratified.json").read_text())
MODELS = [("logreg", "logreg", {}, None)] + [(f"{n}_tuned", n, c["params"], c["class_weight"])
                                             for n, c in final["models"].items()]
BEST = final["best_model"] + "_tuned"


def original_name(col):
    col = col.split("__", 1)[1]
    for c in CATEGORICAL:
        if col.startswith(c + "_"):
            return c
    return col


def tree_shap(model, name, Xt):
    """Returns array (n_rows, n_classes, n_transformed_features) of SHAP values (bias column dropped)."""
    if name == "xgboost":
        sv = model.get_booster().predict(xgb.DMatrix(Xt), pred_contribs=True)
    else:
        sv = model.predict(Xt, pred_contrib=True)
        if isinstance(sv, list):
            sv = np.stack(sv, axis=1)
        else:
            sv = sv.reshape(len(Xt), len(CLASSES), -1)
    return sv[:, :, :-1]


rows, local_rows = [], []
for f in folds:
    rep, fold = f["repeat_id"], f["fold_id"]
    tr, va = f["train_row_ids"], f["validation_row_ids"]
    ytr, yva = y_all.loc[tr].values, y_all.loc[va].values
    Xva = df.loc[va, FEATS]
    for mid, name, params, cw in MODELS:
        pipe = make_pipeline(name, "C1", NUMERIC, params)
        sw = compute_sample_weight("balanced", ytr) if cw else None
        if sw is not None:
            pipe.fit(df.loc[tr, FEATS], ytr, model__sample_weight=sw)
        else:
            pipe.fit(df.loc[tr, FEATS], ytr)
        pi = permutation_importance(pipe, Xva, yva, scoring="f1_macro", n_repeats=10, random_state=SEED)
        imp = {"permutation": pd.Series(pi.importances_mean, index=FEATS)}
        if name != "logreg":
            pre, mdl = pipe.named_steps["pre"], pipe.named_steps["model"]
            Xt = pre.transform(Xva)
            orig = [original_name(c) for c in pre.get_feature_names_out()]
            sv = tree_shap(mdl, name, Xt)
            imp["shap"] = pd.Series(np.abs(sv).sum(1).mean(0), index=orig).groupby(level=0).sum().reindex(FEATS)
            # TOTAL gain per feature, normalised to sum 1. Defaults differ between libraries (LightGBM's
            # feature_importances_ are split counts, XGBoost's are the average gain per split), so both are set.
            if name == "lightgbm":
                g = mdl.booster_.feature_importance(importance_type="gain")
            else:
                mdl.importance_type = "total_gain"
                g = mdl.feature_importances_
            g = np.asarray(g, dtype=float) / np.sum(g)
            imp["gain"] = pd.Series(g, index=orig).groupby(level=0).sum().reindex(FEATS)
            if mid == BEST and rep == 0:     # keep per-row SHAP of the predicted class for local analysis
                proba = mdl.predict_proba(Xt)
                pred = proba.argmax(1)
                agg = pd.DataFrame(sv[np.arange(len(pred)), pred, :], columns=orig).T.groupby(level=0).sum().T
                agg = agg[FEATS]
                agg.insert(0, "row_id", va); agg["y_true"] = [CLASSES[i] for i in yva]
                agg["y_pred"] = [CLASSES[i] for i in pred]; agg["confidence"] = proba.max(1)
                agg["shap_class_index"] = pred
                local_rows.append(agg)
        for method, s in imp.items():
            rk = s.rank(ascending=False, method="first").astype(int)
            for feat in FEATS:
                rows.append({"binome_id": BINOME_ID, "model_id": mid, "cv_repetition": rep, "cv_fold": fold,
                             "method": method, "feature": feat, "importance": s[feat], "rank": rk[feat]})
    print(f"rep {rep} fold {fold} done", flush=True)

fi = pd.DataFrame(rows)
fi.to_csv(TAB / "feature_importance_folds.csv", index=False)
glob = fi.groupby(["model_id", "method", "feature"]).importance.agg(["mean", "std"]).reset_index()
glob["rank"] = glob.groupby(["model_id", "method"])["mean"].rank(ascending=False, method="first").astype(int)
glob = glob.sort_values(["model_id", "method", "rank"])
glob.to_csv(TAB / "feature_importance_global.csv", index=False)
print(glob[glob["rank"] <= 5].round(4).to_string())


# ------------------------------------------------ ranking stability
def compare(a, b, k):
    ta, tb = set(a.nlargest(k).index), set(b.nlargest(k).index)
    return len(ta & tb) / k, len(ta & tb) / len(ta | tb)


stab = []
for (mid, method), g in fi.groupby(["model_id", "method"]):
    piv = g.pivot_table(index=["cv_repetition", "cv_fold"], columns="feature", values="importance")
    # (i) between folds of the same repetition
    vals = {k: [] for k in ("rho", "rho_top5", "top3", "top5", "top10", "jac10")}
    for r in range(3):
        sub = piv.loc[r]
        for i, j in combinations(sub.index, 2):
            a, b = sub.loc[i], sub.loc[j]
            vals["rho"].append(spearmanr(a, b).statistic)
            top = a.add(b).nlargest(5).index
            vals["rho_top5"].append(spearmanr(a[top], b[top]).statistic)
            for k in (3, 5, 10):
                vals[f"top{k}"].append(compare(a, b, k)[0])
            vals["jac10"].append(compare(a, b, 10)[1])
    stab.append({"model_id": mid, "method": method, "level": "between folds (same repetition)",
                 "n_pairs": len(vals["rho"]), "spearman_mean": np.mean(vals["rho"]),
                 "spearman_min": np.min(vals["rho"]), "top3_overlap": np.mean(vals["top3"]),
                 "top5_overlap": np.mean(vals["top5"]), "top10_overlap": np.mean(vals["top10"]),
                 "jaccard_top10": np.mean(vals["jac10"])})
    # (ii) between repetitions (importance averaged over the 10 folds of each repetition)
    reps = piv.groupby(level=0).mean()
    rr = [spearmanr(reps.loc[i], reps.loc[j]).statistic for i, j in combinations(range(3), 2)]
    t = [compare(reps.loc[i], reps.loc[j], k)[0] for i, j in combinations(range(3), 2) for k in (3, 5, 10)]
    stab.append({"model_id": mid, "method": method, "level": "between repetitions", "n_pairs": 3,
                 "spearman_mean": np.mean(rr), "spearman_min": np.min(rr),
                 "top3_overlap": np.mean(t[0::3]), "top5_overlap": np.mean(t[1::3]),
                 "top10_overlap": np.mean(t[2::3]),
                 "jaccard_top10": np.mean([compare(reps.loc[i], reps.loc[j], 10)[1]
                                           for i, j in combinations(range(3), 2)])})
# (iii) between models / methods (global mean importance)
G = glob.pivot_table(index="feature", columns=["model_id", "method"], values="mean")
G.columns = [f"{a} | {b}" for a, b in G.columns]
agree = pd.DataFrame(index=G.columns, columns=G.columns, dtype=float)
for a in G.columns:
    for b in G.columns:
        agree.loc[a, b] = spearmanr(G[a], G[b]).statistic
for a, b in combinations(G.columns, 2):
    stab.append({"model_id": a, "method": b, "level": "between models/methods", "n_pairs": 1,
                 "spearman_mean": agree.loc[a, b], "spearman_min": agree.loc[a, b],
                 "top3_overlap": compare(G[a], G[b], 3)[0], "top5_overlap": compare(G[a], G[b], 5)[0],
                 "top10_overlap": compare(G[a], G[b], 10)[0], "jaccard_top10": compare(G[a], G[b], 10)[1]})
st = pd.DataFrame(stab)
st["stable_rho_gt_0.8"] = st.spearman_mean > 0.8
st["stable_top10_gt_70pct"] = st.top10_overlap > 0.7
st.to_csv(TAB / "explanation_stability.csv", index=False)
print(st.round(3).to_string())

fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(agree.astype(float), annot=True, fmt=".2f", cmap="Greens", vmin=-0.2, vmax=1, ax=ax)
ax.set_title("Agreement of global importance rankings (Spearman rho)")
fig.tight_layout(); fig.savefig(FIG / "explanation_agreement.png", dpi=120); plt.close(fig)

# ------------------------------------------------ figures: permutation (30 folds) and SHAP global
top = glob[(glob.method == "permutation")].groupby("feature")["mean"].max().nlargest(10).index
fig, axes = plt.subplots(1, 3, figsize=(17, 5), sharex=False)
for ax, (mid, *_rest) in zip(axes, MODELS):
    g = fi[(fi.model_id == mid) & (fi.method == "permutation") & fi.feature.isin(top)]
    order = g.groupby("feature").importance.mean().sort_values(ascending=False).index
    sns.boxplot(data=g, y="feature", x="importance", order=order, ax=ax, color="#97bc62")
    ax.set_title(f"{mid}: permutation importance (30 folds)"); ax.set_xlabel("drop in macro-F1")
fig.tight_layout(); fig.savefig(FIG / "permutation_importance.png", dpi=120); plt.close(fig)

loc = pd.concat(local_rows, ignore_index=True)
# per-class global SHAP bar for the best model (recomputed on repetition-0 OOF rows)
fig, ax = plt.subplots(figsize=(9, 6))
cls_imp = loc.groupby("y_pred")[FEATS].apply(lambda d: d.abs().mean()).T
cls_imp = cls_imp.loc[cls_imp.sum(1).sort_values().index[-10:]]
cls_imp.plot.barh(stacked=True, ax=ax, color=["#6b7b8c", "#d9962b", "#b5443a", "#3a7ca5", "#2c5f2d"])
ax.set_xlabel("mean |SHAP| for the predicted class (log-odds)")
ax.set_title(f"{BEST}: which sensor drives each predicted class")
fig.tight_layout(); fig.savefig(FIG / "shap_global.png", dpi=120); plt.close(fig)

# dependence: SHAP of a sensor for the class it defines, against the sensor value
name = final["best_model"]
f0 = folds[0]
pipe = make_pipeline(name, "C1", NUMERIC, final["models"][name]["params"])
ytr0 = y_all.loc[f0["train_row_ids"]].values
cw = final["models"][name]["class_weight"]
if cw:
    pipe.fit(df.loc[f0["train_row_ids"], FEATS], ytr0, model__sample_weight=compute_sample_weight("balanced", ytr0))
else:
    pipe.fit(df.loc[f0["train_row_ids"], FEATS], ytr0)
Xv0 = df.loc[f0["validation_row_ids"], FEATS]
Xt0 = pipe.named_steps["pre"].transform(Xv0)
names0 = [original_name(c) for c in pipe.named_steps["pre"].get_feature_names_out()]
sv0 = tree_shap(pipe.named_steps["model"], name, Xt0)
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, (feat, cls, thr) in zip(axes, [("soil_moisture_pct", "Dry_Stress", [35]),
                                       ("air_temperature_c", "Heat_Stress", [34]),
                                       ("relative_humidity_pct", "High_Humidity", [85])]):
    j, c = names0.index(feat), CLASSES.index(cls)
    ax.scatter(Xv0[feat], sv0[:, c, j], s=6, alpha=.5, color="#2c5f2d")
    for t in thr:
        ax.axvline(t, ls="--", c="#b5443a", lw=1)
    ax.set_xlabel(feat); ax.set_ylabel(f"SHAP value for class {cls}")
    ax.set_title(f"{feat} -> {cls}")
fig.suptitle(f"{BEST}: SHAP dependence, repetition 0 OOF (dashed line: threshold of the labelling rule)")
fig.tight_layout(); fig.savefig(FIG / "shap_dependence.png", dpi=120); plt.close(fig)

# ------------------------------------------------ local explanations (3 categories)
correct = loc.y_true == loc.y_pred
cats = {"confident_correct": correct & (loc.confidence >= 0.95),
        "confident_wrong": ~correct & (loc.confidence >= 0.70),
        "uncertain": (loc.confidence >= 0.40) & (loc.confidence <= 0.60)}
raw = df.set_index("row_id", drop=False)
lrows, examples = [], []
for cat, sel in cats.items():
    sub = loc[sel]
    d = pd.concat([(raw.loc[sub.row_id, "soil_moisture_pct"] - 35).abs(),
                   (raw.loc[sub.row_id, "air_temperature_c"] - 32).abs(),
                   (raw.loc[sub.row_id, "air_temperature_c"] - 34).abs(),
                   (raw.loc[sub.row_id, "relative_humidity_pct"] - 80).abs(),
                   (raw.loc[sub.row_id, "relative_humidity_pct"] - 85).abs(),
                   # three further thresholds of the Adverse class (06_target_rule_check.py)
                   (raw.loc[sub.row_id, "air_temperature_c"] - 20).abs(),
                   (raw.loc[sub.row_id, "relative_humidity_pct"] - 45).abs(),
                   (raw.loc[sub.row_id, "soil_moisture_pct"] - 70).abs()], axis=1).min(1)
    row = {"category": cat, "n_examples": len(sub),
           "median_distance_to_threshold": float(d.median()) if len(sub) else np.nan}
    row.update({f"mean_shap_{f}": sub[f].mean() for f in FEATS})
    row.update({f"mean_abs_shap_{f}": sub[f].abs().mean() for f in FEATS})
    lrows.append(row)
    for _, r in sub.sort_values("confidence", ascending=(cat == "uncertain")).head(3).iterrows():
        top3 = r[FEATS].astype(float).abs().nlargest(3)
        examples.append({"category": cat, "row_id": int(r.row_id), "y_true": r.y_true, "y_pred": r.y_pred,
                         "confidence": round(r.confidence, 4),
                         "air_temperature_c": raw.loc[r.row_id, "air_temperature_c"],
                         "relative_humidity_pct": raw.loc[r.row_id, "relative_humidity_pct"],
                         "soil_moisture_pct": raw.loc[r.row_id, "soil_moisture_pct"],
                         "top_shap_features": "; ".join(f"{k}={r[k]:+.2f}" for k in top3.index)})
le = pd.DataFrame(lrows)
le.to_csv(TAB / "local_explanations.csv", index=False)
pd.DataFrame(examples).to_csv(TAB / "local_examples.csv", index=False)
print(le[["category", "n_examples", "median_distance_to_threshold"]].to_string())
key = ["soil_moisture_pct", "air_temperature_c", "relative_humidity_pct", "crop_type", "growth_stage",
       "soil_temperature_c", "leaf_wetness_pct", "solar_radiation_w_m2"]
fig, ax = plt.subplots(figsize=(10, 5))
mat = le.set_index("category")[[f"mean_abs_shap_{k}" for k in key]]
mat.columns = key
sns.heatmap(mat, annot=True, fmt=".2f", cmap="Greens", ax=ax)
ax.set_title(f"{BEST}: mean |SHAP| of the predicted class, by example category (repetition 0 OOF)")
fig.tight_layout(); fig.savefig(FIG / "local_explanations.png", dpi=120); plt.close(fig)

# ------------------------------------------------ top-k features check (repetition 0)
rank = glob[(glob.model_id == BEST) & (glob.method == "permutation")].sort_values("rank").feature.tolist()
cfg = final["models"][name]
trows = []
for k in (1, 2, 3, 5, 10, len(FEATS)):
    feats = rank[:k]
    num = [c for c in feats if c in NUMERIC]
    cat = [c for c in feats if c in CATEGORICAL]
    scores = []
    for f in [f for f in folds if f["repeat_id"] == 0]:
        tr, va = f["train_row_ids"], f["validation_row_ids"]
        parts = [("num", "passthrough", num)] + ([("cat", OneHotEncoder(handle_unknown="ignore"), cat)] if cat else [])
        p = Pipeline([("pre", ColumnTransformer(parts)), ("model", make_model(name, cfg["params"]))])
        ytr = y_all.loc[tr].values
        if cfg["class_weight"]:
            p.fit(df.loc[tr, feats], ytr, model__sample_weight=compute_sample_weight("balanced", ytr))
        else:
            p.fit(df.loc[tr, feats], ytr)
        scores.append(f1_score(y_all.loc[va].values, p.predict(df.loc[va, feats]), average="macro"))
    trows.append({"model_id": BEST, "k": k, "features": ", ".join(feats), "f1_macro_mean": np.mean(scores),
                  "f1_macro_std": np.std(scores, ddof=1)})
    print(f"top-{k}: {np.mean(scores):.4f}", flush=True)
pd.DataFrame(trows).to_csv(TAB / "topk_features_check.csv", index=False)
print("Step E done")
