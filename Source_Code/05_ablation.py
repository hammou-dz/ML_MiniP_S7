"""Ablation study for binôme 9-10 (max 2 factors per model), stratified 10x3, config C1.

Factor 1: n_estimators x learning_rate  -> (50,0.3) (100,0.1) (200,0.05) (500,0.01)
Factor 2: tree complexity               -> XGBoost max_depth 3/6/10 ; LightGBM num_leaves 15/31/63/127
Delta = paired difference vs the default configuration, computed per repetition (mean of 10 folds).
"""
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import *
from common import *

df, extra = load_data()
CLASSES = sorted(df[TARGET].unique())
y_all = df[TARGET].map({c: i for i, c in enumerate(CLASSES)})
folds = json.loads((DATA / "splits_stratified.json").read_text())

GRID = []
for m in ("xgboost", "lightgbm"):
    for ne, lr in [(50, 0.3), (100, 0.1), (200, 0.05), (500, 0.01)]:
        GRID.append((m, "n_estimators x learning_rate", f"({ne},{lr})",
                     {"n_estimators": ne, "learning_rate": lr}))
for d in (3, 6, 10):
    GRID.append(("xgboost", "max_depth", str(d), {"max_depth": d}))
for nl in (15, 31, 63, 127):
    GRID.append(("lightgbm", "num_leaves", str(nl), {"num_leaves": nl}))
DEFAULT = {"n_estimators x learning_rate": "(100,0.1)", "max_depth": "6", "num_leaves": "31"}

rows = []
for model_name, factor, level, params in GRID:
    for f in folds:
        tr, va = f["train_row_ids"], f["validation_row_ids"]
        pipe = make_pipeline(model_name, "C1", NUMERIC, params)
        m, _, _, _ = fit_eval(pipe, df.loc[tr, NUMERIC + CATEGORICAL], y_all.loc[tr].values,
                              df.loc[va, NUMERIC + CATEGORICAL], y_all.loc[va].values, CLASSES)
        rows.append({"model_name": model_name, "factor": factor, "level": level,
                     "repeat_id": f["repeat_id"], "fold_id": f["fold_id"], **m})
    last = pd.DataFrame(rows[-len(folds):])
    print(f"{model_name:9s} {factor:30s} {level:12s} F1={last.f1_macro.mean():.4f} "
          f"fit={last.fit_time_sec.mean():.2f}s", flush=True)
ab = pd.DataFrame(rows)
ab.to_csv(TAB / "ablation_fold_metrics.csv", index=False)

# paired deltas at repetition level (3 values), as required by §8
mets = ["f1_macro", "balanced_accuracy", "auc_roc", "pr_auc", "precision_macro", "recall_macro",
        "specificity", "fit_time_sec", "inference_time_sec", "model_size_mb"]
rep = ab.groupby(["model_name", "factor", "level", "repeat_id"])[mets].mean().reset_index()
out = []
for (mn, fac), g in rep.groupby(["model_name", "factor"]):
    ref = g[g.level == DEFAULT[fac]].set_index("repeat_id")
    for lvl, gl in g.groupby("level"):
        gl = gl.set_index("repeat_id")
        r = {"model_name": mn, "factor": fac, "level": lvl, "is_default": lvl == DEFAULT[fac]}
        for met in mets:
            r[f"{met}_mean"] = gl[met].mean()
            r[f"{met}_std_rep"] = gl[met].std()
            r[f"delta_{met}_vs_default"] = (gl[met] - ref[met]).mean()
        out.append(r)
abl = pd.DataFrame(out)
abl.to_csv(TAB / "ablation_results.csv", index=False)
print(abl[["model_name", "factor", "level", "f1_macro_mean", "delta_f1_macro_vs_default",
           "fit_time_sec_mean"]].round(4).to_string())

fig, axes = plt.subplots(1, 3, figsize=(17, 5))
for mn, mk in (("xgboost", "o"), ("lightgbm", "s")):
    g = abl[(abl.model_name == mn) & (abl.factor == "n_estimators x learning_rate")]
    axes[0].errorbar(g.level, g.f1_macro_mean, yerr=g.f1_macro_std_rep, marker=mk, label=mn,
                     capsize=3)
    axes[1].plot(g.level, g.fit_time_sec_mean, marker=mk, label=mn)
axes[0].set_title("Macro-F1 vs (n_estimators, learning_rate)")
axes[1].set_title("Training time per fold (s)")
for mn, fac in (("xgboost", "max_depth"), ("lightgbm", "num_leaves")):
    g = abl[(abl.model_name == mn) & (abl.factor == fac)].copy()
    g["lv"] = g.level.astype(int); g = g.sort_values("lv")
    axes[2].errorbar([f"{fac}={l}" for l in g.lv], g.f1_macro_mean, yerr=g.f1_macro_std_rep,
                     marker="o", label=mn, capsize=3)
axes[2].set_title("Macro-F1 vs tree complexity"); axes[2].tick_params(axis="x", rotation=30)
for ax in axes:
    ax.legend(); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(FIG / "ablation.png", dpi=120)
print("Ablation done")
