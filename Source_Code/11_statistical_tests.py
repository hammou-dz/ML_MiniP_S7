"""Part 2 - Step D: statistical significance testing and model comparison (assignment section 8).

Fold scores of one cross-validation are NOT independent, so no naive t-test on folds.
Level 1 (main):  one score per repetition (mean of its 10 folds) -> 3 paired scores per model.
                 Mean +- std, 95% CI (Student t), paired delta per repetition with its CI,
                 Wilcoxon signed-rank + Holm-Bonferroni, effect size (Cohen's d_z), Friedman over models.
                 Note: with 3 pairs the smallest possible two-sided Wilcoxon p-value is 0.25,
                 so Level 1 can never reach p < 0.05 (low power, stated in the report).
Level 2 (complementary): the 30 fold scores, bootstrap 95% CI of the paired delta (10,000 resamples)
                 and a paired sign-flip permutation test (10,000 permutations) + Holm.
Test set: exact McNemar tests from 09_final_test.py.
Significant = corrected p < 0.05. Practically relevant = |delta macro-F1| >= 0.02.
(In the class design, binome 15 centralizes these tests; we compute them for our own report so the
numbers can be checked against binome 15's consolidated values.)

Outputs: Results/B09-10/comparisons.csv (standard schema), Results/Tables/repetition_scores.csv,
         Results/Tables/friedman_tests.csv, Results/Tables/mean_ranks.csv
"""
import json
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from config import *

rng = np.random.RandomState(SEED)
final = json.loads((DATA / "final_model_config.json").read_text())
base = pd.read_csv(TAB / "fold_metrics.csv")
tuned = pd.read_csv(TAB / "tuned_fold_metrics.csv")
base = base[(base.validation_strategy == "stratified_10x3") & (base.preprocessing_config == "C1")]
keep = [(f"{n}_tuned", "CW" if c["class_weight"] else "C1") for n, c in final["models"].items()]
tuned = tuned[(tuned.validation_strategy == "stratified_10x3") &
              tuned[["model_name", "preprocessing_config"]].apply(tuple, axis=1).isin(keep)]
F = pd.concat([base, tuned])
MODELS = ["dummy_most_frequent", "dummy_stratified", "naive_bayes", "decision_tree", "logreg",
          "xgboost", "lightgbm", "xgboost_tuned", "lightgbm_tuned"]
METRICS = ["f1_macro", "balanced_accuracy"]


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


# ------------------------------------------------ repetition-level scores
rep = F.groupby(["model_name", "repeat_id"])[METRICS].mean().reset_index()
rep.to_csv(TAB / "repetition_scores.csv", index=False)

# ------------------------------------------------ Friedman over all models + mean ranks
fr_rows, rank_rows = [], []
for met in METRICS:
    for level, frame, block in (("repetition", rep, "repeat_id"),
                                ("fold", F.assign(block=F.repeat_id * 10 + F.fold_id), "block")):
        piv = frame.pivot_table(index=block, columns="model_name", values=met)[MODELS]
        st, p = stats.friedmanchisquare(*[piv[m].values for m in MODELS])
        fr_rows.append({"metric": met, "level": level, "n_blocks": len(piv), "n_models": len(MODELS),
                        "chi2": st, "p_value": p,
                        "note": "fold blocks are not independent; repetition level is the main analysis"
                        if level == "fold" else "3 blocks: low power"})
        if level == "repetition":
            ranks = piv.rank(axis=1, ascending=False).mean()
            for m in MODELS:
                rank_rows.append({"metric": met, "model_id": m, "mean_rank": ranks[m]})
pd.DataFrame(fr_rows).to_csv(TAB / "friedman_tests.csv", index=False)
pd.DataFrame(rank_rows).to_csv(TAB / "mean_ranks.csv", index=False)
print(pd.DataFrame(fr_rows).to_string())

# ------------------------------------------------ pairwise comparisons
PAIRS = [("xgboost_tuned", "logreg"), ("lightgbm_tuned", "logreg"), ("xgboost_tuned", "lightgbm_tuned"),
         ("xgboost_tuned", "xgboost"), ("lightgbm_tuned", "lightgbm"), ("xgboost", "lightgbm"),
         ("xgboost_tuned", "decision_tree"), ("lightgbm_tuned", "decision_tree"),
         ("xgboost_tuned", "naive_bayes"), ("lightgbm_tuned", "naive_bayes"),
         ("xgboost_tuned", "dummy_most_frequent"), ("xgboost_tuned", "dummy_stratified")]
rows = []
for met in METRICS:
    for k, (a, b) in enumerate(PAIRS, 1):
        ra = rep[rep.model_name == a].sort_values("repeat_id")[met].values
        rb = rep[rep.model_name == b].sort_values("repeat_id")[met].values
        d3 = ra - rb
        ci3 = stats.t.interval(0.95, 2, loc=d3.mean(), scale=stats.sem(d3)) if d3.std() > 0 else (d3.mean(),) * 2
        p3 = stats.wilcoxon(ra, rb).pvalue if np.any(d3 != 0) else 1.0
        dz = d3.mean() / d3.std(ddof=1) if d3.std(ddof=1) > 0 else np.inf * np.sign(d3.mean())
        rows.append({"comparison_id": f"B910.{k}.L1", "binome_id": BINOME_ID, "model_a": a, "model_b": b,
                     "metric": met, "mean_a": ra.mean(), "mean_b": rb.mean(), "delta": d3.mean(),
                     "delta_ci_lower": ci3[0], "delta_ci_upper": ci3[1], "effect_size": dz,
                     "p_value": p3, "test_used": "wilcoxon",
                     "notes": "level 1: 3 repetition scores; effect size = Cohen d_z; min possible p = 0.25"})
        fa = F[F.model_name == a].sort_values(["repeat_id", "fold_id"])[met].values
        fb = F[F.model_name == b].sort_values(["repeat_id", "fold_id"])[met].values
        d30 = fa - fb
        boots = np.array([d30[rng.randint(0, 30, 30)].mean() for _ in range(10000)])
        signs = rng.choice([-1, 1], size=(10000, 30))
        perm = np.abs((signs * d30).mean(1))
        p30 = (1 + np.sum(perm >= abs(d30.mean()) - 1e-15)) / (10000 + 1)
        rows.append({"comparison_id": f"B910.{k}.L2", "binome_id": BINOME_ID, "model_a": a, "model_b": b,
                     "metric": met, "mean_a": fa.mean(), "mean_b": fb.mean(), "delta": d30.mean(),
                     "delta_ci_lower": np.percentile(boots, 2.5), "delta_ci_upper": np.percentile(boots, 97.5),
                     "effect_size": d30.mean() / d30.std(ddof=1) if d30.std(ddof=1) > 0 else np.nan,
                     "p_value": p30, "test_used": "permutation",
                     "notes": "level 2: 30 paired fold scores, 10,000 sign-flip permutations, bootstrap CI; "
                              "folds not independent"})
comp = pd.DataFrame(rows)
for (met, test), idx in comp.groupby(["metric", "test_used"]).groups.items():
    comp.loc[idx, "p_value_corrected"] = holm(comp.loc[idx, "p_value"].values)

mc = pd.read_csv(TAB / "test_mcnemar.csv")
mc["p_value_corrected"] = holm(mc.p_value.values)
tr = pd.read_csv(TAB / "test_results.csv").set_index("model_id")
trows = []
for k, r in enumerate(mc.itertuples(), 1):
    trows.append({"comparison_id": f"B910.T{k}", "binome_id": BINOME_ID, "model_a": r.model_a,
                           "model_b": r.model_b, "metric": "f1_macro",
                           "mean_a": tr.loc[r.model_a, "f1_macro"], "mean_b": tr.loc[r.model_b, "f1_macro"],
                           "delta": tr.loc[r.model_a, "f1_macro"] - tr.loc[r.model_b, "f1_macro"],
                           "delta_ci_lower": np.nan, "delta_ci_upper": np.nan,
                           "effect_size": (r.a_right_b_wrong - r.a_wrong_b_right) / max(1, r.a_right_b_wrong + r.a_wrong_b_right),
                           "p_value": r.p_value, "p_value_corrected": r.p_value_corrected,
                           "test_used": "mcnemar",
                           "notes": f"final test set; discordant pairs {r.a_right_b_wrong}/{r.a_wrong_b_right}; "
                                    "effect size = (n01-n10)/(n01+n10)"})
comp = pd.concat([comp, pd.DataFrame(trows)], ignore_index=True)
comp["significant"] = comp.p_value_corrected < 0.05
comp["practically_relevant"] = comp.delta.abs() >= 0.02
cols = ["comparison_id", "binome_id", "model_a", "model_b", "metric", "mean_a", "mean_b", "delta",
        "delta_ci_lower", "delta_ci_upper", "effect_size", "p_value", "p_value_corrected", "test_used",
        "significant", "practically_relevant", "notes"]
comp[cols].to_csv(STD / "comparisons.csv", index=False)
show = comp[comp.metric == "f1_macro"][["comparison_id", "model_a", "model_b", "delta", "delta_ci_lower",
                                         "delta_ci_upper", "p_value_corrected", "significant",
                                         "practically_relevant"]]
print(show.round(4).to_string())
print("Step D done")
