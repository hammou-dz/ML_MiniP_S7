"""Why do boosting models reach ~0.99 macro-F1? Check whether the target is a threshold rule.

A shallow decision tree on only 3 variables (air temperature, humidity, soil moisture) is trained on
the development set with stratified 5-fold CV. If it reaches ~0.99, the label was most likely generated
by fixed thresholds on these variables (synthetic dataset) -> high scores are expected, not leakage.
"""
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier, export_text

from config import *

df = pd.read_csv(DATA / "data_clean.csv")
dev = df[df.row_id.isin(pd.read_csv(DATA / "dev_index.csv").row_id)]
y = dev[TARGET]
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
sets = {"3 vars (air_temp, humidity, soil_moisture)":
        ["air_temperature_c", "relative_humidity_pct", "soil_moisture_pct"],
        "all 18 numeric": NUMERIC}
rows = []
for name, feats in sets.items():
    for depth in (2, 3, 4, 5, 6, None):
        s = cross_val_score(DecisionTreeClassifier(max_depth=depth, random_state=SEED), dev[feats],
                            y, cv=cv, scoring="f1_macro")
        rows.append({"feature_set": name, "max_depth": depth, "f1_macro_mean": s.mean(),
                     "f1_macro_std": s.std()})
out = pd.DataFrame(rows)
out.to_csv(TAB / "target_rule_check.csv", index=False)
print(out.round(4).to_string())
feats = sets["3 vars (air_temp, humidity, soil_moisture)"]
tree = DecisionTreeClassifier(max_depth=4, random_state=SEED).fit(dev[feats], y)
rules = export_text(tree, feature_names=feats)
(TAB / "target_rule_tree.txt").write_text(rules)
print(rules)

# ------------------------------------------------ explicit rule recovered from the tree splits and the residual
# errors of the tuned models (10_robustness.py). Written by hand, checked on ALL rows (development + test):
# it is a description of how the labels were generated, not a model, and is never used for training.
import numpy as np

T, H, S = df.air_temperature_c, df.relative_humidity_pct, df.soil_moisture_pct
rule = np.select(
    [S <= 35, T > 34, H > 85, (T >= 32) | (T <= 20) | (H >= 80) | (H < 45) | (S > 70)],
    ["Dry_Stress", "Heat_Stress", "High_Humidity", "Adverse"], default="Optimal")
agree = rule == df[TARGET].values
full = pd.DataFrame({
    "rule": ["1. soil_moisture <= 35 -> Dry_Stress", "2. else air_temperature > 34 -> Heat_Stress",
             "3. else humidity > 85 -> High_Humidity",
             "4. else temp >= 32 or temp <= 20 or humidity >= 80 or humidity < 45 or soil_moisture > 70 -> Adverse",
             "5. else -> Optimal"],
    "n_rows_assigned": [int((rule == c).sum()) for c in
                        ["Dry_Stress", "Heat_Stress", "High_Humidity", "Adverse", "Optimal"]]})
full["agreement_all_rows"] = agree.mean()
full["n_disagreements"] = int((~agree).sum())
full.to_csv(TAB / "target_rule_full.csv", index=False)
print(full.to_string())
print("rows where the rule and the label disagree:")
print(df.loc[~agree, ["row_id", "air_temperature_c", "relative_humidity_pct", "soil_moisture_pct", TARGET]]
      .assign(rule=rule[~agree]).to_string())
