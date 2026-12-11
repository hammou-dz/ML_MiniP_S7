"""Phase 3 - Build all splits BEFORE any learned preprocessing.

[ DEVELOPMENT 80% ] [ GAP 48 rows = 24 h ] [ FINAL TEST ~20% ]   (chronological)
CV folds are created only inside DEVELOPMENT. The test set is locked until the final step (B).
"""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold, TimeSeriesSplit,
                                     GroupKFold)

from config import *

GAP = 48
df = pd.read_csv(DATA / "data_clean.csv", parse_dates=[TIMESTAMP]).sort_values(TIMESTAMP)
meta = pd.read_csv(DATA / "data_metadata.csv")
df = df.merge(meta[["row_id", "sensor_node_id", "field_zone"]], on="row_id")
df = df.sort_values(TIMESTAMP).reset_index(drop=True)

n = len(df)
n_dev = int(0.8 * n)
dev = df.iloc[:n_dev]
gap = df.iloc[n_dev:n_dev + GAP]
test = df.iloc[n_dev + GAP:]
for name, part in [("dev", dev), ("gap", gap), ("test", test)]:
    part[["row_id", TIMESTAMP]].assign(partition={"dev": "development"}.get(name, name)) \
        .to_csv(DATA / f"{name}_index.csv", index=False)
assert not set(dev.row_id) & set(test.row_id) and not set(gap.row_id) & set(test.row_id)
summary = {
    "rule": "chronological: first 80% = development, next 48 rows (24 h at 30 min) = gap, rest = test",
    "dev_start": str(dev[TIMESTAMP].min()), "dev_end": str(dev[TIMESTAMP].max()),
    "gap_start": str(gap[TIMESTAMP].min()), "gap_end": str(gap[TIMESTAMP].max()),
    "test_start": str(test[TIMESTAMP].min()), "test_end": str(test[TIMESTAMP].max()),
    "n_dev": len(dev), "n_gap": len(gap), "n_test": len(test), "gap_rows": GAP,
    "dev_class_pct": (dev[TARGET].value_counts(normalize=True) * 100).round(2).to_dict(),
    "test_class_pct": (test[TARGET].value_counts(normalize=True) * 100).round(2).to_dict(),
    "dataset_version": "data_clean.csv v1.0",
}
(DATA / "split_summary.json").write_text(json.dumps(summary, indent=2))

ids = dev.row_id.values
y = dev[TARGET].values

# ---------------- Step 6: stratified 10 folds x 3 repetitions
rskf = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=SEED)
rows, js, counts = [], [], []
for i, (tr, va) in enumerate(rskf.split(ids, y)):
    rep, fold = divmod(i, 10)
    assert not set(tr) & set(va)
    js.append({"repeat_id": rep, "fold_id": fold, "train_row_ids": ids[tr].tolist(),
               "validation_row_ids": ids[va].tolist()})
    for split, idx in (("train", tr), ("validation", va)):
        rows.append(pd.DataFrame({"repeat_id": rep, "fold_id": fold, "row_id": ids[idx],
                                  "split": split}))
        vc = pd.Series(y[idx]).value_counts()
        for cls, c in vc.items():
            counts.append({"repeat_id": rep, "fold_id": fold, "split": split, "class": cls,
                           "count": c, "proportion": round(c / len(idx), 4)})
splits = pd.concat(rows)
# every dev row validated exactly once per repetition
chk = splits[splits.split == "validation"].groupby("repeat_id").row_id.agg(["count", "nunique"])
assert (chk["count"] == len(dev)).all() and (chk["nunique"] == len(dev)).all()
splits.to_csv(DATA / "splits_stratified.csv", index=False)
(DATA / "splits_stratified.json").write_text(json.dumps(js))
pd.DataFrame(counts).to_csv(TAB / "stratified_class_counts.csv", index=False)
(DATA / "stratified_cv_config.json").write_text(json.dumps(
    {"n_splits": 10, "n_repeats": 3, "random_state": SEED,
     "method": "sklearn RepeatedStratifiedKFold", "target": TARGET,
     "dataset_version": "data_clean.csv v1.0"}, indent=2))

# ---------------- Step 11.1: plain StratifiedKFold, 5 folds (the workflow's random-validation reference).
# The assignment's main protocol is 10 folds x 3 repetitions (above); the 5-fold version is kept so the
# four Step-11 strategies (stratified / temporal / sensor / zone) all use 5 folds and compare like-for-like.
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
js5 = [{"repeat_id": 0, "fold_id": f, "train_row_ids": ids[tr].tolist(),
        "validation_row_ids": ids[va].tolist()} for f, (tr, va) in enumerate(skf.split(ids, y))]
(DATA / "splits_stratified_5fold.json").write_text(json.dumps(js5))
(DATA / "stratified_5fold_cv_config.json").write_text(json.dumps(
    {"n_splits": 5, "shuffle": True, "random_state": SEED, "method": "sklearn StratifiedKFold",
     "purpose": "Step 11.1 reference with 5 folds, same fold count as temporal and group schemes"},
    indent=2))

# ---------------- Step 7: TimeSeriesSplit, 5 folds, gap 48 (dev already sorted by time)
tss = TimeSeriesSplit(n_splits=5, gap=GAP)
rows, js, summ, counts = [], [], [], []
ts = dev[TIMESTAMP].values
for f, (tr, va) in enumerate(tss.split(ids)):
    g = np.arange(tr[-1] + 1, va[0])
    assert ts[tr].max() < ts[va].min() and len(g) == GAP
    js.append({"fold_id": f, "train_row_ids": ids[tr].tolist(), "gap_row_ids": ids[g].tolist(),
               "validation_row_ids": ids[va].tolist()})
    for split, idx in (("train", tr), ("gap", g), ("validation", va)):
        rows.append(pd.DataFrame({"fold_id": f, "row_id": ids[idx], TIMESTAMP: ts[idx],
                                  "split": split}))
        if split != "gap":
            vc = pd.Series(y[idx]).value_counts()
            for cls, c in vc.items():
                counts.append({"fold_id": f, "split": split, "class": cls, "count": c,
                               "proportion": round(c / len(idx), 4)})
    summ.append({"fold_id": f, "train_start": ts[tr].min(), "train_end": ts[tr].max(),
                 "n_train": len(tr), "gap_start": ts[g].min(), "gap_end": ts[g].max(),
                 "n_gap": len(g), "val_start": ts[va].min(), "val_end": ts[va].max(),
                 "n_val": len(va)})
pd.concat(rows).to_csv(DATA / "splits_temporal.csv", index=False)
(DATA / "splits_temporal.json").write_text(json.dumps(js))
pd.DataFrame(summ).to_csv(TAB / "temporal_fold_summary.csv", index=False)
pd.DataFrame(counts).to_csv(TAB / "temporal_class_counts.csv", index=False)
(DATA / "temporal_cv_config.json").write_text(json.dumps(
    {"n_splits": 5, "gap": GAP, "timestamp_column": TIMESTAMP,
     "ordering_rule": "ascending timestamp, expanding training window",
     "dataset_version": "data_clean.csv v1.0"}, indent=2))

# ---------------- Step 8: GroupKFold by sensor_node_id and by field_zone (5 folds)
for col in ("sensor_node_id", "field_zone"):
    groups = dev[col].values
    rows, js = [], []
    for f, (tr, va) in enumerate(GroupKFold(n_splits=5).split(ids, y, groups)):
        assert not set(groups[tr]) & set(groups[va])
        js.append({"fold_id": f, "train_group_ids": sorted(set(groups[tr])),
                   "validation_group_ids": sorted(set(groups[va])),
                   "train_row_ids": ids[tr].tolist(), "validation_row_ids": ids[va].tolist()})
        for split, idx in (("train", tr), ("validation", va)):
            rows.append(pd.DataFrame({"fold_id": f, "row_id": ids[idx], "group_id": groups[idx],
                                      "split": split}))
    tag = "sensor" if col == "sensor_node_id" else "zone"
    pd.concat(rows).to_csv(DATA / f"splits_spatial_{tag}.csv", index=False)
    (DATA / f"splits_spatial_{tag}.json").write_text(json.dumps(js))
    (DATA / f"spatial_cv_config_{tag}.json").write_text(json.dumps(
        {"group_definition": col, "n_splits": 5, "grouping_column": col,
         "caveat": "labels are not stable physical locations - see spatial_group_decision.md",
         "dataset_version": "data_clean.csv v1.0"}, indent=2))
print(json.dumps(summary, indent=2))
print("Phase 3 done")
