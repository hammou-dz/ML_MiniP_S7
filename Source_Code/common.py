"""Shared helpers: data loading, leak-free pipelines, temporal features, metrics."""
import json
import pickle
import time

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_recall_fscore_support,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, label_binarize
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from config import *
from temporal_features import add_temporal_features



def load_data():
    """Clean data sorted by time, with causal temporal features (config C5) added.

    Features come from temporal_features.py: they use only the row's own timestamp or PAST rows
    and never the target, so computing them once on the full series causes no leakage.
    """
    df = pd.read_csv(DATA / "data_clean.csv", parse_dates=[TIMESTAMP]).sort_values(TIMESTAMP)
    df, cols = add_temporal_features(df, TIMESTAMP)
    return df.set_index("row_id", drop=False), cols


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each numeric column to [q_low, q_high] quantiles LEARNED ON THE TRAINING FOLD (C4)."""
    def __init__(self, q_low=0.01, q_high=0.99):
        self.q_low, self.q_high = q_low, q_high

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.q_low, axis=0)
        self.hi_ = np.nanquantile(X, self.q_high, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)


def make_model(name, params=None, n_classes=5):
    p = dict(params or {})
    if name == "dummy_most_frequent":   # B1
        return DummyClassifier(strategy="most_frequent")
    if name == "dummy_stratified":      # B2
        return DummyClassifier(strategy="stratified", random_state=SEED)
    if name == "naive_bayes":           # B3 (non-optimized Gaussian NB)
        return GaussianNB()
    if name == "decision_tree":         # B4 (non-optimized tree, default depth)
        return DecisionTreeClassifier(random_state=SEED)
    if name == "logreg":                # reference model (binômes 3-4 default values)
        return LogisticRegression(C=1.0, max_iter=1000, random_state=SEED, **p)
    if name == "xgboost":
        base = dict(n_estimators=100, learning_rate=0.1, max_depth=6, reg_alpha=0, reg_lambda=1,
                    subsample=1.0, colsample_bytree=1.0, objective="multi:softprob",
                    num_class=n_classes, tree_method="hist", eval_metric="mlogloss",
                    random_state=SEED, n_jobs=4)
        base.update(p)
        return XGBClassifier(**base)
    if name == "lightgbm":
        base = dict(n_estimators=100, learning_rate=0.1, num_leaves=31, max_depth=-1,
                    reg_alpha=0, reg_lambda=0, random_state=SEED, n_jobs=4, verbose=-1)
        base.update(p)
        return LGBMClassifier(**base)
    raise ValueError(name)


def make_pipeline(model_name, config, numeric, params=None):
    """config: C1 basic | C3 scaling | C4 outlier clipping | C5 feature engineering.

    Every data-dependent step lives inside the Pipeline, so it is fitted on the training fold only.
    """
    scale = model_name == "logreg" or config == "C3"   # NB and trees are scale-invariant
    num_steps = []
    if model_name in ("logreg", "naive_bayes", "decision_tree"):  # lag features have NaN in the first row; trees handle NaN natively
        num_steps.append(("imputer", SimpleImputer(strategy="median")))
    if config == "C4":
        num_steps.append(("winsor", Winsorizer()))
    if scale:
        num_steps.append(("scaler", StandardScaler()))
    num_tf = Pipeline(num_steps) if num_steps else "passthrough"
    pre = ColumnTransformer([
        ("num", num_tf, numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    return Pipeline([("pre", pre), ("model", make_model(model_name, params))])


def features_for(config, extra):
    return NUMERIC + (extra if config == "C5" else [])


def compute_metrics(y_true, y_pred, proba, classes):
    k = len(classes)
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
    }
    cm = confusion_matrix(y_true, y_pred, labels=range(k))
    tn = cm.sum() - cm.sum(0) - cm.sum(1) + np.diag(cm)
    fp = cm.sum(0) - np.diag(cm)
    m["specificity"] = float(np.mean(tn / np.maximum(tn + fp, 1)))
    Y = label_binarize(y_true, classes=range(k))
    present = Y.sum(0) > 0
    try:
        m["auc_roc"] = roc_auc_score(Y[:, present], proba[:, present], average="macro")
    except ValueError:
        m["auc_roc"] = np.nan
    m["pr_auc"] = average_precision_score(Y[:, present], proba[:, present], average="macro")
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=range(k), zero_division=0)
    for i, c in enumerate(classes):
        m[f"precision_{c}"], m[f"recall_{c}"], m[f"f1_{c}"] = p[i], r[i], f[i]
    return m, cm


def fit_eval(pipe, Xtr, ytr, Xva, yva, classes, sample_weight=None):
    t0 = time.perf_counter()
    if sample_weight is not None:
        pipe.fit(Xtr, ytr, model__sample_weight=sample_weight)
    else:
        pipe.fit(Xtr, ytr)
    fit_t = time.perf_counter() - t0
    t0 = time.perf_counter()
    proba = pipe.predict_proba(Xva)
    pred = proba.argmax(1)
    inf_t = time.perf_counter() - t0
    m, cm = compute_metrics(yva, pred, proba, classes)
    m["fit_time_sec"], m["inference_time_sec"] = fit_t, inf_t
    m["model_size_mb"] = len(pickle.dumps(pipe)) / 1e6
    return m, cm, pred, proba


def model_family(name):
    return {"dummy_most_frequent": "baseline", "dummy_stratified": "baseline",
            "naive_bayes": "baseline", "decision_tree": "baseline",
            "logreg": "linear", "xgboost": "boosting", "lightgbm": "boosting"}[name.replace("_tuned", "")]


def pipeline_hash(pipe):
    """Deterministic short hash of the unfitted pipeline (structure + every hyperparameter)."""
    import hashlib
    return hashlib.sha256(repr(pipe.get_params(deep=True)).encode()).hexdigest()[:12]


def git_commit():
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def library_versions():
    import sklearn, xgboost, lightgbm, numpy, scipy, sys
    return json.dumps({"python": sys.version.split()[0], "sklearn": sklearn.__version__,
                       "xgboost": xgboost.__version__, "lightgbm": lightgbm.__version__,
                       "numpy": numpy.__version__, "pandas": pd.__version__,
                       "scipy": scipy.__version__})
