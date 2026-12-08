"""
DataPilot 3.0 — Phase 8: interactive predictive analytics engine.

Scope
  * Regression and classification with scikit-learn Pipelines (preprocessing is fitted on the TRAINING split only).
  * Task detection, feature/target validation, target-leakage screening, cost safeguards.
  * Evaluation on a held-out test split, same-split model comparison, single-row prediction with schema validation.
  * Model-specific feature importance / coefficients (never presented as causal).

Not here (on purpose)
  * No pickle/joblib files are ever read or written; trained models live in the caller's in-memory session store.
  * No eval/exec, no network access, no paid or cloud services.
  * Phase 2's preprocessor is intentionally not used inside the fit: it imputes/encodes/scales the *whole* frame,
    which would leak test-set statistics into training.  sklearn Pipelines fitted on the train split are used instead.
"""
from __future__ import annotations

import math
import re
import time
import uuid
import warnings
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, mean_absolute_error,
                             mean_squared_error, precision_recall_fscore_support, r2_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from server.serialize import clean

# ------------------------------------------------------------------ limits (all enforced server-side)
DEFAULT_SEED = 42
MIN_ROWS = 30                    # usable rows (after dropping missing targets / duplicates)
MAX_TRAIN_ROWS = 50_000          # larger frames are sampled deterministically, with a warning
MAX_FEATURES = 60
MAX_CLASSES = 25
MAX_CATEGORY_LEVELS = 50         # per categorical feature
MAX_ENCODED_COLUMNS = 600
MAX_COST_UNITS = 2.0e9           # rows x encoded columns x trees (see estimate_cost)
MAX_MODELS_PER_SESSION = 12
TEST_SIZE_RANGE = (0.1, 0.5)
SAMPLE_POINTS = 500              # scatter points returned for actual-vs-predicted
MODEL_ID_RE = re.compile(r"^[0-9a-f]{12}$")

TASKS = ("regression", "classification")
MODELS: dict[str, dict[str, str]] = {
    "regression": {"linear": "Linear Regression", "decision_tree": "Decision Tree Regressor", "random_forest": "Random Forest Regressor"},
    "classification": {"logistic": "Logistic Regression", "decision_tree": "Decision Tree Classifier", "random_forest": "Random Forest Classifier"},
}
# user-tunable hyper-parameters: name, type, bounds, default (anything else is rejected)
PARAMS: dict[str, list[dict]] = {
    "linear": [],
    "logistic": [
        {"name": "C", "type": "float", "min": 0.001, "max": 1000.0, "default": 1.0, "label": "Inverse regularisation (C)"},
        {"name": "balanced", "type": "bool", "default": False, "label": "Balance class weights"},
    ],
    "decision_tree": [
        {"name": "max_depth", "type": "int", "min": 1, "max": 30, "default": 6, "label": "Max depth"},
        {"name": "min_samples_leaf", "type": "int", "min": 1, "max": 200, "default": 5, "label": "Min samples per leaf"},
        {"name": "balanced", "type": "bool", "default": False, "label": "Balance class weights", "only": "classification"},
    ],
    "random_forest": [
        {"name": "n_estimators", "type": "int", "min": 10, "max": 300, "default": 100, "label": "Trees"},
        {"name": "max_depth", "type": "int", "min": 1, "max": 30, "default": 12, "label": "Max depth"},
        {"name": "min_samples_leaf", "type": "int", "min": 1, "max": 200, "default": 2, "label": "Min samples per leaf"},
        {"name": "balanced", "type": "bool", "default": False, "label": "Balance class weights", "only": "classification"},
    ],
}
REGRESSION_METRICS = {"rmse": ("RMSE", False), "mae": ("MAE", False), "r2": ("R²", True)}          # (label, higher_is_better)
CLASSIFICATION_METRICS = {"f1_macro": ("F1 (macro)", True), "f1_weighted": ("F1 (weighted)", True),
                          "accuracy": ("Accuracy", True), "balanced_accuracy": ("Balanced accuracy", True)}
EVALUATION_NOTE = ("These results come from one random train/test split of your data. They depend on data quality, the features "
                   "you selected, the split and the model settings, and say nothing about data you have not provided.")
CAUSAL_NOTE = "Importance and coefficients describe what THIS model relies on. They are associations, not causes."


# ------------------------------------------------------------------ stored model
@dataclass
class ModelRecord:
    id: str
    created: float
    task: str
    model_key: str
    model_name: str
    target: str
    features: list
    num_cols: list
    cat_cols: list
    bool_cols: list
    params: dict
    seed: int
    test_size: float
    pipeline: Any
    metrics: dict
    schema: list
    n_train: int
    n_test: int
    source: str = "dataset"
    classes: list = field(default_factory=list)
    importance: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)

    def summary(self) -> dict:
        return {"model_id": self.id, "model": self.model_name, "model_key": self.model_key, "task": self.task, "target": self.target,
                "n_features": len(self.features), "metrics": self.metrics, "n_train": self.n_train, "n_test": self.n_test,
                "seed": self.seed, "test_size": self.test_size, "created": self.created, "source": self.source}


# ------------------------------------------------------------------ small helpers
def _is_bool(s: pd.Series) -> bool:
    return pd.api.types.is_bool_dtype(s)


def _is_num(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not _is_bool(s)


def _looks_datetime(s: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(s):
        return True
    if _is_num(s) or _is_bool(s):
        return False
    sample = s.dropna().astype(str).head(200)
    if len(sample) < 5 or sample.str.len().median() < 6:
        return False
    try:
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    except Exception:
        return False
    return float(parsed.notna().mean()) >= 0.9


def _name_tokens(name: str) -> set:
    return {t for t in re.split(r"[^a-z0-9]+", str(name).lower()) if t}


def _num_ok(x: Any) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _class_labels(y: pd.Series) -> pd.Series:
    if _is_bool(y):
        return y.astype(str)
    if _is_num(y) and (y.dropna() % 1 == 0).all():
        return y.astype("Int64").astype(str).where(y.notna())
    return y.astype(str).where(y.notna())


def _finite_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)


# ------------------------------------------------------------------ task detection
def detect_task(y: pd.Series) -> dict:
    """Suggest regression/classification from dtype and cardinality. The caller must still let the user confirm."""
    s = y.dropna()
    n = len(s)
    if n == 0:
        raise ValueError("The target column has no values.")
    nun = int(s.nunique())
    if nun < 2:
        raise ValueError("The target column is constant (only one distinct value); there is nothing to predict.")
    can_reg = _is_num(s)
    can_cls = 2 <= nun <= MAX_CLASSES
    if _is_bool(s):
        task, why, conf = "classification", "True/False column", "high"
    elif not can_reg:
        task, why, conf = "classification", f"text/categorical column with {nun} distinct values", "high" if can_cls else "low"
    elif nun == 2:
        task, why, conf = "classification", "numeric column with exactly 2 distinct values (looks like a 0/1 flag)", "high"
    elif (s % 1 == 0).all() and nun <= 10:
        task, why, conf = "classification", f"whole numbers with only {nun} distinct values (could also be a count — confirm)", "medium"
    elif (s % 1 == 0).all() and nun <= MAX_CLASSES and nun <= 0.05 * n:
        task, why, conf = "regression", f"whole numbers with {nun} distinct values (could be categories — confirm)", "medium"
    else:
        task, why, conf = "regression", f"continuous numeric column ({nun:,} distinct values)", "high"
    if task == "classification" and not can_cls:
        why += f"; more than {MAX_CLASSES} classes is not supported"
    return {"task": task, "reason": why, "confidence": conf, "unique": nun, "rows_with_value": int(n),
            "supports": {"regression": bool(can_reg), "classification": bool(can_cls)}}


# ------------------------------------------------------------------ column profiling + overview
def profile_columns(df: pd.DataFrame) -> list[dict]:
    n = len(df)
    out = []
    for c in df.columns:
        s = df[c]
        nun = int(s.nunique(dropna=True))
        miss = float(s.isna().mean() * 100) if n else 0.0
        reason = None
        if _looks_datetime(s):
            kind, reason = "datetime", "date/time column (not supported as a feature; derive numeric parts first)"
        elif _is_bool(s):
            kind = "boolean"
        elif _is_num(s):
            kind = "numeric"
        else:
            kind = "categorical"
        if reason is None:
            if nun == 0:
                reason = "all values missing"
            elif nun <= 1:
                reason = "constant column (carries no information)"
            elif kind == "numeric" and n and nun >= 0.95 * n and (s.dropna() % 1 == 0).all():
                reason = "looks like a row identifier"
            elif kind == "categorical" and n and nun >= 0.95 * n:
                reason = "unique per row (identifier or free text)"
            elif kind == "categorical" and nun > MAX_CATEGORY_LEVELS:
                reason = f"too many categories ({nun} > {MAX_CATEGORY_LEVELS})"
        out.append({"name": str(c), "kind": kind, "unique": nun, "missing_pct": round(miss, 2),
                    "usable_as_feature": reason is None, "reason": reason,
                    "target_support": {"regression": kind == "numeric" and nun >= 2,
                                       "classification": 2 <= nun <= MAX_CLASSES and kind != "datetime"}})
    return out


def model_catalog() -> dict:
    return {"tasks": list(TASKS), "models": MODELS, "params": PARAMS,
            "metrics": {"regression": {k: {"label": v[0], "higher_is_better": v[1]} for k, v in REGRESSION_METRICS.items()},
                        "classification": {k: {"label": v[0], "higher_is_better": v[1]} for k, v in CLASSIFICATION_METRICS.items()}}}


def overview(df: pd.DataFrame, source: str = "dataset") -> dict:
    cols = profile_columns(df)
    for c in cols:
        if c["target_support"]["regression"] or c["target_support"]["classification"]:
            try:
                c["suggested_task"] = detect_task(df[c["name"]])["task"]
            except ValueError:
                c["suggested_task"] = None
    return {"source": source, "rows": int(len(df)), "columns": cols,
            "memory_mb": round(float(df.memory_usage(deep=True).sum()) / 1e6, 2),
            "limits": {"min_rows": MIN_ROWS, "max_train_rows": MAX_TRAIN_ROWS, "max_features": MAX_FEATURES, "max_classes": MAX_CLASSES,
                       "max_category_levels": MAX_CATEGORY_LEVELS, "test_size": list(TEST_SIZE_RANGE), "max_models": MAX_MODELS_PER_SESSION},
            "catalog": model_catalog(), "defaults": {"test_size": 0.2, "seed": DEFAULT_SEED},
            "notes": [EVALUATION_NOTE, CAUSAL_NOTE]}


# ------------------------------------------------------------------ leakage screening
def check_leakage(df: pd.DataFrame, target: str, features: list[str], task: str, seed: int = DEFAULT_SEED) -> list[dict]:
    """Screen for features that (almost) give away the target. 'error' blocks training; 'warning' is reported with the result."""
    out: list[dict] = []
    y = df[target]
    n = len(df)
    for c in features:
        x = df[c]
        both = pd.concat([x, y], axis=1).dropna()
        if len(both) < 10:
            continue
        xs, ys = both.iloc[:, 0], both.iloc[:, 1]
        found = None
        if (xs.astype(str).values == ys.astype(str).values).all():
            found = ("error", "identical to the target", 1.0)
        elif _is_num(xs) and _is_num(ys) and xs.nunique() > 1 and ys.nunique() > 1:
            r = float(np.corrcoef(xs.astype(float), ys.astype(float))[0, 1])
            if abs(r) >= 0.9999:
                found = ("error", f"is a linear copy of the target (|r| = {abs(r):.4f})", abs(r))
            elif abs(r) >= 0.95:
                found = ("warning", f"is almost perfectly correlated with the target (|r| = {abs(r):.3f}); it may be derived from it", abs(r))
        if found is None and task == "classification":
            lab = _class_labels(ys)
            base = float(lab.value_counts(normalize=True).iloc[0])
            if base < 0.95:
                if xs.nunique() <= max(2, min(MAX_CATEGORY_LEVELS, len(both) // 5)):
                    g = pd.crosstab(xs.astype(str), lab)
                    purity = float(g.max(axis=1).sum() / g.values.sum())
                    if purity >= 0.99:
                        found = ("warning", f"almost perfectly determines the target (purity {purity:.1%} vs {base:.1%} majority)", purity)
                elif _is_num(xs):
                    Xtr, Xte, ytr, yte = train_test_split(xs.astype(float).to_frame(), lab, test_size=0.3, random_state=seed)
                    acc = float((DecisionTreeClassifier(max_depth=3, random_state=seed).fit(Xtr, ytr).predict(Xte) == yte).mean())
                    if acc >= 0.99:
                        found = ("warning", f"alone predicts the target with {acc:.1%} test accuracy (vs {base:.1%} majority)", acc)
        elif found is None and task == "regression" and _is_num(ys) and not _is_num(xs) and xs.nunique() <= max(2, len(both) // 5):
            groups = ys.groupby(xs.astype(str))
            tot = float(((ys - ys.mean()) ** 2).sum())
            if tot > 0:
                eta2 = float(1 - ((ys - groups.transform("mean")) ** 2).sum() / tot)
                if eta2 >= 0.98:
                    found = ("warning", f"explains {eta2:.1%} of the target's variance on its own", eta2)
        if found is None and _name_tokens(target) and _name_tokens(target) <= _name_tokens(c):
            found = ("warning", f"its name contains the target name '{target}'; it may be derived from the target", None)
        if found:
            out.append({"column": c, "severity": found[0], "reason": found[1], "score": found[2]})
    return out


# ------------------------------------------------------------------ validation
def _validate_split_params(test_size: Any, seed: Any) -> tuple[float, int]:
    if isinstance(test_size, bool) or not _num_ok(test_size):
        raise ValueError("test_size must be a number between 0.1 and 0.5.")
    ts = float(test_size)
    if not (TEST_SIZE_RANGE[0] <= ts <= TEST_SIZE_RANGE[1]):
        raise ValueError(f"test_size must be between {TEST_SIZE_RANGE[0]} and {TEST_SIZE_RANGE[1]} (got {ts}).")
    if isinstance(seed, bool) or not _num_ok(seed) or float(seed) != int(float(seed)) or not (0 <= int(float(seed)) <= 2**31 - 1):
        raise ValueError("random_state must be a whole number between 0 and 2147483647.")
    return ts, int(float(seed))


def validate_params(model_key: str, params: Optional[dict], task: str) -> dict:
    spec = [p for p in PARAMS.get(model_key, []) if p.get("only", task) == task]
    allowed = {p["name"]: p for p in spec}
    params = params or {}
    if not isinstance(params, dict):
        raise ValueError("params must be an object.")
    unknown = [k for k in params if k not in allowed]
    if unknown:
        raise ValueError(f"Unknown or unsupported setting(s) for {MODELS[task][model_key]}: {', '.join(map(str, unknown))}.")
    out = {}
    for name, p in allowed.items():
        v = params.get(name, p["default"])
        if p["type"] == "bool":
            if not isinstance(v, bool):
                raise ValueError(f"'{p['label']}' must be true or false.")
        else:
            if isinstance(v, bool) or not _num_ok(v):
                raise ValueError(f"'{p['label']}' must be a number.")
            v = float(v)
            if p["type"] == "int":
                if v != int(v):
                    raise ValueError(f"'{p['label']}' must be a whole number.")
                v = int(v)
            if not (p["min"] <= v <= p["max"]):
                raise ValueError(f"'{p['label']}' must be between {p['min']} and {p['max']} (got {v}).")
        out[name] = v
    return out


def _check_model(task: str, model_key: str) -> None:
    if task not in TASKS:
        raise ValueError("task must be 'regression' or 'classification'.")
    if model_key not in MODELS[task]:
        raise ValueError(f"Model '{model_key}' is not available for {task}. Choose one of: {', '.join(MODELS[task])}.")


def validate_request(df: pd.DataFrame, target: Any, features: Any, task: Any) -> dict:
    """Return {ok, errors, warnings, leakage, ...}. Never mutates df. Errors block training."""
    errors: list[dict] = []
    warnings: list[dict] = []

    def err(code, msg, column=None):
        errors.append({"code": code, "message": msg, **({"column": column} if column else {})})

    def warn(code, msg, column=None):
        warnings.append({"code": code, "message": msg, **({"column": column} if column else {})})

    if df is None or len(df) == 0 or df.shape[1] == 0:
        err("empty_dataset", "The dataset is empty.")
        return {"ok": False, "errors": errors, "warnings": warnings, "leakage": []}
    if not isinstance(target, str) or target not in df.columns:
        err("unknown_target", f"Target column '{target}' does not exist in the dataset." if isinstance(target, str) else "Choose a target column.")
        return {"ok": False, "errors": errors, "warnings": warnings, "leakage": []}
    if task not in TASKS:
        err("bad_task", "Confirm the task: 'regression' or 'classification'.")
    if not isinstance(features, list) or not features:
        err("no_features", "Select at least one feature column.")
        features = []
    if any(not isinstance(f, str) for f in features):
        err("bad_feature", "Feature names must be text.")
        features = [f for f in features if isinstance(f, str)]
    dups = sorted({f for f in features if features.count(f) > 1})
    if dups:
        err("duplicate_features", f"Duplicate feature selections: {', '.join(dups)}.")
    features = list(dict.fromkeys(features))
    if target in features:
        err("target_in_features", f"The target '{target}' cannot also be an input feature.", target)
        features = [f for f in features if f != target]
    missing_cols = [f for f in features if f not in df.columns]
    if missing_cols:
        err("unknown_feature", f"Feature column(s) not in the dataset: {', '.join(missing_cols)}.")
        features = [f for f in features if f in df.columns]
    if len(features) > MAX_FEATURES:
        err("too_many_features", f"At most {MAX_FEATURES} features can be used (selected {len(features)}).")

    y = df[target]
    n_missing = int(y.isna().sum())
    usable = len(df) - n_missing
    if n_missing:
        warn("missing_target", f"{n_missing:,} row(s) have no '{target}' value and will be left out of training and testing.", target)
    if usable == 0:
        err("target_all_missing", f"The target '{target}' has no values.", target)
    elif y.dropna().nunique() < 2:
        err("constant_target", f"The target '{target}' is constant, so there is nothing to predict.", target)
    elif usable < MIN_ROWS:
        err("insufficient_rows", f"Need at least {MIN_ROWS} rows with a known '{target}'; found {usable}.")
    if task in TASKS and usable and y.dropna().nunique() >= 2:
        if task == "regression" and not _is_num(y):
            err("target_not_numeric", f"'{target}' is not numeric, so it cannot be used for regression. Choose classification.", target)
        if task == "classification":
            k = int(y.dropna().nunique())
            if k > MAX_CLASSES:
                err("too_many_classes", f"'{target}' has {k} distinct values; classification supports at most {MAX_CLASSES} classes. Choose regression or another target.", target)
            else:
                lab = _class_labels(y.dropna())
                vc = lab.value_counts()
                tiny = vc[vc < 2]
                if len(tiny):
                    warn("rare_class", f"Class(es) with a single row ({', '.join(map(str, tiny.index[:5]))}); the split cannot be stratified.", target)
                share = vc.iloc[-1] / vc.sum()
                if share < 0.10 or vc.iloc[0] / vc.iloc[-1] >= 5:
                    warn("class_imbalance", f"Classes are imbalanced (smallest class {share:.1%} of rows). Accuracy can look high while rare classes are missed — "
                                            "look at recall/F1 and consider 'Balance class weights'.", target)

    prof = {p["name"]: p for p in profile_columns(df[[c for c in features]])} if features else {}
    for f in features:
        p = prof.get(f)
        if p and not p["usable_as_feature"]:
            code = ("constant_feature" if "constant" in p["reason"] else "datetime_feature" if p["kind"] == "datetime" else
                    "all_missing_feature" if "all values missing" in p["reason"] else "invalid_feature")
            err(code, f"Feature '{f}' cannot be used: {p['reason']}. Remove it from the selection.", f)
        elif p and p["missing_pct"] >= 50:
            warn("mostly_missing_feature", f"Feature '{f}' is {p['missing_pct']:.0f}% missing; missing values will be imputed from training data.", f)
        elif p and p["missing_pct"] > 0:
            warn("missing_values", f"Feature '{f}' has {p['missing_pct']:.1f}% missing values; they are imputed inside the pipeline (fitted on training rows only).", f)

    leak: list[dict] = []
    blocking = {e["column"] for e in errors if e.get("column")}
    target_errors = {"target_not_numeric", "too_many_classes", "bad_task", "constant_target", "target_all_missing", "insufficient_rows"}
    if task in TASKS and usable >= MIN_ROWS and y.dropna().nunique() >= 2 and not any(e["code"] in target_errors for e in errors):
        try:
            leak = check_leakage(df.loc[y.notna()], target, [f for f in features if f not in blocking], task)
        except Exception:
            leak = []
    for L in leak:
        if L["severity"] == "error":
            err("target_leakage", f"Feature '{L['column']}' {L['reason']}. It cannot be used to predict the target.", L["column"])
        else:
            warn("possible_leakage", f"Possible target leakage: '{L['column']}' {L['reason']}. A model using it may look better than it will in real use.", L["column"])
    return {"ok": not errors, "errors": errors, "warnings": warnings, "leakage": leak, "features": features,
            "rows_usable": int(usable), "rows_missing_target": n_missing}


def _raise_if_invalid(v: dict) -> None:
    if not v["ok"]:
        raise ValueError(" ".join(e["message"] for e in v["errors"][:4]))


# ------------------------------------------------------------------ data preparation
def prepare(df: pd.DataFrame, target: str, features: list[str], task: str, drop_duplicates: bool = True, seed: int = DEFAULT_SEED) -> dict:
    """Return a clean *copy* of the needed columns (the session's dataset is never modified)."""
    data = df[features + [target]].copy()
    info = {"rows_in": int(len(data))}
    y = data[target]
    keep = y.notna()
    if task == "regression":
        yn = _finite_numeric(y)
        keep &= yn.notna()
        data[target] = yn
    info["dropped_missing_target"] = int((~keep).sum())
    data = data[keep]
    if drop_duplicates:
        before = len(data)
        data = data.drop_duplicates()
        info["dropped_duplicates"] = int(before - len(data))
    else:
        info["dropped_duplicates"] = 0
    info["sampled_from"] = None
    if len(data) > MAX_TRAIN_ROWS:
        info["sampled_from"] = int(len(data))
        data = data.sample(MAX_TRAIN_ROWS, random_state=seed)
    if len(data) < MIN_ROWS:
        raise ValueError(f"Only {len(data)} usable rows remain after cleaning (need {MIN_ROWS}).")
    X = data[features].copy()
    bool_cols = [c for c in features if _is_bool(X[c])]
    for c in bool_cols:
        X[c] = X[c].map({True: "True", False: "False"})
    num = [c for c in features if _is_num(X[c])]
    for c in num:
        X[c] = _finite_numeric(X[c]).astype(float)
    cat = [c for c in features if c not in num]
    for c in cat:
        X[c] = X[c].astype("object").where(X[c].notna(), np.nan)
        X[c] = X[c].map(lambda v: v if (isinstance(v, float) and math.isnan(v)) else str(v))
    yv = _class_labels(data[target]) if task == "classification" else data[target].astype(float)
    info["rows_used"] = int(len(data))
    return {"X": X, "y": yv, "num": num, "cat": cat, "bool_cols": bool_cols, "info": info}


def split(X: pd.DataFrame, y: pd.Series, task: str, test_size: float, seed: int) -> dict:
    warnings = []
    strat = None
    if task == "classification":
        vc = y.value_counts()
        n_test = math.ceil(len(y) * test_size)
        if vc.min() >= 2 and n_test >= len(vc) and (len(y) - n_test) >= len(vc):
            strat = y
        else:
            warnings.append({"code": "not_stratified", "message": "The split could not be stratified (a class is too rare for the chosen test size), so class proportions may differ between train and test."})
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=strat)
    if len(yte) < 30:
        warnings.append({"code": "small_test_set", "message": f"The test set has only {len(yte)} rows, so metrics are noisy."})
    return {"Xtr": Xtr, "Xte": Xte, "ytr": ytr, "yte": yte, "warnings": warnings, "stratified": strat is not None}


# ------------------------------------------------------------------ model construction + cost
def estimate_cost(n_rows: int, enc_cols: int, model_key: str, params: dict) -> float:
    trees = params.get("n_estimators", 1) if model_key == "random_forest" else 1
    return float(n_rows) * max(enc_cols, 1) * trees


def _encoded_columns(X: pd.DataFrame, num: list, cat: list) -> int:
    return len(num) + sum(min(int(X[c].nunique(dropna=True)), MAX_CATEGORY_LEVELS) for c in cat)


def build_pipeline(task: str, model_key: str, num: list, cat: list, params: dict, seed: int) -> Pipeline:
    scale = model_key in ("linear", "logistic")                 # scaling only where it matters
    parts = []
    if num:
        steps = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else [])
        parts.append(("num", Pipeline(steps), num))
    if cat:
        parts.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                                       ("oh", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False))]), cat))
    cw = "balanced" if params.get("balanced") else None
    d, leaf = params.get("max_depth"), params.get("min_samples_leaf")
    if task == "regression":
        est = {"linear": lambda: LinearRegression(),
               "decision_tree": lambda: DecisionTreeRegressor(max_depth=d, min_samples_leaf=leaf, random_state=seed),
               "random_forest": lambda: RandomForestRegressor(n_estimators=params.get("n_estimators"), max_depth=d, min_samples_leaf=leaf, random_state=seed, n_jobs=1)}[model_key]()
    else:
        est = {"logistic": lambda: LogisticRegression(C=params.get("C", 1.0), max_iter=2000, class_weight=cw, random_state=seed),
               "decision_tree": lambda: DecisionTreeClassifier(max_depth=d, min_samples_leaf=leaf, class_weight=cw, random_state=seed),
               "random_forest": lambda: RandomForestClassifier(n_estimators=params.get("n_estimators"), max_depth=d, min_samples_leaf=leaf, class_weight=cw, random_state=seed, n_jobs=1)}[model_key]()
    return Pipeline([("pre", ColumnTransformer(parts, remainder="drop", verbose_feature_names_out=True)), ("est", est)])


# ------------------------------------------------------------------ evaluation
def _hist(values: np.ndarray, bins: int = 24) -> dict:
    counts, edges = np.histogram(values, bins=bins)
    return {"edges": edges, "counts": counts}


def evaluate_regression(pipe: Pipeline, sp: dict, seed: int) -> dict:
    pred = pipe.predict(sp["Xte"])
    yte, ytr = sp["yte"].to_numpy(), sp["ytr"].to_numpy()
    mse = float(mean_squared_error(yte, pred))
    undefined = []
    r2 = float(r2_score(yte, pred)) if len(yte) >= 2 and np.var(yte) > 0 else None
    if r2 is None:
        undefined.append("R² is undefined because the test target has no variance (or fewer than 2 rows).")
    base_pred = np.full(len(yte), ytr.mean())
    tr_pred = pipe.predict(sp["Xtr"])
    metrics = {"MAE": float(mean_absolute_error(yte, pred)), "MSE": mse, "RMSE": float(math.sqrt(mse)), "R²": r2}
    k = min(SAMPLE_POINTS, len(yte))
    idx = np.random.RandomState(seed).choice(len(yte), k, replace=False)
    resid = yte - pred
    return {"metrics": metrics, "undefined": undefined,
            "baseline": {"RMSE": float(math.sqrt(mean_squared_error(yte, base_pred))), "MAE": float(mean_absolute_error(yte, base_pred)), "label": "always predicting the training mean"},
            "train_metrics": {"R²": float(r2_score(ytr, tr_pred)) if np.var(ytr) > 0 else None, "RMSE": float(math.sqrt(mean_squared_error(ytr, tr_pred)))},
            "charts": {"actual_vs_pred": np.c_[yte[idx], pred[idx]], "residuals": {**_hist(resid), "mean": float(resid.mean()), "std": float(resid.std())}}}


def evaluate_classification(pipe: Pipeline, sp: dict) -> dict:
    pred = pipe.predict(sp["Xte"])
    yte, ytr = sp["yte"], sp["ytr"]
    labels = sorted(set(sp["ytr"]) | set(yte))
    p, r, f, sup = precision_recall_fscore_support(yte, pred, labels=labels, zero_division=0)
    pm, rm, fm, _ = precision_recall_fscore_support(yte, pred, labels=labels, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(yte, pred, labels=labels, average="weighted", zero_division=0)
    never = [str(l) for l, c in zip(labels, [(pred == l).sum() for l in labels]) if c == 0 and (yte == l).any()]
    undefined = ([f"Precision is undefined (reported as 0) for class(es) the model never predicted: {', '.join(never)}."] if never else [])
    metrics = {"Accuracy": float(accuracy_score(yte, pred)), "Balanced accuracy": float(balanced_accuracy_score(yte, pred)),
               "Precision (macro)": float(pm), "Recall (macro)": float(rm), "F1 (macro)": float(fm),
               "Precision (weighted)": float(pw), "Recall (weighted)": float(rw), "F1 (weighted)": float(fw)}
    if len(labels) == 2:
        pos = labels[1]
        metrics.update({f"Precision ({pos})": float(p[1]), f"Recall ({pos})": float(r[1]), f"F1 ({pos})": float(f[1])})
    major = ytr.value_counts().index[0]
    return {"metrics": metrics, "undefined": undefined, "labels": labels,
            "baseline": {"Accuracy": float((yte == major).mean()), "label": f"always predicting the most common training class ('{major}')"},
            "train_metrics": {"Accuracy": float(accuracy_score(ytr, pipe.predict(sp["Xtr"])))},
            "per_class": [{"label": str(l), "precision": float(a), "recall": float(b), "f1": float(c), "support": int(d)} for l, a, b, c, d in zip(labels, p, r, f, sup)],
            "charts": {"confusion": {"labels": [str(l) for l in labels], "matrix": confusion_matrix(yte, pred, labels=labels)}}}


def _fold_names(names: list[str], num: list, cat: list) -> list[str]:
    """Map transformed column names ('num__age', 'cat__region_North') back to the original column."""
    out = []
    for n in names:
        if n.startswith("num__"):
            out.append(n[5:])
        else:
            body = n[5:]
            cands = [c for c in cat if body == c or body.startswith(c + "_")]
            out.append(max(cands, key=len) if cands else body)
    return out


def explain(pipe: Pipeline, model_key: str, num: list, cat: list, top_terms: int = 20) -> dict:
    est, pre = pipe.named_steps["est"], pipe.named_steps["pre"]
    names = list(pre.get_feature_names_out())
    orig = _fold_names(names, num, cat)
    if hasattr(est, "feature_importances_"):
        raw = np.asarray(est.feature_importances_, dtype=float)
        kind, method = "tree_importance", "Impurity-based importance (share of the model's splits)"
        signed = None
    else:
        coef = np.asarray(est.coef_, dtype=float)
        signed = coef if coef.ndim == 1 else (coef[0] if coef.shape[0] == 1 else None)
        raw = np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)
        kind, method = "coefficients", "Standardised coefficients (numeric inputs are scaled, so sizes are comparable)"
    agg: dict[str, float] = {}
    for o, v in zip(orig, raw):
        agg[o] = agg.get(o, 0.0) + float(v)
    total = sum(agg.values()) or 1.0
    items = sorted(({"feature": k, "importance": v / total, "raw": v} for k, v in agg.items()), key=lambda d: -d["importance"])
    res = {"kind": kind, "method": method, "items": items, "note": CAUSAL_NOTE}
    if signed is not None:
        terms = sorted(({"term": n.split("__", 1)[1], "coefficient": float(c)} for n, c in zip(names, signed)), key=lambda d: -abs(d["coefficient"]))
        res["coefficients"] = terms[:top_terms]
        res["coefficients_note"] = "Sign shows the direction of association inside this model; for classification it refers to the last class label."
    elif kind == "coefficients":
        res["coefficients_note"] = "Multi-class model: importance is the mean absolute coefficient across classes."
    return res


# ------------------------------------------------------------------ schema for prediction forms
def build_schema(X: pd.DataFrame, num: list, cat: list, features: list[str]) -> list[dict]:
    out = []
    for c in features:
        s = X[c]
        if c in num:
            v = s.dropna()
            out.append({"name": c, "kind": "numeric", "min": float(v.min()), "max": float(v.max()), "median": float(v.median()),
                        "integer": bool((v % 1 == 0).all()), "missing_pct": round(float(s.isna().mean() * 100), 2)})
        else:
            vc = s.dropna().value_counts()
            out.append({"name": c, "kind": "categorical", "categories": [str(k) for k in vc.index[:MAX_CATEGORY_LEVELS]],
                        "default": str(vc.index[0]) if len(vc) else None, "missing_pct": round(float(s.isna().mean() * 100), 2)})
    return out


# ------------------------------------------------------------------ training / comparison
def _fit_one(task, model_key, params, prep, sp, seed, test_size, target, features, source, warnings, store) -> tuple[ModelRecord, dict]:
    params = validate_params(model_key, params, task)
    enc = _encoded_columns(prep["X"], prep["num"], prep["cat"])
    if enc > MAX_ENCODED_COLUMNS:
        raise ValueError(f"The selected features expand to about {enc} model inputs (limit {MAX_ENCODED_COLUMNS}). Remove high-cardinality categorical features.")
    cost = estimate_cost(len(sp["Xtr"]), enc, model_key, params)
    if cost > MAX_COST_UNITS:
        raise ValueError("This configuration is too expensive for an interactive session "
                         f"(about {len(sp['Xtr']):,} rows x {enc} inputs x {params.get('n_estimators', 1)} trees). Reduce the trees, features or rows.")
    t0 = time.perf_counter()
    pipe = build_pipeline(task, model_key, prep["num"], prep["cat"], params, seed).fit(sp["Xtr"], sp["ytr"])
    secs = time.perf_counter() - t0
    ev = evaluate_regression(pipe, sp, seed) if task == "regression" else evaluate_classification(pipe, sp)
    notes = list(warnings)
    if task == "regression":
        r2, tr2 = ev["metrics"]["R²"], ev["train_metrics"]["R²"]
        if r2 is not None and r2 < 0:
            notes.append({"code": "worse_than_mean", "message": "R² is below 0: on unseen data this model is worse than always predicting the average."})
        elif r2 is not None and tr2 is not None and tr2 - r2 > 0.2:
            notes.append({"code": "overfitting", "message": f"Training R² ({tr2:.2f}) is much higher than test R² ({r2:.2f}); the model may be overfitting."})
    else:
        acc, base, tr = ev["metrics"]["Accuracy"], ev["baseline"]["Accuracy"], ev["train_metrics"]["Accuracy"]
        if acc <= base + 0.02:
            notes.append({"code": "no_better_than_baseline", "message": f"Accuracy ({acc:.1%}) is not meaningfully better than {ev['baseline']['label']} ({base:.1%}). Do not rely on it."})
        if tr - acc > 0.15:
            notes.append({"code": "overfitting", "message": f"Training accuracy ({tr:.1%}) is much higher than test accuracy ({acc:.1%}); the model may be overfitting."})
    for u in ev["undefined"]:
        notes.append({"code": "undefined_metric", "message": u})
    expl = explain(pipe, model_key, prep["num"], prep["cat"])
    rec = ModelRecord(id=uuid.uuid4().hex[:12], created=time.time(), task=task, model_key=model_key, model_name=MODELS[task][model_key], target=target,
                      features=list(features), num_cols=prep["num"], cat_cols=prep["cat"], bool_cols=prep["bool_cols"], params=params, seed=seed,
                      test_size=test_size, pipeline=pipe, metrics=ev["metrics"], schema=build_schema(sp["Xtr"], prep["num"], prep["cat"], features),
                      n_train=len(sp["Xtr"]), n_test=len(sp["Xte"]), source=source, classes=[str(c) for c in ev.get("labels", [])],
                      importance=expl, warnings=notes)
    store_model(store, rec)
    res = {"model_id": rec.id, "status": "trained", "model": rec.model_name, "model_key": model_key, "task": task, "target": target,
           "features": list(features), "params": params, "seed": seed, "test_size": test_size, "n_train": rec.n_train, "n_test": rec.n_test,
           "metrics": ev["metrics"], "baseline": ev["baseline"], "train_metrics": ev["train_metrics"], "charts": ev["charts"],
           "importance": expl, "schema": rec.schema, "warnings": notes, "train_seconds": round(secs, 3), "encoded_inputs": int(enc),
           "pipeline": _pipeline_steps(prep, model_key), "notes": [EVALUATION_NOTE]}
    if task == "classification":
        res["per_class"], res["classes"] = ev["per_class"], rec.classes
    return rec, res


def _pipeline_steps(prep: dict, model_key: str) -> list[str]:
    s = []
    if prep["num"]:
        s.append(f"{len(prep['num'])} numeric column(s): median imputation" + (" + standard scaling" if model_key in ("linear", "logistic") else " (no scaling needed for trees)"))
    if prep["cat"]:
        s.append(f"{len(prep['cat'])} categorical column(s): most-frequent imputation + one-hot encoding (unseen categories ignored)")
    s.append("All of the above are fitted on the training rows only, then applied to the test rows.")
    return s


def store_model(store: dict, rec: ModelRecord) -> None:
    while len(store) >= MAX_MODELS_PER_SESSION:
        store.pop(next(iter(store)))               # oldest first
    store[rec.id] = rec


def _setup(df, target, features, task, model_keys, test_size, seed, drop_duplicates):
    ts, seed = _validate_split_params(test_size, seed)
    v = validate_request(df, target, features, task)
    _raise_if_invalid(v)
    for m in model_keys:
        _check_model(task, m)
    feats = v["features"]
    prep = prepare(df, target, feats, task, drop_duplicates, seed)
    sp = split(prep["X"], prep["y"], task, ts, seed)
    warns = [{"code": w["code"], "message": w["message"], **({"column": w["column"]} if "column" in w else {})} for w in v["warnings"]] + sp["warnings"]
    info = prep["info"]
    if info["dropped_duplicates"]:
        warns.append({"code": "duplicates_removed", "message": f"{info['dropped_duplicates']:,} exact duplicate row(s) were removed from the training copy (your dataset is unchanged)."})
    if info["sampled_from"]:
        warns.append({"code": "sampled", "message": f"{info['sampled_from']:,} rows exceed the {MAX_TRAIN_ROWS:,}-row training limit; a deterministic random sample of {MAX_TRAIN_ROWS:,} was used."})
    return ts, seed, feats, prep, sp, warns, info, v


def train(df, target, features, task, model_key, store, params=None, test_size=0.2, seed=DEFAULT_SEED, drop_duplicates=True, source="dataset") -> dict:
    ts, seed, feats, prep, sp, warns, info, v = _setup(df, target, features, task, [model_key], test_size, seed, drop_duplicates)
    rec, res = _fit_one(task, model_key, params, prep, sp, seed, ts, target, feats, source, warns, store)
    res["data"] = {**info, "stratified": sp["stratified"], "source": source}
    res["leakage"] = v["leakage"]
    res["headline"] = headline(res)
    return clean(res)


def headline(res: dict) -> str:
    m = res["metrics"]
    if res["task"] == "regression":
        r2 = m.get("R²")
        return (f"{res['model']} explains {max(r2, 0) * 100:.0f}% of the variance in {res['target']} on held-out test rows (RMSE {m['RMSE']:.4g})."
                if r2 is not None else f"{res['model']}: RMSE {m['RMSE']:.4g} on held-out test rows.")
    return f"{res['model']} predicts {res['target']} correctly {m['Accuracy'] * 100:.0f}% of the time on held-out test rows (macro F1 {m['F1 (macro)']:.2f})."


def compare(df, target, features, task, store, models=None, params=None, test_size=0.2, seed=DEFAULT_SEED, metric=None, drop_duplicates=True, source="dataset") -> dict:
    models = list(dict.fromkeys(MODELS[task if task in MODELS else "regression"].keys() if models is None else models))
    if not models:
        raise ValueError("Choose at least one model to compare.")
    ts, seed, feats, prep, sp, warns, info, v = _setup(df, target, features, task, models, test_size, seed, drop_duplicates)
    table = REGRESSION_METRICS if task == "regression" else CLASSIFICATION_METRICS
    metric = metric or next(iter(table))
    if metric not in table:
        raise ValueError(f"Unknown metric '{metric}' for {task}. Choose one of: {', '.join(table)}.")
    label, higher = table[metric]
    key_name = label
    rows = []
    for m in models:
        try:
            rec, res = _fit_one(task, m, (params or {}).get(m), prep, sp, seed, ts, target, feats, source, warns, store)
            score = res["metrics"].get(key_name)
            train_score = res["train_metrics"].get({"R²": "R²", "RMSE": "RMSE", "Accuracy": "Accuracy"}.get(key_name, ""), None)
            rows.append({"model_key": m, "model": rec.model_name, "status": "trained", "model_id": rec.id, "metrics": res["metrics"], "score": score,
                         "train_score": train_score, "train_seconds": res["train_seconds"], "warnings": [w for w in res["warnings"] if w["code"] in ("overfitting", "no_better_than_baseline", "worse_than_mean", "undefined_metric")],
                         "baseline": res["baseline"]})
        except ValueError as e:
            rows.append({"model_key": m, "model": MODELS[task][m], "status": "failed", "error": str(e), "score": None})
        except Exception:
            rows.append({"model_key": m, "model": MODELS[task][m], "status": "failed", "error": "Training failed unexpectedly for this model.", "score": None})
    ok = [r for r in rows if r["status"] == "trained" and r["score"] is not None]
    best = None
    if ok:
        best = (max if higher else min)(ok, key=lambda r: r["score"])
        for i, r in enumerate(sorted(ok, key=lambda r: r["score"], reverse=higher), 1):
            r["rank"] = i
    note = None
    if best and len(ok) > 1:
        vals = sorted(r["score"] for r in ok)
        spread = abs(vals[-1] - vals[0])
        if spread <= 0.01 * max(abs(vals[-1]), 1e-9):
            note = "The top models are within 1% of each other on this single test split; the ranking is not reliable evidence that one is better."
    return clean({"task": task, "target": target, "features": feats, "metric": metric, "metric_label": label, "higher_is_better": higher,
                  "test_size": ts, "seed": seed, "n_train": len(sp["Xtr"]), "n_test": len(sp["Xte"]), "results": rows,
                  "best": ({"model_id": best["model_id"], "model": best["model"], "score": best["score"],
                            "statement": f"Best on the held-out test set by {label} ({'higher' if higher else 'lower'} is better); training scores were not used to choose."} if best else None),
                  "note": note, "warnings": warns, "data": {**info, "stratified": sp["stratified"], "source": source}, "notes": [EVALUATION_NOTE]})


# ------------------------------------------------------------------ prediction
def get_record(store: dict, model_id: Any) -> ModelRecord:
    if not isinstance(model_id, str) or not MODEL_ID_RE.match(model_id):
        raise ValueError("Invalid model id.")
    rec = store.get(model_id)
    if rec is None:
        raise LookupError("Model not found. Models are kept in memory for this session only; train it again.")
    return rec


def _clean_value(spec: dict, raw: Any, bool_col: bool) -> tuple[Any, Optional[str]]:
    blank = raw is None or (isinstance(raw, str) and raw.strip() == "") or (isinstance(raw, float) and math.isnan(raw))
    name = spec["name"]
    if blank:
        return np.nan, f"'{name}' was left blank; the training {'median' if spec['kind'] == 'numeric' else 'most frequent value'} is used."
    if spec["kind"] == "numeric":
        if isinstance(raw, bool) or not _num_ok(raw):
            raise ValueError(f"'{name}' must be a finite number.")
        v = float(raw)
        if v < spec["min"] or v > spec["max"]:
            return v, f"'{name}' = {v:g} is outside the range seen in training ({spec['min']:g} to {spec['max']:g}); the prediction is an extrapolation and may be unreliable."
        return v, None
    if isinstance(raw, (dict, list)):
        raise ValueError(f"'{name}' must be a single value.")
    s = str(raw).strip()
    if bool_col:
        low = s.lower()
        if low in ("true", "1", "yes"):
            s = "True"
        elif low in ("false", "0", "no"):
            s = "False"
        else:
            raise ValueError(f"'{name}' must be True or False.")
    if len(s) > 200:
        raise ValueError(f"'{name}' is too long.")
    if s not in spec["categories"]:
        return s, f"'{name}' = '{s}' was not seen in training; the model treats it as an unknown category."
    return s, None


def predict(store: dict, model_id: Any, values: Any) -> dict:
    rec = get_record(store, model_id)
    if not isinstance(values, dict):
        raise ValueError("values must be an object mapping feature names to values.")
    unknown = [k for k in values if k not in rec.features]
    if unknown:
        raise ValueError(f"Unknown feature(s): {', '.join(map(str, unknown[:5]))}. This model expects: {', '.join(rec.features)}.")
    row, notes = {}, []
    for spec in rec.schema:
        v, note = _clean_value(spec, values.get(spec["name"]), spec["name"] in rec.bool_cols)
        row[spec["name"]] = v
        if note:
            notes.append(note)
    if all(isinstance(v, float) and math.isnan(v) for v in row.values()):
        raise ValueError("Provide a value for at least one feature.")
    X = pd.DataFrame([row], columns=rec.features)
    for c in rec.num_cols:
        X[c] = X[c].astype(float)
    for c in rec.cat_cols:
        X[c] = X[c].astype("object")
    out = {"model_id": rec.id, "model": rec.model_name, "task": rec.task, "target": rec.target, "warnings": notes,
           "inputs": {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in row.items()}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)           # unknown categories are reported to the user instead
        raw_pred = rec.pipeline.predict(X)[0] if rec.task == "regression" else None
        proba = rec.pipeline.predict_proba(X)[0] if rec.task == "classification" else None
    if rec.task == "regression":
        out["prediction"] = float(raw_pred)
    else:
        est = rec.pipeline.named_steps["est"]
        pairs = sorted(({"label": str(c), "probability": float(p)} for c, p in zip(est.classes_, proba)), key=lambda d: -d["probability"])
        out["prediction"], out["probabilities"] = pairs[0]["label"], pairs
        out["probability_note"] = "Probabilities are the model's own scores; for trees and regularised models they are not guaranteed to be calibrated."
    return clean(out)


def model_info(rec: ModelRecord) -> dict:
    return clean({**rec.summary(), "features": rec.features, "params": rec.params, "schema": rec.schema, "importance": rec.importance,
                  "classes": rec.classes, "warnings": rec.warnings, "notes": [EVALUATION_NOTE]})


def report_summary(res: dict) -> dict:
    """Shape consumed by the existing Report page (session.prediction): headline/model/task/target/metrics(float only)."""
    return {"model_id": res.get("model_id"), "task": res["task"], "model": res["model"], "target": res["target"], "headline": res["headline"],
            "metrics": {k: float(v) for k, v in res["metrics"].items() if isinstance(v, (int, float)) and v is not None and math.isfinite(v)}}
