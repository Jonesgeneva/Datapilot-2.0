"""Phase 8 — lean baseline predictive modelling (scikit-learn)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from server.serialize import clean

MODELS = {
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
    "linear": "Linear / Logistic Regression",
}


def detect_task(y: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(y) or not pd.api.types.is_numeric_dtype(y):
        return "classification"
    return "classification" if y.nunique() <= 10 and (y.dropna() % 1 == 0).all() else "regression"


def suggest_targets(df: pd.DataFrame) -> list[dict]:
    out = []
    n_rows = len(df)
    for c in df.columns:
        s = df[c]
        n = s.nunique(dropna=True)
        numeric = pd.api.types.is_numeric_dtype(s)
        if n < 2 or pd.api.types.is_datetime64_any_dtype(s):
            continue
        if not numeric and n > 25:                      # free text / dates-as-text / identifiers
            continue
        if numeric and n >= 0.95 * n_rows and (s.dropna() % 1 == 0).all():   # unique integer key
            continue
        out.append({"name": c, "task": detect_task(s.dropna()), "unique": int(n)})
    return out


def run(df: pd.DataFrame, target: str, model: str = "random_forest", task: str = "auto", test_size: float = 0.2) -> dict:
    if target not in df.columns:
        raise ValueError(f"Unknown target column '{target}'.")
    data = df.dropna(subset=[target]).copy()
    if len(data) < 30:
        raise ValueError(f"Need at least 30 rows with a known '{target}' to train a reliable baseline (found {len(data)}).")
    y = data[target]
    task = detect_task(y) if task == "auto" else task

    # choose feature columns, excluding identifiers / free text / datetimes
    excluded: list[dict] = []
    feats: list[str] = []
    for c in data.columns:
        if c == target:
            continue
        s = data[c]
        nun = s.nunique(dropna=True)
        if pd.api.types.is_datetime64_any_dtype(s):
            excluded.append({"column": c, "reason": "datetime"})
        elif nun <= 1:
            excluded.append({"column": c, "reason": "constant"})
        elif not pd.api.types.is_numeric_dtype(s) and nun > max(30, 0.5 * len(data)):
            excluded.append({"column": c, "reason": "high-cardinality / identifier text"})
        elif pd.api.types.is_numeric_dtype(s) and (c.lower() == "id" or c.lower().endswith("_id") or c.lower().endswith("id")) and nun >= 0.95 * len(data):
            excluded.append({"column": c, "reason": "looks like an identifier"})
        else:
            feats.append(c)
    if not feats:
        raise ValueError("No usable feature columns remain after excluding identifiers/constants.")

    X = data[feats].copy()
    for c in X.columns:
        if X[c].dtype == bool:
            X[c] = X[c].astype(str)
    num = [c for c in feats if pd.api.types.is_numeric_dtype(X[c])]
    cat = [c for c in feats if c not in num]
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", max_categories=30))]), cat),
    ])

    if task == "classification":
        yv = y.astype(str)
        if yv.nunique() > 25:
            raise ValueError("Target has more than 25 classes; choose a different target or regression.")
        est = {"random_forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
               "gradient_boosting": GradientBoostingClassifier(random_state=42),
               "linear": LogisticRegression(max_iter=1000)}[model]
        strat = yv if yv.value_counts().min() >= 2 else None
    else:
        yv = pd.to_numeric(y, errors="coerce")
        est = {"random_forest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
               "gradient_boosting": GradientBoostingRegressor(random_state=42),
               "linear": LinearRegression()}[model]
        strat = None

    Xtr, Xte, ytr, yte = train_test_split(X, yv, test_size=test_size, random_state=42, stratify=strat)
    pipe = Pipeline([("pre", pre), ("est", est)]).fit(Xtr, ytr)
    pred = pipe.predict(Xte)

    res: dict = {"task": task, "model": MODELS[model], "target": target, "features": feats, "excluded": excluded,
                 "n_train": len(Xtr), "n_test": len(Xte)}
    if task == "regression":
        rmse = float(np.sqrt(mean_squared_error(yte, pred)))
        base = float(np.sqrt(mean_squared_error(yte, np.full(len(yte), ytr.mean()))))
        res["metrics"] = {"R²": r2_score(yte, pred), "MAE": mean_absolute_error(yte, pred), "RMSE": rmse, "Baseline RMSE": base}
        k = min(400, len(yte))
        idx = np.random.RandomState(0).choice(len(yte), k, replace=False)
        res["actual_vs_pred"] = np.c_[np.asarray(yte)[idx], pred[idx]]
        res["headline"] = f"Explains {max(res['metrics']['R²'], 0) * 100:.0f}% of the variance in {target} on unseen data."
    else:
        labels = sorted(yv.unique())
        res["metrics"] = {"Accuracy": accuracy_score(yte, pred), "F1 (weighted)": f1_score(yte, pred, average="weighted"),
                          "Baseline (majority)": float((yte == ytr.mode()[0]).mean())}
        res["confusion"] = {"labels": labels, "matrix": confusion_matrix(yte, pred, labels=labels)}
        res["headline"] = f"Predicts {target} correctly {res['metrics']['Accuracy'] * 100:.0f}% of the time on unseen data."

    # permutation importance on original columns (capped for speed)
    cap = min(len(Xte), 1500)
    try:
        pi = permutation_importance(pipe, Xte.iloc[:cap], yte.iloc[:cap], n_repeats=5, random_state=42, n_jobs=-1)
        imp = sorted(zip(feats, pi.importances_mean, pi.importances_std), key=lambda t: -t[1])
        res["importance"] = [{"feature": f, "importance": max(float(m), 0.0), "std": float(s)} for f, m, s in imp]
    except Exception:
        res["importance"] = []
    return clean(res)
