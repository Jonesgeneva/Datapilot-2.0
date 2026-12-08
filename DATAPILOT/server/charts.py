"""Chart *data* builders. The browser renders them (ECharts); no images are generated server-side."""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd

from utils.config import DEFAULT_HISTOGRAM_BINS, DEFAULT_MAX_BAR_CATEGORIES, DEFAULT_SCATTER_SAMPLE_LIMIT
from server.serialize import clean


def _num(df: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(df[col], errors="coerce").dropna()


def _kde(x: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Gaussian KDE with Silverman bandwidth (no scipy dependency)."""
    n = len(x)
    sd = np.std(x, ddof=1) if n > 1 else 0
    iqr = np.subtract(*np.percentile(x, [75, 25])) if n > 1 else 0
    s = min(sd, iqr / 1.34) if iqr > 0 else sd
    if n < 2 or s == 0:
        return np.zeros_like(grid)
    h = 0.9 * s * n ** (-1 / 5)
    z = (grid[:, None] - x[None, :]) / h
    return np.exp(-0.5 * z ** 2).sum(axis=1) / (n * h * np.sqrt(2 * np.pi))


def _box_stats(s: pd.Series) -> dict:
    q1, med, q3 = s.quantile([.25, .5, .75])
    iqr = q3 - q1
    lo_f, hi_f = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    inside = s[(s >= lo_f) & (s <= hi_f)]
    out = s[(s < lo_f) | (s > hi_f)]
    return {
        "min": inside.min() if len(inside) else s.min(), "q1": q1, "median": med, "q3": q3,
        "max": inside.max() if len(inside) else s.max(), "mean": s.mean(), "n": int(len(s)),
        "outliers": out.head(200).tolist(), "outlier_count": int(len(out)),
    }


def histogram(df, col, bins=DEFAULT_HISTOGRAM_BINS, kde=True):
    s = _num(df, col)
    if s.empty:
        raise ValueError(f"Column '{col}' has no numeric values to plot.")
    counts, edges = np.histogram(s.values, bins=int(bins))
    out = {"type": "histogram", "column": col, "edges": edges, "counts": counts,
           "stats": {"n": len(s), "mean": s.mean(), "median": s.median(), "std": s.std(), "min": s.min(), "max": s.max(),
                     "skew": s.skew() if len(s) > 2 else None}}
    if kde:
        grid = np.linspace(edges[0], edges[-1], 120)
        out["kde"] = [[x, y * len(s) * (edges[1] - edges[0])] for x, y in zip(grid, _kde(s.values, grid))]
    out["note"] = f"{len(s):,} non-null values in {int(bins)} bins."
    return clean(out)


def box(df, col, group_by: Optional[str] = None):
    s = _num(df, col)
    if s.empty:
        raise ValueError(f"Column '{col}' has no numeric values to plot.")
    groups = []
    if group_by and group_by in df.columns:
        sub = df[[col, group_by]].copy()
        sub[col] = pd.to_numeric(sub[col], errors="coerce")
        sub = sub.dropna()
        top = sub[group_by].astype(str).value_counts().head(12).index
        for g in top:
            gs = sub.loc[sub[group_by].astype(str) == g, col]
            if len(gs):
                groups.append({"name": g, **_box_stats(gs)})
    else:
        groups.append({"name": col, **_box_stats(s)})
    tot = sum(g["outlier_count"] for g in groups)
    return clean({"type": "box", "column": col, "group_by": group_by, "groups": groups,
                  "note": f"{tot:,} outlier point(s) beyond the 1.5×IQR whiskers."})


def bar(df, col, max_categories=DEFAULT_MAX_BAR_CATEGORIES):
    vc = df[col].astype("object").where(df[col].notna(), "∅ missing").astype(str).value_counts()
    total = int(vc.sum())
    shown = vc.head(int(max_categories))
    return clean({"type": "bar", "column": col, "categories": shown.index.tolist(), "counts": shown.values,
                  "pct": (shown.values / total * 100).round(2), "total": total, "unique": int(len(vc)),
                  "note": f"Showing top {len(shown)} of {len(vc)} categories ({total:,} rows)."})


def scatter(df, x, y, hue=None, sample_limit=DEFAULT_SCATTER_SAMPLE_LIMIT):
    cols = [x, y] + ([hue] if hue and hue in df.columns else [])
    sub = df[cols].copy()
    sub[x] = pd.to_numeric(sub[x], errors="coerce")
    sub[y] = pd.to_numeric(sub[y], errors="coerce")
    sub = sub.dropna()
    if sub.empty:
        raise ValueError("No complete (x, y) pairs available.")
    sampled = len(sub) > sample_limit
    full = sub
    if sampled:
        sub = sub.sample(sample_limit, random_state=42)
    series = []
    if hue and hue in sub.columns:
        top = sub[hue].astype(str).value_counts().head(10).index
        for g in top:
            gd = sub[sub[hue].astype(str) == g]
            series.append({"name": g, "data": gd[[x, y]].values})
    else:
        series.append({"name": "points", "data": sub[[x, y]].values})
    r = float(np.corrcoef(full[x], full[y])[0, 1]) if len(full) > 2 and full[x].std() > 0 and full[y].std() > 0 else None
    line = None
    if r is not None:
        m, b = np.polyfit(full[x], full[y], 1)
        x0, x1 = float(full[x].min()), float(full[x].max())
        line = [[x0, m * x0 + b], [x1, m * x1 + b]]
    return clean({"type": "scatter", "x": x, "y": y, "hue": hue, "series": series, "r": r, "trend": line, "n": len(full),
                  "note": f"{len(full):,} points" + (f" (sampled {sample_limit:,})" if sampled else "") +
                          (f" · Pearson r = {r:.3f}" if r is not None else "")})


def heatmap(df, method="pearson"):
    num = df.select_dtypes(include="number")
    num = num.loc[:, num.nunique() > 1]
    if num.shape[1] < 2:
        raise ValueError("Need at least two non-constant numerical columns.")
    c = num.corr(method=method)
    return clean({"type": "heatmap", "method": method, "labels": c.columns.tolist(), "matrix": c.values.round(4),
                  "note": f"{method.capitalize()} correlation across {c.shape[0]} numerical columns. Correlation ≠ causation."})


def compare(df, c1, c2):
    a, b = _num(df, c1), _num(df, c2)
    if a.empty or b.empty:
        raise ValueError("Both columns need numeric values.")
    # Compare on a common standardised (z-score) scale so different units are comparable.
    za, zb = (a - a.mean()) / (a.std() or 1), (b - b.mean()) / (b.std() or 1)
    lo, hi = float(min(za.min(), zb.min())), float(max(za.max(), zb.max()))
    grid = np.linspace(lo, hi, 120)
    return clean({"type": "compare", "c1": c1, "c2": c2, "grid": grid,
                  "d1": _kde(za.values, grid), "d2": _kde(zb.values, grid),
                  "box": [{"name": c1, **_box_stats(za)}, {"name": c2, **_box_stats(zb)}],
                  "raw": {c1: {"mean": a.mean(), "std": a.std()}, c2: {"mean": b.mean(), "std": b.std()}},
                  "note": "Both features standardised (z-score) so differing units are comparable."})


def missing(df):
    total = len(df)
    ms = df.isna().sum()
    order = ms.sort_values(ascending=False)
    return clean({"type": "missing", "columns": order.index.tolist(), "counts": order.values,
                  "pct": (order.values / max(total, 1) * 100).round(2), "rows": total,
                  "note": f"{int(ms.sum()):,} missing cells across {int((ms > 0).sum())} of {df.shape[1]} columns."})


def build(df: pd.DataFrame, p: dict) -> dict:
    t = p.get("type")
    if t == "histogram":
        return histogram(df, p["col"], p.get("bins", DEFAULT_HISTOGRAM_BINS), p.get("kde", True))
    if t == "box":
        return box(df, p["col"], p.get("group"))
    if t == "bar":
        return bar(df, p["col"], p.get("max_categories", DEFAULT_MAX_BAR_CATEGORIES))
    if t == "scatter":
        return scatter(df, p["x"], p["y"], p.get("hue"))
    if t == "heatmap":
        return heatmap(df, p.get("method", "pearson"))
    if t == "compare":
        return compare(df, p["c1"], p["c2"])
    if t == "missing":
        return missing(df)
    raise ValueError(f"Unknown chart type '{t}'.")


def column_cards(df: pd.DataFrame, profile: dict) -> list[dict]:
    """Per-column mini-profile with a sparkline-ready distribution."""
    cards = []
    n = len(df)
    for c in df.columns:
        s = df[c]
        kind = ("numeric" if c in profile["numerical_columns"] else "boolean" if c in profile["boolean_columns"]
                else "datetime" if c in profile["datetime_columns"] else "categorical")
        card: dict[str, Any] = {"name": c, "kind": kind, "dtype": str(s.dtype), "missing": int(s.isna().sum()),
                                "missing_pct": round(float(s.isna().mean() * 100), 2) if n else 0,
                                "unique": int(s.nunique(dropna=True))}
        if kind == "numeric":
            v = pd.to_numeric(s, errors="coerce").dropna()
            if len(v):
                counts, _ = np.histogram(v.values, bins=14)
                card.update({"spark": counts, "min": v.min(), "max": v.max(), "mean": v.mean(), "median": v.median()})
        else:
            vc = s.astype(str).value_counts(dropna=True).head(5)
            card["spark"] = vc.values
            card["top"] = [[k, int(x)] for k, x in vc.items()]
        cards.append(clean(card))
    return cards
