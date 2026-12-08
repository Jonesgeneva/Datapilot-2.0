"""JSON serialisation helpers: turn pandas / numpy objects into plain JSON-safe data."""
from __future__ import annotations

import math
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd


def df_to_table(df: pd.DataFrame, index: bool = False, index_name: str = "Column", limit: int | None = None) -> dict:
    """DataFrame -> {"columns": [...], "rows": [[...], ...]} (compact, order-preserving)."""
    if df is None:
        return {"columns": [], "rows": []}
    d = df
    if index:
        d = df.reset_index()
        d = d.rename(columns={d.columns[0]: index_name})
    if limit is not None:
        d = d.head(limit)
    return {"columns": [str(c) for c in d.columns], "rows": [[clean(v) for v in row] for row in d.itertuples(index=False, name=None)]}


def clean(o: Any) -> Any:
    """Recursively convert to JSON-safe python primitives (NaN/inf -> None)."""
    if o is None:
        return None
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(o, str):
        return o
    if isinstance(o, (pd.Timestamp, datetime, date)):
        return None if o is pd.NaT else str(o)
    if o is pd.NaT:
        return None
    if isinstance(o, pd.DataFrame):
        return df_to_table(o, index=not isinstance(o.index, pd.RangeIndex), index_name=str(o.index.name or "Row"))
    if isinstance(o, pd.Series):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return [clean(v) for v in o.tolist()]
    if hasattr(o, "__dataclass_fields__"):
        return {k: clean(getattr(o, k)) for k in o.__dataclass_fields__}
    try:
        if pd.isna(o):
            return None
    except Exception:
        pass
    return str(o)
