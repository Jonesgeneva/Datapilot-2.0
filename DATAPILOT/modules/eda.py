"""
DataPilot 2.0 — modules/eda.py
Phase 3: Statistical Exploratory Data Analysis

All functions in this module are READ-ONLY with respect to the input DataFrame.
No charts are produced here — visualisation belongs to Phase 4.
No DataFrame mutations occur; copies are used where intermediate transformation
is required for computation (e.g. dropping constant columns for correlation).

Public API
----------
detect_eda_column_types(df)
calculate_descriptive_statistics(df, col_types)
analyze_categorical_columns(df, col_types)
analyze_numerical_features(df, col_types)
calculate_correlation_matrix(df, col_types, method)
identify_strong_correlations(corr_matrix, threshold)
analyze_missing_patterns(df)
generate_eda_summary(df, col_types, desc_stats, cat_analysis,
                     num_analysis, strong_correlations, missing_patterns)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from utils.config import (
    DEFAULT_CORRELATION_METHOD,
    DEFAULT_CORRELATION_THRESHOLD,
)


# ---------------------------------------------------------------------------
# 1. Column type detection
# ---------------------------------------------------------------------------

def detect_eda_column_types(df: pd.DataFrame) -> dict[str, list[str]]:
    """Classify DataFrame columns into analytical type buckets.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to classify.  Must not be empty.

    Returns
    -------
    dict with keys:
        "numerical"   — continuous numeric columns
        "categorical" — object / boolean / low-cardinality integer columns
        "datetime"    — datetime64 columns
        "constant"    — columns with a single unique value (any dtype)
        "high_cardinality" — object columns whose unique-value ratio > 0.9
                             AND unique count > 50  (likely free-text / IDs)
        "all"         — all column names in original order
    """
    if df is None or df.empty:
        return {
            "numerical": [],
            "categorical": [],
            "datetime": [],
            "constant": [],
            "high_cardinality": [],
            "all": [],
        }

    numerical: list[str] = []
    categorical: list[str] = []
    datetime_cols: list[str] = []
    constant: list[str] = []
    high_cardinality: list[str] = []

    n_rows = len(df)

    for col in df.columns:
        series = df[col]
        n_unique = series.nunique(dropna=True)

        # Constant column — skip further classification
        if n_unique <= 1:
            constant.append(col)
            continue

        dtype = series.dtype

        if pd.api.types.is_datetime64_any_dtype(dtype):
            datetime_cols.append(col)

        elif pd.api.types.is_bool_dtype(dtype):
            categorical.append(col)

        elif pd.api.types.is_numeric_dtype(dtype):
            # Treat integer columns with very few distinct values as categorical
            if pd.api.types.is_integer_dtype(dtype) and n_unique <= 15:
                categorical.append(col)
            else:
                numerical.append(col)

        else:
            # Object / string columns
            unique_ratio = n_unique / n_rows if n_rows > 0 else 0
            if unique_ratio > 0.9 and n_unique > 50:
                high_cardinality.append(col)
            else:
                categorical.append(col)

    return {
        "numerical": numerical,
        "categorical": categorical,
        "datetime": datetime_cols,
        "constant": constant,
        "high_cardinality": high_cardinality,
        "all": list(df.columns),
    }


# ---------------------------------------------------------------------------
# 2. Descriptive statistics
# ---------------------------------------------------------------------------

def calculate_descriptive_statistics(
    df: pd.DataFrame,
    col_types: dict[str, list[str]],
) -> dict[str, Any]:
    """Compute descriptive statistics for numerical columns.

    Returns a dict with:
        "summary_df"  — pd.DataFrame with one row per numerical column and
                        columns: count, missing, missing_pct, mean, std, min,
                        p25, median, p75, max, skewness, kurtosis
        "columns_analysed" — list of column names included
        "skewed_columns"   — columns where |skewness| > 1 (highly skewed)
        "message"          — advisory string if no numerical columns exist
    """
    num_cols = col_types.get("numerical", [])

    if not num_cols:
        return {
            "summary_df": pd.DataFrame(),
            "columns_analysed": [],
            "skewed_columns": [],
            "message": "No numerical columns were detected for descriptive statistics.",
        }

    rows: list[dict] = []
    skewed: list[str] = []

    for col in num_cols:
        s = df[col].dropna()
        total = len(df[col])
        missing = total - len(s)
        missing_pct = (missing / total * 100) if total > 0 else 0.0

        mean_val = float(s.mean()) if len(s) > 0 else float("nan")
        std_val = float(s.std()) if len(s) > 1 else float("nan")
        min_val = float(s.min()) if len(s) > 0 else float("nan")
        p25 = float(s.quantile(0.25)) if len(s) > 0 else float("nan")
        median_val = float(s.median()) if len(s) > 0 else float("nan")
        p75 = float(s.quantile(0.75)) if len(s) > 0 else float("nan")
        max_val = float(s.max()) if len(s) > 0 else float("nan")

        # pandas skew / kurt require ≥ 3 / ≥ 4 non-null values respectively
        skewness = float(s.skew()) if len(s) >= 3 else float("nan")
        kurt = float(s.kurt()) if len(s) >= 4 else float("nan")

        if not math.isnan(skewness) and abs(skewness) > 1.0:
            skewed.append(col)

        rows.append(
            {
                "Column": col,
                "Count": len(s),
                "Missing": missing,
                "Missing %": round(missing_pct, 2),
                "Mean": round(mean_val, 4) if not math.isnan(mean_val) else None,
                "Std Dev": round(std_val, 4) if not math.isnan(std_val) else None,
                "Min": round(min_val, 4) if not math.isnan(min_val) else None,
                "25th %ile": round(p25, 4) if not math.isnan(p25) else None,
                "Median": round(median_val, 4) if not math.isnan(median_val) else None,
                "75th %ile": round(p75, 4) if not math.isnan(p75) else None,
                "Max": round(max_val, 4) if not math.isnan(max_val) else None,
                "Skewness": round(skewness, 4) if not math.isnan(skewness) else None,
                "Kurtosis": round(kurt, 4) if not math.isnan(kurt) else None,
            }
        )

    summary_df = pd.DataFrame(rows).set_index("Column")

    return {
        "summary_df": summary_df,
        "columns_analysed": num_cols,
        "skewed_columns": skewed,
        "message": "",
    }


# ---------------------------------------------------------------------------
# 3. Categorical column analysis
# ---------------------------------------------------------------------------

def analyze_categorical_columns(
    df: pd.DataFrame,
    col_types: dict[str, list[str]],
) -> dict[str, Any]:
    """Analyse categorical columns for value frequencies and cardinality.

    Returns
    -------
    dict with:
        "columns_analysed" — list of categorical column names
        "cardinality_df"   — pd.DataFrame: Column | Unique Values | Missing |
                             Missing % | Top Value | Top Freq | Top Freq %
        "top_values"       — dict[col_name, pd.Series] — top-10 value counts
                             for each categorical column
        "message"          — advisory string if no categorical columns exist
    """
    cat_cols = col_types.get("categorical", [])

    if not cat_cols:
        return {
            "columns_analysed": [],
            "cardinality_df": pd.DataFrame(),
            "top_values": {},
            "message": "No categorical columns were detected.",
        }

    cardinality_rows: list[dict] = []
    top_values: dict[str, pd.Series] = {}

    for col in cat_cols:
        series = df[col]
        total = len(series)
        missing = int(series.isna().sum())
        missing_pct = round(missing / total * 100, 2) if total > 0 else 0.0
        n_unique = int(series.nunique(dropna=True))

        vc = series.dropna().value_counts()
        top_values[col] = vc.head(10)

        if len(vc) > 0:
            top_val = str(vc.index[0])
            top_freq = int(vc.iloc[0])
            top_freq_pct = round(top_freq / total * 100, 2) if total > 0 else 0.0
        else:
            top_val = "N/A"
            top_freq = 0
            top_freq_pct = 0.0

        cardinality_rows.append(
            {
                "Column": col,
                "Unique Values": n_unique,
                "Missing": missing,
                "Missing %": missing_pct,
                "Top Value": top_val,
                "Top Freq": top_freq,
                "Top Freq %": top_freq_pct,
            }
        )

    cardinality_df = pd.DataFrame(cardinality_rows).set_index("Column")

    return {
        "columns_analysed": cat_cols,
        "cardinality_df": cardinality_df,
        "top_values": top_values,
        "message": "",
    }


# ---------------------------------------------------------------------------
# 4. Numerical feature analysis (IQR-based outlier flagging)
# ---------------------------------------------------------------------------

def analyze_numerical_features(
    df: pd.DataFrame,
    col_types: dict[str, list[str]],
    iqr_factor: float = 1.5,
) -> dict[str, Any]:
    """Compute IQR-based outlier statistics for numerical columns.

    This function does NOT remove outliers — it only reports counts for
    informational purposes within the EDA phase.

    Returns
    -------
    dict with:
        "columns_analysed" — list of numerical column names
        "outlier_df"       — pd.DataFrame: Column | Q1 | Q3 | IQR |
                             Lower Fence | Upper Fence | Outlier Count |
                             Outlier %
        "message"          — advisory string if no numerical columns exist
    """
    num_cols = col_types.get("numerical", [])

    if not num_cols:
        return {
            "columns_analysed": [],
            "outlier_df": pd.DataFrame(),
            "message": "No numerical columns were detected for outlier analysis.",
        }

    rows: list[dict] = []

    for col in num_cols:
        s = df[col].dropna()
        if len(s) < 4:
            # Not enough data for meaningful IQR analysis
            rows.append(
                {
                    "Column": col,
                    "Q1": None,
                    "Q3": None,
                    "IQR": None,
                    "Lower Fence": None,
                    "Upper Fence": None,
                    "Outlier Count": None,
                    "Outlier %": None,
                }
            )
            continue

        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        lower_fence = q1 - iqr_factor * iqr
        upper_fence = q3 + iqr_factor * iqr
        outlier_mask = (s < lower_fence) | (s > upper_fence)
        outlier_count = int(outlier_mask.sum())
        total = len(df[col])
        outlier_pct = round(outlier_count / total * 100, 2) if total > 0 else 0.0

        rows.append(
            {
                "Column": col,
                "Q1": round(q1, 4),
                "Q3": round(q3, 4),
                "IQR": round(iqr, 4),
                "Lower Fence": round(lower_fence, 4),
                "Upper Fence": round(upper_fence, 4),
                "Outlier Count": outlier_count,
                "Outlier %": outlier_pct,
            }
        )

    outlier_df = pd.DataFrame(rows).set_index("Column")

    return {
        "columns_analysed": num_cols,
        "outlier_df": outlier_df,
        "message": "",
    }


# ---------------------------------------------------------------------------
# 5. Correlation matrix
# ---------------------------------------------------------------------------

def calculate_correlation_matrix(
    df: pd.DataFrame,
    col_types: dict[str, list[str]],
    method: str = DEFAULT_CORRELATION_METHOD,
) -> dict[str, Any]:
    """Compute a pairwise correlation matrix for numerical columns.

    Constant columns are excluded because they produce undefined (NaN)
    correlation values.  Columns with fewer than 2 non-null values are also
    excluded.

    Parameters
    ----------
    method : str
        One of "pearson", "kendall", "spearman".

    Returns
    -------
    dict with:
        "corr_matrix"      — pd.DataFrame correlation matrix (may be empty)
        "method"           — method string actually used
        "columns_used"     — list of column names included
        "excluded_columns" — list of columns dropped (constant / insufficient data)
        "message"          — advisory string (empty on success)
    """
    num_cols = col_types.get("numerical", [])
    constant_cols = col_types.get("constant", [])

    # Remove constant columns and those already identified as constant
    eligible = [c for c in num_cols if c not in constant_cols]

    # Additionally drop columns with < 2 non-null values
    insufficient: list[str] = []
    usable: list[str] = []
    for col in eligible:
        if df[col].count() < 2:
            insufficient.append(col)
        else:
            usable.append(col)

    excluded = list(set(constant_cols) & set(num_cols)) + insufficient

    if len(usable) < 2:
        return {
            "corr_matrix": pd.DataFrame(),
            "method": method,
            "columns_used": usable,
            "excluded_columns": excluded,
            "message": (
                "Correlation matrix requires at least 2 valid numerical columns.  "
                f"Only {len(usable)} usable column(s) found after excluding constants "
                "and columns with insufficient data."
            ),
        }

    # Work on a copy to avoid mutating the caller's DataFrame
    subset = df[usable].copy()

    # Drop any remaining all-constant columns in the subset (edge case after
    # preprocessing added dummy columns that are all-zero)
    runtime_constant = [c for c in usable if subset[c].nunique() <= 1]
    if runtime_constant:
        subset = subset.drop(columns=runtime_constant)
        excluded.extend(runtime_constant)
        usable = [c for c in usable if c not in runtime_constant]

    if len(usable) < 2:
        return {
            "corr_matrix": pd.DataFrame(),
            "method": method,
            "columns_used": usable,
            "excluded_columns": excluded,
            "message": (
                "After runtime constant-column removal, fewer than 2 numerical "
                "columns remain for correlation analysis."
            ),
        }

    corr_matrix = subset.corr(method=method)  # type: ignore[call-arg]

    return {
        "corr_matrix": corr_matrix,
        "method": method,
        "columns_used": usable,
        "excluded_columns": excluded,
        "message": "",
    }


# ---------------------------------------------------------------------------
# 6. Identify strong correlations
# ---------------------------------------------------------------------------

def identify_strong_correlations(
    corr_matrix: pd.DataFrame,
    threshold: float = DEFAULT_CORRELATION_THRESHOLD,
) -> list[dict[str, Any]]:
    """Extract strongly correlated column pairs from a correlation matrix.

    Only the upper triangle of the matrix is examined to avoid reporting
    duplicate pairs (A-B and B-A) and self-correlations (A-A).

    Parameters
    ----------
    corr_matrix : pd.DataFrame
        Square symmetric correlation matrix as returned by
        ``calculate_correlation_matrix``.
    threshold : float
        Absolute correlation value at or above which a pair is considered
        "strong".  Default: 0.70 (from config).

    Returns
    -------
    list of dicts, each with keys:
        "column_a", "column_b", "correlation", "strength"
    Sorted by absolute correlation descending.

    Note
    ----
    Correlation does not imply causation.
    """
    if corr_matrix is None or corr_matrix.empty:
        return []

    pairs: list[dict[str, Any]] = []
    cols = list(corr_matrix.columns)
    n = len(cols)

    for i in range(n):
        for j in range(i + 1, n):  # upper triangle only
            val = corr_matrix.iloc[i, j]
            if pd.isna(val):
                continue
            abs_val = abs(val)
            if abs_val >= threshold:
                if abs_val >= 0.90:
                    strength = "Very Strong"
                elif abs_val >= 0.75:
                    strength = "Strong"
                else:
                    strength = "Moderate-Strong"

                pairs.append(
                    {
                        "column_a": cols[i],
                        "column_b": cols[j],
                        "correlation": round(float(val), 4),
                        "strength": strength,
                    }
                )

    pairs.sort(key=lambda x: abs(x["correlation"]), reverse=True)
    return pairs


# ---------------------------------------------------------------------------
# 7. Missing value pattern analysis
# ---------------------------------------------------------------------------

def analyze_missing_patterns(df: pd.DataFrame) -> dict[str, Any]:
    """Analyse missing value distribution across the DataFrame.

    Returns
    -------
    dict with:
        "missing_df"           — pd.DataFrame indexed by Column with columns:
                                 Missing Count | Missing % | Data Type
        "total_missing_cells"  — int, total NaN cells across the whole dataset
        "total_cells"          — int, total cells (rows × columns)
        "overall_missing_pct"  — float, dataset-wide missing percentage
        "columns_with_missing" — list of column names that have ≥ 1 missing value
        "fully_missing_columns"— list of columns where ALL values are missing
        "complete_columns"     — list of columns with zero missing values
        "complete_rows"        — int, count of rows with no NaN in any column
        "rows_with_any_missing"— int, rows with at least one missing value
        "message"              — advisory string (empty on success)
    """
    if df is None or df.empty:
        return {
            "missing_df": pd.DataFrame(),
            "total_missing_cells": 0,
            "total_cells": 0,
            "overall_missing_pct": 0.0,
            "columns_with_missing": [],
            "fully_missing_columns": [],
            "complete_columns": [],
            "complete_rows": 0,
            "rows_with_any_missing": 0,
            "message": "DataFrame is empty — missing value analysis cannot be performed.",
        }

    n_rows, n_cols = df.shape
    total_cells = n_rows * n_cols

    missing_counts = df.isna().sum()
    missing_pcts = (missing_counts / n_rows * 100).round(2)

    missing_df = pd.DataFrame(
        {
            "Missing Count": missing_counts,
            "Missing %": missing_pcts,
            "Data Type": df.dtypes.astype(str),
        }
    )
    missing_df.index.name = "Column"

    total_missing = int(missing_counts.sum())
    overall_pct = round(total_missing / total_cells * 100, 2) if total_cells > 0 else 0.0

    cols_with_missing = list(missing_counts[missing_counts > 0].index)
    fully_missing = list(missing_counts[missing_counts == n_rows].index)
    complete_cols = list(missing_counts[missing_counts == 0].index)

    complete_rows = int(df.dropna().shape[0])
    rows_with_any = n_rows - complete_rows

    return {
        "missing_df": missing_df,
        "total_missing_cells": total_missing,
        "total_cells": total_cells,
        "overall_missing_pct": overall_pct,
        "columns_with_missing": cols_with_missing,
        "fully_missing_columns": fully_missing,
        "complete_columns": complete_cols,
        "complete_rows": complete_rows,
        "rows_with_any_missing": rows_with_any,
        "message": "",
    }


# ---------------------------------------------------------------------------
# 8. EDA summary
# ---------------------------------------------------------------------------

def generate_eda_summary(
    df: pd.DataFrame,
    col_types: dict[str, list[str]],
    desc_stats: dict[str, Any],
    cat_analysis: dict[str, Any],
    num_analysis: dict[str, Any],
    strong_correlations: list[dict[str, Any]],
    missing_patterns: dict[str, Any],
) -> dict[str, Any]:
    """Generate a high-level narrative summary of the EDA findings.

    This function aggregates results from all prior EDA functions into a
    single structured summary suitable for display in the Streamlit UI and
    for seeding future AI-generated insight narratives.

    Returns
    -------
    dict with:
        "dataset_shape"          — (rows, cols) tuple
        "numerical_count"        — int
        "categorical_count"      — int
        "datetime_count"         — int
        "constant_count"         — int
        "high_cardinality_count" — int
        "skewed_columns"         — list[str] (|skew| > 1)
        "strong_correlation_count"  — int
        "overall_missing_pct"    — float
        "columns_with_missing_count"— int
        "key_findings"           — list[str] of human-readable bullet points
        "warnings"               — list[str] of data quality warnings
    """
    n_rows, n_cols = df.shape if df is not None and not df.empty else (0, 0)

    num_count = len(col_types.get("numerical", []))
    cat_count = len(col_types.get("categorical", []))
    dt_count = len(col_types.get("datetime", []))
    const_count = len(col_types.get("constant", []))
    hc_count = len(col_types.get("high_cardinality", []))

    skewed = desc_stats.get("skewed_columns", [])
    n_corr = len(strong_correlations)
    miss_pct = missing_patterns.get("overall_missing_pct", 0.0)
    cols_with_missing = len(missing_patterns.get("columns_with_missing", []))
    fully_missing = missing_patterns.get("fully_missing_columns", [])

    key_findings: list[str] = []
    warnings: list[str] = []

    # Dataset shape
    key_findings.append(
        f"Dataset contains {n_rows:,} rows and {n_cols:,} columns."
    )

    # Column type breakdown
    key_findings.append(
        f"Column type breakdown: {num_count} numerical, {cat_count} categorical, "
        f"{dt_count} datetime, {const_count} constant, {hc_count} high-cardinality."
    )

    # Missing values
    if miss_pct == 0.0:
        key_findings.append("No missing values detected — dataset appears complete.")
    else:
        key_findings.append(
            f"{cols_with_missing} column(s) contain missing values "
            f"({miss_pct:.2f}% of all cells are missing)."
        )

    # Skewness
    if skewed:
        key_findings.append(
            f"{len(skewed)} numerical column(s) exhibit high skewness (|skew| > 1): "
            + ", ".join(f"`{c}`" for c in skewed)
            + ". Consider log or Box-Cox transformation before modelling."
        )
    else:
        key_findings.append(
            "All numerical columns have low-to-moderate skewness (|skew| ≤ 1)."
        )

    # Correlations
    if n_corr > 0:
        key_findings.append(
            f"{n_corr} strong correlation pair(s) detected (|r| ≥ threshold). "
            "Note: correlation does not imply causation."
        )
    else:
        key_findings.append(
            "No strong correlations detected between numerical column pairs at the "
            "current threshold."
        )

    # Constant columns warning
    if const_count > 0:
        warnings.append(
            f"{const_count} constant column(s) detected — these carry no predictive "
            "information and should be dropped before modelling."
        )

    # High cardinality warning
    if hc_count > 0:
        warnings.append(
            f"{hc_count} high-cardinality text column(s) detected — likely free-text "
            "or ID fields.  Review before encoding."
        )

    # Fully missing columns warning
    if fully_missing:
        warnings.append(
            f"Column(s) {fully_missing} contain NO data (100 % missing).  "
            "These should be dropped."
        )

    # Outlier warning summary
    outlier_df = num_analysis.get("outlier_df", pd.DataFrame())
    if not outlier_df.empty and "Outlier Count" in outlier_df.columns:
        cols_with_outliers = outlier_df[
            outlier_df["Outlier Count"].notna() & (outlier_df["Outlier Count"] > 0)
        ]
        if not cols_with_outliers.empty:
            warnings.append(
                f"{len(cols_with_outliers)} numerical column(s) contain IQR-flagged "
                "outliers.  Review the Numerical Feature Analysis section for details."
            )

    return {
        "dataset_shape": (n_rows, n_cols),
        "numerical_count": num_count,
        "categorical_count": cat_count,
        "datetime_count": dt_count,
        "constant_count": const_count,
        "high_cardinality_count": hc_count,
        "skewed_columns": skewed,
        "strong_correlation_count": n_corr,
        "overall_missing_pct": miss_pct,
        "columns_with_missing_count": cols_with_missing,
        "key_findings": key_findings,
        "warnings": warnings,
    }
