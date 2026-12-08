"""
DataPilot 2.0 - Automated Data Preprocessing Module
Phase 2: Data Cleaning, Missing Value Imputation, Deduplication,
Normalization, Encoding, Scaling, and Outlier Processing.

This module provides modular, beginner-friendly, and explainable functions
to transform a validated dataset into an analytics- and ML-ready format.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

from utils.config import (
    PREVIEW_ROW_LIMIT,
)

# Default configuration constants for preprocessing
DEFAULT_NUM_IMPUTATION_STRATEGY = "median"
DEFAULT_CAT_IMPUTATION_STRATEGY = "mode"
DEFAULT_MAX_CARDINALITY = 50
DEFAULT_IQR_FACTOR = 1.5


def detect_missing_values(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Detect missing values across all columns of a DataFrame.

    Parameters:
        df: Pandas DataFrame to inspect.

    Returns:
        Structured dictionary containing missing value counts, percentages,
        affected column list, and a tabular breakdown.
    """
    if df.empty:
        return {
            "total_missing_cells": 0,
            "total_cells": 0,
            "missing_percentage": 0.0,
            "has_missing": False,
            "columns_with_missing": [],
            "column_details": {},
            "table": pd.DataFrame(columns=["Column", "Data Type", "Missing Count", "Missing %"]),
        }

    total_rows = len(df)
    missing_series = df.isna().sum()
    total_missing = int(missing_series.sum())
    total_cells = total_rows * len(df.columns)
    missing_pct = round((total_missing / total_cells * 100), 2) if total_cells > 0 else 0.0

    columns_with_missing = []
    col_details = {}
    table_rows = []

    for col in df.columns:
        m_count = int(missing_series[col])
        col_dtype = str(df[col].dtype)
        col_pct = round((m_count / total_rows * 100), 2) if total_rows > 0 else 0.0

        if m_count > 0:
            columns_with_missing.append(col)

        col_details[col] = {
            "missing_count": m_count,
            "missing_percentage": col_pct,
            "dtype": col_dtype,
        }

        table_rows.append({
            "Column": col,
            "Data Type": col_dtype,
            "Missing Count": m_count,
            "Missing %": f"{col_pct:.2f}%",
        })

    return {
        "total_missing_cells": total_missing,
        "total_cells": total_cells,
        "missing_percentage": missing_pct,
        "has_missing": total_missing > 0,
        "columns_with_missing": columns_with_missing,
        "column_details": col_details,
        "table": pd.DataFrame(table_rows),
    }


def handle_missing_values(
    df: pd.DataFrame,
    num_strategy: str = DEFAULT_NUM_IMPUTATION_STRATEGY,
    cat_strategy: str = DEFAULT_CAT_IMPUTATION_STRATEGY,
    custom_fill_values: Optional[Dict[str, Any]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Impute missing values using configurable, explainable strategies:
    - Numerical columns: Median (default, robust to outliers) or Mean.
    - Categorical columns: Mode (most frequent) or Constant fallback.

    Parameters:
        df: Input DataFrame (will not be modified in-place; a copy is made).
        num_strategy: "median" or "mean".
        cat_strategy: "mode" or "constant".
        custom_fill_values: Optional dictionary mapping column names to specific values.

    Returns:
        Tuple of (imputed_df, imputation_report).
    """
    df_imputed = df.copy()
    report: Dict[str, Any] = {
        "columns_imputed": [],
        "imputation_log": [],
        "strategy_used": {
            "numerical": num_strategy,
            "categorical": cat_strategy,
        },
    }

    if df_imputed.empty:
        return df_imputed, report

    custom_fills = custom_fill_values or {}

    for col in df_imputed.columns:
        missing_count = int(df_imputed[col].isna().sum())
        if missing_count == 0:
            continue

        imputed_val: Any = None
        strategy_desc: str = ""

        # Priority 1: Custom fill value specified for column
        if col in custom_fills:
            imputed_val = custom_fills[col]
            strategy_desc = "Custom user value"
            df_imputed[col] = df_imputed[col].fillna(imputed_val)

        # Priority 2: Numerical column imputation
        elif pd.api.types.is_numeric_dtype(df_imputed[col]) and not pd.api.types.is_bool_dtype(df_imputed[col]):
            if df_imputed[col].isna().all():
                imputed_val = 0.0
                strategy_desc = "Fallback zero (all values were missing)"
            elif num_strategy == "mean":
                col_mean = df_imputed[col].mean()
                imputed_val = 0.0 if pd.isna(col_mean) else col_mean
                strategy_desc = "Mean imputation"
            else:  # default to median
                col_median = df_imputed[col].median()
                imputed_val = 0.0 if pd.isna(col_median) else col_median
                strategy_desc = "Median imputation"

            df_imputed[col] = df_imputed[col].fillna(imputed_val)

        # Priority 3: Categorical / Object / String column imputation
        elif pd.api.types.is_object_dtype(df_imputed[col]) or pd.api.types.is_string_dtype(df_imputed[col]) or isinstance(df_imputed[col].dtype, pd.CategoricalDtype):
            if cat_strategy == "mode":
                mode_series = df_imputed[col].mode(dropna=True)
                if not mode_series.empty:
                    imputed_val = mode_series.iloc[0]
                    strategy_desc = "Mode imputation (most frequent)"
                else:
                    imputed_val = "Missing"
                    strategy_desc = "Fallback constant ('Missing')"
            else:
                imputed_val = "Missing"
                strategy_desc = "Constant imputation ('Missing')"

            df_imputed[col] = df_imputed[col].fillna(imputed_val)

        # Priority 4: Boolean columns
        elif pd.api.types.is_bool_dtype(df_imputed[col]):
            mode_series = df_imputed[col].mode(dropna=True)
            imputed_val = mode_series.iloc[0] if not mode_series.empty else False
            strategy_desc = "Mode imputation (boolean)"
            df_imputed[col] = df_imputed[col].fillna(imputed_val)

        # Priority 5: Datetime columns
        elif pd.api.types.is_datetime64_any_dtype(df_imputed[col]):
            mode_series = df_imputed[col].mode(dropna=True)
            if not mode_series.empty:
                imputed_val = mode_series.iloc[0]
                strategy_desc = "Mode imputation (datetime)"
                df_imputed[col] = df_imputed[col].fillna(imputed_val)
            else:
                strategy_desc = "No valid date available to impute"

        # General fallback if any missing remaining
        if df_imputed[col].isna().sum() > 0:
            df_imputed[col] = df_imputed[col].bfill().ffill()
            strategy_desc += " + Forward/Backward fill"

        report["columns_imputed"].append(col)
        report["imputation_log"].append({
            "column": col,
            "missing_before": missing_count,
            "missing_after": int(df_imputed[col].isna().sum()),
            "strategy": strategy_desc,
            "fill_value": str(imputed_val),
        })

    return df_imputed, report


def detect_duplicates(df: pd.DataFrame) -> int:
    """
    Count duplicate rows in a DataFrame.

    Parameters:
        df: Pandas DataFrame.

    Returns:
        Integer count of duplicate rows.
    """
    if df.empty:
        return 0
    return int(df.duplicated().sum())


def remove_duplicates(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Remove duplicate rows from a DataFrame while preserving the original.

    Parameters:
        df: Input DataFrame.

    Returns:
        Tuple of (deduplicated_df, deduplication_report).
    """
    rows_before = len(df)
    df_clean = df.drop_duplicates().copy()
    rows_after = len(df_clean)
    duplicates_removed = rows_before - rows_after

    report = {
        "rows_before": rows_before,
        "duplicates_removed": duplicates_removed,
        "rows_after": rows_after,
    }
    return df_clean, report


def detect_column_types(
    df: pd.DataFrame,
    normalize_dates: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """
    Identify column types safely and perform non-destructive datetime parsing
    where columns clearly represent date/time strings.

    Parameters:
        df: Input DataFrame.
        normalize_dates: If True, safely convert recognizable date columns to datetime.

    Returns:
        Tuple of (normalized_df, classifications_dict).
    """
    df_norm = df.copy()
    date_keywords = ["date", "time", "year", "timestamp", "dob", "created", "updated", "period"]

    datetime_cols: List[str] = []
    for col in df_norm.columns:
        if pd.api.types.is_datetime64_any_dtype(df_norm[col]):
            datetime_cols.append(col)
        elif normalize_dates and (pd.api.types.is_object_dtype(df_norm[col]) or pd.api.types.is_string_dtype(df_norm[col])):
            col_lower = str(col).lower()
            name_suggests_date = any(kw in col_lower for kw in date_keywords)

            # Test a small sample to confirm parseability
            sample = df_norm[col].dropna().head(10)
            if len(sample) > 0 and (name_suggests_date or any("-" in str(v) or "/" in str(v) for v in sample)):
                try:
                    parsed_sample = pd.to_datetime(sample, errors="coerce", format="mixed")
                    if parsed_sample.notna().all():
                        # Safe conversion on full column
                        converted = pd.to_datetime(df_norm[col], errors="coerce", format="mixed")
                        # Accept conversion if it didn't corrupt the column to all NaT
                        if converted.notna().sum() >= df_norm[col].notna().sum() * 0.8:
                            df_norm[col] = converted
                            datetime_cols.append(col)
                except Exception:
                    pass

    num_cols = [
        c for c in df_norm.select_dtypes(include=["number"]).columns.tolist()
        if not pd.api.types.is_bool_dtype(df_norm[c])
    ]
    bool_cols = df_norm.select_dtypes(include=["bool"]).columns.tolist()
    cat_cols = [
        c for c in df_norm.select_dtypes(include=["object", "category", "string"]).columns.tolist()
        if c not in datetime_cols
    ]

    classifications = {
        "numerical_columns": num_cols,
        "categorical_columns": cat_cols,
        "datetime_columns": datetime_cols,
        "boolean_columns": bool_cols,
    }

    return df_norm, classifications


def detect_outliers(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    iqr_factor: float = DEFAULT_IQR_FACTOR,
) -> Dict[str, Any]:
    """
    Detect statistical outliers in numerical columns using the Interquartile Range (IQR) method:
        IQR = Q3 - Q1
        Lower Bound = Q1 - (iqr_factor * IQR)
        Upper Bound = Q3 + (iqr_factor * IQR)

    Parameters:
        df: Input DataFrame.
        columns: Optional list of numerical columns to evaluate (defaults to all numerical).
        iqr_factor: Multiplier for IQR (standard default: 1.5).

    Returns:
        Structured dictionary containing bounds, outlier counts, and summary table.
    """
    if df.empty:
        return {
            "columns_analyzed": [],
            "column_outliers": {},
            "total_affected_rows": 0,
            "has_outliers": False,
            "summary_table": pd.DataFrame(),
        }

    # Identify candidate numerical columns
    if columns is None:
        candidate_cols = [
            c for c in df.select_dtypes(include=["number"]).columns.tolist()
            if not pd.api.types.is_bool_dtype(df[c])
        ]
    else:
        candidate_cols = [c for c in columns if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]

    column_outliers: Dict[str, Any] = {}
    table_rows: List[Dict[str, Any]] = []
    overall_outlier_mask = pd.Series(False, index=df.index)

    for col in candidate_cols:
        series = df[col].dropna()
        if len(series) < 4:
            # Insufficient data points for meaningful quartiles
            continue

        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = float(q3 - q1)

        # Constant column or 0 IQR
        if iqr == 0:
            continue

        lower_bound = float(q1 - (iqr_factor * iqr))
        upper_bound = float(q3 + (iqr_factor * iqr))

        col_mask = (df[col] < lower_bound) | (df[col] > upper_bound)
        outlier_count = int(col_mask.sum())
        outlier_pct = round((outlier_count / len(df) * 100), 2) if len(df) > 0 else 0.0

        if outlier_count > 0:
            overall_outlier_mask = overall_outlier_mask | col_mask

        info = {
            "q1": round(q1, 3),
            "q3": round(q3, 3),
            "iqr": round(iqr, 3),
            "lower_bound": round(lower_bound, 3),
            "upper_bound": round(upper_bound, 3),
            "outlier_count": outlier_count,
            "outlier_pct": outlier_pct,
        }
        column_outliers[col] = info

        table_rows.append({
            "Column": col,
            "Q1": round(q1, 2),
            "Q3": round(q3, 2),
            "IQR": round(iqr, 2),
            "Lower Bound": round(lower_bound, 2),
            "Upper Bound": round(upper_bound, 2),
            "Outlier Count": outlier_count,
            "Outlier %": f"{outlier_pct:.2f}%",
        })

    total_affected_rows = int(overall_outlier_mask.sum())
    summary_df = pd.DataFrame(table_rows) if table_rows else pd.DataFrame(
        columns=["Column", "Q1", "Q3", "IQR", "Lower Bound", "Upper Bound", "Outlier Count", "Outlier %"]
    )

    return {
        "columns_analyzed": candidate_cols,
        "column_outliers": column_outliers,
        "total_affected_rows": total_affected_rows,
        "has_outliers": total_affected_rows > 0,
        "summary_table": summary_df,
    }


def remove_outliers(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    iqr_factor: float = DEFAULT_IQR_FACTOR,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Remove rows containing statistical outliers in specified numerical columns.
    Detection and removal are strictly separated to maintain full user control.

    Parameters:
        df: Input DataFrame.
        columns: Optional list of numerical columns to filter on.
        iqr_factor: Multiplier for IQR (default: 1.5).

    Returns:
        Tuple of (cleaned_df, outlier_removal_report).
    """
    rows_before = len(df)
    if df.empty:
        return df.copy(), {"rows_before": 0, "outliers_removed": 0, "rows_after": 0, "affected_columns": []}

    detection = detect_outliers(df, columns=columns, iqr_factor=iqr_factor)
    if not detection["has_outliers"]:
        return df.copy(), {
            "rows_before": rows_before,
            "outliers_removed": 0,
            "rows_after": rows_before,
            "affected_columns": detection["columns_analyzed"],
        }

    # Build mask of rows to keep (not outliers in any analyzed column)
    rows_to_keep = pd.Series(True, index=df.index)
    for col, info in detection["column_outliers"].items():
        if info["outlier_count"] > 0:
            col_mask = (df[col] >= info["lower_bound"]) & (df[col] <= info["upper_bound"])
            # If value is null, preserve it for imputation stage
            rows_to_keep = rows_to_keep & (col_mask | df[col].isna())

    df_cleaned = df[rows_to_keep].copy()
    rows_after = len(df_cleaned)
    outliers_removed = rows_before - rows_after

    report = {
        "rows_before": rows_before,
        "outliers_removed": outliers_removed,
        "rows_after": rows_after,
        "affected_columns": list(detection["column_outliers"].keys()),
    }

    return df_cleaned, report


def encode_categorical_columns(
    df: pd.DataFrame,
    columns_to_encode: Optional[List[str]] = None,
    max_cardinality: int = DEFAULT_MAX_CARDINALITY,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Apply One-Hot Encoding to categorical columns for machine-learning readiness.
    High-cardinality columns (exceeding max_cardinality) are skipped to prevent
    explosive dimensionality and memory bloat.

    Parameters:
        df: Input DataFrame.
        columns_to_encode: Specific list of categorical columns to encode.
        max_cardinality: Upper threshold of distinct values permitted for encoding.

    Returns:
        Tuple of (encoded_df, encoding_report).
    """
    df_encoded = df.copy()
    report: Dict[str, Any] = {
        "encoded_columns": [],
        "skipped_columns": {},
        "generated_columns": [],
        "columns_before": len(df.columns),
        "columns_after": len(df.columns),
    }

    if df_encoded.empty:
        return df_encoded, report

    # Auto-detect categorical columns if not explicitly supplied
    if columns_to_encode is None:
        candidate_cols = [
            c for c in df_encoded.select_dtypes(include=["object", "category", "string"]).columns.tolist()
            if not pd.api.types.is_datetime64_any_dtype(df_encoded[c])
        ]
    else:
        candidate_cols = [c for c in columns_to_encode if c in df_encoded.columns]

    cols_to_transform: List[str] = []
    for col in candidate_cols:
        unique_count = int(df_encoded[col].nunique(dropna=True))
        if unique_count > max_cardinality:
            report["skipped_columns"][col] = (
                f"High cardinality ({unique_count} distinct categories > {max_cardinality} threshold). "
                "Skipped to prevent dimensionality explosion."
            )
        elif unique_count <= 1:
            report["skipped_columns"][col] = "Constant or empty column (<= 1 distinct value). Skipped encoding."
        else:
            cols_to_transform.append(col)

    if cols_to_transform:
        # Perform one-hot encoding with integer indicator columns (0/1)
        original_cols = set(df_encoded.columns)
        df_encoded = pd.get_dummies(
            df_encoded,
            columns=cols_to_transform,
            prefix=cols_to_transform,
            drop_first=False,
            dtype=int,
        )
        new_cols = [c for c in df_encoded.columns if c not in original_cols]

        report["encoded_columns"] = cols_to_transform
        report["generated_columns"] = new_cols
        report["columns_after"] = len(df_encoded.columns)

    return df_encoded, report


def scale_numerical_columns(
    df: pd.DataFrame,
    columns_to_scale: Optional[List[str]] = None,
    exclude_id_columns: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Standardize numerical features using StandardScaler (z-score: (x - mean) / std).
    Automatically identifies and skips identifier columns (e.g. 'id', 'order_id')
    to prevent semantically invalid transformations.

    Parameters:
        df: Input DataFrame.
        columns_to_scale: List of numerical columns to scale.
        exclude_id_columns: If True, skips columns with ID-like naming or unique index-like sequences.

    Returns:
        Tuple of (scaled_df, scaling_report).
    """
    df_scaled = df.copy()
    report: Dict[str, Any] = {
        "scaled_columns": [],
        "skipped_columns": {},
        "scaling_method": "StandardScaler (z-score normalization: z = (x - mean) / std)",
    }

    if df_scaled.empty:
        return df_scaled, report

    # Determine numerical columns
    if columns_to_scale is None:
        candidate_cols = [
            c for c in df_scaled.select_dtypes(include=["number"]).columns.tolist()
            if not pd.api.types.is_bool_dtype(df_scaled[c])
        ]
    else:
        candidate_cols = [c for c in columns_to_scale if c in df_scaled.columns and pd.api.types.is_numeric_dtype(df_scaled[c])]

    cols_to_transform: List[str] = []
    id_keywords = ["id", "_id", "order_id", "customer_id", "user_id", "employee_id", "index", "code"]

    for col in candidate_cols:
        col_lower = str(col).lower()

        # Check if column is an identifier
        if exclude_id_columns and any(kw == col_lower or col_lower.endswith(f"_{kw}") or col_lower.startswith(f"{kw}_") for kw in id_keywords):
            report["skipped_columns"][col] = "Identified as ID/identifier column. Preserved unscaled."
            continue

        # Check for constant column (standard deviation is 0)
        std_val = df_scaled[col].std()
        if pd.isna(std_val) or std_val == 0:
            report["skipped_columns"][col] = "Constant numerical column (standard deviation is 0). Skipped."
            continue

        cols_to_transform.append(col)

    if cols_to_transform:
        scaler = StandardScaler()
        # Scale only valid columns and replace values
        scaled_array = scaler.fit_transform(df_scaled[cols_to_transform])
        df_scaled[cols_to_transform] = scaled_array
        report["scaled_columns"] = cols_to_transform

    return df_scaled, report


def preprocess_dataset(
    df: pd.DataFrame,
    config: Optional[Dict[str, Any]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Execute the end-to-end automated preprocessing pipeline in a strict,
    transparent sequence:
    1. Start with pristine copy of validated dataset
    2. Detect and safely normalize column data types
    3. Remove duplicate rows (if enabled)
    4. Handle missing values (if enabled)
    5. Detect statistical outliers (if enabled)
    6. Remove statistical outliers (if explicitly enabled)
    7. One-hot encode categorical columns (if enabled)
    8. Scale numerical columns (if enabled)
    9. Produce final preprocessed dataset
    10. Generate structured preprocessing summary

    Parameters:
        df: Validated raw Pandas DataFrame.
        config: Configuration dictionary with pipeline switches:
            - "handle_missing": bool (default: True)
            - "num_missing_strategy": "median" | "mean" (default: "median")
            - "cat_missing_strategy": "mode" | "constant" (default: "mode")
            - "remove_duplicates": bool (default: True)
            - "detect_outliers": bool (default: True)
            - "remove_outliers": bool (default: False)
            - "encode_categorical": bool (default: False)
            - "max_cardinality": int (default: 50)
            - "scale_numerical": bool (default: False)
            - "exclude_id_scaling": bool (default: True)

    Returns:
        Tuple of (preprocessed_df, summary_report_dict).
    """
    cfg = config or {}
    do_handle_missing = cfg.get("handle_missing", True)
    num_missing_strategy = cfg.get("num_missing_strategy", DEFAULT_NUM_IMPUTATION_STRATEGY)
    cat_missing_strategy = cfg.get("cat_missing_strategy", DEFAULT_CAT_IMPUTATION_STRATEGY)

    do_remove_duplicates = cfg.get("remove_duplicates", True)
    do_detect_outliers = cfg.get("detect_outliers", True)
    do_remove_outliers = cfg.get("remove_outliers", False)
    do_encode_categorical = cfg.get("encode_categorical", False)
    max_cardinality = cfg.get("max_cardinality", DEFAULT_MAX_CARDINALITY)
    do_scale_numerical = cfg.get("scale_numerical", False)
    exclude_id_scaling = cfg.get("exclude_id_scaling", True)

    # Step 1: Preserve original dataset by copying
    processed_df = df.copy()

    # Capture initial state for before/after comparison
    initial_rows = len(df)
    initial_cols = len(df.columns)
    initial_missing_total = int(df.isna().sum().sum())
    initial_duplicate_count = detect_duplicates(df)

    pipeline_log: Dict[str, Any] = {
        "steps_executed": [],
        "missing_handling": None,
        "duplicate_removal": None,
        "outlier_detection": None,
        "outlier_removal": None,
        "categorical_encoding": None,
        "numerical_scaling": None,
    }

    # Step 2: Safe data type normalization (datetime detection)
    processed_df, type_classifications = detect_column_types(processed_df, normalize_dates=True)
    pipeline_log["steps_executed"].append("Data Type Normalization")

    # Step 3: Remove duplicate rows
    if do_remove_duplicates:
        processed_df, dup_report = remove_duplicates(processed_df)
        pipeline_log["duplicate_removal"] = dup_report
        pipeline_log["steps_executed"].append("Duplicate Removal")
    else:
        pipeline_log["duplicate_removal"] = {
            "rows_before": initial_rows,
            "duplicates_removed": 0,
            "rows_after": initial_rows,
            "note": "Skipped (Disabled by user configuration)",
        }

    # Step 4: Handle missing values
    if do_handle_missing:
        processed_df, miss_report = handle_missing_values(
            processed_df,
            num_strategy=num_missing_strategy,
            cat_strategy=cat_missing_strategy,
        )
        pipeline_log["missing_handling"] = miss_report
        pipeline_log["steps_executed"].append("Missing Value Imputation")
    else:
        pipeline_log["missing_handling"] = {
            "columns_imputed": [],
            "imputation_log": [],
            "note": "Skipped (Disabled by user configuration)",
        }

    # Step 5: Detect numerical outliers
    if do_detect_outliers:
        outlier_detection_report = detect_outliers(processed_df)
        pipeline_log["outlier_detection"] = outlier_detection_report
        pipeline_log["steps_executed"].append("Outlier Detection (IQR)")
    else:
        outlier_detection_report = {
            "columns_analyzed": [],
            "column_outliers": {},
            "total_affected_rows": 0,
            "has_outliers": False,
            "summary_table": pd.DataFrame(),
            "note": "Skipped (Disabled by user configuration)",
        }
        pipeline_log["outlier_detection"] = outlier_detection_report

    # Step 6: Apply outlier removal if explicitly enabled
    if do_remove_outliers and outlier_detection_report.get("has_outliers", False):
        processed_df, outlier_rem_report = remove_outliers(processed_df)
        pipeline_log["outlier_removal"] = outlier_rem_report
        pipeline_log["steps_executed"].append("Outlier Removal")
    else:
        pipeline_log["outlier_removal"] = {
            "rows_before": len(processed_df),
            "outliers_removed": 0,
            "rows_after": len(processed_df),
            "note": "Not applied (Outlier removal not enabled or no outliers detected)",
        }

    # Step 7: Encode categorical columns
    if do_encode_categorical:
        processed_df, enc_report = encode_categorical_columns(
            processed_df,
            max_cardinality=max_cardinality,
        )
        pipeline_log["categorical_encoding"] = enc_report
        pipeline_log["steps_executed"].append("Categorical One-Hot Encoding")
    else:
        pipeline_log["categorical_encoding"] = {
            "encoded_columns": [],
            "skipped_columns": {},
            "generated_columns": [],
            "note": "Skipped (Disabled by user configuration)",
        }

    # Step 8: Apply numerical scaling
    if do_scale_numerical:
        processed_df, scale_report = scale_numerical_columns(
            processed_df,
            exclude_id_columns=exclude_id_scaling,
        )
        pipeline_log["numerical_scaling"] = scale_report
        pipeline_log["steps_executed"].append("Numerical Standardization (StandardScaler)")
    else:
        pipeline_log["numerical_scaling"] = {
            "scaled_columns": [],
            "skipped_columns": {},
            "note": "Skipped (Disabled by user configuration)",
        }

    # Step 9 & 10: Produce final metrics and generate comprehensive summary
    final_rows = len(processed_df)
    final_cols = len(processed_df.columns)
    final_missing_total = int(processed_df.isna().sum().sum())
    final_duplicate_count = detect_duplicates(processed_df)

    before_meta = {
        "rows": initial_rows,
        "cols": initial_cols,
        "missing_total": initial_missing_total,
        "duplicates": initial_duplicate_count,
    }

    after_meta = {
        "rows": final_rows,
        "cols": final_cols,
        "missing_total": final_missing_total,
        "duplicates": final_duplicate_count,
    }

    summary = generate_preprocessing_summary(before_meta, after_meta, pipeline_log)
    return processed_df, summary


def generate_preprocessing_summary(
    before_meta: Dict[str, Any],
    after_meta: Dict[str, Any],
    pipeline_log: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Format and structure the final before/after comparison summary report.

    Parameters:
        before_meta: Metrics prior to preprocessing.
        after_meta: Metrics after preprocessing.
        pipeline_log: Execution log of applied operations.

    Returns:
        Structured summary dictionary.
    """
    dup_info = pipeline_log.get("duplicate_removal", {})
    duplicates_removed = dup_info.get("duplicates_removed", 0)

    out_detect = pipeline_log.get("outlier_detection", {})
    outliers_detected = out_detect.get("total_affected_rows", 0)

    out_rem = pipeline_log.get("outlier_removal", {})
    outliers_removed = out_rem.get("outliers_removed", 0)

    enc_info = pipeline_log.get("categorical_encoding", {})
    encoded_cols = enc_info.get("encoded_columns", [])
    generated_cols = enc_info.get("generated_columns", [])

    scale_info = pipeline_log.get("numerical_scaling", {})
    scaled_cols = scale_info.get("scaled_columns", [])

    miss_info = pipeline_log.get("missing_handling", {})
    imputation_log = miss_info.get("imputation_log", [])

    # Tabular before/after comparison
    comparison_table = pd.DataFrame([
        {
            "Metric": "Total Rows",
            "Before": f"{before_meta['rows']:,}",
            "After": f"{after_meta['rows']:,}",
            "Change": f"{after_meta['rows'] - before_meta['rows']:,}",
        },
        {
            "Metric": "Total Columns",
            "Before": f"{before_meta['cols']:,}",
            "After": f"{after_meta['cols']:,}",
            "Change": f"{after_meta['cols'] - before_meta['cols']:,}",
        },
        {
            "Metric": "Missing Cells",
            "Before": f"{before_meta['missing_total']:,}",
            "After": f"{after_meta['missing_total']:,}",
            "Change": f"{after_meta['missing_total'] - before_meta['missing_total']:,}",
        },
        {
            "Metric": "Duplicate Rows",
            "Before": f"{before_meta['duplicates']:,}",
            "After": f"{after_meta['duplicates']:,}",
            "Change": f"-{duplicates_removed:,}",
        },
    ])

    return {
        "before": before_meta,
        "after": after_meta,
        "comparison_table": comparison_table,
        "duplicates_removed": duplicates_removed,
        "outliers_detected": outliers_detected,
        "outliers_removed": outliers_removed,
        "encoded_columns": encoded_cols,
        "generated_dummy_columns": generated_cols,
        "scaled_columns": scaled_cols,
        "imputation_log": imputation_log,
        "pipeline_log": pipeline_log,
    }
