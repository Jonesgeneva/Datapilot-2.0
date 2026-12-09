"""
DataPilot 2.0 - Dataset Loader & Profiling Module
Stage 2: Ingestion, Validation, Memory-Aware Loading, and Structural Profiling

This module handles:
1. Uploaded CSV validation (existence, extension, emptiness, parseability).
2. Size-aware processing strategy selection (In-Memory vs. Chunk-Based).
3. Standard DataFrame loading for small/medium datasets.
4. Incremental chunk-based processing for large datasets.
5. Structural profiling (rows, cols, dtypes, missing values, duplicates, column categories).
6. Safe input handling without code evaluation.
"""

from typing import Any, Optional, Tuple, Union
import io
import os
import pandas as pd
import numpy as np

from utils.config import (
    MAX_IN_MEMORY_SIZE_MB,
    MAX_IN_MEMORY_ROWS,
    DEFAULT_CHUNK_SIZE,
    PREVIEW_ROW_LIMIT,
    SUPPORTED_FILE_EXTENSIONS,
)


def validate_uploaded_file(
    file_obj: Any,
    filename: Optional[str] = None,
    file_size_bytes: Optional[int] = None,
) -> Tuple[bool, str, dict]:
    """
    Validate that an uploaded file exists, has a valid CSV extension, is non-empty,
    and has a readable format without crashing the application.

    Parameters:
        file_obj: The file buffer or Streamlit UploadedFile object.
        filename: Optional explicit filename (inferred from file_obj if available).
        file_size_bytes: Optional explicit file size in bytes.

    Returns:
        Tuple of (is_valid: bool, status_message: str, file_info: dict)
    """
    if file_obj is None:
        return False, "No file was provided for upload.", {}

    # Extract filename
    resolved_name = filename or getattr(file_obj, "name", "")
    if not resolved_name:
        return False, "Unable to determine file name.", {}

    # Validate file extension
    _, ext = os.path.splitext(resolved_name)
    if ext.lower() not in SUPPORTED_FILE_EXTENSIONS:
        return (
            False,
            f"Unsupported file format '{ext}'. Only CSV files ({', '.join(SUPPORTED_FILE_EXTENSIONS)}) are currently supported.",
            {"filename": resolved_name},
        )

    # Determine file size
    resolved_size = file_size_bytes
    if resolved_size is None:
        if hasattr(file_obj, "size"):
            resolved_size = file_obj.size
        else:
            try:
                # Seek to end to calculate size, then reset
                pos = file_obj.tell()
                file_obj.seek(0, os.SEEK_END)
                resolved_size = file_obj.tell()
                file_obj.seek(pos)
            except Exception:
                resolved_size = 0

    if resolved_size == 0:
        return (
            False,
            "The uploaded dataset is empty (0 bytes). Please upload a valid CSV file.",
            {"filename": resolved_name, "size_bytes": 0},
        )

    # Validate that the file starts with readable text (not pure binary or corrupted bytes)
    try:
        if hasattr(file_obj, "seek"):
            file_obj.seek(0)
        # Attempt reading the first small chunk to test readability
        sample = file_obj.read(1024)
        if hasattr(file_obj, "seek"):
            file_obj.seek(0)

        # Check if sample contains only whitespace
        if isinstance(sample, bytes):
            sample_text = sample.decode("utf-8", errors="replace")
        else:
            sample_text = str(sample)

        if not sample_text.strip():
            return (
                False,
                "The uploaded CSV file contains only whitespace or empty content.",
                {"filename": resolved_name, "size_bytes": resolved_size},
            )

    except Exception as e:
        return (
            False,
            f"Unable to read this CSV file. Please check the file format. (Details: {str(e)})",
            {"filename": resolved_name, "size_bytes": resolved_size},
        )

    file_info = {
        "filename": resolved_name,
        "size_bytes": resolved_size,
        "size_mb": round(resolved_size / (1024 * 1024), 2),
    }

    return True, "Dataset uploaded successfully.", file_info


def determine_processing_mode(
    file_size_bytes: int,
    threshold_mb: float = MAX_IN_MEMORY_SIZE_MB,
) -> str:
    """
    Determine whether to load the dataset directly into memory or use
    incremental chunk-based processing based on file size.

    Parameters:
        file_size_bytes: Size of the uploaded file in bytes.
        threshold_mb: Configurable size threshold in Megabytes.

    Returns:
        "In-Memory" or "Chunk-Based"
    """
    file_size_mb = file_size_bytes / (1024 * 1024)
    if file_size_mb > threshold_mb:
        return "Chunk-Based"
    return "In-Memory"


def detect_datetime_columns(
    df: pd.DataFrame,
    sample_size: int = 5,
) -> list[str]:
    """
    Identify potential datetime-like columns without mutating or altering
    underlying DataFrame types in this stage.

    Parameters:
        df: Pandas DataFrame to inspect.
        sample_size: Number of non-null rows to test for datetime parsing.

    Returns:
        List of column names identified as datetime or datetime-like.
    """
    datetime_cols = []
    date_keywords = ["date", "time", "year", "timestamp", "dob", "created", "updated", "period"]

    for col in df.columns:
        # If already a datetime dtype
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            datetime_cols.append(col)
            continue

        # If object/string, check if name has date keyword OR sample parses cleanly
        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            col_lower = str(col).lower()
            name_matches = any(kw in col_lower for kw in date_keywords)

            # Test a small non-null sample to confirm
            non_null_sample = df[col].dropna().head(sample_size)
            if len(non_null_sample) > 0:
                try:
                    # Attempt mixed format parse on sample
                    parsed = pd.to_datetime(non_null_sample, errors="coerce", format="mixed")
                    # If all non-null sample entries parsed successfully and either name matches or values are string-like dates
                    if parsed.notna().all() and (name_matches or any("-" in str(v) or "/" in str(v) for v in non_null_sample)):
                        datetime_cols.append(col)
                except Exception:
                    pass

    return datetime_cols


def load_dataset(
    file_obj: Any,
) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Load a small or medium CSV dataset directly into a Pandas DataFrame.
    Handles multiple common encodings (UTF-8, Latin-1) and common parsing errors.

    Parameters:
        file_obj: File-like object containing CSV data.

    Returns:
        Tuple of (df: Optional[pd.DataFrame], error_message: Optional[str])
    """
    if hasattr(file_obj, "seek"):
        file_obj.seek(0)

    # Attempt parsing with standard UTF-8 encoding
    try:
        df = pd.read_csv(file_obj, encoding="utf-8")
        if hasattr(file_obj, "seek"):
            file_obj.seek(0)
    except UnicodeDecodeError:
        # Fallback to Latin-1 encoding if UTF-8 fails
        try:
            if hasattr(file_obj, "seek"):
                file_obj.seek(0)
            df = pd.read_csv(file_obj, encoding="latin-1")
            if hasattr(file_obj, "seek"):
                file_obj.seek(0)
        except Exception as e:
            return None, f"Encoding error reading CSV file with UTF-8 and Latin-1: {str(e)}"
    except pd.errors.EmptyDataError:
        return None, "The uploaded CSV file is empty or contains no readable columns."
    except pd.errors.ParserError as e:
        return None, f"Unable to parse CSV structure. Check delimiter or quote consistency: {str(e)}"
    except Exception as e:
        return None, f"Unexpected error loading CSV file: {str(e)}"

    # Validate that columns exist
    if df is None or len(df.columns) == 0:
        return None, "Dataset does not contain any recognizable columns."

    return df, None


def profile_dataset(
    df: pd.DataFrame,
    dataset_name: str = "",
    file_size_bytes: int = 0,
) -> dict:
    """
    Compute comprehensive structural profiling metrics for an in-memory DataFrame.
    Does not mutate or aggressively convert data types.

    Parameters:
        df: The loaded Pandas DataFrame.
        dataset_name: Name of the dataset.
        file_size_bytes: Size of the original uploaded file in bytes.

    Returns:
        Dictionary containing profiling metrics and metadata.
    """
    row_count = len(df)
    col_count = len(df.columns)
    columns = list(df.columns)

    # Data types mapping
    dtypes_map = {col: str(df[col].dtype) for col in columns}

    # Missing value analysis per column
    missing_series = df.isna().sum()
    missing_data = []
    for col in columns:
        m_count = int(missing_series[col])
        m_pct = (m_count / row_count * 100) if row_count > 0 else 0.0
        missing_data.append({
            "Column": col,
            "Data Type": dtypes_map[col],
            "Missing Count": m_count,
            "Missing %": f"{m_pct:.2f}%",
            "_pct_val": m_pct,  # numeric value for sorting/filtering
        })
    missing_table = pd.DataFrame(missing_data)

    total_missing_cells = int(missing_series.sum())
    total_cells = row_count * col_count
    missing_pct_overall = (total_missing_cells / total_cells * 100) if total_cells > 0 else 0.0

    # Duplicate detection (computationally feasible for in-memory DataFrame)
    try:
        duplicate_count = int(df.duplicated().sum())
    except Exception:
        duplicate_count = 0

    # Categorize columns
    num_cols = df.select_dtypes(include=["number"]).columns.tolist()
    bool_cols = df.select_dtypes(include=["bool"]).columns.tolist()
    datetime_cols = detect_datetime_columns(df)
    cat_cols = [
        col for col in df.select_dtypes(include=["object", "category", "string"]).columns.tolist()
        if col not in datetime_cols
    ]

    # Memory footprint of the loaded DataFrame
    memory_usage_mb = round(float(df.memory_usage(deep=True).sum()) / (1024 * 1024), 3)

    return {
        "name": dataset_name,
        "row_count": row_count,
        "col_count": col_count,
        "columns": columns,
        "dtypes": dtypes_map,
        "missing_table": missing_table,
        "total_missing_cells": total_missing_cells,
        "total_cells": total_cells,
        "missing_pct_overall": round(missing_pct_overall, 2),
        "duplicate_count": duplicate_count,
        "duplicate_note": None,
        "numerical_columns": num_cols,
        "categorical_columns": cat_cols,
        "boolean_columns": bool_cols,
        "datetime_columns": datetime_cols,
        "memory_usage_mb": memory_usage_mb,
        "file_size_mb": round(file_size_bytes / (1024 * 1024), 2),
        "processing_mode": "In-Memory",
        "preview_df": df.head(PREVIEW_ROW_LIMIT),
    }


def load_large_dataset_in_chunks(
    file_obj: Any,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    dataset_name: str = "",
    file_size_bytes: int = 0,
) -> Tuple[Optional[dict], Optional[str]]:
    """
    Process large CSV files incrementally in memory-safe chunks.
    Accumulates dataset-level summary statistics without retaining every chunk in RAM.

    Parameters:
        file_obj: File-like object or buffer.
        chunk_size: Number of rows to read per iteration.
        dataset_name: Identifier for the dataset.
        file_size_bytes: Total file size in bytes.

    Returns:
        Tuple of (profile_dict: Optional[dict], error_message: Optional[str])
    """
    if hasattr(file_obj, "seek") and not getattr(file_obj, "closed", False):
        try:
            file_obj.seek(0)
        except Exception:
            pass

    columns = []
    dtypes_map = {}
    preview_df = None
    num_cols = []
    bool_cols = []
    datetime_cols = []
    cat_cols = []
    missing_counts = {}
    total_rows = 0

    def _process_reader(reader) -> None:
        nonlocal columns, dtypes_map, preview_df, num_cols, bool_cols, datetime_cols, cat_cols, missing_counts, total_rows
        for i, chunk in enumerate(reader):
            if i == 0:
                columns = list(chunk.columns)
                dtypes_map = {col: str(chunk[col].dtype) for col in columns}
                preview_df = chunk.head(PREVIEW_ROW_LIMIT).copy()
                num_cols = chunk.select_dtypes(include=["number"]).columns.tolist()
                bool_cols = chunk.select_dtypes(include=["bool"]).columns.tolist()
                datetime_cols = detect_datetime_columns(chunk)
                cat_cols = [
                    col for col in chunk.select_dtypes(include=["object", "category", "string"]).columns.tolist()
                    if col not in datetime_cols
                ]
                missing_counts = {col: 0 for col in columns}

            chunk_rows = len(chunk)
            total_rows += chunk_rows

            chunk_missing = chunk.isna().sum()
            for col in columns:
                if col in chunk_missing:
                    missing_counts[col] += int(chunk_missing[col])

            del chunk

    try:
        try:
            chunk_reader = pd.read_csv(
                file_obj,
                chunksize=chunk_size,
                encoding="utf-8",
                low_memory=False,
            )
            _process_reader(chunk_reader)
        except UnicodeDecodeError:
            # Fallback to Latin-1
            if hasattr(file_obj, "seek") and not getattr(file_obj, "closed", False):
                try:
                    file_obj.seek(0)
                except Exception:
                    pass
            total_rows = 0
            chunk_reader = pd.read_csv(
                file_obj,
                chunksize=chunk_size,
                encoding="latin-1",
                low_memory=False,
            )
            _process_reader(chunk_reader)

    except pd.errors.EmptyDataError:
        return None, "The uploaded CSV file contains no data or headers."
    except pd.errors.ParserError as e:
        return None, f"Parser error reading CSV chunks: {str(e)}"
    except Exception as e:
        return None, f"Error occurred while processing CSV chunks: {str(e)}"
    finally:
        if hasattr(file_obj, "seek") and not getattr(file_obj, "closed", False):
            try:
                file_obj.seek(0)
            except Exception:
                pass

    if total_rows == 0:
        return None, "The CSV file does not contain any data rows."

    col_count = len(columns)

    # Build missing value table
    missing_data = []
    for col in columns:
        m_count = missing_counts[col]
        m_pct = (m_count / total_rows * 100) if total_rows > 0 else 0.0
        missing_data.append({
            "Column": col,
            "Data Type": dtypes_map[col],
            "Missing Count": m_count,
            "Missing %": f"{m_pct:.2f}%",
            "_pct_val": m_pct,
        })
    missing_table = pd.DataFrame(missing_data)

    total_missing_cells = sum(missing_counts.values())
    total_cells = total_rows * col_count
    missing_pct_overall = (total_missing_cells / total_cells * 100) if total_cells > 0 else 0.0

    # Note on duplicate detection for chunked datasets:
    # Full duplicate detection across millions of rows requires cross-chunk hashing
    # which defeats the constrained-memory goal of this stage.
    duplicate_note = "Duplicate detection for very large datasets is deferred to an optimized processing stage to avoid memory overflow."

    profile = {
        "name": dataset_name,
        "row_count": total_rows,
        "col_count": col_count,
        "columns": columns,
        "dtypes": dtypes_map,
        "missing_table": missing_table,
        "total_missing_cells": total_missing_cells,
        "total_cells": total_cells,
        "missing_pct_overall": round(missing_pct_overall, 2),
        "duplicate_count": None,
        "duplicate_note": duplicate_note,
        "numerical_columns": num_cols,
        "categorical_columns": cat_cols,
        "boolean_columns": bool_cols,
        "datetime_columns": datetime_cols,
        "memory_usage_mb": round(file_size_bytes / (1024 * 1024), 2),
        "file_size_mb": round(file_size_bytes / (1024 * 1024), 2),
        "processing_mode": "Chunk-Based",
        "preview_df": preview_df,
        "chunk_size_used": chunk_size,
    }

    return profile, None


def get_dataset_metadata(profile: dict) -> dict:
    """
    Extract high-level summary metadata from a profile dictionary.
    Suitable for session state storage and cross-module referencing.

    Parameters:
        profile: Dataset profile dictionary.

    Returns:
        Structured summary metadata dictionary.
    """
    return {
        "dataset_name": profile.get("name", "Unknown"),
        "row_count": profile.get("row_count", 0),
        "col_count": profile.get("col_count", 0),
        "processing_mode": profile.get("processing_mode", "In-Memory"),
        "num_numerical": len(profile.get("numerical_columns", [])),
        "num_categorical": len(profile.get("categorical_columns", [])),
        "num_datetime": len(profile.get("datetime_columns", [])),
        "num_boolean": len(profile.get("boolean_columns", [])),
        "total_missing_cells": profile.get("total_missing_cells", 0),
        "missing_pct_overall": profile.get("missing_pct_overall", 0.0),
        "duplicate_count": profile.get("duplicate_count"),
        "duplicate_note": profile.get("duplicate_note"),
        "memory_usage_mb": profile.get("memory_usage_mb", 0.0),
        "file_size_mb": profile.get("file_size_mb", 0.0),
    }
