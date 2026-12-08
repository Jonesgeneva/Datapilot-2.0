"""
DataPilot 2.0 - Phase 2 Automated Verification Suite
Tests for Automated Data Preprocessing Module:
- Missing value analysis & imputation (Median/Mean & Mode/Constant)
- Duplicate row detection and removal
- Column data type classification and safe datetime normalization
- One-hot categorical encoding with cardinality protection
- Numerical standardization using StandardScaler with ID-exclusion
- Statistical outlier detection and controlled removal using IQR
- End-to-end preprocessing pipeline execution and summary generation
- Edge cases and Phase 1 regression verification
"""

import io
import sys
import os
import unittest
import pandas as pd
import numpy as np

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.config import (
    MAX_IN_MEMORY_SIZE_MB,
    DEFAULT_NUM_IMPUTATION_STRATEGY,
    DEFAULT_CAT_IMPUTATION_STRATEGY,
)
from modules.dataset_loader import (
    validate_uploaded_file,
    determine_processing_mode,
    load_dataset,
    profile_dataset,
    get_dataset_metadata,
)
from modules.preprocessor import (
    detect_missing_values,
    handle_missing_values,
    detect_duplicates,
    remove_duplicates,
    detect_column_types,
    detect_outliers,
    remove_outliers,
    encode_categorical_columns,
    scale_numerical_columns,
    preprocess_dataset,
    generate_preprocessing_summary,
)


class MockUploadedFile(io.BytesIO):
    """Simulates Streamlit's UploadedFile object."""
    def __init__(self, content: bytes, name: str):
        super().__init__(content)
        self.name = name
        self.size = len(content)


class TestPhase2PreprocessingModule(unittest.TestCase):

    def test_01_missing_numerical_imputation(self):
        """TEST 1: Dataset with missing numerical values detected & imputed via median."""
        df = pd.DataFrame({
            "age": [20.0, 30.0, np.nan, 40.0, 100.0],  # median of [20, 30, 40, 100] is 35.0
            "income": [1000.0, np.nan, 3000.0, 4000.0, 5000.0], # median of [1000, 3000, 4000, 5000] is 3500.0
        })

        detection = detect_missing_values(df)
        self.assertTrue(detection["has_missing"])
        self.assertEqual(detection["total_missing_cells"], 2)
        self.assertIn("age", detection["columns_with_missing"])
        self.assertIn("income", detection["columns_with_missing"])

        # Median imputation
        df_imputed, report = handle_missing_values(df, num_strategy="median")
        self.assertEqual(df_imputed["age"].isna().sum(), 0)
        self.assertEqual(df_imputed["income"].isna().sum(), 0)
        self.assertEqual(df_imputed.loc[2, "age"], 35.0)
        self.assertEqual(df_imputed.loc[1, "income"], 3500.0)
        self.assertEqual(len(report["columns_imputed"]), 2)
        print("\n[PASS] Test 1: Missing Numerical Imputation (Median)")

    def test_02_missing_categorical_imputation(self):
        """TEST 2: Dataset with missing categorical values detected & imputed via mode."""
        df = pd.DataFrame({
            "city": ["New York", "London", "London", None, "Tokyo"],  # mode is "London"
            "status": ["Active", None, "Active", "Inactive", None],    # mode is "Active"
        })

        detection = detect_missing_values(df)
        self.assertTrue(detection["has_missing"])
        self.assertEqual(detection["total_missing_cells"], 3)

        df_imputed, report = handle_missing_values(df, cat_strategy="mode")
        self.assertEqual(df_imputed["city"].isna().sum(), 0)
        self.assertEqual(df_imputed["status"].isna().sum(), 0)
        self.assertEqual(df_imputed.loc[3, "city"], "London")
        self.assertEqual(df_imputed.loc[1, "status"], "Active")
        self.assertEqual(df_imputed.loc[4, "status"], "Active")
        print("[PASS] Test 2: Missing Categorical Imputation (Mode)")

    def test_03_duplicate_detection_and_removal(self):
        """TEST 3: Duplicate rows detected, removed cleanly, and tracked."""
        df = pd.DataFrame({
            "id": [1, 2, 2, 3, 4, 4, 4],
            "feature": ["A", "B", "B", "C", "D", "D", "D"],
        })
        self.assertEqual(detect_duplicates(df), 3)

        df_clean, report = remove_duplicates(df)
        self.assertEqual(report["rows_before"], 7)
        self.assertEqual(report["duplicates_removed"], 3)
        self.assertEqual(report["rows_after"], 4)
        self.assertEqual(len(df_clean), 4)
        self.assertEqual(detect_duplicates(df_clean), 0)
        print("[PASS] Test 3: Duplicate Row Detection and Removal")

    def test_04_categorical_encoding(self):
        """TEST 4: One-hot encoding creates expected dummy columns with cardinality limits."""
        df = pd.DataFrame({
            "department": ["HR", "Finance", "IT", "HR"],
            "high_cardinality_col": [f"ID_{i}" for i in range(4)],
        })

        # Test encoding with max_cardinality=2
        df_encoded, report = encode_categorical_columns(df, max_cardinality=2)
        # department has 3 distinct values > 2, so it should be skipped
        self.assertIn("department", report["skipped_columns"])

        # Test encoding with max_cardinality=10
        df_encoded_full, report_full = encode_categorical_columns(df, max_cardinality=10)
        self.assertIn("department", report_full["encoded_columns"])
        self.assertIn("department_HR", df_encoded_full.columns)
        self.assertIn("department_Finance", df_encoded_full.columns)
        self.assertIn("department_IT", df_encoded_full.columns)
        self.assertEqual(df_encoded_full.loc[0, "department_HR"], 1)
        self.assertEqual(df_encoded_full.loc[1, "department_HR"], 0)
        print("[PASS] Test 4: Categorical One-Hot Encoding")

    def test_05_numerical_scaling(self):
        """TEST 5: StandardScaler scales numeric columns to mean ~ 0 and std ~ 1 while excluding IDs."""
        df = pd.DataFrame({
            "order_id": [101, 102, 103, 104, 105],
            "sales": [10.0, 20.0, 30.0, 40.0, 50.0],
            "quantity": [1, 2, 3, 4, 5],
        })

        df_scaled, report = scale_numerical_columns(df, exclude_id_columns=True)
        self.assertIn("order_id", report["skipped_columns"])
        self.assertIn("sales", report["scaled_columns"])
        self.assertIn("quantity", report["scaled_columns"])

        # Check mean is approximately 0 and std is approximately 1
        self.assertAlmostEqual(float(df_scaled["sales"].mean()), 0.0, places=5)
        self.assertAlmostEqual(float(df_scaled["sales"].std(ddof=0)), 1.0, places=5)
        self.assertAlmostEqual(float(df_scaled["quantity"].mean()), 0.0, places=5)
        # order_id remains unchanged
        self.assertEqual(list(df_scaled["order_id"]), [101, 102, 103, 104, 105])
        print("[PASS] Test 5: Numerical Standardization (StandardScaler)")

    def test_06_outlier_detection_and_removal(self):
        """TEST 6: IQR outlier detection identifies extreme values without automatic deletion."""
        # Q1 = 10, Q3 = 14, IQR = 4. Lower bound = 10 - 6 = 4. Upper bound = 14 + 6 = 20.
        # 1000 is an extreme outlier.
        df = pd.DataFrame({
            "val": [10.0, 11.0, 12.0, 13.0, 14.0, 1000.0],
        })

        detection = detect_outliers(df)
        self.assertTrue(detection["has_outliers"])
        self.assertEqual(detection["total_affected_rows"], 1)
        self.assertEqual(detection["column_outliers"]["val"]["outlier_count"], 1)

        # Removal occurs ONLY when explicitly invoked
        df_clean, rem_report = remove_outliers(df)
        self.assertEqual(rem_report["rows_before"], 6)
        self.assertEqual(rem_report["outliers_removed"], 1)
        self.assertEqual(rem_report["rows_after"], 5)
        self.assertNotIn(1000.0, df_clean["val"].values)
        print("[PASS] Test 6: IQR Outlier Detection and Controlled Removal")

    def test_07_clean_dataset_pipeline(self):
        """TEST 7: Preprocessing pipeline runs cleanly on dataset without defects."""
        df = pd.DataFrame({
            "age": [25, 30, 35, 40],
            "score": [80.0, 85.0, 90.0, 95.0],
        })

        config = {
            "handle_missing": True,
            "remove_duplicates": True,
            "detect_outliers": True,
            "remove_outliers": False,
            "encode_categorical": True,
            "scale_numerical": False,
        }

        df_processed, summary = preprocess_dataset(df, config=config)
        self.assertEqual(len(df_processed), 4)
        self.assertEqual(summary["duplicates_removed"], 0)
        self.assertEqual(summary["before"]["missing_total"], 0)
        self.assertEqual(summary["after"]["missing_total"], 0)
        print("[PASS] Test 7: Clean Dataset Pipeline Execution")

    def test_08_edge_cases(self):
        """TEST 8: Edge cases such as empty df, constant column, all-missing column."""
        # Edge case A: Empty DataFrame
        empty_df = pd.DataFrame()
        proc_empty, sum_empty = preprocess_dataset(empty_df)
        self.assertEqual(len(proc_empty), 0)

        # Edge case B: Constant numerical column
        const_df = pd.DataFrame({"id": [1, 2, 3, 4], "const": [5.0, 5.0, 5.0, 5.0]})
        proc_const, sum_const = preprocess_dataset(const_df, config={"scale_numerical": True, "detect_outliers": True})
        self.assertEqual(len(proc_const), 4)
        # Constant column skipped in scaling and outlier detection
        self.assertIn("const", sum_const["pipeline_log"]["numerical_scaling"]["skipped_columns"])

        # Edge case C: All-missing column
        all_na_df = pd.DataFrame({"na_col": [np.nan, np.nan, np.nan]})
        proc_na, sum_na = preprocess_dataset(all_na_df, config={"handle_missing": True})
        self.assertEqual(proc_na["na_col"].isna().sum(), 0)

        # Edge case D: Datetime recognition
        date_df = pd.DataFrame({"order_date": ["2023-01-01", "2023-01-02", "2023-01-03"]})
        proc_date, types_info = detect_column_types(date_df, normalize_dates=True)
        self.assertIn("order_date", types_info["datetime_columns"])
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(proc_date["order_date"]))
        print("[PASS] Test 8: Edge Cases Handled Gracefully")

    def test_09_phase1_regression_test(self):
        """TEST 9: Phase 1 regression test ensuring upload, validation, and profiling are intact."""
        csv_bytes = b"id,name,amount\n1,Alice,100\n2,Bob,200\n"
        mock_file = MockUploadedFile(csv_bytes, "test_regression.csv")

        # Validation
        is_valid, msg, info = validate_uploaded_file(mock_file)
        self.assertTrue(is_valid)

        # Mode determination
        mode = determine_processing_mode(mock_file.size, threshold_mb=25.0)
        self.assertEqual(mode, "In-Memory")

        # Loading
        df, err = load_dataset(mock_file)
        self.assertIsNone(err)
        self.assertEqual(len(df), 2)

        # Profiling
        profile = profile_dataset(df, dataset_name="test_regression.csv", file_size_bytes=mock_file.size)
        self.assertEqual(profile["row_count"], 2)
        self.assertEqual(profile["col_count"], 3)
        self.assertEqual(profile["duplicate_count"], 0)

        # Pipeline integration: run preprocessing on loaded Phase 1 DataFrame
        df_prep, prep_summary = preprocess_dataset(df)
        self.assertEqual(len(df_prep), 2)
        print("[PASS] Test 9: Phase 1 Regression Intact & Phase 2 Pipeline Compatible")


if __name__ == "__main__":
    unittest.main()
