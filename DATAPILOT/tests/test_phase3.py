"""
tests/test_phase3.py
DataPilot 2.0 — Phase 3 Unit Tests: Statistical EDA

Test inventory (13 tests):
    01 detect_eda_column_types — basic classification
    02 detect_eda_column_types — constant columns detected
    03 detect_eda_column_types — empty DataFrame returns empty lists
    04 calculate_descriptive_statistics — numerical summary accuracy
    05 calculate_descriptive_statistics — no numerical columns advisory
    06 analyze_categorical_columns — cardinality and top-value correctness
    07 analyze_categorical_columns — no categorical columns advisory
    08 analyze_numerical_features — outlier count accuracy
    09 calculate_correlation_matrix — matrix shape and method
    10 calculate_correlation_matrix — insufficient columns advisory
    11 identify_strong_correlations — upper-triangle, sorted, no self-pairs
    12 analyze_missing_patterns — missing counts and overall pct
    13 generate_eda_summary — key_findings list non-empty, shape correct

Phase 1 & 2 regression is covered implicitly by importing from the same
modules; add explicit regression smoke tests as comments for maintainability.
"""

import sys
import os
import unittest
import io

import pandas as pd
import numpy as np

# Ensure project root is on the path regardless of how the test runner is invoked
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from modules.eda import (
    detect_eda_column_types,
    calculate_descriptive_statistics,
    analyze_categorical_columns,
    analyze_numerical_features,
    calculate_correlation_matrix,
    identify_strong_correlations,
    analyze_missing_patterns,
    generate_eda_summary,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_sample_df() -> pd.DataFrame:
    """Return a well-formed mixed-type DataFrame for testing."""
    np.random.seed(42)
    n = 50
    return pd.DataFrame(
        {
            "age": np.random.randint(18, 70, size=n).astype(float),
            "salary": np.random.normal(50_000, 15_000, size=n),
            "score": np.random.uniform(0, 100, size=n),
            "department": np.random.choice(["HR", "Eng", "Sales", "Mkt"], size=n),
            "active": np.random.choice([True, False], size=n),
            "constant_col": ["same"] * n,
            "joined": pd.date_range("2020-01-01", periods=n, freq="D"),
        }
    )


def _make_df_with_missing() -> pd.DataFrame:
    """DataFrame containing deliberate NaN values."""
    df = _make_sample_df().drop(columns=["joined", "constant_col", "active"])
    df.loc[0:4, "salary"] = np.nan  # 5 missing in salary
    df.loc[10:14, "department"] = np.nan  # 5 missing in department
    return df


def _make_correlated_df() -> pd.DataFrame:
    """DataFrame where two columns are highly correlated."""
    np.random.seed(0)
    x = np.linspace(0, 10, 100)
    y = 2 * x + np.random.normal(0, 0.1, 100)   # r ≈ 0.999
    z = np.random.normal(5, 2, 100)              # unrelated
    return pd.DataFrame({"x": x, "y": y, "z": z})


# ---------------------------------------------------------------------------
# Test Cases
# ---------------------------------------------------------------------------

class TestDetectEDAColumnTypes(unittest.TestCase):

    def test_01_basic_classification(self):
        """Numerical, categorical, datetime, and constant cols correctly classified."""
        df = _make_sample_df()
        result = detect_eda_column_types(df)

        self.assertIn("age", result["numerical"])
        self.assertIn("salary", result["numerical"])
        self.assertIn("score", result["numerical"])
        self.assertIn("department", result["categorical"])
        self.assertIn("joined", result["datetime"])

    def test_02_constant_column_detected(self):
        """Constant columns are segregated and not put into numerical or categorical."""
        df = _make_sample_df()
        result = detect_eda_column_types(df)

        self.assertIn("constant_col", result["constant"])
        self.assertNotIn("constant_col", result["numerical"])
        self.assertNotIn("constant_col", result["categorical"])

    def test_03_empty_dataframe(self):
        """Empty DataFrame returns all empty lists without raising an exception."""
        result = detect_eda_column_types(pd.DataFrame())
        for key in ("numerical", "categorical", "datetime", "constant", "high_cardinality", "all"):
            self.assertEqual(result[key], [])


class TestCalculateDescriptiveStatistics(unittest.TestCase):

    def test_04_numerical_summary_accuracy(self):
        """Mean and median values are within expected tolerance."""
        df = pd.DataFrame({"val": [1.0, 2.0, 3.0, 4.0, 5.0]})
        col_types = detect_eda_column_types(df)
        result = calculate_descriptive_statistics(df, col_types)

        self.assertFalse(result["summary_df"].empty)
        row = result["summary_df"].loc["val"]
        self.assertAlmostEqual(row["Mean"], 3.0, places=2)
        self.assertAlmostEqual(row["Median"], 3.0, places=2)

    def test_05_no_numerical_columns_advisory(self):
        """When there are no numerical columns, an advisory message is returned."""
        df = pd.DataFrame({"cat": ["a", "b", "c"]})
        col_types = detect_eda_column_types(df)
        result = calculate_descriptive_statistics(df, col_types)

        self.assertTrue(result["summary_df"].empty)
        self.assertGreater(len(result["message"]), 0)


class TestAnalyzeCategoricalColumns(unittest.TestCase):

    def test_06_cardinality_and_top_value(self):
        """Cardinality DataFrame has correct unique counts and top value."""
        df = pd.DataFrame({"color": ["red", "blue", "red", "green", "red"]})
        col_types = detect_eda_column_types(df)
        result = analyze_categorical_columns(df, col_types)

        self.assertIn("color", result["cardinality_df"].index)
        row = result["cardinality_df"].loc["color"]
        self.assertEqual(row["Unique Values"], 3)
        self.assertEqual(row["Top Value"], "red")
        self.assertEqual(row["Top Freq"], 3)

    def test_07_no_categorical_columns_advisory(self):
        """All-numerical DataFrame triggers an advisory message."""
        df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
        col_types = detect_eda_column_types(df)
        result = analyze_categorical_columns(df, col_types)

        self.assertTrue(result["cardinality_df"].empty)
        self.assertGreater(len(result["message"]), 0)


class TestAnalyzeNumericalFeatures(unittest.TestCase):

    def test_08_outlier_count_accuracy(self):
        """IQR outlier detection correctly flags values beyond the fences.

        Columns are float-typed so detect_eda_column_types classifies them
        as numerical (integer columns with ≤ 15 unique values are classified
        as categorical by design — use float to bypass that heuristic).
        """
        # 8 values between 1-10 (float), two obvious outliers at -1000 and +1000
        values = [float(v) for v in range(1, 9)] + [-1000.0, 1000.0]
        df = pd.DataFrame({"val": values})
        col_types = detect_eda_column_types(df)
        result = analyze_numerical_features(df, col_types)

        self.assertFalse(result["outlier_df"].empty)
        count = result["outlier_df"].loc["val", "Outlier Count"]
        self.assertEqual(count, 2)


class TestCalculateCorrelationMatrix(unittest.TestCase):

    def test_09_matrix_shape_and_method(self):
        """Correlation matrix is square and method metadata is stored."""
        df = _make_correlated_df()
        col_types = detect_eda_column_types(df)
        result = calculate_correlation_matrix(df, col_types, method="pearson")

        matrix = result["corr_matrix"]
        self.assertFalse(matrix.empty)
        self.assertEqual(matrix.shape[0], matrix.shape[1])  # square
        self.assertEqual(result["method"], "pearson")

    def test_10_insufficient_columns_advisory(self):
        """Single-column DataFrame triggers an advisory message."""
        df = pd.DataFrame({"only_one": [1.0, 2.0, 3.0]})
        col_types = detect_eda_column_types(df)
        result = calculate_correlation_matrix(df, col_types)

        self.assertTrue(result["corr_matrix"].empty)
        self.assertGreater(len(result["message"]), 0)


class TestIdentifyStrongCorrelations(unittest.TestCase):

    def test_11_upper_triangle_sorted_no_self_pairs(self):
        """Strong correlations: no self-pairs, no duplicate pairs, sorted desc."""
        df = _make_correlated_df()
        col_types = detect_eda_column_types(df)
        corr_result = calculate_correlation_matrix(df, col_types)
        pairs = identify_strong_correlations(corr_result["corr_matrix"], threshold=0.70)

        # All pairs must have distinct columns
        for p in pairs:
            self.assertNotEqual(p["column_a"], p["column_b"])

        # No duplicate (A,B) / (B,A) pairs
        seen = set()
        for p in pairs:
            key = frozenset([p["column_a"], p["column_b"]])
            self.assertNotIn(key, seen, f"Duplicate pair: {key}")
            seen.add(key)

        # Should be sorted descending by absolute correlation
        abs_vals = [abs(p["correlation"]) for p in pairs]
        self.assertEqual(abs_vals, sorted(abs_vals, reverse=True))

        # x and y should appear as a very strong pair
        pair_names = [frozenset([p["column_a"], p["column_b"]]) for p in pairs]
        self.assertIn(frozenset(["x", "y"]), pair_names)


class TestAnalyzeMissingPatterns(unittest.TestCase):

    def test_12_missing_counts_and_overall_pct(self):
        """Missing value analysis returns correct counts and overall percentage."""
        df = _make_df_with_missing()
        result = analyze_missing_patterns(df)

        # salary has 5 missing values
        self.assertEqual(result["missing_df"].loc["salary", "Missing Count"], 5)
        self.assertIn("salary", result["columns_with_missing"])

        # Overall missing pct must be > 0
        self.assertGreater(result["overall_missing_pct"], 0.0)

        # complete_rows + rows_with_any_missing == total rows
        self.assertEqual(
            result["complete_rows"] + result["rows_with_any_missing"],
            len(df),
        )


class TestGenerateEdaSummary(unittest.TestCase):

    def test_13_summary_shape_and_findings(self):
        """EDA summary has correct shape metadata and non-empty key findings."""
        df = _make_sample_df().drop(columns=["constant_col"])
        col_types = detect_eda_column_types(df)
        desc = calculate_descriptive_statistics(df, col_types)
        cat = analyze_categorical_columns(df, col_types)
        num = analyze_numerical_features(df, col_types)
        corr = calculate_correlation_matrix(df, col_types)
        pairs = identify_strong_correlations(corr["corr_matrix"])
        missing = analyze_missing_patterns(df)

        summary = generate_eda_summary(df, col_types, desc, cat, num, pairs, missing)

        # Shape should match the DataFrame
        self.assertEqual(summary["dataset_shape"], df.shape)

        # key_findings must be non-empty
        self.assertGreater(len(summary["key_findings"]), 0)

        # numerical_count must be correct (age, salary, score)
        self.assertEqual(summary["numerical_count"], len(col_types["numerical"]))


# ---------------------------------------------------------------------------
# Regression smoke-tests: Phase 1 & Phase 2 modules still importable
# ---------------------------------------------------------------------------
class TestPhase1And2Regression(unittest.TestCase):
    """Ensure Phase 1 and Phase 2 modules haven't been broken by Phase 3 work."""

    def test_phase1_import(self):
        """dataset_loader module imports without error."""
        from modules import dataset_loader  # noqa: F401

    def test_phase2_import(self):
        """preprocessor module imports without error."""
        from modules import preprocessor  # noqa: F401


if __name__ == "__main__":
    unittest.main(verbosity=2)
