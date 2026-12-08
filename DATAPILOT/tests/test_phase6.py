"""
tests/test_phase6.py
DataPilot 2.0 — Phase 6 Unit Tests: Natural-Language Analytics Engine

Test Inventory (18 tests):
    01 test_01_intent_agg_mean: Exact calculation of mean on numeric column with null handling
    02 test_02_intent_agg_sum: Exact sum computation and separation from 'total rows'
    03 test_03_intent_agg_max_min: Exact max and min calculations on numeric features
    04 test_04_intent_agg_count_global: Global dataset row count execution
    05 test_05_intent_agg_unique: Count of distinct categories on categorical column
    06 test_06_filter_count_numeric: Numeric filter comparison with missing value exclusion
    07 test_07_filter_count_string: Categorical equality filter comparison
    08 test_08_filter_invalid_value_rejected: Rejection when applying invalid type to filter
    09 test_09_top_n_entity_and_ranking: Top-N identifies entity column and ranking column
    10 test_10_top_n_ties_handled: Boundary ties preserved with informative notice
    11 test_11_missing_info_query: Missing value count per column and globally
    12 test_12_distribution_query_eda_schema: Distribution query extracts Phase 3 summary_df schema
    13 test_13_fuzzy_column_resolution: Misspelled column resolved via difflib cutoff
    14 test_14_ambiguous_column_rejected: Similar column candidates rejected as ambiguous
    15 test_15_chunk_mode_exact_and_restricted: Chunk mode exact counts and safe blocking of mean
    16 test_16_empty_dataset_graceful_handling: Empty 0-row DataFrame handled defensively
    17 test_17_unsupported_question_rejection: Unsupported question rejected without hallucinations
    18 test_18_regression_phases_0_to_5: Regression import verification for Phases 1 through 5
"""

import sys
import os
import unittest
import pandas as pd
import numpy as np

# Ensure project root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from modules.nl_query import (
    QueryIntent,
    QueryResult,
    resolve_column_name,
    parse_nl_query,
    validate_query_prerequisites,
    execute_analytical_query,
    format_query_response,
)


class TestPhase6NLQuery(unittest.TestCase):

    def setUp(self):
        # Deterministic sample dataset with known ground truth
        self.df = pd.DataFrame({
            "Product": ["Alpha", "Beta", "Gamma", "Delta", "Epsilon"],
            "Category": ["Hardware", "Software", "Hardware", "Software", "Hardware"],
            "Sales": [100.0, 250.0, 50.0, 400.0, np.nan],  # 4 non-nulls, mean=200, sum=800, max=400, min=50
            "Quantity": [10, 25, 5, 25, 10],               # ties at 10 (2) and 25 (2)
        })
        self.columns = list(self.df.columns)

        # Mock pre-computed Phase 3 EDA structure
        self.eda_results = {
            "desc_stats": {
                "summary_df": pd.DataFrame({
                    "Count": [4, 5],
                    "Missing": [1, 0],
                    "Missing %": [20.0, 0.0],
                    "Mean": [200.0, 15.0],
                    "Std Dev": [152.75, 9.35],
                    "Min": [50.0, 5.0],
                    "25th %ile": [87.5, 10.0],
                    "Median": [175.0, 10.0],
                    "75th %ile": [287.5, 25.0],
                    "Max": [400.0, 25.0],
                    "Skewness": [0.65, 0.22],
                    "Kurtosis": [-1.2, -1.8],
                }, index=["Sales", "Quantity"]),
                "columns_analysed": ["Sales", "Quantity"],
                "skewed_columns": [],
            }
        }

        # Mock Chunk-based profile
        self.chunk_profile = {
            "name": "large_dataset.csv",
            "row_count": 50000,
            "col_count": 4,
            "columns": ["Product", "Category", "Sales", "Quantity"],
            "processing_mode": "Chunk-Based",
            "total_missing_cells": 120,
            "missing_pct_overall": 0.06,
            "missing_table": pd.DataFrame({
                "Column": ["Product", "Category", "Sales", "Quantity"],
                "Data Type": ["object", "object", "float64", "int64"],
                "Missing Count": [0, 0, 120, 0],
                "Missing %": ["0.00%", "0.00%", "0.24%", "0.00%"],
            }),
        }

    # 1. AGG_MEAN
    def test_01_intent_agg_mean(self):
        """Mean calculation on numeric column excludes nulls and returns exact average."""
        intent = parse_nl_query("What is the average Sales?", self.columns)
        self.assertEqual(intent.intent_id, "AGG_MEAN")
        self.assertEqual(intent.target_column, "Sales")

        result = execute_analytical_query(intent, self.df)
        self.assertEqual(result.status, "SUCCESS")
        self.assertEqual(result.records_evaluated, 4)
        self.assertEqual(result.missing_excluded, 1)
        self.assertIn("200.0000", result.headline_answer)

    # 2. AGG_SUM
    def test_02_intent_agg_sum(self):
        """Sum calculation calculates aggregate sum and distinguishes from row count."""
        intent = parse_nl_query("Calculate total Sales", self.columns)
        self.assertEqual(intent.intent_id, "AGG_SUM")
        self.assertEqual(intent.target_column, "Sales")

        result = execute_analytical_query(intent, self.df)
        self.assertEqual(result.status, "SUCCESS")
        self.assertIn("800.0000", result.headline_answer)

    # 3. AGG_MAX & AGG_MIN
    def test_03_intent_agg_max_min(self):
        """Max and min calculations return exact extremes."""
        intent_max = parse_nl_query("What is the highest Sales?", self.columns)
        self.assertEqual(intent_max.intent_id, "AGG_MAX")
        res_max = execute_analytical_query(intent_max, self.df)
        self.assertIn("400.0000", res_max.headline_answer)

        intent_min = parse_nl_query("What is the minimum Quantity?", self.columns)
        self.assertEqual(intent_min.intent_id, "AGG_MIN")
        res_min = execute_analytical_query(intent_min, self.df)
        self.assertIn("5", res_min.headline_answer)

    # 4. AGG_COUNT
    def test_04_intent_agg_count_global(self):
        """Row count queries return exact total dataset rows."""
        intent = parse_nl_query("How many rows are in this dataset?", self.columns)
        self.assertEqual(intent.intent_id, "AGG_COUNT")
        result = execute_analytical_query(intent, self.df)
        self.assertEqual(result.status, "SUCCESS")
        self.assertIn("5 total rows", result.headline_answer)

    # 5. AGG_UNIQUE
    def test_05_intent_agg_unique(self):
        """Unique category count returns distinct count on categorical column."""
        intent = parse_nl_query("How many unique categories are there?", self.columns)
        self.assertEqual(intent.intent_id, "AGG_UNIQUE")
        self.assertEqual(intent.target_column, "Category")
        result = execute_analytical_query(intent, self.df)
        self.assertEqual(result.status, "SUCCESS")
        self.assertIn("2 unique values", result.headline_answer)

    # 6. FILTER_COUNT Numeric
    def test_06_filter_count_numeric(self):
        """Numeric filter queries accurately evaluate comparisons excluding nulls."""
        intent = parse_nl_query("How many rows where Sales > 150?", self.columns)
        self.assertEqual(intent.intent_id, "FILTER_COUNT")
        self.assertEqual(intent.target_column, "Sales")
        self.assertEqual(intent.filter_operator, "gt")
        self.assertEqual(intent.filter_value, 150.0)

        result = execute_analytical_query(intent, self.df)
        self.assertEqual(result.status, "SUCCESS")
        # Sales > 150 are Beta (250) and Delta (400) -> 2 rows
        self.assertIn("2 rows", result.headline_answer)
        self.assertEqual(result.missing_excluded, 1)

    # 7. FILTER_COUNT String
    def test_07_filter_count_string(self):
        """Categorical equality filter queries match text exactly."""
        intent = parse_nl_query("Count rows where Category is 'Hardware'", self.columns)
        self.assertEqual(intent.intent_id, "FILTER_COUNT")
        self.assertEqual(intent.target_column, "Category")
        self.assertEqual(intent.filter_operator, "eq")

        result = execute_analytical_query(intent, self.df)
        self.assertEqual(result.status, "SUCCESS")
        # Hardware: Alpha, Gamma, Epsilon -> 3 rows
        self.assertIn("3 rows", result.headline_answer)

    # 8. Filter Invalid Value Rejection
    def test_08_filter_invalid_value_rejected(self):
        """Rejects non-numeric filter values applied against numerical columns."""
        intent = QueryIntent(
            intent_id="FILTER_COUNT",
            target_column="Sales",
            filter_operator="gt",
            filter_value="VeryHigh",
        )
        is_valid, reason = validate_query_prerequisites(intent, self.df, None, False)
        self.assertFalse(is_valid)
        self.assertIn("non-numeric", reason.lower())

    # 9. TOP_N Entity & Ranking
    def test_09_top_n_entity_and_ranking(self):
        """Top-N correctly identifies ranking column and display entity column."""
        intent = parse_nl_query("Show top 2 products by Sales", self.columns)
        self.assertEqual(intent.intent_id, "TOP_N")
        self.assertEqual(intent.target_column, "Sales")
        self.assertEqual(intent.entity_column, "Product")
        self.assertEqual(intent.top_n_count, 2)

        result = execute_analytical_query(intent, self.df)
        self.assertEqual(result.status, "SUCCESS")
        self.assertIsInstance(result.detailed_data, pd.DataFrame)
        # Top 2 by sales: Delta (400) and Beta (250)
        top_products = list(result.detailed_data["Product"])
        self.assertIn("Delta", top_products)
        self.assertIn("Beta", top_products)

    # 10. TOP_N Ties Handled
    def test_10_top_n_ties_handled(self):
        """Boundary ties in Top-N are preserved using keep='all' and noted."""
        # Top 1 by Quantity: Delta (25) and Beta (25) tie for #1
        intent = QueryIntent(
            intent_id="TOP_N",
            target_column="Quantity",
            entity_column="Product",
            top_n_count=1,
            is_ascending=False,
        )
        result = execute_analytical_query(intent, self.df)
        self.assertEqual(result.status, "SUCCESS")
        # 2 records returned because both have 25
        self.assertGreaterEqual(len(result.detailed_data), 2)
        self.assertTrue(any("tie" in n.lower() or "boundary" in n.lower() for n in result.advisory_notes))

    # 11. MISSING_INFO Query
    def test_11_missing_info_query(self):
        """Missing value query returns exact missing counts per column and globally."""
        intent_col = parse_nl_query("How many missing values in Sales?", self.columns)
        self.assertEqual(intent_col.intent_id, "MISSING_INFO")
        res_col = execute_analytical_query(intent_col, self.df)
        self.assertEqual(res_col.status, "SUCCESS")
        self.assertIn("1 missing values", res_col.headline_answer)

        intent_all = parse_nl_query("Which columns have missing data?", self.columns)
        self.assertEqual(intent_all.intent_id, "MISSING_INFO")
        res_all = execute_analytical_query(intent_all, self.df)
        self.assertEqual(res_all.status, "SUCCESS")
        self.assertIn("1 total missing cells", res_all.headline_answer)

    # 12. DISTRIBUTION Query with EDA Schema
    def test_12_distribution_query_eda_schema(self):
        """Distribution query extracts pre-computed Phase 3 descriptive statistics."""
        intent = parse_nl_query("Describe the distribution of Sales", self.columns)
        self.assertEqual(intent.intent_id, "DISTRIBUTION")
        self.assertEqual(intent.target_column, "Sales")

        result = execute_analytical_query(intent, self.df, eda_results=self.eda_results)
        self.assertEqual(result.status, "SUCCESS")
        self.assertIn("Mean=200.0", result.headline_answer)
        self.assertIn("Median=175.0", result.headline_answer)
        self.assertIn("Skewness=0.65", result.headline_answer)

    # 13. Fuzzy Column Resolution
    def test_13_fuzzy_column_resolution(self):
        """Resolves misspelled column name within difflib similarity threshold."""
        # 'Salees' -> 'Sales'
        col, conf, _ = resolve_column_name("Salees", self.columns, cutoff=0.70)
        self.assertEqual(col, "Sales")
        self.assertEqual(conf, "MEDIUM")

    # 14. Ambiguous Column Rejected
    def test_14_ambiguous_column_rejected(self):
        """Rejects match when multiple candidates have near-identical similarity scores."""
        colliding_cols = ["Item_Sales", "Total_Sales"]
        # 'Sales' is equally close to Item_Sales and Total_Sales
        col, conf, err = resolve_column_name("Sales", colliding_cols, cutoff=0.50, ambiguity_delta=0.05)
        self.assertIsNone(col)
        self.assertIn("ambiguous", err.lower())

    # 15. Chunk-Mode Restrictions
    def test_15_chunk_mode_exact_and_restricted(self):
        """Chunk mode allows exact row count and missing summaries, but blocks resident operations."""
        intent_count = parse_nl_query("How many rows are there?", self.columns)
        res_count = execute_analytical_query(intent_count, df=None, profile=self.chunk_profile)
        self.assertEqual(res_count.status, "SUCCESS")
        self.assertIn("50,000 total rows", res_count.headline_answer)

        intent_mean = parse_nl_query("What is the average Sales?", self.columns)
        res_mean = execute_analytical_query(intent_mean, df=None, profile=self.chunk_profile)
        self.assertEqual(res_mean.status, "REJECTED")
        self.assertIn("chunk-based", res_mean.headline_answer.lower())

    # 16. Empty Dataset Handling
    def test_16_empty_dataset_graceful_handling(self):
        """Empty 0-row DataFrame is handled defensively without exceptions."""
        empty_df = pd.DataFrame(columns=self.columns)
        intent = parse_nl_query("What is the average Sales?", self.columns)
        result = execute_analytical_query(intent, empty_df)
        self.assertEqual(result.status, "REJECTED")
        self.assertIn("zero rows", result.headline_answer.lower())

    # 17. Unsupported Question Rejection
    def test_17_unsupported_question_rejection(self):
        """Unsupported questions are rejected gracefully without hallucinations."""
        intent = parse_nl_query("What will our revenue be in 2030?", self.columns)
        self.assertEqual(intent.intent_id, "UNKNOWN")
        result = execute_analytical_query(intent, self.df)
        self.assertEqual(result.status, "REJECTED")
        self.assertIn("could not", result.headline_answer.lower())

    # 18. Regression Import Test for Phases 0 through 5
    def test_18_regression_phases_0_to_5(self):
        """Ensures that all modules from Phases 1, 2, 3, 4, and 5 remain importable and functional."""
        import modules.dataset_loader as dl
        import modules.preprocessor as pp
        import modules.eda as eda
        import modules.visualizer as viz
        import modules.ai_analyst as analyst

        self.assertTrue(hasattr(dl, "load_dataset"))
        self.assertTrue(hasattr(dl, "load_large_dataset_in_chunks"))
        self.assertTrue(hasattr(pp, "preprocess_dataset"))
        self.assertTrue(hasattr(eda, "calculate_descriptive_statistics"))
        self.assertTrue(hasattr(viz, "create_histogram"))
        self.assertTrue(hasattr(analyst, "generate_ai_analyst_report"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
