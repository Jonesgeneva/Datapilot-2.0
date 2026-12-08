"""
tests/test_phase4.py
DataPilot 2.0 — Phase 4 Unit Tests: Interactive Data Visualization

Test inventory (14 tests):
    01 test_histogram_valid: Generates histogram for numerical column
    02 test_histogram_non_numeric: Rejects non-numeric column gracefully
    03 test_histogram_constant_column: Handles constant column without error (disables KDE)
    04 test_box_plot_valid: Generates single box plot
    05 test_box_plot_grouped: Generates grouped box plot with categorical grouping
    06 test_bar_chart_valid: Generates horizontal bar chart for categorical feature
    07 test_bar_chart_category_limit: Truncates and notes high-cardinality bar charts
    08 test_scatter_plot_valid: Generates scatter plot between two numerical columns
    09 test_scatter_plot_non_numeric_rejection: Rejects non-numeric columns for scatter plot
    10 test_correlation_heatmap_valid: Generates correlation heatmap for numerical columns
    11 test_correlation_heatmap_insufficient_cols: Rejects when fewer than 2 numerical columns exist
    12 test_missing_values_chart: Renders missing value frequency chart
    13 test_empty_dataframe_handling: All visualization functions handle empty DataFrame gracefully
    14 test_source_dataframe_unmutated: Ensures visualization routines never mutate the input DataFrame
    15 test_regression_imports: Ensures Phase 1, Phase 2, and Phase 3 modules remain importable
"""

import sys
import os
import unittest
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Ensure project root is on the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from modules.visualizer import (
    create_histogram,
    create_box_plot,
    create_bar_chart,
    create_scatter_plot,
    create_correlation_heatmap,
    create_feature_comparison_plot,
    create_missing_values_chart,
)


def _make_test_df() -> pd.DataFrame:
    """Create a reproducible test dataset."""
    np.random.seed(42)
    n = 60
    return pd.DataFrame({
        "age": np.random.randint(20, 65, size=n).astype(float),
        "salary": np.random.normal(55_000, 12_000, size=n),
        "score": np.random.uniform(50, 100, size=n),
        "department": np.random.choice(["Sales", "Engineering", "HR", "Marketing"], size=n),
        "constant_col": [10.0] * n,
    })


class TestPhase4Visualizer(unittest.TestCase):

    def setUp(self):
        self.df = _make_test_df()

    def tearDown(self):
        plt.close("all")  # Prevent figure accumulation in memory during tests

    def test_01_histogram_valid(self):
        """Generates a valid Matplotlib figure for numerical histogram."""
        fig, note = create_histogram(self.df, "salary", bins=15, kde=True)
        self.assertIsNotNone(fig)
        self.assertIsInstance(fig, plt.Figure)
        self.assertIn("salary", note)

    def test_02_histogram_non_numeric(self):
        """Rejects categorical column for histogram with an advisory message."""
        fig, msg = create_histogram(self.df, "department")
        self.assertIsNone(fig)
        self.assertIn("not numerical", msg)

    def test_03_histogram_constant_column(self):
        """Constant column is handled safely without KDE crashing."""
        fig, note = create_histogram(self.df, "constant_col", kde=True)
        self.assertIsNotNone(fig)
        self.assertIn("constant", note.lower())

    def test_04_box_plot_valid(self):
        """Generates valid box plot figure."""
        fig, note = create_box_plot(self.df, "score")
        self.assertIsNotNone(fig)
        self.assertIsInstance(fig, plt.Figure)
        self.assertIn("Whiskers", note)

    def test_05_box_plot_grouped(self):
        """Generates valid grouped box plot."""
        fig, note = create_box_plot(self.df, "salary", group_by="department")
        self.assertIsNotNone(fig)
        self.assertIn("department", note)

    def test_06_bar_chart_valid(self):
        """Generates categorical frequency bar chart."""
        fig, note = create_bar_chart(self.df, "department")
        self.assertIsNotNone(fig)
        self.assertIn("categories", note)

    def test_07_bar_chart_category_limit(self):
        """High-cardinality categorical column is truncated to max_categories."""
        high_card_df = pd.DataFrame({"id": [f"Cat_{i}" for i in range(50)]})
        fig, note = create_bar_chart(high_card_df, "id", max_categories=10)
        self.assertIsNotNone(fig)
        self.assertIn("top 10", note)

    def test_08_scatter_plot_valid(self):
        """Generates scatter plot between two numerical columns."""
        fig, note = create_scatter_plot(self.df, "age", "salary", hue_col="department")
        self.assertIsNotNone(fig)
        self.assertIn("Pearson correlation", note)

    def test_09_scatter_plot_non_numeric_rejection(self):
        """Rejects non-numeric x or y column for scatter plot."""
        fig, msg = create_scatter_plot(self.df, "department", "salary")
        self.assertIsNone(fig)
        self.assertIn("numerical axes", msg)

    def test_10_correlation_heatmap_valid(self):
        """Generates correlation heatmap figure across numerical columns."""
        fig, note = create_correlation_heatmap(self.df, method="pearson")
        self.assertIsNotNone(fig)
        self.assertIn("correlation", note.lower())

    def test_11_correlation_heatmap_insufficient_cols(self):
        """Rejects correlation heatmap when fewer than 2 usable numerical columns exist."""
        single_num_df = pd.DataFrame({"single": [1.0, 2.0, 3.0], "text": ["a", "b", "c"]})
        fig, msg = create_correlation_heatmap(single_num_df)
        self.assertIsNone(fig)
        self.assertIn("requires at least 2", msg)

    def test_12_missing_values_chart(self):
        """Generates missing value chart correctly for complete and incomplete data."""
        # 1. Complete dataset
        fig1, note1 = create_missing_values_chart(self.df)
        self.assertIsNotNone(fig1)
        self.assertIn("100% complete", note1)

        # 2. Dataset with deliberate missing values
        df_miss = self.df.copy()
        df_miss.loc[0:5, "salary"] = np.nan
        fig2, note2 = create_missing_values_chart(df_miss)
        self.assertIsNotNone(fig2)
        self.assertIn("missing values", note2.lower())

    def test_13_empty_dataframe_handling(self):
        """All visualizer routines handle empty DataFrames safely without crashing."""
        empty_df = pd.DataFrame()
        for func in (
            lambda: create_histogram(empty_df, "col"),
            lambda: create_box_plot(empty_df, "col"),
            lambda: create_bar_chart(empty_df, "col"),
            lambda: create_scatter_plot(empty_df, "c1", "c2"),
            lambda: create_correlation_heatmap(empty_df),
            lambda: create_feature_comparison_plot(empty_df, "c1", "c2"),
            lambda: create_missing_values_chart(empty_df),
        ):
            fig, msg = func()
            self.assertIsNone(fig)
            self.assertTrue(len(msg) > 0)

    def test_14_source_dataframe_unmutated(self):
        """Verifies source DataFrame is never modified by visualization functions."""
        orig_df = self.df.copy()
        create_histogram(self.df, "salary")
        create_box_plot(self.df, "salary", group_by="department")
        create_bar_chart(self.df, "department")
        create_scatter_plot(self.df, "age", "salary")
        create_correlation_heatmap(self.df)
        create_feature_comparison_plot(self.df, "age", "salary")
        create_missing_values_chart(self.df)

        pd.testing.assert_frame_equal(self.df, orig_df)

    def test_15_regression_imports(self):
        """Ensures modules from Phase 1, Phase 2, and Phase 3 remain importable and unbroken."""
        import modules.dataset_loader as dl
        import modules.preprocessor as pp
        import modules.eda as eda

        self.assertTrue(hasattr(dl, "load_dataset"))
        self.assertTrue(hasattr(pp, "preprocess_dataset"))
        self.assertTrue(hasattr(eda, "calculate_descriptive_statistics"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
