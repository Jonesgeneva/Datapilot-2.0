"""
tests/test_phase5.py
DataPilot 2.0 — Phase 5 Unit Tests: AI Data Analyst Agent

Test inventory (14 tests):
    01 test_health_assessment_clean_dataset: High health score on complete clean data
    02 test_health_assessment_missing_penalty: Deducts score appropriately on missing data
    03 test_health_assessment_chunk_based_mode: Correctly notes chunked processing without failure
    04 test_health_assessment_empty_inputs: Handles empty profile & summary gracefully
    05 test_distribution_insights_skewness: Accurately identifies right/left skewed features
    06 test_distribution_insights_outliers: Correctly highlights IQR outlier concentrations
    07 test_correlation_insights_strong_pairs: Notes strongest pair and calculates metrics
    08 test_correlation_insights_associative_language: Enforces non-causal language in findings
    09 test_correlation_insights_empty_pairs: Handles zero correlation gracefully
    10 test_data_quality_risks_constant_and_missing: Flags constant columns and severe missingness
    11 test_analytical_hypotheses_generation: Generates meaningful, structured hypotheses
    12 test_consolidated_report_markdown_generation: Compiles full valid markdown report
    13 test_deterministic_output: Verifies identical inputs produce identical analyst reports
    14 test_regression_imports: Ensures Phase 1, Phase 2, Phase 3, and Phase 4 modules remain intact
"""

import sys
import os
import unittest
import pandas as pd
import numpy as np

# Ensure project root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from modules.ai_analyst import (
    generate_dataset_health_assessment,
    analyze_distribution_insights,
    analyze_correlation_insights,
    analyze_data_quality_risks,
    suggest_analytical_hypotheses,
    generate_ai_analyst_report,
)


class TestPhase5AIAnalyst(unittest.TestCase):

    def setUp(self):
        # Mock Clean Dataset Profile
        self.clean_profile = {
            "name": "clean_data.csv",
            "row_count": 500,
            "col_count": 5,
            "processing_mode": "In-Memory",
            "duplicate_count": 0,
            "missing_table": pd.DataFrame({
                "Column": ["a", "b", "c", "d", "e"],
                "Missing Count": [0, 0, 0, 0, 0],
            }),
        }

        # Mock Clean EDA Summary
        self.clean_eda_summary = {
            "dataset_shape": (500, 5),
            "overall_missing_pct": 0.0,
            "constant_count": 0,
        }

        # Mock Numerical Stats with deliberate skewness
        self.desc_stats = {
            "summary_df": pd.DataFrame({
                "Mean": [50.0, 120.0],
                "Median": [45.0, 80.0],
                "Skewness": [0.2, 2.5],  # feature 'y' has high skew
            }, index=["x", "y"]),
        }

        # Mock Outlier Analysis
        self.num_analysis = {
            "outlier_df": pd.DataFrame({
                "Outlier Count": [2, 35],
                "Outlier %": [0.4, 7.0],  # feature 'y' exceeds 5% threshold
                "Lower Fence": [10.0, 20.0],
                "Upper Fence": [90.0, 150.0],
            }, index=["x", "y"]),
        }

        # Mock Correlation Pairs
        self.strong_correlations = [
            {
                "column_a": "x",
                "column_b": "y",
                "correlation": 0.88,
                "strength": "Very Strong",
            }
        ]

    def test_01_health_assessment_clean_dataset(self):
        """Clean dataset achieves an Excellent health score (>= 85)."""
        res = generate_dataset_health_assessment(self.clean_profile, eda_summary=self.clean_eda_summary)
        self.assertGreaterEqual(res["health_score"], 85)
        self.assertEqual(res["health_tier"], "Excellent")
        self.assertEqual(res["completeness_pct"], 100.0)

    def test_02_health_assessment_missing_penalty(self):
        """Heavy missing data incurs score penalty."""
        dirty_eda = {
            "dataset_shape": (500, 5),
            "overall_missing_pct": 25.0,
            "constant_count": 1,
        }
        res = generate_dataset_health_assessment(eda_summary=dirty_eda)
        self.assertLess(res["health_score"], 70)
        self.assertIn("incompleteness", "".join(res["narrative"]).lower())

    def test_03_health_assessment_chunk_based_mode(self):
        """Chunk-based processing mode is transparently documented in the narrative."""
        chunk_profile = {
            "name": "huge_data.csv",
            "row_count": 500000,
            "col_count": 20,
            "processing_mode": "Chunk-Based",
        }
        res = generate_dataset_health_assessment(profile=chunk_profile)
        narrative_str = " ".join(res["narrative"])
        self.assertIn("chunk", narrative_str.lower())

    def test_04_health_assessment_empty_inputs(self):
        """Empty or None inputs return graceful fallback without raising unhandled errors."""
        res = generate_dataset_health_assessment(None, None, None)
        self.assertEqual(res["health_tier"], "Insufficient Data")
        self.assertEqual(res["health_score"], 0)

    def test_05_distribution_insights_skewness(self):
        """Accurately identifies right-skewed features."""
        res = analyze_distribution_insights(self.desc_stats, None)
        self.assertEqual(len(res["skewed_features"]), 1)
        self.assertEqual(res["skewed_features"][0]["column"], "y")
        self.assertIn("asymmetric", res["findings"][0].lower())

    def test_06_distribution_insights_outliers(self):
        """Accurately identifies features with elevated outlier ratios."""
        res = analyze_distribution_insights(None, self.num_analysis)
        self.assertEqual(len(res["outlier_features"]), 1)
        self.assertEqual(res["outlier_features"][0]["column"], "y")
        combined_findings = " ".join(res["findings"]).lower()
        self.assertIn("outlier", combined_findings)

    def test_07_correlation_insights_strong_pairs(self):
        """Calculates strongest pair and multicollinearity assessment."""
        res = analyze_correlation_insights(self.strong_correlations)
        self.assertEqual(res["pairs_count"], 1)
        self.assertIsNotNone(res["strongest_pair"])
        self.assertEqual(res["strongest_pair"]["column_a"], "x")

    def test_08_correlation_insights_associative_language(self):
        """Verifies strictly non-causal language is used in correlation findings."""
        res = analyze_correlation_insights(self.strong_correlations)
        combined_text = " ".join(res["findings"]).lower()
        self.assertIn("does not imply causation", combined_text)
        self.assertNotIn("causes", combined_text)
        self.assertNotIn("leads to", combined_text)

    def test_09_correlation_insights_empty_pairs(self):
        """Handles absence of strong correlations gracefully."""
        res = analyze_correlation_insights([])
        self.assertEqual(res["pairs_count"], 0)
        self.assertIn("low linear collinearity", res["findings"][0])

    def test_10_data_quality_risks_constant_and_missing(self):
        """Identifies constant features and high missing percentages."""
        missing_patterns = {
            "missing_df": pd.DataFrame({
                "Missing %": [95.0, 5.0],
            }, index=["bad_col", "good_col"]),
        }
        col_types = {
            "constant": ["zero_variance_col"],
            "high_cardinality": [],
        }
        res = analyze_data_quality_risks(missing_patterns=missing_patterns, col_types=col_types)
        self.assertIn(res["risk_level"], ["Moderate", "Elevated"])
        issues_str = " ".join(res["flagged_issues"])
        self.assertIn("bad_col", issues_str)
        self.assertIn("zero_variance_col", issues_str)

    def test_11_analytical_hypotheses_generation(self):
        """Generates evidence-backed hypotheses from correlations and skewness."""
        col_types = {
            "categorical": ["category"],
            "numerical": ["x", "y"],
        }
        hypotheses = suggest_analytical_hypotheses(
            col_types=col_types,
            strong_correlations=self.strong_correlations,
            desc_stats=self.desc_stats,
        )
        self.assertGreaterEqual(len(hypotheses), 2)
        # Check that hypotheses have required keys
        for h in hypotheses:
            self.assertIn("hypothesis", h)
            self.assertIn("rationale", h)
            self.assertIn("suggested_analysis", h)

    def test_12_consolidated_report_markdown_generation(self):
        """Master report generator produces comprehensive markdown."""
        eda_results = {
            "desc_stats": self.desc_stats,
            "num_analysis": self.num_analysis,
            "strong_correlations": self.strong_correlations,
            "col_types": {"categorical": ["c"], "numerical": ["x", "y"], "constant": [], "high_cardinality": []},
            "summary": self.clean_eda_summary,
        }
        report = generate_ai_analyst_report(
            profile=self.clean_profile,
            prep_summary={"duplicates_removed": 0},
            eda_results=eda_results,
        )
        self.assertIn("markdown_report", report)
        md = report["markdown_report"]
        self.assertIn("# DataPilot 2.0 — AI Data Analyst Executive Report", md)
        self.assertIn("Health Score", md)
        self.assertIn("Hypothesis", md)

    def test_13_deterministic_output(self):
        """Identical inputs produce identical outputs (zero hallucination or stochasticity)."""
        eda_results = {
            "desc_stats": self.desc_stats,
            "num_analysis": self.num_analysis,
            "strong_correlations": self.strong_correlations,
            "summary": self.clean_eda_summary,
        }
        r1 = generate_ai_analyst_report(self.clean_profile, None, eda_results)
        r2 = generate_ai_analyst_report(self.clean_profile, None, eda_results)
        self.assertEqual(r1["markdown_report"], r2["markdown_report"])
        self.assertEqual(r1["health"]["health_score"], r2["health"]["health_score"])

    def test_14_regression_imports(self):
        """Verifies Phase 1, 2, 3, and 4 modules remain unbroken and importable."""
        import modules.dataset_loader as dl
        import modules.preprocessor as pp
        import modules.eda as eda
        import modules.visualizer as viz

        self.assertTrue(hasattr(dl, "load_dataset"))
        self.assertTrue(hasattr(pp, "preprocess_dataset"))
        self.assertTrue(hasattr(eda, "calculate_descriptive_statistics"))
        self.assertTrue(hasattr(viz, "create_histogram"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
