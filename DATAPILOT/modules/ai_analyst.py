"""
DataPilot 2.0 — modules/ai_analyst.py
Phase 5: AI Data Analyst Agent

Offline, rule-based statistical expert system.
Synthesizes dataset profiles, preprocessing summaries, and Phase 3 EDA metrics
into rigorous, evidence-based analytical findings without hallucinations.

Core Design Principles:
1. Strict Associative Language: Correlation is never framed as causation.
2. Evidence-Based Reasoning: Every insight is backed by exact computed metrics.
3. Memory Safety: Gracefully handles chunk-based profile summaries without
   materializing full DataFrames.
4. Robust Fallbacks: Defensively handles empty inputs, missing keys, and uncomputed EDA.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
import numpy as np

from utils.config import (
    DEFAULT_SKEW_THRESHOLD,
    DEFAULT_OUTLIER_PCT_THRESHOLD,
    DEFAULT_HIGH_MISSING_PCT_THRESHOLD,
    DEFAULT_MAX_HYPOTHESES_COUNT,
)


def _safe_float(val: Any, default: float = 0.0) -> float:
    """Safely convert value to float, handling None, NaN, and conversion errors."""
    if val is None:
        return default
    try:
        f = float(val)
        return default if math.isnan(f) else f
    except (ValueError, TypeError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    """Safely convert value to int, handling None, NaN, and conversion errors."""
    if val is None:
        return default
    try:
        return int(val)
    except (ValueError, TypeError):
        return default


# ---------------------------------------------------------------------------
# 1. Dataset Health & Overview Assessment
# ---------------------------------------------------------------------------
def generate_dataset_health_assessment(
    profile: Optional[Dict[str, Any]] = None,
    prep_summary: Optional[Dict[str, Any]] = None,
    eda_summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate overall dataset structural health, completeness, and cleanliness.

    Returns a structured dictionary with:
        "health_score": int (0 to 100)
        "health_tier": str ("Excellent", "Good", "Moderate", "Action Required")
        "completeness_pct": float
        "key_metrics": dict
        "narrative": list[str]
    """
    if not profile and not eda_summary:
        return {
            "health_score": 0,
            "health_tier": "Insufficient Data",
            "completeness_pct": 0.0,
            "key_metrics": {},
            "narrative": ["No profile or EDA information is available to assess dataset health."],
        }

    narrative: List[str] = []
    penalty = 0

    # Extract dimensions
    rows = 0
    cols = 0
    if profile:
        rows = _safe_int(profile.get("row_count"))
        cols = _safe_int(profile.get("col_count"))
    elif eda_summary and "dataset_shape" in eda_summary:
        rows, cols = eda_summary["dataset_shape"]

    # Extract missing percentage
    overall_missing_pct = 0.0
    if eda_summary and "overall_missing_pct" in eda_summary:
        overall_missing_pct = _safe_float(eda_summary["overall_missing_pct"])
    elif profile and "missing_table" in profile:
        mt = profile["missing_table"]
        if isinstance(mt, pd.DataFrame) and "Missing Count" in mt.columns and rows > 0 and cols > 0:
            total_missing = mt["Missing Count"].sum()
            overall_missing_pct = round((total_missing / (rows * cols)) * 100, 2)

    completeness_pct = round(max(0.0, 100.0 - overall_missing_pct), 2)

    # Missing penalty
    if overall_missing_pct > 20.0:
        penalty += 30
        narrative.append(f"Significant data incompleteness detected: {overall_missing_pct:.1f}% of total cells are missing.")
    elif overall_missing_pct > 5.0:
        penalty += 15
        narrative.append(f"Moderate missing values detected: {overall_missing_pct:.1f}% of total cells are missing.")
    elif overall_missing_pct > 0.0:
        penalty += 5
        narrative.append(f"Minor missing values detected: {overall_missing_pct:.1f}% of total cells are missing.")
    else:
        narrative.append("Complete dataset: zero missing cells detected across all attributes.")

    # Duplicate rows penalty
    dup_count = 0
    if prep_summary and "duplicates_removed" in prep_summary:
        dup_count = _safe_int(prep_summary["duplicates_removed"])
        if dup_count > 0:
            narrative.append(f"Automated preprocessing successfully resolved {dup_count:,} duplicate records.")
    elif profile and profile.get("duplicate_count") is not None:
        dup_count = _safe_int(profile.get("duplicate_count"))
        if dup_count > 0:
            penalty += 15
            narrative.append(f"Uncleaned duplicates: {dup_count:,} duplicate rows identified.")

    # Constant columns check
    constant_cols = []
    if eda_summary and "constant_count" in eda_summary:
        const_count = _safe_int(eda_summary["constant_count"])
        if const_count > 0:
            penalty += 10
            narrative.append(f"{const_count} constant (zero-variance) attribute(s) present, which provide no predictive or analytical variance.")

    # Mode note
    mode_str = profile.get("processing_mode", "In-Memory") if profile else "In-Memory"
    if mode_str == "Chunk-Based":
        narrative.append("Processed under Memory-Aware Chunk-Streaming mode to protect host memory capacity.")

    health_score = max(0, min(100, 100 - penalty))
    if health_score >= 85:
        tier = "Excellent"
    elif health_score >= 70:
        tier = "Good"
    elif health_score >= 50:
        tier = "Moderate"
    else:
        tier = "Action Required"

    narrative.insert(0, f"Dataset comprises {rows:,} observation(s) across {cols} feature(s) with an overall health rating of {health_score}/100 ({tier}).")

    return {
        "health_score": health_score,
        "health_tier": tier,
        "completeness_pct": completeness_pct,
        "key_metrics": {
            "total_rows": rows,
            "total_columns": cols,
            "missing_pct": overall_missing_pct,
            "duplicates": dup_count,
            "processing_mode": mode_str,
        },
        "narrative": narrative,
    }


# ---------------------------------------------------------------------------
# 2. Distributional & Outlier Anomalies Analysis
# ---------------------------------------------------------------------------
def analyze_distribution_insights(
    desc_stats: Optional[Dict[str, Any]] = None,
    num_analysis: Optional[Dict[str, Any]] = None,
    skew_threshold: float = DEFAULT_SKEW_THRESHOLD,
    outlier_threshold: float = DEFAULT_OUTLIER_PCT_THRESHOLD,
) -> Dict[str, Any]:
    """Inspect numerical distributions, identifying skewness, tail asymmetry, and IQR outliers.

    Returns:
        "skewed_features": list of dicts
        "outlier_features": list of dicts
        "findings": list[str]
    """
    if not desc_stats and not num_analysis:
        return {
            "skewed_features": [],
            "outlier_features": [],
            "findings": ["No numerical descriptive statistics or outlier analysis available to assess distributions."],
        }

    findings: List[str] = []
    skewed_features: List[Dict[str, Any]] = []
    outlier_features: List[Dict[str, Any]] = []

    # Inspect Skewness from desc_stats
    summary_df = desc_stats.get("summary_df") if desc_stats else None
    if isinstance(summary_df, pd.DataFrame) and not summary_df.empty:
        for col_name, row in summary_df.iterrows():
            skew_val = _safe_float(row.get("Skewness"), default=float("nan"))
            if not math.isnan(skew_val) and abs(skew_val) >= skew_threshold:
                direction = "right-skewed (positive tail)" if skew_val > 0 else "left-skewed (negative tail)"
                skewed_features.append({
                    "column": str(col_name),
                    "skewness": round(skew_val, 2),
                    "direction": direction,
                    "mean": _safe_float(row.get("Mean")),
                    "median": _safe_float(row.get("Median")),
                })

    if skewed_features:
        skew_names = [f"'{f['column']}' (skew={f['skewness']})" for f in skewed_features]
        findings.append(
            f"Asymmetric distributions observed in {len(skewed_features)} feature(s): {', '.join(skew_names)}. "
            "For these attributes, the median serves as a more reliable measure of central tendency than the mean. "
            "Consider power/log transformations if applying linear algorithms."
        )
    else:
        findings.append("Evaluated numerical features exhibit balanced symmetry with low-to-moderate skewness (|skew| < 1.0).")

    # Inspect Outliers from num_analysis
    outlier_df = num_analysis.get("outlier_df") if num_analysis else None
    if isinstance(outlier_df, pd.DataFrame) and not outlier_df.empty:
        for col_name, row in outlier_df.iterrows():
            outlier_pct = _safe_float(row.get("Outlier %"), default=0.0)
            outlier_cnt = _safe_int(row.get("Outlier Count"), default=0)
            if outlier_cnt > 0 and outlier_pct >= outlier_threshold:
                outlier_features.append({
                    "column": str(col_name),
                    "outlier_count": outlier_cnt,
                    "outlier_pct": outlier_pct,
                    "lower_fence": _safe_float(row.get("Lower Fence")),
                    "upper_fence": _safe_float(row.get("Upper Fence")),
                })

    if outlier_features:
        out_desc = [f"'{f['column']}' ({f['outlier_count']:,} points, {f['outlier_pct']}%)" for f in outlier_features]
        findings.append(
            f"Elevated outlier concentrations (>= {outlier_threshold}% outside 1.5×IQR fences) detected in {len(outlier_features)} feature(s): {', '.join(out_desc)}. "
            "Note: These points represent statistical extremes within the observed sample and should be verified with domain context before trimming."
        )
    else:
        findings.append("No numerical features show heavy outlier concentrations exceeding the 5.0% IQR threshold.")

    return {
        "skewed_features": skewed_features,
        "outlier_features": outlier_features,
        "findings": findings,
    }


# ---------------------------------------------------------------------------
# 3. Correlation & Associative Relationships Analysis
# ---------------------------------------------------------------------------
def analyze_correlation_insights(
    strong_correlations: Optional[List[Dict[str, Any]]] = None,
    corr_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Inspect pairwise associations, strictly enforcing associative (non-causal) interpretation.

    Returns:
        "pairs_count": int
        "strongest_pair": Optional[dict]
        "multicollinearity_risk": bool
        "findings": list[str]
    """
    pairs = strong_correlations if isinstance(strong_correlations, list) else []

    if not pairs:
        msg = (
            "No strong pairwise correlations (|r| >= threshold) were detected among numerical attributes. "
            "This suggests numerical features exhibit low linear collinearity, providing relatively independent dimensional information."
        )
        if corr_result and corr_result.get("message"):
            msg += f" Note: {corr_result['message']}"
        return {
            "pairs_count": 0,
            "strongest_pair": None,
            "multicollinearity_risk": False,
            "findings": [msg],
        }

    findings: List[str] = []
    pairs_sorted = sorted(pairs, key=lambda x: abs(_safe_float(x.get("correlation"))), reverse=True)
    strongest = pairs_sorted[0]

    findings.append(
        f"Identified {len(pairs)} strongly correlated feature pair(s) (|r| >= 0.70). "
        f"The most pronounced association occurs between '{strongest['column_a']}' and '{strongest['column_b']}' "
        f"with a correlation coefficient of r = {strongest['correlation']:.3f} ({strongest.get('strength', 'Strong')})."
    )

    # Strictly associative disclaimer and multicollinearity assessment
    multicollinearity = len(pairs) >= 2 or any(abs(_safe_float(p.get("correlation"))) >= 0.85 for p in pairs)
    if multicollinearity:
        findings.append(
            "Multicollinearity Advisory: Several strongly associated feature pairs were detected. "
            "When training regression or generalized linear models, highly collinear predictors can inflate coefficient variance. "
            "Consider feature selection or dimensionality reduction."
        )

    findings.append(
        "Important Principle: Statistical correlation measures simultaneous mathematical co-variation. "
        "Correlation does not imply causation; no causal claims should be inferred from these correlations without experimental or domain validation."
    )

    return {
        "pairs_count": len(pairs),
        "strongest_pair": strongest,
        "multicollinearity_risk": multicollinearity,
        "findings": findings,
    }


# ---------------------------------------------------------------------------
# 4. Data Quality & Modeling Risks Analysis
# ---------------------------------------------------------------------------
def analyze_data_quality_risks(
    profile: Optional[Dict[str, Any]] = None,
    prep_summary: Optional[Dict[str, Any]] = None,
    missing_patterns: Optional[Dict[str, Any]] = None,
    col_types: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, Any]:
    """Examine risks such as constant attributes, high-missingness columns, and high-cardinality strings.

    Returns:
        "risk_level": str ("Low", "Moderate", "Elevated")
        "flagged_issues": list[str]
        "recommendations": list[str]
    """
    issues: List[str] = []
    recommendations: List[str] = []

    # Check for fully missing or high missing columns
    if missing_patterns and isinstance(missing_patterns.get("missing_df"), pd.DataFrame):
        mdf = missing_patterns["missing_df"]
        for col_name, row in mdf.iterrows():
            m_pct = _safe_float(row.get("Missing %"))
            if m_pct >= 90.0:
                issues.append(f"Column '{col_name}' has critical missingness ({m_pct:.1f}% null).")
                recommendations.append(f"Drop '{col_name}' as it contains insufficient observed data for inference.")
            elif m_pct >= DEFAULT_HIGH_MISSING_PCT_THRESHOLD:
                issues.append(f"Column '{col_name}' contains substantial missing values ({m_pct:.1f}% null).")
                recommendations.append(f"Evaluate whether missingness in '{col_name}' is Missing at Random (MAR) before relying on simple imputation.")

    # Check for constant columns
    if col_types and "constant" in col_types:
        consts = col_types["constant"]
        if consts:
            issues.append(f"{len(consts)} constant feature(s) identified: {', '.join(consts)}.")
            recommendations.append(f"Remove constant attributes ({', '.join(consts)}) because zero variance offers zero explanatory power.")

    # Check for high cardinality text columns
    if col_types and "high_cardinality" in col_types:
        hc = col_types["high_cardinality"]
        if hc:
            issues.append(f"{len(hc)} high-cardinality text/ID attribute(s) detected: {', '.join(hc)}.")
            recommendations.append(f"Avoid naive one-hot encoding on high-cardinality columns ({', '.join(hc)}) to prevent dimensional explosion.")

    if not issues:
        issues.append("No critical data-quality anomalies or schema structural defects detected.")
        recommendations.append("Dataset structure is clean and well-conditioned for downstream visualization and predictive modeling.")
        risk_level = "Low"
    elif len(issues) >= 3:
        risk_level = "Elevated"
    else:
        risk_level = "Moderate"

    return {
        "risk_level": risk_level,
        "flagged_issues": issues,
        "recommendations": recommendations,
    }


# ---------------------------------------------------------------------------
# 5. Actionable Analytical Hypotheses & Inquiry Questions
# ---------------------------------------------------------------------------
def suggest_analytical_hypotheses(
    col_types: Optional[Dict[str, List[str]]] = None,
    strong_correlations: Optional[List[Dict[str, Any]]] = None,
    desc_stats: Optional[Dict[str, Any]] = None,
    max_count: int = DEFAULT_MAX_HYPOTHESES_COUNT,
) -> List[Dict[str, str]]:
    """Synthesize evidence-based inquiry questions and analytical hypotheses tailored to the features.

    Returns:
        list of dicts with keys: "hypothesis", "rationale", "suggested_analysis"
    """
    hypotheses: List[Dict[str, str]] = []

    # 1. Hypothesis from strong correlation
    if strong_correlations and len(strong_correlations) > 0:
        top_corr = strong_correlations[0]
        c1, c2, r = top_corr["column_a"], top_corr["column_b"], top_corr["correlation"]
        hypotheses.append({
            "hypothesis": f"Significant linear co-movement exists between '{c1}' and '{c2}'.",
            "rationale": f"Observed sample correlation coefficient is r = {r:.3f}.",
            "suggested_analysis": f"Execute regression analysis between '{c1}' and '{c2}', testing for non-linear residual patterns.",
        })

    # 2. Hypothesis from categorical distribution
    cat_cols = col_types.get("categorical", []) if col_types else []
    num_cols = col_types.get("numerical", []) if col_types else []

    if cat_cols and num_cols:
        cat_feature = cat_cols[0]
        num_feature = num_cols[0]
        hypotheses.append({
            "hypothesis": f"Subgroup differences exist in '{num_feature}' across segments of '{cat_feature}'.",
            "rationale": f"Categorical groupings in '{cat_feature}' may exhibit distinct location or scale shifts in '{num_feature}'.",
            "suggested_analysis": f"Perform a grouped ANOVA or Kruskal-Wallis test across '{cat_feature}' categories for '{num_feature}'.",
        })

    # 3. Hypothesis from skewed distribution
    summary_df = desc_stats.get("summary_df") if desc_stats else None
    if isinstance(summary_df, pd.DataFrame) and not summary_df.empty:
        for col_name, row in summary_df.iterrows():
            skew_val = _safe_float(row.get("Skewness"), default=0.0)
            if abs(skew_val) >= DEFAULT_SKEW_THRESHOLD:
                hypotheses.append({
                    "hypothesis": f"Extreme values in '{col_name}' exert disproportionate influence on global summaries.",
                    "rationale": f"Skewness of {skew_val:.2f} indicates asymmetric concentration in the tail.",
                    "suggested_analysis": f"Evaluate model performance comparing raw '{col_name}' against logarithmic log1p transformation.",
                })
                break

    # 4. General baseline hypothesis
    if len(num_cols) >= 2 and len(hypotheses) < max_count:
        n1, n2 = num_cols[0], num_cols[1]
        hypotheses.append({
            "hypothesis": f"Multivariate interactions between '{n1}' and other features provide predictive utility.",
            "rationale": "Continuous feature combinations often capture latent dynamics not visible in univariate analysis.",
            "suggested_analysis": "Train a baseline Random Forest or Gradient Boosting model to evaluate feature importances.",
        })

    return hypotheses[:max_count]


# ---------------------------------------------------------------------------
# 6. Consolidated Master Analyst Report Generator
# ---------------------------------------------------------------------------
def generate_ai_analyst_report(
    profile: Optional[Dict[str, Any]] = None,
    prep_summary: Optional[Dict[str, Any]] = None,
    eda_results: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compile a complete, evidence-based analyst report synthesizing all upstream findings.

    Returns:
        Structured dictionary containing health assessment, distribution insights,
        correlation findings, quality risks, hypotheses, and an exportable Markdown report.
    """
    col_types = eda_results.get("col_types") if eda_results else None
    desc_stats = eda_results.get("desc_stats") if eda_results else None
    num_analysis = eda_results.get("num_analysis") if eda_results else None
    corr_result = eda_results.get("corr_result") if eda_results else None
    strong_correlations = eda_results.get("strong_correlations") if eda_results else None
    missing_patterns = eda_results.get("missing_patterns") if eda_results else None
    eda_summary = eda_results.get("summary") if eda_results else None

    # Compute individual analyst dimensions
    health = generate_dataset_health_assessment(profile, prep_summary, eda_summary)
    dist = analyze_distribution_insights(desc_stats, num_analysis)
    corr = analyze_correlation_insights(strong_correlations, corr_result)
    risks = analyze_data_quality_risks(profile, prep_summary, missing_patterns, col_types)
    hypotheses = suggest_analytical_hypotheses(col_types, strong_correlations, desc_stats)

    # Build clean Markdown document
    dataset_name = profile.get("name", "Active Dataset") if profile else "Active Dataset"
    md_lines: List[str] = [
        f"# DataPilot 2.0 — AI Data Analyst Executive Report",
        f"**Target Dataset:** `{dataset_name}`  ",
        f"**Health Score:** {health['health_score']}/100 ({health['health_tier']}) | **Completeness:** {health['completeness_pct']}%  \n",
        "---",
        "## 1. Executive Health & Structural Assessment",
    ]
    for p in health["narrative"]:
        md_lines.append(f"- {p}")

    md_lines.extend([
        "",
        "## 2. Distributional Characteristics & Statistical Anomalies",
    ])
    for p in dist["findings"]:
        md_lines.append(f"- {p}")

    md_lines.extend([
        "",
        "## 3. Associative Patterns & Correlation Insights",
    ])
    for p in corr["findings"]:
        md_lines.append(f"- {p}")

    md_lines.extend([
        "",
        "## 4. Data Quality Observations & Risk Mitigations",
        f"**Overall Risk Tier:** {risks['risk_level']}\n",
        "**Identified Issues:**",
    ])
    for issue in risks["flagged_issues"]:
        md_lines.append(f"- {issue}")

    md_lines.append("\n**Recommended Mitigations:**")
    for rec in risks["recommendations"]:
        md_lines.append(f"- {rec}")

    md_lines.extend([
        "",
        "## 5. Suggested Analytical Inquiries & Hypotheses",
    ])
    for idx, hyp in enumerate(hypotheses, 1):
        md_lines.append(f"### Hypothesis {idx}: {hyp['hypothesis']}")
        md_lines.append(f"- **Rationale:** {hyp['rationale']}")
        md_lines.append(f"- **Recommended Verification:** {hyp['suggested_analysis']}\n")

    md_lines.extend([
        "---",
        "*Report synthesized deterministically by DataPilot 2.0 AI Data Analyst Expert System.*  ",
        "*Principle: Observational statistical metrics do not substantiate causal mechanisms.*"
    ])

    markdown_report = "\n".join(md_lines)

    return {
        "dataset_name": dataset_name,
        "health": health,
        "distributions": dist,
        "correlations": corr,
        "risks": risks,
        "hypotheses": hypotheses,
        "markdown_report": markdown_report,
    }
