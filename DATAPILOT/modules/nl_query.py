"""
DataPilot 2.0 — modules/nl_query.py
Phase 6: Natural-Language Analytics Engine

Standard-library based offline natural-language query interface.
Translates plain-English inquiries into deterministic, safe analytical operations
executed against loaded datasets, profiles, or Phase 3 EDA structures.

Design Principles:
1. Zero Code Generation / No eval(): All operations are mapped to fixed, pre-compiled callables.
2. Offline / No External APIs: Uses Python standard-library re, difflib, and dataclasses.
3. Memory-Aware: Supports exact chunk-mode metadata and restricts resident DataFrame operations.
4. Robust Fallbacks: Explicitly reports unsupported, ambiguous, or invalid queries without guessing.
"""

from __future__ import annotations

import re
import difflib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd
import numpy as np

from utils.config import (
    NL_QUERY_MAX_HISTORY,
    NL_TOP_N_DEFAULT,
    NL_TOP_N_MAX,
    NL_FUZZY_MATCH_CUTOFF,
    NL_FUZZY_AMBIGUITY_DELTA,
)


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

@dataclass
class QueryIntent:
    """Structured representation of a parsed natural-language inquiry."""
    intent_id: str                              # e.g., "AGG_MEAN", "FILTER_COUNT", "TOP_N"
    target_column: Optional[str] = None         # Primary metric or ranking column
    entity_column: Optional[str] = None         # Display/entity label column (for TOP_N)
    filter_operator: Optional[str] = None       # "gt", "gte", "lt", "lte", "eq", "neq"
    filter_value: Optional[Any] = None          # Typed filter threshold/target
    top_n_count: int = NL_TOP_N_DEFAULT         # Number of records requested for TOP_N
    is_ascending: bool = False                  # True for bottom/lowest, False for top/highest
    confidence: str = "HIGH"                    # "HIGH", "MEDIUM", "LOW"
    raw_query: str = ""
    error_message: Optional[str] = None


@dataclass
class QueryResult:
    """Structured result returned by analytical execution."""
    status: str                                 # "SUCCESS", "REJECTED", "ADVISORY"
    intent_id: str
    headline_answer: str                        # Direct human-readable answer string
    detailed_data: Optional[Any] = None         # pd.DataFrame, pd.Series, or dict
    operation_performed: str = ""               # Technical description of calculation
    column_used: str = ""
    records_evaluated: int = 0                  # Count of non-null records inspected
    missing_excluded: int = 0                   # Null records excluded from computation
    advisory_notes: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Whitelists & Pre-compiled Operator Definitions
# ---------------------------------------------------------------------------

VALID_OPERATORS: Dict[str, str] = {
    "gt": ">",
    "gte": ">=",
    "lt": "<",
    "lte": "<=",
    "eq": "==",
    "neq": "!=",
}

# Explicit operator patterns: checked in priority order
# Symbol patterns do NOT use \b boundaries because symbols are non-word chars
OPERATOR_RULES: List[Tuple[str, str]] = [
    ("gte", r">="),
    ("lte", r"<="),
    ("neq", r"!="),
    ("eq",  r"=="),
    ("gt",  r">"),
    ("lt",  r"<"),
    ("gte", r"\b(greater than or equal to|at least|no less than)\b"),
    ("lte", r"\b(less than or equal to|at most|no more than)\b"),
    ("gt",  r"\b(greater than|more than|above|exceeding|higher than)\b"),
    ("lt",  r"\b(less than|fewer than|below|under|lower than)\b"),
    ("neq", r"\b(not equal to|is not|different from)\b"),
    ("eq",  r"\b(equal to|equals|exactly)\b"),
]


# ---------------------------------------------------------------------------
# Column Name Resolution
# ---------------------------------------------------------------------------

def resolve_column_name(
    token: str,
    available_columns: List[str],
    cutoff: float = NL_FUZZY_MATCH_CUTOFF,
    ambiguity_delta: float = NL_FUZZY_AMBIGUITY_DELTA,
) -> Tuple[Optional[str], str, Optional[str]]:
    """Resolve a candidate string token to an exact dataset column name.

    Resolution Strategy:
    1. Exact match (case-insensitive) -> HIGH confidence.
    2. Normalized match (ignoring underscores, spaces, hyphens) -> HIGH confidence.
    3. Fuzzy string matching using difflib -> MEDIUM confidence.
       If two or more candidates have similarity scores within ambiguity_delta,
       the match is rejected as ambiguous.

    Returns:
        (resolved_column_name, confidence_level, error_or_advisory_message)
    """
    if not token or not available_columns:
        return None, "LOW", "No candidate token or available columns provided."

    clean_token = token.strip()
    clean_token_lower = clean_token.lower()

    # 1. Exact case-insensitive match
    for col in available_columns:
        if col.lower() == clean_token_lower:
            return col, "HIGH", None

    # 2. Normalized match (strip punctuation, whitespace)
    def _norm(s: str) -> str:
        return re.sub(r"[\s_\-]+", "", s).lower()

    norm_token = _norm(clean_token)
    for col in available_columns:
        if _norm(col) == norm_token:
            return col, "HIGH", None

    # Also check singular / plural in exact and normalized forms
    for col in available_columns:
        c_low = col.lower()
        if clean_token_lower == c_low + "s" or clean_token_lower == c_low + "es":
            return col, "HIGH", None
        if c_low.endswith("s") and clean_token_lower == c_low[:-1]:
            return col, "HIGH", None

    # Prefix / suffix component match (e.g. 'sales' -> 'sales_amount', 'discount' -> 'discount_pct')
    component_matches = [
        c for c in available_columns
        if c.lower().startswith(clean_token_lower + "_") or c.lower().endswith("_" + clean_token_lower)
    ]
    if len(component_matches) == 1:
        return component_matches[0], "HIGH", None
    elif len(component_matches) > 1:
        return (
            None,
            "LOW",
            f"Ambiguous column prefix '{token}'. Matches {', '.join(component_matches)}. Please specify clearly.",
        )

    # 3. Fuzzy match via difflib
    matches = difflib.get_close_matches(clean_token, available_columns, n=3, cutoff=cutoff)
    if not matches:
        # Also try matching against normalized versions
        norm_map = {_norm(c): c for c in available_columns}
        norm_matches = difflib.get_close_matches(norm_token, list(norm_map.keys()), n=3, cutoff=cutoff)
        if norm_matches:
            matches = [norm_map[nm] for nm in norm_matches]

    if not matches:
        return None, "LOW", f"Could not match '{token}' to any available column."

    # Ambiguity check: check top matches similarity difference
    if len(matches) > 1:
        s1 = difflib.SequenceMatcher(None, clean_token_lower, matches[0].lower()).ratio()
        s2 = difflib.SequenceMatcher(None, clean_token_lower, matches[1].lower()).ratio()
        if abs(s1 - s2) <= ambiguity_delta:
            return (
                None,
                "LOW",
                f"Ambiguous column reference '{token}'. Matches both '{matches[0]}' and '{matches[1]}'. Please specify clearly.",
            )

    return matches[0], "MEDIUM", None


def extract_candidate_columns(
    text: str,
    available_columns: List[str],
) -> List[Tuple[str, str, int, int]]:
    """Scan query text for substrings matching available columns.

    Supports exact names, normalized variants, and common plural/singular forms.
    Returns list of tuples: (matched_column, matched_text, start_idx, end_idx)
    sorted by match start index.
    """
    found: List[Tuple[str, str, int, int]] = []
    text_lower = text.lower()

    # Sort available columns longest first to prioritize compound names
    sorted_cols = sorted(available_columns, key=lambda c: len(c), reverse=True)

    for col in sorted_cols:
        col_lower = col.lower()
        patterns = [r"\b" + re.escape(col_lower) + r"\b"]
        if col_lower.endswith("s"):
            patterns.append(r"\b" + re.escape(col_lower[:-1]) + r"\b")
        else:
            patterns.append(r"\b" + re.escape(col_lower + "s") + r"\b")
            patterns.append(r"\b" + re.escape(col_lower + "es") + r"\b")
        if col_lower.endswith("y"):
            patterns.append(r"\b" + re.escape(col_lower[:-1] + "ies") + r"\b")

        for pat in patterns:
            for m in re.finditer(pat, text_lower):
                found.append((col, text[m.start():m.end()], m.start(), m.end()))

    if not found:
        # Try finding fuzzy single-word tokens
        words = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", text)
        for w in words:
            if w.lower() in {
                "what", "is", "the", "of", "in", "for", "where", "how", "many",
                "show", "give", "top", "bottom", "highest", "lowest", "total",
                "average", "mean", "min", "max", "sum", "rows", "records", "data",
                "dataset", "column", "count", "values", "unique", "null", "missing",
            }:
                continue
            resolved, conf, _ = resolve_column_name(w, available_columns)
            if resolved:
                m = re.search(r"\b" + re.escape(w) + r"\b", text)
                if m:
                    found.append((resolved, w, m.start(), m.end()))

    # Deduplicate overlapping matches keeping the longest match
    deduped: List[Tuple[str, str, int, int]] = []
    for candidate in sorted(found, key=lambda x: (x[3] - x[2]), reverse=True):
        overlap = False
        for existing in deduped:
            if not (candidate[3] <= existing[2] or candidate[2] >= existing[3]):
                overlap = True
                break
        if not overlap:
            deduped.append(candidate)

    # Sort candidates by their appearance in the text
    return sorted(deduped, key=lambda x: x[2])


# ---------------------------------------------------------------------------
# Natural-Language Query Parser
# ---------------------------------------------------------------------------

def parse_nl_query(
    query: str,
    available_columns: List[str],
) -> QueryIntent:
    """Parse a plain-English inquiry into a structured QueryIntent.

    Applies a ranked, collision-free evaluation pipeline:
    1. TOP_N queries
    2. FILTER_COUNT queries
    3. MISSING_INFO queries
    4. Single-metric aggregations (AGG_MEAN, AGG_SUM, AGG_MAX, AGG_MIN, AGG_UNIQUE, DISTRIBUTION)
    5. AGG_COUNT queries
    """
    if not query or not query.strip():
        return QueryIntent(
            intent_id="UNKNOWN",
            confidence="LOW",
            raw_query=query or "",
            error_message="Query string is empty. Please enter an analytical question.",
        )

    q = query.strip()
    q_lower = q.lower()
    candidate_cols = extract_candidate_columns(q, available_columns)

    # -----------------------------------------------------------------------
    # 1. TOP_N Detection (Highest Precedence)
    # -----------------------------------------------------------------------
    top_n_pattern = r"\b(top|bottom|highest|lowest|best|worst|first|last)\s+(\d+)\b"
    m_top = re.search(top_n_pattern, q_lower)
    is_top_by_phrase = bool(re.search(r"\b(top|bottom|highest|lowest|best|worst)\b.*?\b(by|sorted by|ordered by|ranking)\b", q_lower))

    if m_top or is_top_by_phrase:
        direction_word = m_top.group(1) if m_top else ("bottom" if "bottom" in q_lower or "lowest" in q_lower or "worst" in q_lower else "top")
        is_ascending = direction_word in {"bottom", "lowest", "worst", "last"}

        n_val = NL_TOP_N_DEFAULT
        if m_top:
            try:
                parsed_n = int(m_top.group(2))
                n_val = min(max(1, parsed_n), NL_TOP_N_MAX)
            except ValueError:
                n_val = NL_TOP_N_DEFAULT

        # Determine ranking column vs entity column
        ranking_col = None
        entity_col = None

        by_match = re.search(r"\bby\s+([A-Za-z0-9_\s]+)", q_lower)
        if by_match:
            by_token = by_match.group(1).strip()
            # Try matching candidate columns inside by_token
            by_cands = extract_candidate_columns(by_token, available_columns)
            if by_cands:
                ranking_col = by_cands[0][0]
            else:
                resolved_by, _, _ = resolve_column_name(by_token, available_columns)
                if resolved_by:
                    ranking_col = resolved_by

            if ranking_col:
                other_candidates = [c[0] for c in candidate_cols if c[0] != ranking_col]
                if other_candidates:
                    entity_col = other_candidates[0]

        if not ranking_col:
            if len(candidate_cols) >= 2:
                entity_col = candidate_cols[0][0]
                ranking_col = candidate_cols[1][0]
            elif len(candidate_cols) == 1:
                ranking_col = candidate_cols[0][0]

        if ranking_col:
            return QueryIntent(
                intent_id="TOP_N",
                target_column=ranking_col,
                entity_column=entity_col,
                top_n_count=n_val,
                is_ascending=is_ascending,
                confidence="HIGH" if m_top else "MEDIUM",
                raw_query=q,
            )

    # -----------------------------------------------------------------------
    # 2. FILTER_COUNT Detection
    # -----------------------------------------------------------------------
    # Must have condition marker OR direct comparison symbol
    has_condition_marker = bool(re.search(r"\b(where|with|having|that have|whose|which have)\b", q_lower))
    has_operator_symbol = bool(re.search(r"(?:>=|<=|!=|==|>|<)", q_lower))

    operator_found: Optional[str] = None
    operator_raw: Optional[str] = None
    op_start_pos: int = -1

    for op_id, pattern in OPERATOR_RULES:
        m_op = re.search(pattern, q_lower)
        if m_op:
            operator_found = op_id
            operator_raw = m_op.group(0)
            op_start_pos = m_op.start()
            break

    # If the operator is 'is' or 'equals', only treat as filter if explicit condition marker is present
    # To prevent "What is the average..." from being parsed as filter
    if not operator_found and has_condition_marker:
        m_is = re.search(r"\b(where|with|having)\s+([A-Za-z0-9_]+)\s+(is|is not|equals?)\b", q_lower)
        if m_is:
            op_word = m_is.group(3)
            operator_found = "neq" if "not" in op_word else "eq"
            operator_raw = op_word
            op_start_pos = m_is.start(3)

    is_filter_query = (has_condition_marker or has_operator_symbol) and (operator_found is not None) and bool(candidate_cols)

    if is_filter_query and operator_raw:
        target_col = candidate_cols[0][0]

        # Extract value after operator
        after_op = q_lower[op_start_pos + len(operator_raw):].strip().rstrip("?.,;")

        filter_val = None
        # Try matching quoted string
        m_quote = re.search(r"['\"]([^'\"]+)['\"]", after_op)
        if m_quote:
            filter_val = m_quote.group(1)
        else:
            # Try matching number
            m_num = re.search(r"[-+]?\d*\.?\d+", after_op)
            if m_num:
                try:
                    num_str = m_num.group(0)
                    filter_val = float(num_str) if "." in num_str else int(num_str)
                except ValueError:
                    filter_val = after_op.split()[0] if after_op.split() else None
            else:
                # Match single word token
                words = after_op.split()
                if words:
                    filter_val = words[0].strip(" '\"?.,;")

        if filter_val is not None:
            return QueryIntent(
                intent_id="FILTER_COUNT",
                target_column=target_col,
                filter_operator=operator_found,
                filter_value=filter_val,
                confidence="HIGH",
                raw_query=q,
            )

    # -----------------------------------------------------------------------
    # 3. MISSING_INFO Detection
    # -----------------------------------------------------------------------
    if re.search(r"\b(missing|null|nan|blank|unfilled|empty cells)\b", q_lower):
        col_target = candidate_cols[0][0] if candidate_cols else None
        return QueryIntent(
            intent_id="MISSING_INFO",
            target_column=col_target,
            confidence="HIGH",
            raw_query=q,
        )

    # -----------------------------------------------------------------------
    # 4. Single-Metric Aggregations & Distribution
    # -----------------------------------------------------------------------

    # AGG_MEAN
    if re.search(r"\b(average|mean|avg)\b", q_lower):
        col_target = candidate_cols[0][0] if candidate_cols else None
        if col_target:
            return QueryIntent(intent_id="AGG_MEAN", target_column=col_target, confidence="HIGH", raw_query=q)
        return QueryIntent(
            intent_id="AGG_MEAN",
            confidence="LOW",
            raw_query=q,
            error_message="Average requested, but could not identify which column to average.",
        )

    # AGG_SUM ("total <col>" vs "total rows")
    if re.search(r"\b(sum of|sum|total)\b", q_lower):
        # Explicit guard: "total rows" or "total records" belongs to AGG_COUNT
        if not re.search(r"\b(total\s+(rows|records|entries|count|observations|dataset|data))\b", q_lower):
            col_target = candidate_cols[0][0] if candidate_cols else None
            if col_target:
                return QueryIntent(intent_id="AGG_SUM", target_column=col_target, confidence="HIGH", raw_query=q)

    # AGG_MAX
    if re.search(r"\b(maximum|max of|max|peak|highest|greatest)\b", q_lower):
        col_target = candidate_cols[0][0] if candidate_cols else None
        if col_target:
            return QueryIntent(intent_id="AGG_MAX", target_column=col_target, confidence="HIGH", raw_query=q)

    # AGG_MIN
    if re.search(r"\b(minimum|min of|min|lowest|smallest|least)\b", q_lower):
        col_target = candidate_cols[0][0] if candidate_cols else None
        if col_target:
            return QueryIntent(intent_id="AGG_MIN", target_column=col_target, confidence="HIGH", raw_query=q)

    # AGG_UNIQUE
    if re.search(r"\b(unique|distinct|how many different)\b", q_lower):
        col_target = candidate_cols[0][0] if candidate_cols else None
        if col_target:
            return QueryIntent(intent_id="AGG_UNIQUE", target_column=col_target, confidence="HIGH", raw_query=q)

    # DISTRIBUTION
    if re.search(r"\b(distribution of|distribution|describe|summary of|spread of|stats for)\b", q_lower):
        col_target = candidate_cols[0][0] if candidate_cols else None
        if col_target:
            return QueryIntent(intent_id="DISTRIBUTION", target_column=col_target, confidence="HIGH", raw_query=q)

    # -----------------------------------------------------------------------
    # 5. AGG_COUNT Detection (Lowest Precedence)
    # -----------------------------------------------------------------------
    if re.search(r"\b(how many rows|row count|how many records|how many entries|total rows|total records|count of rows)\b", q_lower):
        return QueryIntent(intent_id="AGG_COUNT", confidence="HIGH", raw_query=q)

    # Fallback / Unsupported question
    return QueryIntent(
        intent_id="UNKNOWN",
        confidence="LOW",
        raw_query=q,
        error_message=(
            "Could not confidently interpret your question. "
            "Supported questions include: average/sum/max/min of a column, row count, "
            "missing values, top N records, or filtered counts (e.g. 'how many rows where Sales > 500')."
        ),
    )


# ---------------------------------------------------------------------------
# Prerequisite & Semantic Validation
# ---------------------------------------------------------------------------

def validate_query_prerequisites(
    intent: QueryIntent,
    df: Optional[pd.DataFrame],
    profile: Optional[Dict[str, Any]],
    is_chunked: bool = False,
) -> Tuple[bool, str]:
    """Validate that analytical preconditions are satisfied before computation.

    Returns:
        (is_valid: bool, rejection_reason: str)
    """
    if intent.intent_id == "UNKNOWN":
        return False, intent.error_message or "Unsupported or unrecognized inquiry."

    if df is None and profile is None:
        return False, "No dataset is currently uploaded or profiled. Please upload a dataset in Phase 1 first."

    # Chunk-mode restrictions
    if is_chunked:
        if intent.intent_id not in {"AGG_COUNT", "MISSING_INFO", "DISTRIBUTION"}:
            return (
                False,
                f"Operation '{intent.intent_id}' requires resident in-memory data. "
                "The current dataset was loaded in Chunk-Based mode to protect system memory. "
                "In chunk mode, available operations are: Row Count and Missing Values Summary.",
            )

    # Empty DataFrame check for in-memory datasets
    if df is not None and len(df) == 0:
        return False, "The loaded dataset contains zero rows. Analytical queries cannot be evaluated."

    # Column requirement check for targeted intents
    required_column_intents = {
        "AGG_MEAN", "AGG_SUM", "AGG_MAX", "AGG_MIN", "AGG_UNIQUE", "FILTER_COUNT", "TOP_N", "DISTRIBUTION"
    }
    if intent.intent_id in required_column_intents and not intent.target_column:
        return (
            False,
            f"Operation '{intent.intent_id}' requires a target column, but no valid column was identified in your query.",
        )

    # Column existence check
    if intent.target_column:
        available_cols = list(df.columns) if df is not None else profile.get("columns", [])
        if intent.target_column not in available_cols:
            return False, f"Target column '{intent.target_column}' is not present in the dataset."

    # Type compatibility checks for in-memory datasets
    if df is not None and intent.target_column:
        target_series = df[intent.target_column]
        is_num = pd.api.types.is_numeric_dtype(target_series)

        if intent.intent_id in {"AGG_MEAN", "AGG_SUM"}:
            if not is_num:
                return (
                    False,
                    f"Column '{intent.target_column}' has data type '{target_series.dtype}' and is not numeric. "
                    f"Operation '{intent.intent_id}' requires a numerical feature.",
                )

        if intent.intent_id == "TOP_N":
            if not is_num:
                return (
                    False,
                    f"Ranking column '{intent.target_column}' must be numerical for Top-N ordering, "
                    f"but has type '{target_series.dtype}'.",
                )

        if intent.intent_id == "FILTER_COUNT":
            op = intent.filter_operator
            val = intent.filter_value
            if is_num:
                try:
                    float(val)
                except (ValueError, TypeError):
                    return (
                        False,
                        f"Cannot evaluate non-numeric filter value '{val}' against numerical column '{intent.target_column}'.",
                    )
            else:
                # String/categorical column only supports equality / inequality
                if op not in {"eq", "neq"}:
                    return (
                        False,
                        f"Inequality operator '{op}' is not supported for non-numeric column '{intent.target_column}'. "
                        "Only equality ('equals' / 'is') and inequality ('is not') filters are valid.",
                    )

    return True, ""


# ---------------------------------------------------------------------------
# Execution Engine (Strictly Non-Code Generation / Dispatch)
# ---------------------------------------------------------------------------

def execute_analytical_query(
    intent: QueryIntent,
    df: Optional[pd.DataFrame],
    eda_results: Optional[Dict[str, Any]] = None,
    profile: Optional[Dict[str, Any]] = None,
) -> QueryResult:
    """Execute a validated QueryIntent deterministically without code generation."""
    is_chunked = profile is not None and profile.get("processing_mode") == "Chunk-Based"

    # Pre-flight validation
    is_valid, reason = validate_query_prerequisites(intent, df, profile, is_chunked)
    if not is_valid:
        return QueryResult(
            status="REJECTED",
            intent_id=intent.intent_id,
            headline_answer=f"Query could not be executed: {reason}",
            operation_performed="Validation rejection",
        )

    # 1. AGG_COUNT
    if intent.intent_id == "AGG_COUNT":
        if df is not None:
            count_val = len(df)
        elif profile:
            count_val = profile.get("row_count", 0)
        else:
            count_val = 0

        return QueryResult(
            status="SUCCESS",
            intent_id="AGG_COUNT",
            headline_answer=f"The dataset contains {count_val:,} total rows.",
            operation_performed="Calculated total dataset row count",
            records_evaluated=count_val,
        )

    # 2. MISSING_INFO
    if intent.intent_id == "MISSING_INFO":
        target_col = intent.target_column

        # Specific column missing query
        if target_col:
            if df is not None:
                null_count = int(df[target_col].isna().sum())
                total_rows = len(df)
            elif profile and "missing_table" in profile:
                mt = profile["missing_table"]
                row_match = mt[mt["Column"] == target_col]
                null_count = int(row_match["Missing Count"].iloc[0]) if not row_match.empty else 0
                total_rows = profile.get("row_count", 0)
            else:
                null_count, total_rows = 0, 0

            pct = (null_count / total_rows * 100) if total_rows > 0 else 0.0
            return QueryResult(
                status="SUCCESS",
                intent_id="MISSING_INFO",
                headline_answer=f"Column '{target_col}' contains {null_count:,} missing values ({pct:.2f}% null).",
                column_used=target_col,
                records_evaluated=total_rows,
                missing_excluded=null_count,
                operation_performed=f"Counted null/NaN cells in column '{target_col}'",
            )

        # Global dataset missing query
        if profile and "missing_table" in profile:
            m_table = profile["missing_table"]
            total_missing = profile.get("total_missing_cells", 0)
            overall_pct = profile.get("missing_pct_overall", 0.0)
        elif df is not None:
            m_counts = df.isna().sum()
            total_missing = int(m_counts.sum())
            total_cells = df.size
            overall_pct = round(total_missing / total_cells * 100, 2) if total_cells > 0 else 0.0
            m_table = pd.DataFrame({
                "Column": df.columns,
                "Missing Count": m_counts.values,
                "Missing %": [f"{(c/len(df)*100):.2f}%" for c in m_counts.values],
            })
        else:
            total_missing, overall_pct, m_table = 0, 0.0, pd.DataFrame()

        return QueryResult(
            status="SUCCESS",
            intent_id="MISSING_INFO",
            headline_answer=f"The dataset contains {total_missing:,} total missing cells ({overall_pct:.2f}% overall completeness).",
            detailed_data=m_table,
            operation_performed="Audited dataset-wide missing values per column",
        )

    # In-memory guaranteed operations
    assert df is not None, "In-memory DataFrame required for subsequent operations."
    col = intent.target_column
    assert col is not None, "Target column required for single-column aggregations."

    series = df[col]
    clean_series = series.dropna()
    missing_count = len(series) - len(clean_series)
    evaluated_count = len(clean_series)

    # 3. AGG_MEAN
    if intent.intent_id == "AGG_MEAN":
        if evaluated_count == 0:
            return QueryResult(
                status="REJECTED",
                intent_id="AGG_MEAN",
                headline_answer=f"Column '{col}' contains zero non-null observations; cannot calculate mean.",
                column_used=col,
            )
        mean_val = float(clean_series.mean())
        return QueryResult(
            status="SUCCESS",
            intent_id="AGG_MEAN",
            headline_answer=f"The average of '{col}' is {mean_val:,.4f}.",
            operation_performed=f"Computed arithmetic mean of '{col}' (excluding {missing_count} nulls)",
            column_used=col,
            records_evaluated=evaluated_count,
            missing_excluded=missing_count,
        )

    # 4. AGG_SUM
    if intent.intent_id == "AGG_SUM":
        sum_val = float(clean_series.sum())
        return QueryResult(
            status="SUCCESS",
            intent_id="AGG_SUM",
            headline_answer=f"The total sum of '{col}' is {sum_val:,.4f}.",
            operation_performed=f"Calculated aggregate sum of '{col}'",
            column_used=col,
            records_evaluated=evaluated_count,
            missing_excluded=missing_count,
        )

    # 5. AGG_MAX
    if intent.intent_id == "AGG_MAX":
        if evaluated_count == 0:
            return QueryResult(
                status="REJECTED",
                intent_id="AGG_MAX",
                headline_answer=f"Column '{col}' has no valid entries to determine maximum.",
                column_used=col,
            )
        max_val = clean_series.max()
        formatted_val = f"{max_val:,.4f}" if isinstance(max_val, (int, float, np.number)) else str(max_val)
        return QueryResult(
            status="SUCCESS",
            intent_id="AGG_MAX",
            headline_answer=f"The maximum value in '{col}' is {formatted_val}.",
            operation_performed=f"Determined maximum value of '{col}'",
            column_used=col,
            records_evaluated=evaluated_count,
            missing_excluded=missing_count,
        )

    # 6. AGG_MIN
    if intent.intent_id == "AGG_MIN":
        if evaluated_count == 0:
            return QueryResult(
                status="REJECTED",
                intent_id="AGG_MIN",
                headline_answer=f"Column '{col}' has no valid entries to determine minimum.",
                column_used=col,
            )
        min_val = clean_series.min()
        formatted_val = f"{min_val:,.4f}" if isinstance(min_val, (int, float, np.number)) else str(min_val)
        return QueryResult(
            status="SUCCESS",
            intent_id="AGG_MIN",
            headline_answer=f"The minimum value in '{col}' is {formatted_val}.",
            operation_performed=f"Determined minimum value of '{col}'",
            column_used=col,
            records_evaluated=evaluated_count,
            missing_excluded=missing_count,
        )

    # 7. AGG_UNIQUE
    if intent.intent_id == "AGG_UNIQUE":
        n_unique = int(clean_series.nunique())
        top_cats = clean_series.value_counts().head(5).to_dict()
        top_summary = ", ".join(f"'{k}' ({v})" for k, v in top_cats.items())
        return QueryResult(
            status="SUCCESS",
            intent_id="AGG_UNIQUE",
            headline_answer=f"Column '{col}' has {n_unique:,} unique values.",
            operation_performed=f"Counted distinct non-null categories in '{col}'",
            column_used=col,
            records_evaluated=evaluated_count,
            missing_excluded=missing_count,
            advisory_notes=[f"Top values: {top_summary}"] if top_summary else [],
        )

    # 8. FILTER_COUNT
    if intent.intent_id == "FILTER_COUNT":
        op = intent.filter_operator
        target_val = intent.filter_value
        is_num = pd.api.types.is_numeric_dtype(clean_series)

        if is_num:
            num_val = float(target_val)
            if op == "gt":
                mask = clean_series > num_val
            elif op == "gte":
                mask = clean_series >= num_val
            elif op == "lt":
                mask = clean_series < num_val
            elif op == "lte":
                mask = clean_series <= num_val
            elif op == "eq":
                mask = clean_series == num_val
            elif op == "neq":
                mask = clean_series != num_val
            else:
                mask = pd.Series(False, index=clean_series.index)
            op_symbol = VALID_OPERATORS.get(op or "", op)
            condition_desc = f"{col} {op_symbol} {num_val}"
        else:
            str_target = str(target_val).strip().lower()
            str_series = clean_series.astype(str).str.strip().str.lower()
            if op == "eq":
                mask = str_series == str_target
                condition_desc = f"{col} == '{target_val}'"
            elif op == "neq":
                mask = str_series != str_target
                condition_desc = f"{col} != '{target_val}'"
            else:
                mask = pd.Series(False, index=clean_series.index)
                condition_desc = f"{col} ? '{target_val}'"

        match_count = int(mask.sum())
        match_pct = (match_count / len(clean_series) * 100) if len(clean_series) > 0 else 0.0

        return QueryResult(
            status="SUCCESS",
            intent_id="FILTER_COUNT",
            headline_answer=f"Found {match_count:,} rows matching condition ({match_pct:.2f}% of observed records).",
            operation_performed=f"Filtered records where {condition_desc} (excluded {missing_count} nulls)",
            column_used=col,
            records_evaluated=evaluated_count,
            missing_excluded=missing_count,
        )

    # 9. TOP_N
    if intent.intent_id == "TOP_N":
        n = intent.top_n_count
        ranking_col = intent.target_column
        entity_col = intent.entity_column
        is_asc = intent.is_ascending

        # Perform sorting keeping boundary ties
        if is_asc:
            sorted_df = df.nsmallest(n, ranking_col, keep="all")
            order_label = "lowest"
        else:
            sorted_df = df.nlargest(n, ranking_col, keep="all")
            order_label = "highest"

        # Select display columns
        display_cols = []
        if entity_col and entity_col in df.columns:
            display_cols.append(entity_col)
        display_cols.append(ranking_col)
        # Add other contextual columns if available
        for other_col in df.columns:
            if other_col not in display_cols and len(display_cols) < 4:
                display_cols.append(other_col)

        result_subset = sorted_df[display_cols].copy()
        tie_advisory = []
        if len(result_subset) > n:
            tie_advisory.append(
                f"Note: Requested top {n}, but {len(result_subset)} records returned due to identical ranking values at boundary."
            )

        return QueryResult(
            status="SUCCESS",
            intent_id="TOP_N",
            headline_answer=f"Retrieved {len(result_subset)} rows with the {order_label} '{ranking_col}'.",
            detailed_data=result_subset,
            operation_performed=f"Extracted {order_label} {n} rows by '{ranking_col}' (keep='all')",
            column_used=ranking_col,
            records_evaluated=len(df),
            advisory_notes=tie_advisory,
        )

    # 10. DISTRIBUTION
    if intent.intent_id == "DISTRIBUTION":
        # Check if pre-computed Phase 3 EDA is available
        if eda_results and "desc_stats" in eda_results and isinstance(eda_results["desc_stats"].get("summary_df"), pd.DataFrame):
            summary_df = eda_results["desc_stats"]["summary_df"]
            if col in summary_df.index:
                col_stats = summary_df.loc[col].to_dict()
                headline = (
                    f"Distribution for '{col}': Mean={col_stats.get('Mean')}, "
                    f"Median={col_stats.get('Median')}, Std Dev={col_stats.get('Std Dev')}, "
                    f"Skewness={col_stats.get('Skewness')}."
                )
                return QueryResult(
                    status="SUCCESS",
                    intent_id="DISTRIBUTION",
                    headline_answer=headline,
                    detailed_data=pd.DataFrame([col_stats], index=[col]),
                    operation_performed=f"Extracted Phase 3 EDA descriptive statistics for '{col}'",
                    column_used=col,
                    records_evaluated=evaluated_count,
                    missing_excluded=missing_count,
                )

        # On-the-fly calculation fallback
        if not pd.api.types.is_numeric_dtype(clean_series):
            vc = clean_series.value_counts().head(10)
            return QueryResult(
                status="SUCCESS",
                intent_id="DISTRIBUTION",
                headline_answer=f"Categorical distribution for '{col}' with {clean_series.nunique()} unique categories.",
                detailed_data=vc.to_frame(name="Count"),
                operation_performed=f"Computed categorical frequency distribution for '{col}'",
                column_used=col,
                records_evaluated=evaluated_count,
                missing_excluded=missing_count,
            )

        desc = clean_series.describe()
        stats_dict = {
            "Count": int(desc["count"]),
            "Missing": missing_count,
            "Mean": round(float(desc["mean"]), 4),
            "Std Dev": round(float(desc["std"]), 4) if len(clean_series) > 1 else 0.0,
            "Min": round(float(desc["min"]), 4),
            "25th %ile": round(float(desc["25%"]), 4),
            "Median": round(float(desc["50%"]), 4),
            "75th %ile": round(float(desc["75%"]), 4),
            "Max": round(float(desc["max"]), 4),
            "Skewness": round(float(clean_series.skew()), 4) if len(clean_series) >= 3 else None,
        }
        headline = (
            f"Distribution for '{col}': Mean={stats_dict['Mean']}, "
            f"Median={stats_dict['Median']}, Std Dev={stats_dict['Std Dev']}, "
            f"Skewness={stats_dict['Skewness']}."
        )
        return QueryResult(
            status="SUCCESS",
            intent_id="DISTRIBUTION",
            headline_answer=headline,
            detailed_data=pd.DataFrame([stats_dict], index=[col]),
            operation_performed=f"Calculated descriptive distribution parameters for '{col}'",
            column_used=col,
            records_evaluated=evaluated_count,
            missing_excluded=missing_count,
        )

    return QueryResult(
        status="REJECTED",
        intent_id=intent.intent_id,
        headline_answer="Unrecognized operation encountered during execution dispatch.",
    )


def format_query_response(result: QueryResult) -> Dict[str, Any]:
    """Convert QueryResult into formatted UI display payload."""
    return {
        "status": result.status,
        "intent_id": result.intent_id,
        "headline": result.headline_answer,
        "operation": result.operation_performed,
        "column_used": result.column_used,
        "records_evaluated": result.records_evaluated,
        "missing_excluded": result.missing_excluded,
        "detailed_data": result.detailed_data,
        "advisories": result.advisory_notes,
    }


def get_supported_question_examples(columns: Optional[List[str]] = None) -> List[str]:
    """Generate representative sample inquiries tailored to available columns."""
    c1 = columns[0] if columns and len(columns) > 0 else "Sales"
    c2 = columns[1] if columns and len(columns) > 1 else "Region"

    return [
        f"What is the average {c1}?",
        f"What is the total sum of {c1}?",
        f"How many rows are there?",
        f"How many missing values in {c1}?",
        f"How many unique values in {c2}?",
        f"How many rows where {c1} > 500?",
        f"Show top 5 records by {c1}",
        f"Describe the distribution of {c1}",
    ]
