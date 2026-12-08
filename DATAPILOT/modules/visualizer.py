"""
DataPilot 2.0 — modules/visualizer.py
Phase 4: Interactive Data Visualization

Reusable chart-generation routines built with Matplotlib and Seaborn.
All functions in this module are strictly NON-MUTATING with respect to the input DataFrame.
Defensive copies and column validation are applied to ensure robust and safe execution.

Public API
----------
create_histogram(df, column, bins=20, kde=True)
create_box_plot(df, column, group_by=None)
create_bar_chart(df, column, max_categories=20)
create_scatter_plot(df, x_col, y_col, hue_col=None, sample_limit=5000)
create_correlation_heatmap(df, col_types=None, method="pearson", annot=True)
create_feature_comparison_plot(df, num_col1, num_col2)
create_missing_values_chart(df)
"""

from __future__ import annotations

from typing import Any, Optional, Tuple
import matplotlib
matplotlib.use("Agg")  # Thread-safe headless backend for Streamlit
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

from utils.config import (
    DEFAULT_MAX_BAR_CATEGORIES,
    DEFAULT_HISTOGRAM_BINS,
    DEFAULT_SCATTER_SAMPLE_LIMIT,
)


# Set clean, consistent styling across all charts
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    "font.family": "sans-serif",
    "figure.autolayout": True,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})


def _validate_dataframe(df: pd.DataFrame) -> Tuple[bool, str]:
    """Validate that input is a valid non-empty pandas DataFrame."""
    if df is None:
        return False, "Input DataFrame is None."
    if not isinstance(df, pd.DataFrame):
        return False, f"Expected pandas DataFrame, got {type(df).__name__}."
    if df.empty or len(df) == 0:
        return False, "The DataFrame is empty (0 rows)."
    return True, ""


# ---------------------------------------------------------------------------
# 1. Numerical distribution histogram
# ---------------------------------------------------------------------------
def create_histogram(
    df: pd.DataFrame,
    column: str,
    bins: int = DEFAULT_HISTOGRAM_BINS,
    kde: bool = True,
) -> Tuple[Optional[plt.Figure], str]:
    """Generate a histogram with optional Kernel Density Estimate (KDE).

    Returns
    -------
    (fig, note) : Tuple[Optional[plt.Figure], str]
        Matplotlib figure or None, along with advisory string / error note.
    """
    valid, msg = _validate_dataframe(df)
    if not valid:
        return None, msg

    if column not in df.columns:
        return None, f"Column '{column}' does not exist in dataset."

    series = df[column].dropna()
    if len(series) == 0:
        return None, f"Column '{column}' has 0 valid (non-null) data points to plot."

    if not pd.api.types.is_numeric_dtype(series.dtype):
        return None, f"Column '{column}' is not numerical (data type: {series.dtype})."

    # Edge case: Constant column (zero variance)
    is_constant = series.nunique() <= 1
    if is_constant:
        kde = False  # KDE cannot be estimated on constant data

    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.histplot(
        series,
        bins=bins,
        kde=kde,
        color="#2b5c8f",
        edgecolor="white",
        alpha=0.75,
        ax=ax,
    )

    mean_val = float(series.mean())
    median_val = float(series.median())
    ax.axvline(mean_val, color="#d9534f", linestyle="--", linewidth=1.5, label=f"Mean: {mean_val:.2f}")
    ax.axvline(median_val, color="#5cb85c", linestyle=":", linewidth=1.8, label=f"Median: {median_val:.2f}")

    ax.set_title(f"Distribution Histogram of '{column}'")
    ax.set_xlabel(column)
    ax.set_ylabel("Frequency Count")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9)

    note = f"Plotted {len(series):,} non-null values for '{column}' using {bins} bins."
    if is_constant:
        note += " (Notice: Column has constant value; KDE was disabled)."

    return fig, note


# ---------------------------------------------------------------------------
# 2. Numerical box plot
# ---------------------------------------------------------------------------
def create_box_plot(
    df: pd.DataFrame,
    column: str,
    group_by: Optional[str] = None,
) -> Tuple[Optional[plt.Figure], str]:
    """Generate a box plot for numerical columns, with optional categorical grouping.

    Returns
    -------
    (fig, note) : Tuple[Optional[plt.Figure], str]
    """
    valid, msg = _validate_dataframe(df)
    if not valid:
        return None, msg

    if column not in df.columns:
        return None, f"Column '{column}' does not exist in dataset."

    if not pd.api.types.is_numeric_dtype(df[column].dtype):
        return None, f"Column '{column}' is not numerical (data type: {df[column].dtype})."

    fig, ax = plt.subplots(figsize=(8, 5))

    if group_by:
        if group_by not in df.columns:
            return None, f"Group-by column '{group_by}' does not exist in dataset."

        subset = df[[column, group_by]].dropna()
        if len(subset) == 0:
            return None, f"No non-null data points available for '{column}' grouped by '{group_by}'."

        # Limit to top 10 groups if cardinality is high
        n_unique_groups = subset[group_by].nunique()
        note_group = ""
        if n_unique_groups > 10:
            top_groups = subset[group_by].value_counts().head(10).index
            subset = subset[subset[group_by].isin(top_groups)]
            note_group = f" (Displaying top 10 most frequent groups out of {n_unique_groups})."

        sns.boxplot(
            data=subset,
            x=group_by,
            y=column,
            hue=group_by,
            palette="Set2",
            legend=False,
            ax=ax,
            fliersize=4,
        )
        ax.set_title(f"Box Plot of '{column}' Grouped by '{group_by}'")
        ax.set_xlabel(group_by)
        ax.set_ylabel(column)
        if len(subset[group_by].unique()) > 4:
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        note = f"Plotted {len(subset):,} values across categories in '{group_by}'.{note_group}"
    else:
        series = df[column].dropna()
        if len(series) == 0:
            return None, f"Column '{column}' has 0 valid (non-null) data points to plot."

        sns.boxplot(
            y=series,
            color="#4a90e2",
            width=0.4,
            ax=ax,
            fliersize=4,
        )
        ax.set_title(f"Box Plot of '{column}'")
        ax.set_ylabel(column)
        note = f"Plotted {len(series):,} non-null values. Whiskers show 1.5×IQR fences."

    return fig, note


# ---------------------------------------------------------------------------
# 3. Categorical frequency bar chart
# ---------------------------------------------------------------------------
def create_bar_chart(
    df: pd.DataFrame,
    column: str,
    max_categories: int = DEFAULT_MAX_BAR_CATEGORIES,
) -> Tuple[Optional[plt.Figure], str]:
    """Generate a frequency bar chart for categorical or discrete columns.

    Returns
    -------
    (fig, note) : Tuple[Optional[plt.Figure], str]
    """
    valid, msg = _validate_dataframe(df)
    if not valid:
        return None, msg

    if column not in df.columns:
        return None, f"Column '{column}' does not exist in dataset."

    series = df[column].dropna().astype(str)
    if len(series) == 0:
        return None, f"Column '{column}' contains only missing (null) values."

    counts = series.value_counts()
    total_distinct = len(counts)

    omitted_note = ""
    if total_distinct > max_categories:
        counts = counts.head(max_categories)
        omitted_note = f" (Showing top {max_categories} of {total_distinct} unique categories)."

    fig, ax = plt.subplots(figsize=(8.5, max(4.5, min(8.0, len(counts) * 0.35))))
    y_pos = np.arange(len(counts))

    bars = ax.barh(y_pos, counts.values, color="#357ebd", edgecolor="white", alpha=0.85)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(counts.index)
    ax.invert_yaxis()  # Largest category at top

    # Add count labels at the end of each bar
    max_val = counts.values.max() if len(counts) > 0 else 1
    for bar in bars:
        width = bar.get_width()
        pct = (width / len(series)) * 100
        ax.text(
            width + (max_val * 0.015),
            bar.get_y() + bar.get_height() / 2,
            f"{int(width):,} ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=9,
            color="#333333",
        )

    ax.set_xlim(0, max_val * 1.18)
    ax.set_title(f"Category Frequencies of '{column}'")
    ax.set_xlabel("Observation Count")
    ax.set_ylabel(column)

    note = f"Plotted {len(counts)} categories representing {counts.sum():,} observations.{omitted_note}"
    return fig, note


# ---------------------------------------------------------------------------
# 4. Scatter plot for two numerical columns
# ---------------------------------------------------------------------------
def create_scatter_plot(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    hue_col: Optional[str] = None,
    sample_limit: int = DEFAULT_SCATTER_SAMPLE_LIMIT,
) -> Tuple[Optional[plt.Figure], str]:
    """Generate a 2D scatter plot between two numerical columns with optional hue.

    Returns
    -------
    (fig, note) : Tuple[Optional[plt.Figure], str]
    """
    valid, msg = _validate_dataframe(df)
    if not valid:
        return None, msg

    for col_name in (x_col, y_col):
        if col_name not in df.columns:
            return None, f"Column '{col_name}' does not exist in dataset."
        if not pd.api.types.is_numeric_dtype(df[col_name].dtype):
            return None, f"Scatter plot requires numerical axes. Column '{col_name}' is {df[col_name].dtype}."

    cols = [x_col, y_col]
    if hue_col:
        if hue_col not in df.columns:
            return None, f"Hue column '{hue_col}' does not exist in dataset."
        cols.append(hue_col)

    subset = df[cols].dropna()
    if len(subset) < 2:
        return None, f"Fewer than 2 valid paired data points between '{x_col}' and '{y_col}'."

    sample_note = ""
    if len(subset) > sample_limit:
        subset = subset.sample(n=sample_limit, random_state=42)
        sample_note = f" (Sampled {sample_limit:,} points for responsiveness)."

    fig, ax = plt.subplots(figsize=(8, 5))

    if hue_col:
        # If hue has too many categories, restrict hue to top 8 to prevent legend pollution
        if subset[hue_col].nunique() > 8:
            top_hues = subset[hue_col].value_counts().head(8).index
            subset = subset[subset[hue_col].isin(top_hues)]
            sample_note += f" (Hue limited to top 8 groups of '{hue_col}')."

        sns.scatterplot(
            data=subset,
            x=x_col,
            y=y_col,
            hue=hue_col,
            alpha=0.65,
            edgecolor="none",
            s=40,
            palette="tab10",
            ax=ax,
        )
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0, title=hue_col)
    else:
        sns.scatterplot(
            data=subset,
            x=x_col,
            y=y_col,
            color="#2b5c8f",
            alpha=0.6,
            edgecolor="none",
            s=40,
            ax=ax,
        )

    # Compute correlation coefficient for display
    corr_val = subset[[x_col, y_col]].corr().iloc[0, 1]
    r_str = f"r = {corr_val:.3f}" if not np.isnan(corr_val) else "r = N/A"

    ax.set_title(f"Scatter Plot: '{x_col}' vs '{y_col}' ({r_str})")
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)

    note = f"Plotted {len(subset):,} points. Pearson correlation: {r_str}.{sample_note}"
    return fig, note


# ---------------------------------------------------------------------------
# 5. Correlation heatmap
# ---------------------------------------------------------------------------
def create_correlation_heatmap(
    df: pd.DataFrame,
    col_types: Optional[dict[str, list[str]]] = None,
    method: str = "pearson",
    annot: bool = True,
) -> Tuple[Optional[plt.Figure], str]:
    """Generate a styled correlation matrix heatmap for numerical columns.

    Returns
    -------
    (fig, note) : Tuple[Optional[plt.Figure], str]
    """
    valid, msg = _validate_dataframe(df)
    if not valid:
        return None, msg

    if col_types and "numerical" in col_types:
        num_cols = [c for c in col_types["numerical"] if c in df.columns]
    else:
        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c].dtype)]

    # Drop constant columns (std == 0) as correlation is undefined
    usable_cols = [c for c in num_cols if df[c].nunique(dropna=True) > 1 and df[c].count() >= 2]

    if len(usable_cols) < 2:
        return None, (
            f"Correlation heatmap requires at least 2 non-constant numerical columns. "
            f"Found {len(usable_cols)} usable column(s)."
        )

    corr_matrix = df[usable_cols].corr(method=method)  # type: ignore[call-arg]

    n_features = len(usable_cols)
    fig_size = max(6.0, min(12.0, n_features * 0.85))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.88))

    # Clean diverging colormap
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1) if n_features > 10 else None

    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=annot and n_features <= 15,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8, "label": f"{method.capitalize()} Correlation Coefficient"},
        ax=ax,
    )

    ax.set_title(f"Pairwise Feature Correlation Heatmap ({method.capitalize()})")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    plt.setp(ax.get_yticklabels(), rotation=0)

    note = (
        f"Computed {method.capitalize()} correlation across {n_features} numerical features. "
        "Important: Correlation does not imply causation."
    )
    return fig, note


# ---------------------------------------------------------------------------
# 6. Feature comparison plot (Violin / KDE overlay)
# ---------------------------------------------------------------------------
def create_feature_comparison_plot(
    df: pd.DataFrame,
    num_col1: str,
    num_col2: str,
) -> Tuple[Optional[plt.Figure], str]:
    """Compare two numerical feature distributions side-by-side using violin and box overlays.

    Returns
    -------
    (fig, note) : Tuple[Optional[plt.Figure], str]
    """
    valid, msg = _validate_dataframe(df)
    if not valid:
        return None, msg

    for col in (num_col1, num_col2):
        if col not in df.columns:
            return None, f"Column '{col}' does not exist in dataset."
        if not pd.api.types.is_numeric_dtype(df[col].dtype):
            return None, f"Feature comparison requires numerical columns. '{col}' is {df[col].dtype}."

    s1 = df[num_col1].dropna()
    s2 = df[num_col2].dropna()

    if len(s1) == 0 or len(s2) == 0:
        return None, "One or both selected columns contain no non-null data points."

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    # Subplot 1: Normalized KDE comparison
    sns.kdeplot(s1, fill=True, color="#2b5c8f", alpha=0.35, label=f"{num_col1} (n={len(s1)})", ax=axes[0])
    sns.kdeplot(s2, fill=True, color="#d9534f", alpha=0.35, label=f"{num_col2} (n={len(s2)})", ax=axes[0])
    axes[0].set_title("Density Distributions (KDE)")
    axes[0].set_xlabel("Value")
    axes[0].set_ylabel("Density")
    axes[0].legend(frameon=True, facecolor="white")

    # Subplot 2: Side-by-side boxplots
    comp_df = pd.DataFrame({
        "Feature": [num_col1] * len(s1) + [num_col2] * len(s2),
        "Value": pd.concat([s1, s2], ignore_index=True),
    })
    sns.boxplot(
        data=comp_df,
        x="Feature",
        y="Value",
        hue="Feature",
        palette=["#2b5c8f", "#d9534f"],
        legend=False,
        ax=axes[1],
        width=0.4,
    )
    axes[1].set_title("Side-by-Side Box Comparison")
    axes[1].set_xlabel("Feature")
    axes[1].set_ylabel("Value")

    fig.suptitle(f"Numerical Feature Comparison: '{num_col1}' vs '{num_col2}'", fontsize=14, fontweight="bold")

    note = (
        f"Compared '{num_col1}' (mean={s1.mean():.2f}, std={s1.std():.2f}) against "
        f"'{num_col2}' (mean={s2.mean():.2f}, std={s2.std():.2f})."
    )
    return fig, note


# ---------------------------------------------------------------------------
# 7. Missing value pattern visualization
# ---------------------------------------------------------------------------
def create_missing_values_chart(
    df: pd.DataFrame,
) -> Tuple[Optional[plt.Figure], str]:
    """Generate a horizontal bar chart of missing value percentages per column.

    Returns
    -------
    (fig, note) : Tuple[Optional[plt.Figure], str]
    """
    valid, msg = _validate_dataframe(df)
    if not valid:
        return None, msg

    n_rows = len(df)
    missing_counts = df.isna().sum()
    missing_pcts = (missing_counts / n_rows * 100).round(2)

    cols_with_missing = missing_counts[missing_counts > 0].sort_values(ascending=True)

    if len(cols_with_missing) == 0:
        fig, ax = plt.subplots(figsize=(7, 2.5))
        ax.text(
            0.5,
            0.5,
            "No Missing Values Detected in Dataset (100% Complete)",
            ha="center",
            va="center",
            fontsize=12,
            fontweight="bold",
            color="#2e7d32",
        )
        ax.set_axis_off()
        return fig, "Dataset is 100% complete — zero missing values found."

    fig, ax = plt.subplots(figsize=(8.5, max(3.5, len(cols_with_missing) * 0.45)))
    y_pos = np.arange(len(cols_with_missing))
    counts = cols_with_missing.values
    pcts = [missing_pcts[c] for c in cols_with_missing.index]

    bars = ax.barh(y_pos, pcts, color="#d9534f", edgecolor="white", alpha=0.85)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(cols_with_missing.index)

    max_pct = max(pcts) if len(pcts) > 0 else 100.0
    for bar, count, pct in zip(bars, counts, pcts):
        ax.text(
            bar.get_width() + (max_pct * 0.02),
            bar.get_y() + bar.get_height() / 2,
            f"{count:,} ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=9,
            color="#333333",
        )

    ax.set_xlim(0, max_pct * 1.25)
    ax.set_title("Missing Values by Column (Count & % of Total Rows)")
    ax.set_xlabel("Missing Percentage (%)")
    ax.set_ylabel("Column")

    note = (
        f"Found missing values across {len(cols_with_missing)} of {len(df.columns)} columns. "
        f"Total missing cells: {int(missing_counts.sum()):,} ({missing_counts.sum() / (n_rows * len(df.columns)) * 100:.2f}%)."
    )
    return fig, note
