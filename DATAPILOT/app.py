"""
DataPilot 2.0
AI-Powered Voice-Enabled Data Analytics and Insight Generation System

Main Streamlit Application Entrypoint
Phase 6: Natural-Language Analytics
(Integrates Phase 1 Ingestion, Phase 2 Preprocessing, Phase 3 EDA,
Phase 4 Visualization, Phase 5 AI Analyst Agent, and Phase 6 NL Query)
"""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from utils.config import (
    MAX_IN_MEMORY_SIZE_MB,
    DEFAULT_CHUNK_SIZE,
    PREVIEW_ROW_LIMIT,
    DEFAULT_CORRELATION_METHOD,
    DEFAULT_CORRELATION_THRESHOLD,
    DEFAULT_MAX_BAR_CATEGORIES,
    DEFAULT_HISTOGRAM_BINS,
    DEFAULT_SCATTER_SAMPLE_LIMIT,
    NL_QUERY_MAX_HISTORY,
)
from modules.dataset_loader import (
    validate_uploaded_file,
    determine_processing_mode,
    load_dataset,
    load_large_dataset_in_chunks,
    profile_dataset,
    get_dataset_metadata,
)
from modules.preprocessor import (
    preprocess_dataset,
    detect_missing_values,
    detect_duplicates,
    detect_outliers,
    DEFAULT_NUM_IMPUTATION_STRATEGY,
    DEFAULT_CAT_IMPUTATION_STRATEGY,
    DEFAULT_MAX_CARDINALITY,
)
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
from modules.visualizer import (
    create_histogram,
    create_box_plot,
    create_bar_chart,
    create_scatter_plot,
    create_correlation_heatmap,
    create_feature_comparison_plot,
    create_missing_values_chart,
)
from modules.ai_analyst import generate_ai_analyst_report
from modules.nl_query import (
    parse_nl_query,
    execute_analytical_query,
    format_query_response,
    get_supported_question_examples,
)

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="DataPilot 2.0",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- SESSION STATE INITIALIZATION ---
if "dataset_profile" not in st.session_state:
    st.session_state.dataset_profile = None
if "dataset_df" not in st.session_state:
    st.session_state.dataset_df = None
if "dataset_metadata" not in st.session_state:
    st.session_state.dataset_metadata = None
if "current_file_id" not in st.session_state:
    st.session_state.current_file_id = None
if "preprocessed_df" not in st.session_state:
    st.session_state.preprocessed_df = None
if "preprocessing_summary" not in st.session_state:
    st.session_state.preprocessing_summary = None
if "eda_results" not in st.session_state:
    st.session_state.eda_results = None
if "viz_last_chart" not in st.session_state:
    st.session_state.viz_last_chart = None
if "analyst_insights" not in st.session_state:
    st.session_state.analyst_insights = None
if "nl_query_history" not in st.session_state:
    st.session_state.nl_query_history = []
if "nl_last_result" not in st.session_state:
    st.session_state.nl_last_result = None


# --- SIDEBAR COMPONENT ---
with st.sidebar:
    st.title("DataPilot 2.0")
    st.caption("AI & Voice-Enabled Data Analytics")
    st.divider()

    st.subheader("System Status")
    st.success("Status: Phase 6 Active")
    st.info("Active Modules: Ingestion, Preprocessing, EDA, Visualization, AI Analyst & NL Query")

    # Display active dataset summary in sidebar if available
    if st.session_state.dataset_metadata is not None:
        st.divider()
        st.subheader("Raw Dataset")
        meta = st.session_state.dataset_metadata
        st.markdown(f"**Name:** `{meta['dataset_name']}`")
        st.markdown(f"**Mode:** `{meta['processing_mode']}`")
        st.markdown(f"**Rows:** `{meta['row_count']:,}` | **Cols:** `{meta['col_count']}`")
        st.markdown(f"**File Size:** `{meta['file_size_mb']:.2f} MB`")

    # Display preprocessed dataset summary in sidebar if available
    if st.session_state.preprocessed_df is not None:
        st.divider()
        st.subheader("Preprocessed Data")
        p_df = st.session_state.preprocessed_df
        st.markdown(f"**Clean Rows:** `{len(p_df):,}`")
        st.markdown(f"**Features:** `{len(p_df.columns)}`")
        st.markdown(f"**Missing Cells:** `{int(p_df.isna().sum().sum()):,}`")

    st.divider()
    st.subheader("Pipeline Roadmap")
    st.markdown(
        """
        - **Phase 0: Project Initialization** `[Completed]`
        - **Phase 1: Dataset Upload & Profiling** `[Completed]`
        - **Phase 2: Automated Preprocessing** `[Completed]`
        - **Phase 3: Exploratory Data Analysis** `[Completed]`
        - **Phase 4: Data Visualization** `[Completed]`
        - **Phase 5: AI Data Analyst Agent** `[Completed]`
        - **Phase 6: AI Natural Language Query & Insights** `[Completed]`
        - **Phase 7: Voice Interaction** `[Planned / Next]`
        - **Phase 8: Predictive Analytics** `[Planned]`
        - **Phase 9: Report Generation** `[Planned]`
        """
    )
    st.divider()
    st.caption("Final Year B.Tech Project | AI & Data Science")


# --- MAIN HEADER ---
st.title("📊 DataPilot 2.0")
st.subheader("AI-Powered Voice-Enabled Data Analytics and Insight Generation System")

st.markdown(
    """
    **DataPilot 2.0** is an intelligent, voice-assisted exploratory data analytics platform. 
    It is designed to streamline the entire data workflow—from raw dataset ingestion and automated 
    cleaning to exploratory visualization, AI-generated natural-language insights, predictive machine 
    learning, and downloadable automated reports.
    """
)

st.divider()


# ==============================================================================
# STAGE 2 COMPONENT: DATASET UPLOAD, VALIDATION, AND PROFILING
# ==============================================================================
st.header("📂 Dataset Upload & Ingestion")
st.write(
    "Upload a structured CSV dataset. DataPilot validates the file format, checks its integrity, "
    "and selects an appropriate memory-aware loading strategy."
)

# File uploader restricted to CSV
uploaded_file = st.file_uploader(
    label="Choose a CSV file",
    type=["csv"],
    help=f"Accepts standard comma-separated values (.csv). Files larger than {MAX_IN_MEMORY_SIZE_MB} MB automatically trigger chunked streaming.",
)

# Configurable options expander for project review demonstration
with st.expander("⚙️ Memory & Ingestion Settings (Review Controls)"):
    st.caption(
        "These engineering thresholds govern how datasets are loaded. "
        "During evaluation, you can lower the threshold to demonstrate chunk-based processing on smaller sample datasets."
    )
    custom_threshold = st.slider(
        "Memory Threshold for Chunk-Based Processing (MB)",
        min_value=0.1,
        max_value=100.0,
        value=float(MAX_IN_MEMORY_SIZE_MB),
        step=0.5,
        help="Datasets whose size exceeds this value will use incremental chunk processing instead of full in-memory loading.",
    )
    chunk_size_setting = st.select_slider(
        "Chunk Size (Rows per batch in chunked mode)",
        options=[100, 500, 1000, 5000, 10000, 25000],
        value=DEFAULT_CHUNK_SIZE,
    )

# Process the uploaded file
if uploaded_file is not None:
    file_identifier = f"{uploaded_file.name}_{uploaded_file.size}_{custom_threshold}_{chunk_size_setting}"

    # Only parse if file changed or settings updated
    if st.session_state.current_file_id != file_identifier:
        # Step 1: Validate file
        is_valid, validation_msg, file_info = validate_uploaded_file(
            file_obj=uploaded_file,
            filename=uploaded_file.name,
            file_size_bytes=uploaded_file.size,
        )

        if not is_valid:
            st.error(f"❌ {validation_msg}")
            st.session_state.dataset_profile = None
            st.session_state.dataset_df = None
            st.session_state.dataset_metadata = None
            st.session_state.current_file_id = None
        else:
            # Step 2: Determine processing strategy
            mode = determine_processing_mode(
                file_size_bytes=uploaded_file.size,
                threshold_mb=custom_threshold,
            )

            # Step 3: Execute loading based on mode
            if mode == "In-Memory":
                with st.spinner("Loading dataset into memory..."):
                    df, load_err = load_dataset(uploaded_file)

                if load_err:
                    st.error(f"❌ {load_err}")
                    st.session_state.dataset_profile = None
                    st.session_state.dataset_df = None
                    st.session_state.dataset_metadata = None
                    st.session_state.current_file_id = None
                else:
                    profile = profile_dataset(
                        df=df,
                        dataset_name=uploaded_file.name,
                        file_size_bytes=uploaded_file.size,
                    )
                    metadata = get_dataset_metadata(profile)

                    st.session_state.dataset_df = df
                    st.session_state.dataset_profile = profile
                    st.session_state.dataset_metadata = metadata
                    st.session_state.current_file_id = file_identifier
                    st.session_state.preprocessed_df = None
                    st.session_state.preprocessing_summary = None
                    st.session_state.eda_results = None
                    st.session_state.analyst_insights = None
                    st.session_state.nl_query_history = []
                    st.session_state.nl_last_result = None

            else:
                # Chunk-based processing
                with st.spinner("Processing large dataset incrementally in chunks..."):
                    profile, chunk_err = load_large_dataset_in_chunks(
                        file_obj=uploaded_file,
                        chunk_size=chunk_size_setting,
                        dataset_name=uploaded_file.name,
                        file_size_bytes=uploaded_file.size,
                    )

                if chunk_err:
                    st.error(f"❌ {chunk_err}")
                    st.session_state.dataset_profile = None
                    st.session_state.dataset_df = None
                    st.session_state.dataset_metadata = None
                    st.session_state.current_file_id = None
                else:
                    metadata = get_dataset_metadata(profile)

                    st.session_state.dataset_df = None  # Prevent large dataset from occupying RAM
                    st.session_state.dataset_profile = profile
                    st.session_state.dataset_metadata = metadata
                    st.session_state.current_file_id = file_identifier
                    st.session_state.preprocessed_df = None
                    st.session_state.preprocessing_summary = None
                    st.session_state.eda_results = None
                    st.session_state.analyst_insights = None
                    st.session_state.nl_query_history = []
                    st.session_state.nl_last_result = None

# --- RENDER DATASET PROFILE DASHBOARD IF LOADED ---
profile = st.session_state.dataset_profile

if profile is not None:
    st.success("✅ Dataset uploaded and profiled successfully.")

    # Status & Processing Strategy Callout
    mode_col1, mode_col2 = st.columns([1, 2])
    with mode_col1:
        st.markdown(f"**Processing Mode:** `{profile['processing_mode']}`")
    with mode_col2:
        if profile["processing_mode"] == "Chunk-Based":
            st.info("ℹ️ **Memory-Aware Mode Active:** This dataset is being processed incrementally to reduce memory usage.")
        else:
            st.caption("Standard in-memory processing is active for this dataset size.")

    # High-level Metrics Row
    m_col1, m_col2, m_col3, m_col4, m_col5 = st.columns(5)
    with m_col1:
        st.metric("Total Rows", f"{profile['row_count']:,}")
    with m_col2:
        st.metric("Total Columns", profile["col_count"])
    with m_col3:
        st.metric("Total Missing Cells", f"{profile['total_missing_cells']:,}")
    with m_col4:
        dup_val = f"{profile['duplicate_count']:,}" if profile["duplicate_count"] is not None else "Deferred"
        st.metric("Duplicate Rows", dup_val)
    with m_col5:
        st.metric("Memory Footprint", f"{profile['memory_usage_mb']:.2f} MB")

    # Section 1: Data Preview
    st.subheader(f"📋 Data Preview — first {PREVIEW_ROW_LIMIT} rows")
    st.caption("Preview displays only initial sample rows to prevent browser overload and excessive memory use.")
    st.dataframe(profile["preview_df"], use_container_width=True)

    # Section 2: Column Categories
    st.subheader("🏷️ Column Classification")
    cat_col1, cat_col2, cat_col3, cat_col4 = st.columns(4)

    with cat_col1:
        with st.container(border=True):
            st.markdown(f"**Numerical Columns ({len(profile['numerical_columns'])})**")
            if profile["numerical_columns"]:
                st.write(", ".join([f"`{c}`" for c in profile["numerical_columns"]]))
            else:
                st.caption("None detected")

    with cat_col2:
        with st.container(border=True):
            st.markdown(f"**Categorical Columns ({len(profile['categorical_columns'])})**")
            if profile["categorical_columns"]:
                st.write(", ".join([f"`{c}`" for c in profile["categorical_columns"]]))
            else:
                st.caption("None detected")

    with cat_col3:
        with st.container(border=True):
            st.markdown(f"**Datetime-like Columns ({len(profile['datetime_columns'])})**")
            if profile["datetime_columns"]:
                st.write(", ".join([f"`{c}`" for c in profile["datetime_columns"]]))
            else:
                st.caption("None detected")

    with cat_col4:
        with st.container(border=True):
            st.markdown(f"**Boolean Columns ({len(profile['boolean_columns'])})**")
            if profile["boolean_columns"]:
                st.write(", ".join([f"`{c}`" for c in profile["boolean_columns"]]))
            else:
                st.caption("None detected")

    # Section 3: Data Types and Missing Values Table
    st.subheader("🔍 Schema & Missing Values Breakdown")
    st.dataframe(
        profile["missing_table"][["Column", "Data Type", "Missing Count", "Missing %"]],
        use_container_width=True,
        hide_index=True,
    )

    # Section 4: Duplicate Information
    st.subheader("📑 Duplicate Records Summary")
    if profile["duplicate_count"] is not None:
        if profile["duplicate_count"] == 0:
            st.write("✅ **No duplicate rows found** in this dataset.")
        else:
            st.warning(f"⚠️ Found **{profile['duplicate_count']:,} duplicate rows** in this dataset.")
    else:
        st.warning(f"⚠️ {profile['duplicate_note']}")

else:
    st.info("👆 Please upload a CSV dataset above to view its structural profile.")

st.divider()


# ==============================================================================
# PHASE 2 COMPONENT: AUTOMATED DATA PREPROCESSING
# ==============================================================================
st.header("🧹 Automated Data Preprocessing")
st.write(
    "Transform, clean, and standardize the validated dataset for downstream analytics, "
    "exploratory visualization, and machine learning."
)

if profile is None:
    st.info("👆 Please upload and validate a dataset in Phase 1 above to activate the automated preprocessing pipeline.")

elif profile["processing_mode"] == "Chunk-Based":
    st.warning(
        "⚠️ **Memory Consideration:** This dataset was loaded using incremental chunk-based streaming to protect system memory. "
        "Preprocessing for large chunk-based datasets is currently limited to operations supported by the available memory-aware pipeline. "
        "In-memory transformations (such as global imputation, scaling, and one-hot encoding) require the dataset to fit comfortably within the single-node memory threshold."
    )

elif st.session_state.dataset_df is not None:
    raw_df = st.session_state.dataset_df
    st.success(f"**Dataset Status:** Ready for preprocessing (`{profile['name']}` — {len(raw_df):,} rows, {len(raw_df.columns)} columns)")

    # Configuration options
    st.subheader("⚙️ Preprocessing Options")
    col_opt1, col_opt2 = st.columns(2)

    with col_opt1:
        cfg_handle_missing = st.checkbox("Handle Missing Values", value=True, help="Impute missing numerical and categorical data.")
        cfg_remove_duplicates = st.checkbox("Remove Duplicate Rows", value=True, help="Deduplicate identical records.")
        cfg_detect_outliers = st.checkbox("Detect Numerical Outliers (IQR)", value=True, help="Compute interquartile bounds and identify extreme points.")

    with col_opt2:
        cfg_remove_outliers = st.checkbox("Remove Outliers", value=False, help="Filter out rows identified as statistical outliers (controlled; disabled by default).")
        cfg_encode_categorical = st.checkbox("Encode Categorical Columns", value=False, help="One-hot encode categorical features for machine-learning readiness.")
        cfg_scale_numerical = st.checkbox("Scale Numerical Columns", value=False, help="Standardize numerical features using StandardScaler (z = (x - mean) / std). Primarily for ML algorithms.")

    with st.expander("🛠️ Advanced Preprocessing Settings"):
        adv_c1, adv_c2, adv_c3 = st.columns(3)
        with adv_c1:
            num_strategy = st.selectbox(
                "Numerical Imputation Strategy",
                options=["median", "mean"],
                index=0,
                help="Median is robust to outliers; mean is sensitive to extreme values.",
            )
        with adv_c2:
            cat_strategy = st.selectbox(
                "Categorical Imputation Strategy",
                options=["mode", "constant"],
                index=0,
                help="Mode imputes the most frequent category; constant uses 'Missing'.",
            )
        with adv_c3:
            max_card = st.number_input(
                "Max Categorical Cardinality",
                min_value=5,
                max_value=200,
                value=int(DEFAULT_MAX_CARDINALITY),
                step=5,
                help="Columns with more distinct categories than this threshold are skipped to prevent dimensionality explosion.",
            )
        exclude_ids = st.checkbox("Exclude Identifier Columns from Scaling", value=True, help="Prevent scaling identifier columns such as 'id', 'order_id', etc.")

    # Execution button
    if st.button("🚀 Run Preprocessing Pipeline", type="primary"):
        with st.spinner("Executing automated preprocessing pipeline..."):
            pipeline_config = {
                "handle_missing": cfg_handle_missing,
                "num_missing_strategy": num_strategy,
                "cat_missing_strategy": cat_strategy,
                "remove_duplicates": cfg_remove_duplicates,
                "detect_outliers": cfg_detect_outliers,
                "remove_outliers": cfg_remove_outliers,
                "encode_categorical": cfg_encode_categorical,
                "max_cardinality": max_card,
                "scale_numerical": cfg_scale_numerical,
                "exclude_id_scaling": exclude_ids,
            }
            try:
                prep_df, prep_summary = preprocess_dataset(raw_df, config=pipeline_config)
                st.session_state.preprocessed_df = prep_df
                st.session_state.preprocessing_summary = prep_summary
                st.success("✅ Preprocessing pipeline completed successfully!")
            except Exception as e:
                st.error(f"❌ Preprocessing failed: {str(e)}")

    # Display Preprocessing Results if available
    if st.session_state.preprocessed_df is not None and st.session_state.preprocessing_summary is not None:
        p_df = st.session_state.preprocessed_df
        summary = st.session_state.preprocessing_summary

        st.divider()
        st.subheader("📊 Preprocessing Summary & Before/After Comparison")

        # Metric cards row
        pm1, pm2, pm3, pm4, pm5 = st.columns(5)
        with pm1:
            st.metric(
                "Rows",
                f"{summary['after']['rows']:,}",
                delta=f"{summary['after']['rows'] - summary['before']['rows']:,}",
            )
        with pm2:
            st.metric(
                "Columns",
                summary["after"]["cols"],
                delta=summary["after"]["cols"] - summary["before"]["cols"],
            )
        with pm3:
            st.metric(
                "Missing Cells",
                f"{summary['after']['missing_total']:,}",
                delta=f"{summary['after']['missing_total'] - summary['before']['missing_total']:,}",
                delta_color="inverse",
            )
        with pm4:
            st.metric("Duplicates Removed", f"{summary['duplicates_removed']:,}")
        with pm5:
            out_label = f"{summary['outliers_detected']:,} detected"
            if summary["outliers_removed"] > 0:
                out_label += f" ({summary['outliers_removed']:,} removed)"
            st.metric("Outliers", out_label)

        # Comparison table
        st.write("**Before vs. After Dataset Metrics:**")
        st.dataframe(summary["comparison_table"], use_container_width=True, hide_index=True)

        # Detailed breakdown in tabs
        tab_log, tab_miss, tab_out, tab_enc = st.tabs([
            "📋 Execution Log",
            "🧩 Missing Values Treatment",
            "📈 Outlier Analysis (IQR)",
            "🏷️ Encoding & Scaling",
        ])

        with tab_log:
            st.markdown("**Executed Preprocessing Steps:**")
            for step in summary["pipeline_log"].get("steps_executed", []):
                st.markdown(f"- ✅ **{step}**")

        with tab_miss:
            imp_log = summary.get("imputation_log", [])
            if imp_log:
                st.dataframe(pd.DataFrame(imp_log), use_container_width=True, hide_index=True)
            else:
                st.info("No missing values were detected or missing value handling was disabled.")

        with tab_out:
            outlier_info = summary["pipeline_log"].get("outlier_detection", {})
            outlier_tbl = outlier_info.get("summary_table", pd.DataFrame())
            if not outlier_tbl.empty:
                st.dataframe(outlier_tbl, use_container_width=True, hide_index=True)
                st.caption("IQR Method: Lower Bound = Q1 - 1.5×IQR, Upper Bound = Q3 + 1.5×IQR.")
                if summary["outliers_removed"] > 0:
                    st.warning(f"⚠️ Removed {summary['outliers_removed']:,} rows identified as statistical outliers.")
                else:
                    st.info("ℹ️ Outliers were detected and recorded, but row removal was not enabled (preserving original distributions).")
            else:
                st.info("No numerical outliers detected in the analyzed columns.")

        with tab_enc:
            enc_cols = summary.get("encoded_columns", [])
            scaled_cols = summary.get("scaled_columns", [])
            enc_c1, enc_c2 = st.columns(2)
            with enc_c1:
                st.markdown(f"**One-Hot Encoded Columns ({len(enc_cols)}):**")
                if enc_cols:
                    st.write(", ".join([f"`{c}`" for c in enc_cols]))
                    st.caption(f"Generated {len(summary.get('generated_dummy_columns', []))} indicator columns.")
                else:
                    st.caption("No categorical columns were encoded.")
            with enc_c2:
                st.markdown(f"**StandardScaler Scaled Columns ({len(scaled_cols)}):**")
                if scaled_cols:
                    st.write(", ".join([f"`{c}`" for c in scaled_cols]))
                else:
                    st.caption("Numerical scaling was not applied.")

        # Processed Data Preview
        st.subheader(f"📋 Preprocessed Dataset Preview — first {PREVIEW_ROW_LIMIT} rows")
        st.caption("Clean, preprocessed dataset ready for exploratory data analysis, visualization, and modeling.")
        st.dataframe(p_df.head(PREVIEW_ROW_LIMIT), use_container_width=True)

        # Download button
        csv_buffer = p_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Preprocessed Dataset (CSV)",
            data=csv_buffer,
            file_name=f"preprocessed_{profile['name']}",
            mime="text/csv",
        )

st.divider()


# ==============================================================================
# PHASE 3 — STATISTICAL EXPLORATORY DATA ANALYSIS
# ==============================================================================
st.header("📊 Statistical Exploratory Data Analysis", divider="gray")
st.write(
    "Compute descriptive statistics, analyse column distributions, detect outliers, "
    "measure pairwise correlations, and inspect missing-value patterns — all from "
    "the preprocessed dataset produced in Phase 2."
)

# Determine which DataFrame to use for EDA
if st.session_state.get("preprocessed_df") is not None:
    _eda_source_df = st.session_state["preprocessed_df"]
elif st.session_state.get("dataset_df") is not None:
    _eda_source_df = st.session_state["dataset_df"]
else:
    _eda_source_df = None
_profile = st.session_state.get("dataset_profile")
_is_chunked = _profile is not None and _profile.get("processing_mode") == "Chunk-Based"

if _profile is None:
    st.info("📂 Upload and profile a dataset in **Phase 1** above to enable EDA.")

elif _is_chunked:
    st.warning(
        "⚠️ **Chunk-Based Dataset Detected** — Statistical EDA requires the full "
        "dataset to be loaded into memory. The current dataset exceeds the in-memory "
        f"threshold ({MAX_IN_MEMORY_SIZE_MB} MB / 100,000 rows). "
        "To use EDA, upload a smaller dataset or increase the memory threshold in `utils/config.py`."
    )

elif _eda_source_df is None:
    st.info("⬆️ Load a dataset via Phase 1 to proceed with EDA.")

else:
    _eda_label = (
        "preprocessed dataset (Phase 2 output)"
        if st.session_state.get("preprocessed_df") is not None
        else "raw dataset (Phase 1 output — preprocessing skipped)"
    )
    st.caption(
        f"EDA source: {_eda_label} · "
        f"{_eda_source_df.shape[0]:,} rows × {_eda_source_df.shape[1]:,} columns"
    )

    # Correlation method / threshold controls + run button
    eda_ctrl_c1, eda_ctrl_c2 = st.columns([3, 1])
    with eda_ctrl_c2:
        _corr_method = st.selectbox(
            "Correlation Method",
            options=["pearson", "kendall", "spearman"],
            index=["pearson", "kendall", "spearman"].index(DEFAULT_CORRELATION_METHOD),
            key="eda_corr_method",
            help="Pearson (linear), Spearman (rank-based), or Kendall (concordance).",
        )
        _corr_threshold = st.slider(
            "Strong Correlation Threshold",
            min_value=0.50,
            max_value=0.99,
            value=DEFAULT_CORRELATION_THRESHOLD,
            step=0.05,
            key="eda_corr_threshold",
            help="Absolute |r| at or above which a pair is flagged as strongly correlated.",
        )
    with eda_ctrl_c1:
        _run_eda = st.button(
            "🔍 Run Statistical EDA",
            type="primary",
            use_container_width=True,
            key="btn_run_eda",
        )

    if _run_eda:
        with st.spinner("Running Statistical EDA — please wait…"):
            _col_types = detect_eda_column_types(_eda_source_df)
            _desc = calculate_descriptive_statistics(_eda_source_df, _col_types)
            _cat = analyze_categorical_columns(_eda_source_df, _col_types)
            _num = analyze_numerical_features(_eda_source_df, _col_types)
            _corr = calculate_correlation_matrix(
                _eda_source_df, _col_types, method=_corr_method
            )
            _pairs = identify_strong_correlations(
                _corr["corr_matrix"], threshold=_corr_threshold
            )
            _missing = analyze_missing_patterns(_eda_source_df)
            _summary = generate_eda_summary(
                _eda_source_df, _col_types, _desc, _cat, _num, _pairs, _missing
            )
            st.session_state.eda_results = {
                "col_types": _col_types,
                "desc_stats": _desc,
                "cat_analysis": _cat,
                "num_analysis": _num,
                "corr_result": _corr,
                "strong_correlations": _pairs,
                "missing_patterns": _missing,
                "summary": _summary,
                "corr_method": _corr_method,
                "corr_threshold": _corr_threshold,
            }
        st.success("✅ Statistical EDA completed successfully.")

    # Display EDA results if they exist in session state
    eda = st.session_state.get("eda_results")
    if eda is not None:
        col_types = eda["col_types"]
        summary = eda["summary"]

        # --- A. EDA OVERVIEW SUMMARY ---
        st.subheader("A. Dataset Overview & Key Findings")
        ov_c1, ov_c2, ov_c3, ov_c4, ov_c5 = st.columns(5)
        ov_c1.metric("Rows", f"{summary['dataset_shape'][0]:,}")
        ov_c2.metric("Columns", f"{summary['dataset_shape'][1]:,}")
        ov_c3.metric("Numerical", summary["numerical_count"])
        ov_c4.metric("Categorical", summary["categorical_count"])
        ov_c5.metric("Missing %", f"{summary['overall_missing_pct']:.2f}%")

        st.markdown("**Key Findings:**")
        for finding in summary["key_findings"]:
            st.markdown(f"- {finding}")

        if summary["warnings"]:
            st.markdown("**⚠️ Data Quality Warnings:**")
            for w in summary["warnings"]:
                st.warning(w)

        with st.expander("Column Type Classification Details", expanded=False):
            _ct_data = {
                "Type": ["Numerical", "Categorical", "Datetime", "Constant", "High-Cardinality"],
                "Count": [
                    len(col_types["numerical"]),
                    len(col_types["categorical"]),
                    len(col_types["datetime"]),
                    len(col_types["constant"]),
                    len(col_types["high_cardinality"]),
                ],
                "Columns": [
                    ", ".join(col_types["numerical"]) or "—",
                    ", ".join(col_types["categorical"]) or "—",
                    ", ".join(col_types["datetime"]) or "—",
                    ", ".join(col_types["constant"]) or "—",
                    ", ".join(col_types["high_cardinality"]) or "—",
                ],
            }
            st.dataframe(pd.DataFrame(_ct_data), use_container_width=True, hide_index=True)

        st.divider()

        # --- B. DESCRIPTIVE STATISTICS ---
        st.subheader("B. Descriptive Statistics — Numerical Columns")
        desc = eda["desc_stats"]
        if desc["summary_df"].empty:
            st.info(desc.get("message", "No numerical columns detected."))
        else:
            st.caption(
                f"Statistics for {len(desc['columns_analysed'])} numerical column(s).  "
                "Computed on non-null observations only."
            )
            st.dataframe(desc["summary_df"], use_container_width=True)
            if desc["skewed_columns"]:
                st.caption(
                    "🔺 **Highly skewed** (|skew| > 1): "
                    + ", ".join(f"`{c}`" for c in desc["skewed_columns"])
                    + " — consider log or Box-Cox transformation before modelling."
                )

        st.divider()

        # --- C. CATEGORICAL COLUMN ANALYSIS ---
        st.subheader("C. Categorical Column Analysis")
        cat = eda["cat_analysis"]
        if cat["cardinality_df"].empty:
            st.info(cat.get("message", "No categorical columns detected."))
        else:
            st.caption(
                f"Cardinality summary for {len(cat['columns_analysed'])} "
                "categorical column(s)."
            )
            st.dataframe(cat["cardinality_df"], use_container_width=True)

            if cat["top_values"]:
                with st.expander("Top 10 Value Frequencies per Categorical Column", expanded=False):
                    for _col_name, _vc in cat["top_values"].items():
                        st.markdown(f"**`{_col_name}`**")
                        _tv_df = _vc.reset_index()
                        _tv_df.columns = ["Value", "Count"]
                        _tv_df["Frequency %"] = (
                            _tv_df["Count"] / len(_eda_source_df) * 100
                        ).round(2)
                        st.dataframe(_tv_df, use_container_width=True, hide_index=True)

        st.divider()

        # --- D. NUMERICAL FEATURE ANALYSIS (OUTLIERS) ---
        st.subheader("D. Numerical Feature Analysis — IQR Outlier Summary")
        num = eda["num_analysis"]
        if num["outlier_df"].empty:
            st.info(num.get("message", "No numerical columns available for outlier analysis."))
        else:
            st.caption(
                f"IQR-based outlier fences for {len(num['columns_analysed'])} numerical "
                "column(s). This is a statistical flag — domain knowledge should guide "
                "the decision to retain or remove flagged rows."
            )
            st.dataframe(num["outlier_df"], use_container_width=True)

        st.divider()

        # --- E. CORRELATION ANALYSIS ---
        st.subheader("E. Pairwise Correlation Analysis")
        corr_result = eda["corr_result"]
        method_used = eda["corr_method"]
        threshold_used = eda["corr_threshold"]

        st.info(
            "ℹ️ **Important:** Correlation measures statistical association between two "
            "variables. **Correlation does not imply causation.** A high |r| value "
            "indicates a relationship in the data, not a cause-and-effect mechanism."
        )

        if corr_result["corr_matrix"].empty:
            st.warning(
                corr_result.get("message", "Correlation matrix could not be computed.")
            )
        else:
            st.caption(
                f"Method: **{method_used.capitalize()}**  ·  "
                f"Columns used: {len(corr_result['columns_used'])}  ·  "
                f"Excluded (constant/insufficient): {len(corr_result['excluded_columns'])}"
            )
            with st.expander("Full Correlation Matrix", expanded=False):
                st.dataframe(
                    corr_result["corr_matrix"]
                    .style.format("{:.3f}")
                    .background_gradient(cmap="RdBu_r", vmin=-1, vmax=1),
                    use_container_width=True,
                )

            st.markdown(f"**Strong Correlations (|r| ≥ {threshold_used})**")
            strong_pairs = eda["strong_correlations"]
            if not strong_pairs:
                st.success(
                    f"No column pairs exceed the threshold of {threshold_used}. "
                    "Features appear relatively independent."
                )
            else:
                _pairs_df = pd.DataFrame(strong_pairs)
                _pairs_df.columns = ["Column A", "Column B", "Correlation", "Strength"]
                st.dataframe(_pairs_df, use_container_width=True, hide_index=True)
                st.caption(
                    "Strongly correlated pairs may indicate multicollinearity. "
                    "Consider feature selection or dimensionality reduction before modelling."
                )

        st.divider()

        # --- F. MISSING VALUE PATTERN ANALYSIS ---
        st.subheader("F. Missing Value Pattern Analysis")
        missing = eda["missing_patterns"]
        if missing.get("message"):
            st.info(missing["message"])
        else:
            mp_c1, mp_c2, mp_c3, mp_c4 = st.columns(4)
            mp_c1.metric("Total Missing Cells", f"{missing['total_missing_cells']:,}")
            mp_c2.metric("Overall Missing %", f"{missing['overall_missing_pct']:.2f}%")
            mp_c3.metric("Complete Rows", f"{missing['complete_rows']:,}")
            mp_c4.metric("Rows with Missing", f"{missing['rows_with_any_missing']:,}")

            with st.expander("Per-Column Missing Value Breakdown", expanded=True):
                _miss_display = missing["missing_df"][
                    missing["missing_df"]["Missing Count"] > 0
                ]
                if _miss_display.empty:
                    st.success("✅ No missing values detected — dataset is complete.")
                else:
                    st.dataframe(_miss_display, use_container_width=True)
                    if missing["fully_missing_columns"]:
                        st.warning(
                            "Fully missing columns (100% null): "
                            + ", ".join(
                                f"`{c}`" for c in missing["fully_missing_columns"]
                            )
                        )

        st.divider()

        # --- G. EXPORT EDA RESULTS ---
        st.subheader("G. Export EDA Results")
        st.caption(
            "Download computed EDA tables as CSV for your project report or "
            "external analysis."
        )
        _export_c1, _export_c2 = st.columns(2)
        with _export_c1:
            if not eda["desc_stats"]["summary_df"].empty:
                _desc_csv = eda["desc_stats"]["summary_df"].to_csv().encode("utf-8")
                st.download_button(
                    label="📥 Descriptive Statistics (CSV)",
                    data=_desc_csv,
                    file_name="eda_descriptive_statistics.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
        with _export_c2:
            if not eda["corr_result"]["corr_matrix"].empty:
                _corr_csv = eda["corr_result"]["corr_matrix"].to_csv().encode("utf-8")
                st.download_button(
                    label="📥 Correlation Matrix (CSV)",
                    data=_corr_csv,
                    file_name="eda_correlation_matrix.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

st.divider()


# ==============================================================================
# PHASE 4 — INTERACTIVE DATA VISUALIZATION
# ==============================================================================
st.header("📈 Interactive Data Visualization", divider="gray")
st.write(
    "Explore feature distributions, correlations, categorical frequencies, and data quality patterns "
    "using rich, publication-ready visual charts generated dynamically from your data."
)

# Determine active dataset source for visualization
if st.session_state.get("preprocessed_df") is not None:
    _viz_source_df = st.session_state["preprocessed_df"]
    _viz_source_label = "Preprocessed Dataset (Phase 2 output — cleaned & transformed)"
elif st.session_state.get("dataset_df") is not None:
    _viz_source_df = st.session_state["dataset_df"]
    _viz_source_label = "Raw Loaded Dataset (Phase 1 output — uncleaned)"
else:
    _viz_source_df = None
    _viz_source_label = "None"

_viz_profile = st.session_state.get("dataset_profile")
_viz_is_chunked = _viz_profile is not None and _viz_profile.get("processing_mode") == "Chunk-Based"

if _viz_profile is None:
    st.info("📂 Please upload and profile a dataset in **Phase 1** above to activate the visualization module.")

elif _viz_is_chunked:
    st.warning(
        "⚠️ **Chunk-Based Dataset Detected** — Interactive visualization requires an in-memory DataFrame "
        f"to compute visual coordinates and aggregate distributions safely. The current dataset exceeds the "
        f"in-memory threshold ({MAX_IN_MEMORY_SIZE_MB} MB / 100,000 rows). "
        "To enable visualization, upload a smaller dataset or increase the memory threshold in `utils/config.py`."
    )

elif _viz_source_df is None or _viz_source_df.empty:
    st.info("⬆️ Load a valid dataset in Phase 1 to begin creating visualizations.")

else:
    st.caption(f"Active Visualization Source: **{_viz_source_label}** · {_viz_source_df.shape[0]:,} rows × {_viz_source_df.shape[1]:,} columns")

    # Inspect column types dynamically for safe UI controls
    _num_cols = [c for c in _viz_source_df.columns if pd.api.types.is_numeric_dtype(_viz_source_df[c].dtype)]
    _cat_cols = [c for c in _viz_source_df.columns if not pd.api.types.is_numeric_dtype(_viz_source_df[c].dtype) or _viz_source_df[c].nunique() <= 15]
    _all_cols = list(_viz_source_df.columns)

    chart_type = st.selectbox(
        "Select Chart Type",
        options=[
            "Histogram (Numerical Distribution)",
            "Box Plot (Distribution & Outliers)",
            "Bar Chart (Categorical Frequencies)",
            "Scatter Plot (Two Numerical Variables)",
            "Correlation Heatmap (Pairwise Relationships)",
            "Feature Comparison (Density & Box Comparison)",
            "Missing Values Chart (Data Quality Overview)",
        ],
        key="viz_chart_selector",
        help="Choose a visualization suited for your analytical inquiry.",
    )

    st.markdown("---")

    # Dynamic controls per chart type
    if chart_type == "Histogram (Numerical Distribution)":
        if not _num_cols:
            st.warning("⚠️ No numerical columns found in the dataset to plot a histogram.")
        else:
            c1, c2, c3 = st.columns([2, 1, 1])
            with c1:
                hist_col = st.selectbox("Numerical Feature", options=_num_cols, key="hist_col")
            with c2:
                hist_bins = st.slider("Bins Count", min_value=5, max_value=60, value=DEFAULT_HISTOGRAM_BINS, step=5, key="hist_bins")
            with c3:
                hist_kde = st.checkbox("Show KDE Curve", value=True, key="hist_kde")

            if st.button("📊 Render Histogram", type="primary", key="btn_render_hist"):
                fig, note = create_histogram(_viz_source_df, hist_col, bins=hist_bins, kde=hist_kde)
                if fig:
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
                    st.caption(f"ℹ️ {note}")
                else:
                    st.error(f"❌ Could not generate histogram: {note}")

    elif chart_type == "Box Plot (Distribution & Outliers)":
        if not _num_cols:
            st.warning("⚠️ No numerical columns found in the dataset to plot a box plot.")
        else:
            c1, c2 = st.columns(2)
            with c1:
                box_col = st.selectbox("Numerical Feature", options=_num_cols, key="box_col")
            with c2:
                box_group = st.selectbox(
                    "Optional Grouping Feature (Categorical)",
                    options=["None"] + _cat_cols,
                    key="box_group",
                )
                box_group_val = None if box_group == "None" else box_group

            if st.button("📊 Render Box Plot", type="primary", key="btn_render_box"):
                fig, note = create_box_plot(_viz_source_df, box_col, group_by=box_group_val)
                if fig:
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
                    st.caption(f"ℹ️ {note}")
                else:
                    st.error(f"❌ Could not generate box plot: {note}")

    elif chart_type == "Bar Chart (Categorical Frequencies)":
        if not _all_cols:
            st.warning("⚠️ No columns available in the dataset.")
        else:
            c1, c2 = st.columns([2, 1])
            with c1:
                bar_col = st.selectbox("Feature to Count", options=_cat_cols if _cat_cols else _all_cols, key="bar_col")
            with c2:
                bar_max_cats = st.slider("Max Categories to Show", min_value=5, max_value=40, value=DEFAULT_MAX_BAR_CATEGORIES, step=5, key="bar_max_cats")

            if st.button("📊 Render Bar Chart", type="primary", key="btn_render_bar"):
                fig, note = create_bar_chart(_viz_source_df, bar_col, max_categories=bar_max_cats)
                if fig:
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
                    st.caption(f"ℹ️ {note}")
                else:
                    st.error(f"❌ Could not generate bar chart: {note}")

    elif chart_type == "Scatter Plot (Two Numerical Variables)":
        if len(_num_cols) < 2:
            st.warning("⚠️ Scatter plot requires at least 2 numerical columns.")
        else:
            c1, c2, c3 = st.columns(3)
            with c1:
                scat_x = st.selectbox("X-Axis Feature", options=_num_cols, index=0, key="scat_x")
            with c2:
                default_y_idx = 1 if len(_num_cols) > 1 else 0
                scat_y = st.selectbox("Y-Axis Feature", options=_num_cols, index=default_y_idx, key="scat_y")
            with c3:
                scat_hue = st.selectbox("Optional Color Hue (Grouping)", options=["None"] + _cat_cols, key="scat_hue")
                scat_hue_val = None if scat_hue == "None" else scat_hue

            if st.button("📊 Render Scatter Plot", type="primary", key="btn_render_scat"):
                fig, note = create_scatter_plot(
                    _viz_source_df,
                    scat_x,
                    scat_y,
                    hue_col=scat_hue_val,
                    sample_limit=DEFAULT_SCATTER_SAMPLE_LIMIT,
                )
                if fig:
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
                    st.caption(f"ℹ️ {note}")
                else:
                    st.error(f"❌ Could not generate scatter plot: {note}")

    elif chart_type == "Correlation Heatmap (Pairwise Relationships)":
        if len(_num_cols) < 2:
            st.warning("⚠️ Correlation heatmap requires at least 2 numerical columns.")
        else:
            c1, c2 = st.columns(2)
            with c1:
                heat_method = st.selectbox("Correlation Method", options=["pearson", "spearman", "kendall"], key="heat_method")
            with c2:
                heat_annot = st.checkbox("Show Correlation Values (Annotate)", value=True, key="heat_annot")

            st.info(
                "ℹ️ **Statistical Principle:** Correlation quantifies linear or monotonic relationships. "
                "**Correlation does not imply causation.**"
            )

            if st.button("📊 Render Correlation Heatmap", type="primary", key="btn_render_heat"):
                fig, note = create_correlation_heatmap(_viz_source_df, method=heat_method, annot=heat_annot)
                if fig:
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
                    st.caption(f"ℹ️ {note}")
                else:
                    st.error(f"❌ Could not generate correlation heatmap: {note}")

    elif chart_type == "Feature Comparison (Density & Box Comparison)":
        if len(_num_cols) < 2:
            st.warning("⚠️ Feature comparison requires at least 2 numerical columns.")
        else:
            c1, c2 = st.columns(2)
            with c1:
                comp_c1 = st.selectbox("First Numerical Feature", options=_num_cols, index=0, key="comp_c1")
            with c2:
                default_comp_idx = 1 if len(_num_cols) > 1 else 0
                comp_c2 = st.selectbox("Second Numerical Feature", options=_num_cols, index=default_comp_idx, key="comp_c2")

            if st.button("📊 Render Feature Comparison", type="primary", key="btn_render_comp"):
                fig, note = create_feature_comparison_plot(_viz_source_df, comp_c1, comp_c2)
                if fig:
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
                    st.caption(f"ℹ️ {note}")
                else:
                    st.error(f"❌ Could not generate comparison plot: {note}")

    elif chart_type == "Missing Values Chart (Data Quality Overview)":
        st.write("Examine data completeness and missing-value percentages across all columns.")
        if st.button("📊 Render Missing Values Chart", type="primary", key="btn_render_miss"):
            fig, note = create_missing_values_chart(_viz_source_df)
            if fig:
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
                st.caption(f"ℹ️ {note}")
            else:
                st.error(f"❌ Could not generate missing values chart: {note}")

st.divider()


# ==============================================================================
# PHASE 5 — AI DATA ANALYST AGENT
# ==============================================================================
st.header("🤖 AI Data Analyst Agent", divider="gray")
st.write(
    "Synthesize comprehensive statistical insights, distribution characteristics, associative patterns, "
    "and evidence-based analytical inquiries from dataset profiling and Phase 3 EDA metrics."
)

_analyst_profile = st.session_state.get("dataset_profile")
_analyst_prep = st.session_state.get("preprocessing_summary")
_analyst_eda = st.session_state.get("eda_results")
_analyst_is_chunked = _analyst_profile is not None and _analyst_profile.get("processing_mode") == "Chunk-Based"

if _analyst_profile is None:
    st.info("📂 Please upload and profile a dataset in **Phase 1** above to activate the AI Data Analyst Agent.")

else:
    # Memory and EDA state advisories
    if _analyst_is_chunked:
        st.info(
            "ℹ️ **Chunk-Based Dataset Active:** The AI Data Analyst Agent is operating on streaming profile "
            "metrics. Full bivariate correlation and distribution tail analyses are limited to in-memory datasets "
            "to protect single-node host RAM."
        )

    if _analyst_eda is None and not _analyst_is_chunked:
        st.warning(
            "💡 **EDA Recommendation:** Phase 3 Statistical EDA has not yet been computed for this dataset. "
            "The AI Analyst Agent can generate structural health insights now, but running EDA in Phase 3 first "
            "will unlock distribution skewness, IQR outlier flags, and correlation findings."
        )

    # Trigger button
    col_btn, col_info = st.columns([2, 3])
    with col_btn:
        _run_analyst = st.button(
            "⚡ Generate AI Analyst Report",
            type="primary",
            use_container_width=True,
            key="btn_run_ai_analyst",
        )

    if _run_analyst:
        with st.spinner("AI Data Analyst Expert System synthesizing evidence-based findings…"):
            report_payload = generate_ai_analyst_report(
                profile=_analyst_profile,
                prep_summary=_analyst_prep,
                eda_results=_analyst_eda,
            )
            st.session_state.analyst_insights = report_payload
            st.success("✅ AI Data Analyst Report generated successfully!")

    # Display report if available in session state
    insights = st.session_state.get("analyst_insights")
    if insights is not None:
        health = insights["health"]
        dist = insights["distributions"]
        corr = insights["correlations"]
        risks = insights["risks"]
        hypotheses = insights["hypotheses"]

        st.markdown(f"### 📋 Executive Assessment: `{insights['dataset_name']}`")

        # Top Metric Cards
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Health Score", f"{health['health_score']}/100", delta=health["health_tier"])
        m2.metric("Data Completeness", f"{health['completeness_pct']}%")
        m3.metric("Observed Rows", f"{health['key_metrics']['total_rows']:,}")
        m4.metric("Risk Rating", risks["risk_level"])

        st.markdown("---")

        # Tabbed Analyst Views
        tab_health, tab_dist, tab_corr, tab_risks, tab_hyp = st.tabs([
            "🏥 Health & Composition",
            "📊 Distribution & Anomalies",
            "🔗 Associative Patterns",
            "⚠️ Quality Risks & Mitigations",
            "💡 Hypotheses & Inquiries",
        ])

        with tab_health:
            st.subheader("Dataset Health & Structural Findings")
            for item in health["narrative"]:
                st.markdown(f"- {item}")

        with tab_dist:
            st.subheader("Distributional Skewness & Outliers")
            for item in dist["findings"]:
                st.markdown(f"- {item}")
            if dist["skewed_features"]:
                with st.expander("Identified Asymmetric Features", expanded=False):
                    st.dataframe(pd.DataFrame(dist["skewed_features"]), use_container_width=True)

        with tab_corr:
            st.subheader("Pairwise Correlations & Multicollinearity")
            st.caption("Statistical Principle: Correlation measures simultaneous variation; it does not substantiate causation.")
            for item in corr["findings"]:
                st.markdown(f"- {item}")

        with tab_risks:
            st.subheader("Data Quality Observations & Recommendations")
            st.markdown(f"**Identified Quality Issues ({len(risks['flagged_issues'])}):**")
            for item in risks["flagged_issues"]:
                st.markdown(f"- {item}")
            st.markdown("**Actionable Mitigations:**")
            for item in risks["recommendations"]:
                st.markdown(f"- {item}")

        with tab_hyp:
            st.subheader("Targeted Analytical Hypotheses")
            st.write("Evidence-based investigative avenues formulated from observed dataset properties:")
            for idx, hyp in enumerate(hypotheses, 1):
                with st.container(border=True):
                    st.markdown(f"**Hypothesis {idx}:** {hyp['hypothesis']}")
                    st.markdown(f"- *Rationale:* {hyp['rationale']}")
                    st.markdown(f"- *Recommended Verification:* `{hyp['suggested_analysis']}`")

        # Markdown Export Download Button
        st.markdown("---")
        c_dl, _ = st.columns([2, 2])
        with c_dl:
            st.download_button(
                label="📥 Download Full Analyst Report (.md)",
                data=insights["markdown_report"].encode("utf-8"),
                file_name=f"DataPilot_Analyst_Report_{insights['dataset_name']}.md",
                mime="text/markdown",
                use_container_width=True,
            )

st.divider()


# ==============================================================================
# PHASE 6 — NATURAL-LANGUAGE ANALYTICS ENGINE
# ==============================================================================
st.header("💬 Natural-Language Analytics", divider="gray")
st.write(
    "Query your dataset using plain-English questions. DataPilot translates inquiries into "
    "safe, deterministic analytical operations without generating or executing arbitrary code."
)

_nl_profile = st.session_state.get("dataset_profile")
_nl_prep_df = st.session_state.get("preprocessed_df")
_nl_raw_df = st.session_state.get("dataset_df")
_nl_eda = st.session_state.get("eda_results")
_nl_source_df = _nl_prep_df if _nl_prep_df is not None else _nl_raw_df
_nl_is_chunked = _nl_profile is not None and _nl_profile.get("processing_mode") == "Chunk-Based"

if _nl_profile is None:
    st.info("📂 Please upload and profile a dataset in **Phase 1** above to activate Natural-Language Analytics.")

else:
    available_cols = list(_nl_source_df.columns) if _nl_source_df is not None else _nl_profile.get("columns", [])

    if _nl_is_chunked:
        st.info(
            "ℹ️ **Chunk-Based Dataset Active:** Operating on exact streaming profile metadata. "
            "Available queries in chunk mode: Total Row Count and Missing Value Summaries. "
            "Individual column aggregations (mean, filter, top-n) require resident in-memory data to protect system RAM."
        )

    # Example question suggestions
    examples = get_supported_question_examples(available_cols)
    with st.expander("💡 Sample Inquiries you can ask", expanded=False):
        st.write("Click an example or type your own question below:")
        ex_cols = st.columns(2)
        for idx, ex in enumerate(examples):
            with ex_cols[idx % 2]:
                st.code(ex, language="text")

    # Question Input
    user_query = st.text_input(
        "Ask an analytical question about your dataset:",
        placeholder=f"e.g., {examples[0] if examples else 'What is the average sales?'}",
        key="nl_query_input_text",
    )

    col_ask, col_clear = st.columns([2, 5])
    with col_ask:
        _ask_btn = st.button("⚡ Ask Question", type="primary", use_container_width=True, key="btn_ask_nl")

    if _ask_btn and user_query:
        with st.spinner("Interpreting inquiry and executing safe analytical operation…"):
            intent = parse_nl_query(user_query, available_cols)
            result = execute_analytical_query(
                intent=intent,
                df=_nl_source_df,
                eda_results=_nl_eda,
                profile=_nl_profile,
            )
            st.session_state.nl_last_result = result

            # Log to query history (capped at NL_QUERY_MAX_HISTORY)
            history_item = {
                "query": user_query,
                "intent": intent.intent_id,
                "status": result.status,
                "answer": result.headline_answer,
                "operation": result.operation_performed,
            }
            if "nl_query_history" not in st.session_state:
                st.session_state.nl_query_history = []
            st.session_state.nl_query_history.insert(0, history_item)
            if len(st.session_state.nl_query_history) > NL_QUERY_MAX_HISTORY:
                st.session_state.nl_query_history = st.session_state.nl_query_history[:NL_QUERY_MAX_HISTORY]

    # Display Last Result
    last_res = st.session_state.get("nl_last_result")
    if last_res is not None:
        st.markdown("---")
        st.markdown("### 📋 Query Result")

        if last_res.status == "SUCCESS":
            st.success(f"**Answer:** {last_res.headline_answer}")
            m_c1, m_c2, m_c3 = st.columns(3)
            m_c1.metric("Operation", last_res.intent_id)
            m_c2.metric("Records Evaluated", f"{last_res.records_evaluated:,}")
            m_c3.metric("Nulls Excluded", f"{last_res.missing_excluded:,}")

            if last_res.operation_performed:
                st.caption(f"🔧 **Computation:** {last_res.operation_performed}")

            if last_res.advisory_notes:
                for note in last_res.advisory_notes:
                    st.info(f"ℹ️ {note}")

            if isinstance(last_res.detailed_data, pd.DataFrame) and not last_res.detailed_data.empty:
                st.dataframe(last_res.detailed_data, use_container_width=True)

        elif last_res.status == "REJECTED":
            st.warning(f"⚠️ {last_res.headline_answer}")
            st.info(
                "💡 **Tip:** Try phrasing questions simply, for example:\n"
                "- *'What is the average `<column>`?'*\n"
                "- *'How many rows where `<column>` > 100?'*\n"
                "- *'Show top 5 `<entity>` by `<column>'*\n"
                "- *'How many missing values in `<column>`?'*"
            )

    # Collapsible Query History Expander
    if st.session_state.get("nl_query_history"):
        with st.expander(f"🕒 Recent Inquiries Log ({len(st.session_state.nl_query_history)} queries)", expanded=False):
            for h in st.session_state.nl_query_history:
                st.markdown(f"**Q: {h['query']}**")
                status_icon = "✅" if h["status"] == "SUCCESS" else "⚠️"
                st.caption(f"{status_icon} [{h['intent']}] {h['answer']}")
                st.divider()

st.divider()


# ==============================================================================
# PROJECT ARCHITECTURE & ROADMAP
# ==============================================================================
st.subheader("Project Architecture & Modular Roadmap")
st.write(
    "DataPilot 2.0 is developed incrementally. Completed modules are active above, "
    "while subsequent modules will be integrated stage by stage:"
)

# Display modular status cards in a 3-column grid
col1, col2, col3 = st.columns(3)

with col1:
    with st.container(border=True):
        st.markdown("### 1. Dataset Ingestion")
        st.success("Status: Completed (Phase 1)")
        st.write("Validation, memory-aware chunked loading, and structural profiling for CSV datasets.")

    with col1:
        with st.container(border=True):
            st.markdown("### 4. Data Visualization")
            st.success("Status: Completed (Phase 4)")
            st.write("Interactive visualizations including distributions, correlation heatmaps, box plots, and scatter charts.")

    with col1:
        with st.container(border=True):
            st.markdown("### 7. Voice Interaction")
            st.info("Status: Planned (Next Module — Phase 7)")
            st.write("Speech-to-text input and text-to-speech feedback for hands-free analytics queries and summaries.")

with col2:
    with col2:
        with st.container(border=True):
            st.markdown("### 2. Data Preprocessing")
            st.success("Status: Completed (Phase 2)")
            st.write("Automated handling of missing values, duplicate records, categorical encoding, scaling, and outlier treatment.")

    with col2:
        with st.container(border=True):
            st.markdown("### 5. AI Data Analyst Agent")
            st.success("Status: Completed (Phase 5)")
            st.write("Evidence-based statistical synthesis, data health scoring, distribution anomalies, and hypothesis generation.")

    with col2:
        with st.container(border=True):
            st.markdown("### 8. Predictive Analytics")
            st.caption("Status: Planned")
            st.write("Automated baseline machine learning models for classification and regression tasks.")

with col3:
    with col3:
        with st.container(border=True):
            st.markdown("### 3. Exploratory Analysis")
            st.success("Status: Completed (Phase 3)")
            st.write(
                "Descriptive statistics, column type classification, outlier analysis, "
                "pairwise correlation, and missing-value pattern reporting."
            )

    with col3:
        with st.container(border=True):
            st.markdown("### 6. AI Natural Language Query & Insights")
            st.success("Status: Completed (Phase 6)")
            st.write("Deterministic natural-language querying over structured datasets without external code execution.")

    with col3:
        with st.container(border=True):
            st.markdown("### 9. Report Generation")
            st.caption("Status: Planned")
            st.write("Comprehensive PDF report generation compiling metrics, visual charts, and AI-generated insights.")

st.divider()

# Footer
st.caption("DataPilot 2.0 | Final Year B.Tech AI & Data Science Project | Phase 6 Completed")


