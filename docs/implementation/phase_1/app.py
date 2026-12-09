"""
DataPilot 2.0
AI-Powered Voice-Enabled Data Analytics and Insight Generation System

Main Streamlit Application Entrypoint
Stage 2: Dataset Upload, Validation, Profiling & Memory-Aware Processing
"""

import streamlit as st
import pandas as pd

from utils.config import (
    MAX_IN_MEMORY_SIZE_MB,
    DEFAULT_CHUNK_SIZE,
    PREVIEW_ROW_LIMIT,
)
from modules.dataset_loader import (
    validate_uploaded_file,
    determine_processing_mode,
    load_dataset,
    load_large_dataset_in_chunks,
    profile_dataset,
    get_dataset_metadata,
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


# --- SIDEBAR COMPONENT ---
with st.sidebar:
    st.title("DataPilot 2.0")
    st.caption("AI & Voice-Enabled Data Analytics")
    st.divider()

    st.subheader("System Status")
    st.success("Status: Stage 2 Active")
    st.info("Active Module: Dataset Upload & Profiling Engine")

    # Display active dataset summary in sidebar if available
    if st.session_state.dataset_metadata is not None:
        st.divider()
        st.subheader("Active Dataset")
        meta = st.session_state.dataset_metadata
        st.markdown(f"**Name:** `{meta['dataset_name']}`")
        st.markdown(f"**Mode:** `{meta['processing_mode']}`")
        st.markdown(f"**Rows:** `{meta['row_count']:,}` | **Cols:** `{meta['col_count']}`")
        st.markdown(f"**File Size:** `{meta['file_size_mb']:.2f} MB`")

    st.divider()
    st.subheader("Pipeline Roadmap")
    st.markdown(
        """
        1. **Dataset Upload & Profiling** `[Completed (Stage 2)]`
        2. **Data Preprocessing** `[Next Module]`
        3. **Exploratory Data Analysis** `[Planned]`
        4. **Data Visualization** `[Planned]`
        5. **AI Natural Language Query** `[Planned]`
        6. **AI Insight Generation** `[Planned]`
        7. **Voice Interaction** `[Planned]`
        8. **Predictive Analytics** `[Planned]`
        9. **Report Generation** `[Planned]`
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
        st.success("Status: Completed (Stage 2)")
        st.write("Validation, memory-aware chunked loading, and structural profiling for CSV datasets.")

    with col1:
        with st.container(border=True):
            st.markdown("### 4. Data Visualization")
            st.caption("Status: Planned")
            st.write("Interactive visualizations including distributions, correlation heatmaps, and customizable charts.")

    with col1:
        with st.container(border=True):
            st.markdown("### 7. Voice Interaction")
            st.caption("Status: Planned")
            st.write("Speech-to-text input and text-to-speech feedback for hands-free analytics queries and summaries.")

with col2:
    with col2:
        with st.container(border=True):
            st.markdown("### 2. Data Preprocessing")
            st.info("Status: Planned (Next Module - Stage 3)")
            st.write("Automated handling of missing values, duplicate records, type casting, and outlier treatment.")

    with col2:
        with st.container(border=True):
            st.markdown("### 5. AI NL Query")
            st.caption("Status: Planned")
            st.write("Natural language querying against datasets powered by an LLM-assisted conversational interface.")

    with col2:
        with st.container(border=True):
            st.markdown("### 8. Predictive Analytics")
            st.caption("Status: Planned")
            st.write("Automated baseline machine learning models for classification and regression tasks.")

with col3:
    with col3:
        with st.container(border=True):
            st.markdown("### 3. Exploratory Analysis")
            st.caption("Status: Planned")
            st.write("Descriptive statistics, data types summary, missing value ratios, and cardinality analysis.")

    with col3:
        with st.container(border=True):
            st.markdown("### 6. AI Insight Generation")
            st.caption("Status: Planned")
            st.write("Automated narrative generation summarizing key trends, anomalies, and business takeaways.")

    with col3:
        with st.container(border=True):
            st.markdown("### 9. Report Generation")
            st.caption("Status: Planned")
            st.write("Comprehensive PDF report generation compiling metrics, visual charts, and AI-generated insights.")

st.divider()

# Footer
st.caption("DataPilot 2.0 | Final Year B.Tech AI & Data Science Project | Stage 2 Completed")
