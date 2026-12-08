# DataPilot 3.0 — Full-Stack Web App

> The Streamlit page has been replaced by a **FastAPI backend + custom single-page frontend**.
> All analytics logic in `modules/` is unchanged and reused. The old Streamlit UI still runs as `app.py`.

## Run it
```bash
pip install -r requirements.txt
python run.py            # opens http://127.0.0.1:8000
```
Works offline: charts, fonts and icons are bundled in `web/vendor`.

## What's new
| Area | Highlights |
| :--- | :--- |
| **Shell** | Sidebar workflow with progress dots, dark/light theme, `Ctrl+K` command palette, responsive layout |
| **Overview** | Drag-and-drop upload, KPI cards, completeness ring, column cards with sparklines, searchable/sortable/paginated data explorer |
| **Data Studio** | Toggle-based pipeline builder, before/after KPIs, execution log, imputation/outlier/encoding tabs, CSV download |
| **Insights** | Descriptive stats, interactive correlation heatmap (Pearson/Spearman/Kendall), strong-pair meters, category top values, outliers, missing patterns |
| **Visualize** | 7 interactive chart types that redraw live (histogram+KDE, box, bar, scatter+trend, heatmap, compare, missing), PNG export |
| **AI Analyst** | Health ring, executive assessment, risks and fixes, hypotheses, Markdown export |
| **Ask Data** | Chat-style NL queries, suggestion chips, **voice input (Phase 7)** via the browser Speech API, optional spoken answers |
| **Predictive Analytics** *(Phase 8)* | Choose target/task/features, train Linear/Tree/Forest (or Logistic) models, test-set metrics vs a naive baseline, same-split model comparison, prediction form, leakage warnings, explainability |
| **Report** *(Phase 9)* | Configurable report (title, dataset, description, author, sections) built only from results you have actually produced; safe sandboxed preview; download as **PDF** (title page, contents, page numbers, charts), **HTML** or **CSV** (one table or a ZIP). Sections with no results are marked "not generated" |

Voice input needs Chrome or Edge.

## Architecture
```
run.py                     start the server
server/                    FastAPI backend (main.py, charts.py, predict.py, report.py, serialize.py)
web/                       frontend, no build step (index.html, css/app.css, js/main.js, js/views/*.js, vendor/)
modules/, utils/           original analytics engine (unchanged)
app.py                     legacy Streamlit UI (optional)
```
Interactive API docs: `http://127.0.0.1:8000/docs`.

---

# Original documentation (DataPilot 2.0)

# DataPilot 2.0
### AI-Powered Voice-Enabled Data Analytics and Insight Generation System

---

## 1. Project Overview
**DataPilot 2.0** is an interactive, voice-enabled exploratory data analytics system designed to automate and simplify end-to-end data science workflows. The system allows users to upload structured datasets, perform automated cleaning and preprocessing, visualize key data distributions and relationships, query datasets using natural language and voice, obtain automated AI-generated narrative insights, train predictive baseline models, and export comprehensive summary reports.

Developed as a final-year B.Tech project in Artificial Intelligence and Data Science.

---

## 2. Project Objectives
- **Automated Workflow**: Reduce manual coding required for initial data assessment, cleaning, and exploratory data analysis (EDA).
- **Memory-Aware Ingestion**: Seamlessly adapt processing strategies between in-memory DataFrame operations and incremental chunked batching.
- **Interactive Visualizations**: Provide fast, interactive charts to inspect correlations, distributions, and outliers (Planned).
- **AI-Driven Insights**: Leverage Large Language Models (LLMs) to automatically explain patterns, detect anomalies, and suggest next actions (Planned).
- **Multimodal Interaction**: Voice-driven queries and optional spoken responses (Phase 7, implemented).
- **Decision Support & Reporting**: Generate downloadable analytical reports summarizing findings, metrics, and charts (Planned).

---

## 3. Current Implementation Status

| Phase / Module | Status | Description |
| :--- | :---: | :--- |
| **Phase 0: Project Initialization** | **Completed** | Clean modular directory structure, minimal Streamlit UI, dependency management. |
| **Phase 1: Dataset Upload & Profiling** | **Completed** | CSV validation, memory-aware chunked loading, and structural profiling dashboard. |
| **Phase 2: Automated Data Preprocessing** | **Completed** | Missing value imputation, deduplication, one-hot encoding, scaling, and IQR outlier detection. |
| **Phase 3: Exploratory Data Analysis (EDA)** | **Completed** | Descriptive statistics, cardinality, numerical IQR fences, correlation matrix, missing pattern matrix. |
| **Phase 4: Data Visualization** | **Completed** | Interactive distributions, box plots, bar charts, scatter plots, correlation heatmaps, feature comparisons. |
| **Phase 5: AI Data Analyst Agent** | **Completed** | Rule-based statistical expert system, data health score, distribution anomalies, and evidence-based hypotheses. |
| **Phase 6: AI Natural Language Query & Insights** | **Completed** | Deterministic natural-language querying over structured datasets using standard-library re and difflib. |
| **Phase 7: Advanced Voice-Based Interaction** | **Completed** (browser-verified with mocked speech APIs; real-microphone testing via `docs/implementation/phase_7/MANUAL_TEST_CHECKLIST.md`) | Browser speech-to-text with review-before-run, language selector, optional spoken answers, privacy consent. |
| **Phase 8: Predictive Analytics** | **Completed** (283 Python tests, 30 Node tests, 52 browser checks) | Interactive regression/classification with leakage-safe sklearn pipelines, evaluation, comparison, prediction and explainability. In-memory models; chunk-based datasets are not supported. |
| **Phase 9: Automated Report Generation** | **Completed** (85 Phase 9 tests; 367 of 368 Python tests pass, 40 Node tests, 74 browser checks) | PDF / HTML / CSV reports from real session results, escaped and sandboxed. Adds the `reportlab` dependency. One earlier Phase 8 guard test that asserts "Phase 9 not started" now fails by design (see `docs/implementation/phase_9/IMPLEMENTATION.md` §9). |

---

## 4. Project Directory Structure

```text
DATAPILOT/
│
├── app.py                   # Main Streamlit application entrypoint
├── requirements.txt         # Project dependencies for the current phase
├── README.md                # Project documentation and guide
│
├── data/                    # Storage directory for sample and uploaded datasets
│   ├── .gitkeep
│   └── sample_sales.csv     # Sample sales dataset for immediate testing
│
├── modules/                 # Functional modules package
│   ├── __init__.py
│   ├── dataset_loader.py    # CSV validation, loading strategies & profiling logic
│   ├── preprocessor.py      # Automated preprocessing, imputation, scaling & outlier logic
│   ├── eda.py               # Statistical exploratory data analysis & correlation logic
│   ├── visualizer.py        # Interactive charts (distributions, heatmaps, scatter, box, bar)
│   ├── ai_analyst.py        # AI Data Analyst Agent: health scoring, anomaly & hypothesis synthesis
│   └── nl_query.py          # Natural-Language Analytics: deterministic regex/difflib query engine
│
├── utils/                   # Shared utility functions and configuration
│   ├── __init__.py
│   └── config.py            # Centralized engineering thresholds and parameters
│
├── tests/                   # Verification and test suites
│   ├── test_stage2.py       # Automated unit tests for Phase 1
│   ├── test_phase2.py       # Automated unit tests for Phase 2
│   ├── test_phase3.py       # Automated unit tests for Phase 3
│   ├── test_phase4.py       # Automated unit tests for Phase 4
│   ├── test_phase5.py       # Automated unit tests for Phase 5
│   └── test_phase6.py       # Automated unit tests for Phase 6
│
└── reports/                 # Output directory for generated PDF reports (Future phase)
    └── .gitkeep
```

---

## 5. STAGE 2 — DATASET UPLOAD, VALIDATION, PROFILING & MEMORY-AWARE PROCESSING

### 1. Objective
Establish a robust, fail-safe ingestion and profiling engine for CSV datasets that gracefully balances memory safety and operational transparency.

### 2. Features Implemented
- **CSV Format & Integrity Validation**: Verifies file existence, `.csv` extension, non-empty payload, and non-whitespace readable streams.
- **Encoding Auto-Detection & Fallback**: Handles UTF-8 encoded files and gracefully falls back to Latin-1 / Windows-1252 if decoding errors occur.
- **Memory-Aware Strategy Selector**: Analyzes file size against configurable engineering thresholds to route processing between In-Memory mode and Chunk-Based mode.
- **Comprehensive Structural Profiling**:
  - Exact row count and column count
  - Memory consumption (in-memory footprint or file size)
  - First-N rows data preview (default 5 rows)
  - Column schema and data types mapping
  - Missing-value count and percentage per column
  - Total missing cells and overall dataset missing percentage
  - Column classification (Numerical, Categorical, Datetime-like, and Boolean)
  - Duplicate row detection (exact count for in-memory datasets)
- **Safe Input Execution**: Interprets CSV content purely as data; no `eval()`, `exec()`, or dynamic code execution is permitted.
- **Streamlit Session State Integration**: Persists loaded profiles across UI re-renders to prevent redundant, expensive re-reads of the uploaded file.

### 3. Dataset Ingestion Flow
```
User Uploads CSV
       │
       ▼
validate_uploaded_file() ──[Invalid]──► Display Streamlit Error Notice
       │
    [Valid]
       │
       ▼
determine_processing_mode()
       │
       ├─ File Size <= Threshold (e.g. 25 MB) ──► load_dataset() [In-Memory] ──► profile_dataset()
       │                                                                                │
       └─ File Size > Threshold (or Forced)   ──► load_large_dataset_in_chunks() ───────┤
                                                                                        ▼
                                                                           Streamlit Dashboard Render
```

### 4. Memory-Aware Strategy
Engineering thresholds are centralized in `utils/config.py`:
- `MAX_IN_MEMORY_SIZE_MB = 25.0` (Default threshold in Megabytes)
- `MAX_IN_MEMORY_ROWS = 100_000` (Recommended row limit)
- `DEFAULT_CHUNK_SIZE = 10_000` (Rows processed per batch in chunked mode)
- `PREVIEW_ROW_LIMIT = 5` (Number of sample rows displayed)

### 5. Small/Medium Dataset Handling
- Datasets under the memory threshold are ingested via `pd.read_csv()`.
- Loaded once into a Pandas DataFrame and stored in Streamlit session state.
- Supports exact duplicate detection via `df.duplicated().sum()`.
- Calculates exact memory footprint via `df.memory_usage(deep=True)`.

### 6. Large Dataset Handling
- Datasets exceeding the threshold are streamed incrementally via `pd.read_csv(..., chunksize=DEFAULT_CHUNK_SIZE)`.
- Chunks are processed sequentially: row counts and missing value totals are accumulated into aggregate structures, and each chunk is released immediately from RAM (`del chunk`).
- Preview is constrained strictly to the first 5 rows of the initial chunk.
- The entire dataset is never retained simultaneously in memory.

### 7. Supported File Types
- **Currently Supported**: Comma-Separated Values (`.csv`).
- Additional formats (Excel `.xlsx`, JSON) are architectural candidates for future stages.

### 8. Error Handling
- **Missing or Non-CSV Files**: Flagged with user-friendly error messages without raising unhandled exceptions.
- **Empty Files (0 Bytes or Whitespace Only)**: Detected before parsing to prevent parser crashes.
- **Malformed / Inconsistent Delimiters**: Caught via `pd.errors.ParserError` with clean UI notices.
- **Encoding Issues**: Automatic fallback prevents `UnicodeDecodeError`.
- **Closed Stream Safety**: I/O buffer pointers are checked before reset operations.

### 9. Current Limitations
> [!IMPORTANT]
> The current implementation provides memory-aware CSV processing using Pandas and chunk-based processing for larger datasets. It is not a distributed Big Data processing system.
>
> - **Duplicate Detection on Chunked Datasets**: Cross-chunk duplicate detection requires retaining large hash sets in RAM, which conflicts with low-memory guarantees. Exact duplicate calculation is deferred to an optimized processing stage for chunked files.
> - **No Distributed Storage**: Operates on single-node local execution. Very massive multi-gigabyte files exceeding local disk/IO capabilities are beyond current scope.
> - **No In-Place Type Mutation**: Datetime columns are recognized for profiling purposes only; explicit datatype conversion is reserved for Stage 3 (Preprocessing).

### 10. Testing Performed
Automated unit test suite (`tests/test_stage2.py`) covers:
1. Small valid CSV ingestion, preview, and profiling (`test_01_small_valid_csv`) — **PASSED**
2. Accurate missing value count and percentage tracking (`test_02_csv_with_missing_values`) — **PASSED**
3. Exact duplicate row detection (`test_03_csv_with_duplicates`) — **PASSED**
4. Graceful handling of malformed/corrupted CSV structure (`test_04_malformed_csv`) — **PASSED**
5. Detection and rejection of 0-byte and whitespace-only files (`test_05_empty_csv`) — **PASSED**
6. Incremental chunked processing on 25,000-row simulated dataset (`test_06_simulated_large_dataset_chunks`) — **PASSED**
7. Immediate rejection of non-CSV file extensions (`test_07_non_csv_rejection`) — **PASSED**
8. Non-UTF-8 (Latin-1) encoding automatic fallback (`test_08_encoding_fallback_latin1`) — **PASSED**

---

## 6. PHASE 2 — AUTOMATED DATA PREPROCESSING

### 1. Objective
Transform validated raw datasets into clean, standardized, and machine-learning-ready formats through a controlled, explainable, and transparent preprocessing pipeline.

### 2. Features Implemented
- **Missing Value Analysis & Imputation**: Configurable median/mean imputation for numerical features and mode/constant imputation for categorical features.
- **Duplicate Row Management**: Automated detection of exact duplicate records with controlled, transparent removal.
- **Data Type Classification & Normalization**: Safe detection of numeric, categorical, boolean, and datetime-like columns with non-destructive datetime parsing.
- **Categorical One-Hot Encoding**: Converts categorical features into integer binary indicator columns with cardinality thresholds to prevent dimensionality explosion.
- **Numerical Standardization**: Standardizes numeric columns via `StandardScaler` ($z = (x - \mu) / \sigma$) with automatic exclusion of identifier columns.
- **Statistical Outlier Detection & Treatment**: Uses the Interquartile Range (IQR) technique ($[Q1 - 1.5 \times IQR, Q3 + 1.5 \times IQR]$) with strict separation between detection and removal.
- **Before / After Comparison**: Comprehensive tracking of rows, columns, missing values, duplicates, and outliers.
- **Interactive Streamlit UI**: User-friendly control panel with live metric comparison cards, tabbed diagnostic logs, and downloadable preprocessed CSV.

### 3. Missing-Value Handling
- **Numerical Columns**: Median imputation is used as the default to prevent distortion from extreme values (mean imputation available via settings).
- **Categorical Columns**: Mode imputation replaces nulls with the most frequent category (constant `"Missing"` available via settings).
- **All-Missing Fallback**: Columns where all entries are null cleanly fall back to `0.0` or `"Missing"` without runtime warnings.
- **Logging**: Every imputed column records missing counts before/after, strategy used, and the exact imputed value.

### 4. Duplicate Handling
- Exact duplicates are detected using `df.duplicated().sum()`.
- Removal is executed via `df.drop_duplicates()` while preserving the pristine original dataset in memory.
- Exact rows removed are tracked and displayed in the before/after summary.

### 5. Data-Type Handling
- Columns are classified into Numerical, Categorical, Datetime-like, and Boolean categories.
- Columns containing recognizable date/time formats are safely parsed to `datetime64[ns]` if at least 80% of entries resolve validly.
- No aggressive, unexplainable type conversions are applied.

### 6. Categorical Encoding
- Categorical features are converted to binary dummy columns (`0` or `1`) using one-hot encoding.
- **Cardinality Protection**: Columns with unique categories exceeding `max_cardinality` (default: 50) are skipped to prevent memory bloat and column explosion.

### 7. Numerical Scaling
- Uses Scikit-learn's `StandardScaler` to transform features to have zero mean and unit variance.
- **Identifier Exclusion**: ID-like columns (e.g. `order_id`, `id`, `customer_id`) and zero-variance columns are automatically identified and skipped.
- Intended primarily for downstream distance-based machine learning algorithms.

### 8. Outlier Detection
- Computed per numerical column using IQR:
  $$\text{IQR} = Q3 - Q1$$
  $$\text{Lower Bound} = Q1 - 1.5 \times \text{IQR}$$
  $$\text{Upper Bound} = Q3 + 1.5 \times \text{IQR}$$
- **Controlled Removal**: Outlier detection is run automatically, but outlier row removal is **disabled by default** to preserve natural data distributions unless explicitly enabled by the user.

### 9. Preprocessing Pipeline Sequence
```
Pristine Validated DataFrame
            │
            ▼
1. Column Type Normalization (Safe Datetime Conversion)
            │
            ▼
2. Duplicate Removal (if enabled)
            │
            ▼
3. Missing Value Imputation (Median / Mode)
            │
            ▼
4. Numerical Outlier Detection (IQR)
            │
            ▼
5. Outlier Removal (if explicitly enabled)
            │
            ▼
6. Categorical One-Hot Encoding (with Cardinality Guard)
            │
            ▼
7. Numerical Standardization (StandardScaler, IDs Excluded)
            │
            ▼
Final Preprocessed DataFrame & Structured Summary
```

### 10. Before/After Summary
The system reports exact metrics before and after execution:
- Total Rows, Total Columns, Total Missing Cells, Duplicate Rows, and Outliers Detected/Removed.
- A dedicated comparison table and detailed tabbed execution log are rendered in the UI.

### 11. Memory Considerations
> [!IMPORTANT]
> The current implementation provides memory-aware CSV processing using Pandas and chunk-based processing for larger datasets. It is not a distributed Big Data processing system.
>
> - **In-Memory Preprocessing**: Automated in-memory preprocessing transformations (scaling, one-hot encoding, and global imputation) are applied to datasets loaded in In-Memory mode (<= 25 MB).
> - **Chunk-Based Handling**: For datasets streamed in chunks, full in-memory preprocessing is deferred, and a clear notification is displayed explaining that operations are limited to the available memory-aware pipeline to protect single-node RAM.

### 12. Error Handling
- Empty DataFrames and zero-row inputs are handled safely without unhandled exceptions.
- Constant numerical columns (zero standard deviation) and all-missing columns are trapped gracefully.
- ID columns and high-cardinality strings are protected from invalid transformations.

### 13. Testing Performed
Automated test suite (`tests/test_phase2.py`) covers:
1. `test_01_missing_numerical_imputation`: Median imputation on numeric features. (**PASSED**)
2. `test_02_missing_categorical_imputation`: Mode imputation on categorical features. (**PASSED**)
3. `test_03_duplicate_detection_and_removal`: Duplicate detection and removal tracking. (**PASSED**)
4. `test_04_categorical_encoding`: One-hot dummy creation with cardinality threshold. (**PASSED**)
5. `test_05_numerical_scaling`: StandardScaler transformation with identifier exclusion. (**PASSED**)
6. `test_06_outlier_detection_and_removal`: IQR outlier detection and controlled filtering. (**PASSED**)
7. `test_07_clean_dataset_pipeline`: End-to-end execution on clean datasets. (**PASSED**)
8. `test_08_edge_cases`: Constant columns, all-missing columns, empty DataFrame. (**PASSED**)
9. `test_09_phase1_regression_test`: Verification that Phase 1 ingestion & profiling are unbroken. (**PASSED**)

### 14. Current Limitations
- **No Distributed Preprocessing**: Operates on single-node Pandas/NumPy execution; does not use Spark or Dask.
- **Encoding Strategy**: One-hot encoding is currently provided; frequency encoding or target encoding is deferred to future modeling stages.
- **Outlier Imputation**: Currently supports outlier detection and filtering; winsorization/capping can be explored in future modeling modules.

---

## 7. PHASE 3 — STATISTICAL EXPLORATORY DATA ANALYSIS (EDA)

### 1. Objective
Provide a robust, read-only statistical exploratory data analysis pipeline that inspects distributions, computes rigorous numerical summaries, detects statistical outliers via IQR, classifies column structures, evaluates pairwise feature correlations, maps missing-value patterns, and generates actionable analytical summaries without mutating the underlying dataset.

### 2. Features Implemented
- **Read-Only Architecture**: All operations are strictly non-mutating with respect to the input DataFrame, working on defensive copies when necessary.
- **Analytical Column Classification (`detect_eda_column_types`)**:
  - Automatically identifies continuous numerical columns, categorical features, datetime attributes, constant features (zero variance), and high-cardinality text/ID fields.
- **Comprehensive Descriptive Statistics (`calculate_descriptive_statistics`)**:
  - Calculates non-null count, missing count, missing percentage, arithmetic mean, standard deviation, minimum, 25th percentile (Q1), median (50th percentile), 75th percentile (Q3), maximum, skewness, and kurtosis.
  - Automatically flags highly skewed features where $|\text{skewness}| > 1.0$ for transformation planning.
- **Categorical & Cardinality Analysis (`analyze_categorical_columns`)**:
  - Measures unique categories, missing ratios, top frequent category, top frequency count, and percentage distribution.
  - Extracts top-10 frequency distributions for every categorical column.
- **Numerical Feature & IQR Outlier Profiling (`analyze_numerical_features`)**:
  - Computes exact first quartile ($Q_1$), third quartile ($Q_3$), Interquartile Range ($\text{IQR} = Q_3 - Q_1$), lower fence ($Q_1 - 1.5 \times \text{IQR}$), and upper fence ($Q_3 + 1.5 \times \text{IQR}$).
  - Quantifies outlier count and outlier percentage per feature without dropping data points.
- **Pairwise Correlation Engine (`calculate_correlation_matrix`)**:
  - Computes pairwise correlation matrices supporting Pearson, Spearman, and Kendall methods.
  - Defensively filters constant columns and features with insufficient observations to prevent NaN matrix degradation.
- **Strong Correlation Identification (`identify_strong_correlations`)**:
  - Traverses the strictly upper triangle of the correlation matrix to eliminate self-pairs ($A \leftrightarrow A$) and duplicate pairs ($A \leftrightarrow B$ vs $B \leftrightarrow A$).
  - Filters pairs meeting or exceeding the configurable threshold (default $|r| \ge 0.70$) and classifies association strength (`Very Strong`, `Strong`, `Moderate-Strong`).
  - Highlights multicollinearity risks while emphasizing the fundamental principle: **correlation does not imply causation**.
- **Missing Value Pattern Analysis (`analyze_missing_patterns`)**:
  - Evaluates dataset-wide missing cells, total cell matrix, dataset missing percentage, complete rows count, rows with missing values, complete columns, and fully missing (100% null) columns.
- **Executive Narrative Summary (`generate_eda_summary`)**:
  - Produces structured KPIs, bulleted analytical insights, and data quality warnings to seed downstream AI insight agents.
- **Interactive Streamlit Interface & CSV Export**:
  - Interactive controls for correlation method and threshold slider.
  - Formatted KPI scorecards, interactive dataframes, styled correlation heat-tables, and one-click CSV downloads for descriptive statistics and correlation matrices.

### 3. Testing Performed
Automated test suite (`tests/test_phase3.py`) verified 15 test routines:
1. `test_01_basic_classification`: Numerical, categorical, datetime classification. (**PASSED**)
2. `test_02_constant_column_detected`: Constant columns isolated from features. (**PASSED**)
3. `test_03_empty_dataframe`: Graceful handling of empty DataFrames. (**PASSED**)
4. `test_04_numerical_summary_accuracy`: Exact mean and median precision. (**PASSED**)
5. `test_05_no_numerical_columns_advisory`: Informative advisory when no numerical columns exist. (**PASSED**)
6. `test_06_cardinality_and_top_value`: Unique count, top value, and top frequency accuracy. (**PASSED**)
7. `test_07_no_categorical_columns_advisory`: Advisory message for numerical-only datasets. (**PASSED**)
8. `test_08_outlier_count_accuracy`: IQR fence outlier count calculation. (**PASSED**)
9. `test_09_matrix_shape_and_method`: Square correlation matrix generation and method verification. (**PASSED**)
10. `test_10_insufficient_columns_advisory`: Defensive advisory when $< 2$ valid numerical columns exist. (**PASSED**)
11. `test_11_upper_triangle_sorted_no_self_pairs`: No self-pairs, no duplicate pairs, sorted descending. (**PASSED**)
12. `test_12_missing_counts_and_overall_pct`: Per-column and dataset-wide missing calculations. (**PASSED**)
13. `test_13_summary_shape_and_findings`: Comprehensive executive summary generation. (**PASSED**)
14. `test_phase1_import`: Regression import test for Phase 1 `dataset_loader`. (**PASSED**)
15. `test_phase2_import`: Regression import test for Phase 2 `preprocessor`. (**PASSED**)

---

## 8. PHASE 4 — INTERACTIVE DATA VISUALIZATION

### 1. Objective
Provide a modular, non-mutating data visualization engine built on Matplotlib and Seaborn that enables interactive inspection of feature distributions, central tendencies, outliers, correlations, categorical frequencies, and missing data patterns across both raw and preprocessed datasets.

### 2. Features Implemented
- **Strict Non-Mutating Execution**: Every chart routine strictly operates on DataFrame copies or read-only views, preventing unintended modifications to downstream modeling data.
- **Defensive Input Validation (`_validate_dataframe`)**: Checks for `None`, non-DataFrame types, empty datasets (0 rows), non-existent columns, non-numeric data types where required, and zero-variance/constant features.
- **Implemented Chart Generators (`modules/visualizer.py`)**:
  1. `create_histogram(df, column, bins=20, kde=True)`: Plots continuous numerical distributions with automated mean/median vertical reference markers and defensive KDE disabling on constant-variance data.
  2. `create_box_plot(df, column, group_by=None)`: Displays five-number summaries and IQR outlier whiskers, supporting optional categorical grouping with high-cardinality truncation.
  3. `create_bar_chart(df, column, max_categories=20)`: Horizontal frequency bar chart with exact count and percentage annotations, sorted descending with category limitation guards.
  4. `create_scatter_plot(df, x_col, y_col, hue_col=None, sample_limit=5000)`: 2D feature interaction scatter plot displaying computed Pearson correlation coefficient ($r$), optional categorical hue, and transparent downsampling for responsive rendering.
  5. `create_correlation_heatmap(df, col_types=None, method="pearson", annot=True)`: Diverging coolwarm heatmap displaying pairwise correlation coefficients with defensive filtering of constant columns.
  6. `create_feature_comparison_plot(df, num_col1, num_col2)`: Dual-panel feature comparison combining normalized KDE density overlays with side-by-side boxplots.
  7. `create_missing_values_chart(df)`: Column-level missing percentage bar chart with data completeness status callouts.
- **Streamlit Interactive UI Integration**:
  - Automatically identifies and bounds to the preprocessed dataset (Phase 2 output) with seamless fallback to raw loaded data.
  - Dynamically populates column dropdowns filtering valid data types (numerical vs categorical).
  - Enforces single-node memory safety: Chunk-based datasets display an informative advisory warning rather than materializing large volumes into RAM.

### 3. Testing Performed
Automated test suite (`tests/test_phase4.py`) verified 15 test routines:
1. `test_01_histogram_valid`: Valid numerical histogram figure generation. (**PASSED**)
2. `test_02_histogram_non_numeric`: Graceful rejection of non-numeric columns for histograms. (**PASSED**)
3. `test_03_histogram_constant_column`: Safe handling of zero-variance constant columns. (**PASSED**)
4. `test_04_box_plot_valid`: Single-feature box plot generation with IQR whiskers. (**PASSED**)
5. `test_05_box_plot_grouped`: Categorically grouped box plot generation. (**PASSED**)
6. `test_06_bar_chart_valid`: Categorical frequency bar chart with count labels. (**PASSED**)
7. `test_07_bar_chart_category_limit`: Truncation and notification on high-cardinality categories. (**PASSED**)
8. `test_08_scatter_plot_valid`: 2D scatter plot with Pearson correlation coefficient calculation. (**PASSED**)
9. `test_09_scatter_plot_non_numeric_rejection`: Safe rejection of non-numeric coordinates. (**PASSED**)
10. `test_10_correlation_heatmap_valid`: Styled correlation matrix heatmap figure generation. (**PASSED**)
11. `test_11_correlation_heatmap_insufficient_cols`: Defensive rejection when $< 2$ numerical columns exist. (**PASSED**)
12. `test_12_missing_values_chart`: Complete and incomplete dataset missing value visualization. (**PASSED**)
13. `test_13_empty_dataframe_handling`: Zero-row / empty DataFrame graceful error handling across all 7 functions. (**PASSED**)
14. `test_14_source_dataframe_unmutated`: Strict non-mutation verification using `assert_frame_equal`. (**PASSED**)
15. `test_15_regression_imports`: Backward-compatibility regression verification for Phases 1, 2, and 3. (**PASSED**)

---

## 9. How to Run the Application

### Step 1: Navigate to the Workspace
```powershell
cd c:\Users\jnsge\OneDrive\Desktop\DATAPILOT
```

### Step 2: Install Required Dependencies
```powershell
pip install -r requirements.txt
```

### Step 3: Run the Complete Automated Test Suite
To discover and run all 79 unit tests across Phases 1–6:
```powershell
python -m unittest discover tests
```

Individual test suites can also be run independently:
```powershell
# Phase 1 Ingestion & Profiling Tests
python tests/test_stage2.py

# Phase 2 Automated Preprocessing Tests
python tests/test_phase2.py

# Phase 3 Statistical EDA Tests
python tests/test_phase3.py

# Phase 4 Interactive Visualization Tests
python tests/test_phase4.py

# Phase 5 AI Data Analyst Agent Tests
python tests/test_phase5.py

# Phase 6 Natural-Language Analytics Tests
python tests/test_phase6.py
```

### Step 4: Launch the Streamlit Web Application
```powershell
streamlit run app.py
```

The application opens automatically in your browser at:
```text
http://localhost:8501
```

Upload [`data/sample_sales.csv`](file:///c:/Users/jnsge/OneDrive/Desktop/DATAPILOT/data/sample_sales.csv) to test the live profiling, preprocessing, statistical EDA, and interactive data visualization workflows.
