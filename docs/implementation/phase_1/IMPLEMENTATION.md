# DataPilot 2.0 — Phase 1 Implementation Report
## Phase 1: Dataset Upload, Validation, Profiling & Memory-Aware Processing
*(Internally designated as Stage 2: Dataset Upload & Profiling)*

---

## 1. Phase Objective

The objective of **Phase 1** (Stage 2) was to construct a robust, production-grade dataset ingestion and profiling engine for **DataPilot 2.0**. The engine must:
1. Validate uploaded CSV datasets for format, extension, size, and readability before parsing.
2. Dynamically choose between full in-memory loading and incremental chunk-based processing based on file size and configurable engineering thresholds.
3. Handle encoding variations (UTF-8 with automatic fallback to Latin-1/Windows-1252) and malformed inputs gracefully without throwing unhandled exceptions.
4. Extract structural profiling metrics (dimensions, schema types, missing values, duplicates, column classification, and memory usage) without mutating underlying data.
5. Provide an interactive Streamlit dashboard allowing users to inspect datasets, configure memory thresholds for review demonstrations, and persist dataset state across UI re-renders.
6. Verify all ingestion requirements with an automated unit test suite.

---

## 2. Architecture

DataPilot 2.0 follows a strict modular separation of concerns:

```
┌─────────────────────────────────────────────────────────────┐
│                      Streamlit Frontend                     │
│                           (app.py)                          │
│   • File Uploader (.csv)                                    │
│   • Threshold & Chunk Controls Expander                     │
│   • Session State Management                                │
│   • Profiling Dashboard (Metrics, Preview, Categories, Schema) │
└──────────────────────────────┬──────────────────────────────┘
                               │ Calls
                               ▼
┌─────────────────────────────────────────────────────────────┐
│                 Dataset Ingestion & Profiler                │
│                 (modules/dataset_loader.py)                 │
│   • validate_uploaded_file()                                │
│   • determine_processing_mode()                             │
│   • load_dataset() [In-Memory]                              │
│   • load_large_dataset_in_chunks() [Chunk-Based]            │
│   • profile_dataset()                                       │
│   • detect_datetime_columns()                               │
│   • get_dataset_metadata()                                  │
└──────────────┬───────────────────────────────┬──────────────┘
               │ Reads                         │ Uses
               ▼                               ▼
┌──────────────────────────────┐ ┌──────────────────────────────┐
│        Configuration         │ │       Pandas / NumPy         │
│      (utils/config.py)       │ │     • read_csv (chunks)      │
│   • MAX_IN_MEMORY_SIZE_MB    │ │     • deep memory usage      │
│   • DEFAULT_CHUNK_SIZE       │ │     • heuristic date parsing │
│   • PREVIEW_ROW_LIMIT        │ │     • null / duplicate masks │
│   • SUPPORTED_EXTENSIONS     │ └──────────────────────────────┘
└──────────────────────────────┘
```

---

## 3. Data Flow

```text
User uploads CSV file via Streamlit file_uploader
                         │
                         ▼
        [Step 1] validate_uploaded_file()
          ├── Check file object is non-null
          ├── Verify extension is '.csv'
          ├── Verify file size > 0 bytes
          └── Verify sample bytes are non-whitespace readable text
                         │
              ┌──────────┴──────────┐
          [Invalid]              [Valid]
              │                     │
              ▼                     ▼
     Display Error Alert    [Step 2] determine_processing_mode()
     Reset Session State            │
              ┌─────────────────────┴─────────────────────┐
              │                                           │
      Size <= Threshold                           Size > Threshold
              │                                           │
              ▼                                           ▼
      [Mode: In-Memory]                          [Mode: Chunk-Based]
              │                                           │
    load_dataset()                             load_large_dataset_in_chunks()
      ├── UTF-8 read                             ├── Stream pd.read_csv(chunksize)
      └── Latin-1 fallback                       ├── UTF-8 read with Latin-1 fallback
              │                                  ├── First chunk: schema & preview
              ▼                                  ├── Accumulate row counts & null sums
    profile_dataset()                            └── Free RAM after each chunk (del chunk)
      ├── Dimension metrics                               │
      ├── Deep memory footprint                           │
      ├── Missing value counts & %                        │
      ├── Exact duplicate row count                       │
      └── Column category classification                  │
              │                                           │
              └─────────────────────┬─────────────────────┘
                                    │
                                    ▼
                         get_dataset_metadata()
                                    │
                                    ▼
                      Save to st.session_state:
                         ├── dataset_profile
                         ├── dataset_df (None if chunked)
                         ├── dataset_metadata
                         └── current_file_id
                                    │
                                    ▼
                      Render Dashboard in UI:
                         ├── Status & Processing Mode Callout
                         ├── 5 Key Metric Cards
                         ├── 5-Row Data Preview Table
                         ├── 4 Column Classification Badges
                         ├── Schema & Missing Values Table
                         └── Duplicate Records Callout
```

---

## 4. Files Created in Phase 1

1. **`modules/dataset_loader.py`**: Ingestion, validation, memory-aware loading strategies, structural profiling, and metadata extraction.
2. **`utils/config.py`**: Centralized engineering parameters and thresholds.
3. **`data/sample_sales.csv`**: Demonstration dataset with 16 rows, 8 columns, intentional missing values, duplicates, and mixed datatypes.
4. **`tests/test_stage2.py`**: Unit test suite with 8 tests verifying all Stage 2 requirements.

---

## 5. Files Modified in Phase 1

1. **`app.py`**: Integrated file uploader, memory threshold sliders, dual-mode loading triggers, session state caching, and full profile visualization dashboard.
2. **`README.md`**: Updated with Stage 2 specifications, data flow diagrams, operational guides, and test execution commands.
3. **`requirements.txt`**: Verified and locked dependencies (`streamlit>=1.30.0`, `pandas>=2.0.0`, `numpy>=1.24.0`).

---

## 6. Function-by-Function Explanation

### In `modules/dataset_loader.py`:

#### 1. `validate_uploaded_file(file_obj, filename=None, file_size_bytes=None) -> Tuple[bool, str, dict]`
- **Purpose**: First line of defense before parsing. Validates that the file exists, has a valid `.csv` extension, is greater than 0 bytes, and contains readable characters rather than pure whitespace or corrupt binary streams.
- **Parameters**: `file_obj` (stream or `UploadedFile`), `filename` (optional string), `file_size_bytes` (optional integer).
- **Processing**:
  - Resolves file name from attribute or parameter; validates extension against `SUPPORTED_FILE_EXTENSIONS`.
  - Determines file size via `.size` attribute or `seek(0, SEEK_END)` calculation.
  - Reads a 1024-byte sample to ensure content is non-whitespace and decodable.
  - Safely resets stream position with `seek(0)`.
- **Returns**: `(is_valid: bool, status_message: str, file_info: dict)`.

#### 2. `determine_processing_mode(file_size_bytes, threshold_mb=MAX_IN_MEMORY_SIZE_MB) -> str`
- **Purpose**: Compares dataset file size against a configurable threshold to determine processing strategy.
- **Parameters**: `file_size_bytes` (int), `threshold_mb` (float, default 25.0).
- **Processing**: Converts bytes to megabytes (`bytes / (1024 * 1024)`). If size exceeds `threshold_mb`, selects chunked mode; otherwise in-memory mode.
- **Returns**: `"In-Memory"` or `"Chunk-Based"`.

#### 3. `detect_datetime_columns(df, sample_size=5) -> list[str]`
- **Purpose**: Heuristically detects datetime-like columns without mutating existing DataFrame dtypes.
- **Parameters**: `df` (DataFrame), `sample_size` (int, default 5).
- **Processing**:
  - Checks if column is already `datetime64`.
  - For `object` or `string` columns: checks if column name matches date keywords (`date`, `time`, `year`, `timestamp`, `dob`, `created`, `updated`, `period`).
  - Samples first 5 non-null rows and attempts parsing with `pd.to_datetime(..., errors="coerce", format="mixed")`.
  - If all sample entries parse successfully and either the name matches or values contain delimiters (`-` or `/`), adds column to datetime list.
- **Returns**: List of datetime column name strings.

#### 4. `load_dataset(file_obj) -> Tuple[Optional[pd.DataFrame], Optional[str]]`
- **Purpose**: Loads small or medium CSV files directly into memory.
- **Parameters**: `file_obj` (file-like object).
- **Processing**:
  - Attempts `pd.read_csv(file_obj, encoding="utf-8")`.
  - If `UnicodeDecodeError` is raised, resets pointer and falls back to `pd.read_csv(file_obj, encoding="latin-1")`.
  - Catches `EmptyDataError`, `ParserError`, and general exceptions, returning user-friendly error messages.
  - Verifies that columns exist in the resulting DataFrame.
- **Returns**: `(df, None)` on success, or `(None, error_message)` on failure.

#### 5. `profile_dataset(df, dataset_name="", file_size_bytes=0) -> dict`
- **Purpose**: Computes structural profiling metrics on an in-memory DataFrame.
- **Parameters**: `df` (DataFrame), `dataset_name` (str), `file_size_bytes` (int).
- **Processing**:
  - Computes row and column counts.
  - Maps data types per column.
  - Computes missing counts and percentages per column and overall.
  - Computes exact duplicate row count using `df.duplicated().sum()`.
  - Classifies columns into numerical, categorical, boolean, and datetime-like.
  - Calculates true in-memory footprint using `df.memory_usage(deep=True).sum()`.
  - Extracts preview DataFrame of the first `PREVIEW_ROW_LIMIT` (5) rows.
- **Returns**: Profile dictionary.

#### 6. `load_large_dataset_in_chunks(file_obj, chunk_size=DEFAULT_CHUNK_SIZE, dataset_name="", file_size_bytes=0) -> Tuple[Optional[dict], Optional[str]]`
- **Purpose**: Incrementally streams large CSV files in batches without keeping the entire dataset in RAM.
- **Parameters**: `file_obj` (file-like object), `chunk_size` (int, default 10,000), `dataset_name` (str), `file_size_bytes` (int).
- **Processing**:
  - Iterates over chunks via `pd.read_csv(..., chunksize=chunk_size, encoding="utf-8", low_memory=False)` with Latin-1 fallback.
  - From Chunk 0: extracts schema, column names, column categories, and first 5 rows for preview.
  - For each chunk: aggregates total rows, accumulates missing counts per column, and immediately deletes chunk from memory (`del chunk`).
  - Sets `duplicate_count` to `None` with an informative notice that exact duplicate detection across millions of rows is deferred to avoid memory overflow.
- **Returns**: `(profile_dict, None)` on success, or `(None, error_message)` on failure.

#### 7. `get_dataset_metadata(profile: dict) -> dict`
- **Purpose**: Extracts compact summary metadata for session state and inter-module communication.
- **Parameters**: `profile` (dict).
- **Returns**: Dictionary with `dataset_name`, `row_count`, `col_count`, `processing_mode`, category counts, missing counts, duplicate counts, and memory footprint.

---

## 7. In-Memory Processing

When dataset size is $\le$ `MAX_IN_MEMORY_SIZE_MB`:
- Ingested via `pd.read_csv()` directly into a Pandas DataFrame.
- Preserved in `st.session_state.dataset_df` for subsequent stages (Stage 3 Preprocessing, Stage 4 EDA).
- Performs exact duplicate calculation: `int(df.duplicated().sum())`.
- Measures precise RAM consumption: `df.memory_usage(deep=True).sum() / (1024 * 1024)`.
- Fast, vector-accelerated profiling across all columns.

---

## 8. Chunk-Based Processing

When dataset size > `MAX_IN_MEMORY_SIZE_MB`:
- Ingested via `pd.read_csv(file_obj, chunksize=chunk_size)`.
- Memory conservation guarantees:
  - RAM consumption is capped at $\approx O(\text{chunk\_size} \times \text{columns})$.
  - Every batch is deleted immediately with `del chunk`.
  - Full dataset DataFrame is NOT stored in `st.session_state` (`st.session_state.dataset_df = None`), protecting the browser and server memory.
- Preview is constrained strictly to the first 5 rows of the initial chunk.
- Running accumulators compute total rows and missing value counts identically to in-memory mode.

---

## 9. Memory Threshold Architecture

Centralized in `utils/config.py`:
- `MAX_IN_MEMORY_SIZE_MB = 25.0`: Default threshold in MB.
- `MAX_IN_MEMORY_ROWS = 100_000`: Recommended row limit.
- `DEFAULT_CHUNK_SIZE = 10_000`: Batch size for streaming.
- `PREVIEW_ROW_LIMIT = 5`: Table preview limit.

**Interactive Review Controls in UI**:
- Streamlit expander: `⚙️ Memory & Ingestion Settings (Review Controls)`
- Slider allows evaluators to dynamically adjust the memory threshold from 0.1 MB to 100.0 MB.
- Allows demonstrating chunked processing on smaller files (such as `data/sample_sales.csv`, ~1 KB) by lowering the threshold to 0.1 MB.
- Slider allows changing chunk sizes between 100, 500, 1,000, 5,000, 10,000, and 25,000 rows.

---

## 10. Missing-Value Profiling

Missing values are tracked at both column and dataset levels:
- Per-column missing count: `df.isna().sum()` or accumulated $\sum \text{chunk.isna().sum()}$.
- Per-column missing percentage: $(\text{count} / \text{total\_rows}) \times 100$.
- Dataset-wide missing cells: Sum of all column missing counts.
- Dataset-wide missing percentage: $\frac{\text{total\_missing\_cells}}{\text{total\_rows} \times \text{col\_count}} \times 100$.
- Displayed in an interactive table with Column name, Data Type, Missing Count, and Missing % formatted to 2 decimal places.

---

## 11. Duplicate Handling

- **In-Memory Mode**: Computes exact duplicate rows using `df.duplicated().sum()`. Reports exact count (e.g., `1 duplicate row found` or `No duplicate rows found`).
- **Chunk-Based Mode**: Cross-chunk duplicate detection requires storing full-row hashes in memory, which breaks the low-memory guarantee. Exact duplicate counting is safely deferred (`duplicate_count = None`), and the UI displays an informative notice explaining that duplicate resolution will occur during optimized preprocessing.

---

## 12. Column Classification

Columns are classified into 4 mutually exclusive categories:
1. **Numerical**: `df.select_dtypes(include=["number"])` (e.g., `int64`, `float64`).
2. **Boolean**: `df.select_dtypes(include=["bool"])`.
3. **Datetime-like**: Detected via `detect_datetime_columns()`, combining dtype checks, column name heuristics, and non-destructive sample date parsing.
4. **Categorical**: Object, string, and categorical dtypes excluding those identified as datetime-like.

---

## 13. Streamlit UI Architecture

The interface in `app.py` is structured into:
1. **Sidebar**:
   - System title and caption.
   - Status badge ("Stage 2 Active").
   - Active dataset metrics card (Name, Mode, Rows, Cols, File Size).
   - Pipeline Roadmap tracking progress across 9 project stages.
2. **Main Header & File Uploader**:
   - Title, subtitle, description.
   - Restricted file uploader (`type=["csv"]`).
   - Memory & Ingestion Settings expander with threshold and chunk sliders.
3. **Dashboard Profile Display**:
   - Processing Mode callout with memory-aware notices.
   - 5 KPI metric cards: Total Rows, Total Columns, Total Missing Cells, Duplicate Rows, Memory Footprint.
   - Data Preview table showing first 5 rows.
   - 4 Column Classification badges with column lists.
   - Schema & Missing Values table.
   - Duplicate records alert.
4. **Modular Roadmap Grid**:
   - 3x3 container layout displaying status and descriptions of all 9 stages.

---

## 14. Error Handling Strategy

| Error Condition | Detection Point | Handling & Recovery |
| :--- | :--- | :--- |
| Non-CSV file extension (`.txt`, `.xlsx`, `.json`) | `validate_uploaded_file()` | Rejected with clear error message; parser is never invoked |
| 0-byte empty file | `validate_uploaded_file()` | Rejected with explicit notice |
| Whitespace-only file | `validate_uploaded_file()` | Rejected after 1KB sample inspection |
| Corrupt binary stream | `validate_uploaded_file()` | Trapped in try/except; user notified |
| Non-UTF-8 encoding (Latin-1 / Windows-1252) | `load_dataset()` / `load_large_dataset_in_chunks()` | Catches `UnicodeDecodeError`, resets stream, re-parses with `encoding="latin-1"` |
| Malformed CSV / inconsistent quotes | `load_dataset()` | Catches `pd.errors.ParserError` and displays clean UI notice without crash |
| Closed stream / seek error | File read functions | Checked via `hasattr(file_obj, "seek") and not getattr(file_obj, "closed", False)` |

---

## 15. Session-State Handling

Streamlit re-runs scripts top-to-bottom on every user interaction. To prevent expensive, redundant re-reading and re-profiling:
- **`st.session_state.current_file_id`**: Stores a composite signature: `f"{name}_{size}_{custom_threshold}_{chunk_size}"`.
- File parsing and profiling only execute when `current_file_id` differs from the current input.
- Profile, DataFrame, and metadata persist across widget interactions (e.g., interacting with other tabs or sliders).
- When a new or invalid file is uploaded, previous session states are safely reset to `None`.

---

## 16. Automated Testing

The automated test suite (`tests/test_stage2.py`) uses `unittest` and includes a `MockUploadedFile` helper simulating Streamlit uploads.

### Test Cases:
1. `test_01_small_valid_csv`: Tests valid CSV ingestion, 3 rows, 5 columns, preview, duplicate detection, numerical/datetime detection, and metadata extraction.
2. `test_02_csv_with_missing_values`: Tests accurate per-column missing count and percentage calculations.
3. `test_03_csv_with_duplicates`: Tests duplicate row detection on known duplicate rows.
4. `test_04_malformed_csv`: Tests graceful error handling on unclosed quotes and inconsistent delimiters without raising unhandled exceptions.
5. `test_05_empty_csv`: Tests rejection of 0-byte files, whitespace-only files, and handling of header-only files.
6. `test_06_simulated_large_dataset_chunks`: Tests 25,000-row simulated CSV with chunked streaming (5,000 rows/chunk), verifying row accumulation, missing value summation, and duplicate deferral.
7. `test_07_non_csv_rejection`: Tests rejection of `.txt` and `.xlsx` files.
8. `test_08_encoding_fallback_latin1`: Tests automatic fallback and correct decoding of French characters (`René`, `Ingénieur`) encoded in Latin-1.

---

## 17. Test Results

Execution output from `python tests/test_stage2.py`:

```text
........
----------------------------------------------------------------------
Ran 8 tests in 0.199s

OK

[PASS] Test 1: Small Valid CSV
[PASS] Test 2: CSV with Missing Values
[PASS] Test 3: CSV with Duplicate Rows
[PASS] Test 4: Malformed CSV Handled Gracefully
[PASS] Test 5: Empty CSV Validation
[PASS] Test 6: Chunk-based Large Dataset Processing
[PASS] Test 7: Non-CSV Files Rejected
[PASS] Test 8: Non-UTF8 (Latin-1) Encoding Fallback
```

All 8 tests pass with zero failures and zero errors.

---

## 18. Limitations

1. **Single-Node Execution**: Designed for single-machine local execution using Pandas; not a distributed big-data framework (e.g., Apache Spark).
2. **Chunked Duplicate Detection**: Cross-chunk duplicate row detection is deferred to Stage 3 (Preprocessing) to prevent excessive memory usage during profiling.
3. **No In-Place Type Mutation**: Datetime columns are recognized for reporting purposes only; explicit dtype casting is deferred to Stage 3.
4. **CSV Exclusivity**: Stage 2 focuses exclusively on `.csv` files. Support for `.xlsx`, `.parquet`, or `.json` can be added in future stages.

---

## 19. How Phase 1 Connects to Future Phases

| Future Stage | Connection to Phase 1 / Stage 2 |
| :--- | :--- |
| **Stage 3: Automated Preprocessing** | Ingests `st.session_state.dataset_df` or streams chunks to perform missing value imputation, duplicate removal, and type conversions based on `dataset_profile['missing_table']` and classification lists. |
| **Stage 4: Exploratory Data Analysis (EDA)** | Uses `profile['numerical_columns']` and `profile['categorical_columns']` to generate descriptive statistics, cardinality reports, and correlation matrices. |
| **Stage 5: Data Visualization** | Uses column lists to populate dropdown selectors for interactive Plotly histograms, scatter plots, box plots, and heatmaps. |
| **Stage 6: AI Natural Language Query** | Passes `dataset_metadata` and schema definitions into LLM prompt contexts to generate accurate pandas query code. |
| **Stage 7: AI Insight Generation** | Uses `missing_pct_overall`, duplicate counts, and column classifications to generate narrative summaries and data-quality assessments. |
| **Stage 8: Voice Interaction** | Provides spoken feedback of high-level metrics (`row_count`, `col_count`, data quality warnings) generated by `get_dataset_metadata()`. |
| **Stage 9: Predictive Analytics** | Uses `numerical_columns` and `categorical_columns` to assist feature selection and target variable identification for ML baselines. |
| **Stage 10: Report Generation** | Directly embeds the profiling tables and KPI metrics from `dataset_profile` into the exported PDF report. |

---

## 20. Source Code File Explanations (Part 8 Details)

### 1. `modules/dataset_loader.py`
- **What it does**: Implements the end-to-end data ingestion, validation, memory-aware loading, and profiling engine.
- **Why it exists**: Isolates pure data processing and analytical computation from UI rendering code.
- **Important functions**: `validate_uploaded_file()`, `determine_processing_mode()`, `detect_datetime_columns()`, `load_dataset()`, `profile_dataset()`, `load_large_dataset_in_chunks()`, `get_dataset_metadata()`.
- **Input**: Raw file streams, file byte arrays, file sizes, and threshold parameters.
- **Processing**: Format checking, byte inspection, UTF-8/Latin-1 decoding, chunked iteration, null/duplicate aggregation, and dtype classification.
- **Output**: Validated DataFrames, profile dictionaries, and error messages.
- **How it connects**: Called directly by `app.py` for UI presentation and by `tests/test_stage2.py` for verification.

### 2. `utils/config.py`
- **What it does**: Stores default configuration thresholds, parameters, and constants.
- **Why it exists**: Avoids hardcoded magic numbers across the codebase and centralizes tunable engineering limits.
- **Important constants**: `MAX_IN_MEMORY_SIZE_MB`, `MAX_IN_MEMORY_ROWS`, `DEFAULT_CHUNK_SIZE`, `PREVIEW_ROW_LIMIT`, `SUPPORTED_FILE_EXTENSIONS`.
- **Input**: None.
- **Processing**: Module-level constant definitions.
- **Output**: Constant values.
- **How it connects**: Imported by `modules/dataset_loader.py`, `app.py`, and `tests/test_stage2.py`.

### 3. `app.py`
- **What it does**: Provides the web dashboard interface for DataPilot 2.0.
- **Why it exists**: Serves as the primary user-facing application for file uploading, parameter tuning, and analytical visualization.
- **Important sections**: Page configuration, session state caching, sidebar metrics and roadmap, review controls expander, loading orchestration, and profile dashboard rendering.
- **Input**: User actions (file uploads, slider adjustments).
- **Processing**: Routes user inputs to `modules/dataset_loader.py`, stores results in `st.session_state`, and constructs Streamlit visual components.
- **Output**: Interactive web pages rendered in the browser.
- **How it connects**: Calls functions in `modules/dataset_loader.py` using constants from `utils/config.py`.

### 4. `tests/test_stage2.py`
- **What it does**: Runs 8 automated unit tests verifying ingestion, validation, memory modes, and profiling.
- **Why it exists**: Guarantees code correctness, guards against regressions, and validates edge cases.
- **Important functions**: 8 test methods in `TestStage2DatasetModule` covering valid CSV, missing values, duplicates, malformed files, empty files, chunked large files, non-CSV rejection, and Latin-1 encoding.
- **Input**: Synthetic CSV byte streams, simulated large datasets, and malformed files.
- **Processing**: Invokes `modules/dataset_loader.py` functions and verifies outputs with `unittest` assertions.
- **Output**: Pass/fail test reports with terminal output.
- **How it connects**: Verifies `modules/dataset_loader.py` and `utils/config.py`.

### 5. `data/sample_sales.csv`
- **What it does**: Provides sample e-commerce sales records for testing.
- **Why it exists**: Enables immediate end-to-end testing and evaluation without requiring external files.
- **Important structure**: 16 rows, 8 columns (`order_id`, `customer_name`, `region`, `order_date`, `sales_amount`, `quantity`, `discount_pct`, `is_expedited`).
- **Input**: Static CSV file on disk.
- **Processing**: Read by `app.py` or test scripts.
- **Output**: Structured rows with deliberate missing values and duplicates for validation.
- **How it connects**: Used by `app.py` during demonstrations.
