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
- **Multimodal Interaction**: Enable voice-driven queries and responses for intuitive, accessible user interaction (Planned).
- **Decision Support & Reporting**: Generate downloadable analytical reports summarizing findings, metrics, and charts (Planned).

---

## 3. Current Implementation Status

| Stage / Module | Status | Description |
| :--- | :---: | :--- |
| **Stage 1: Project Initialization** | **Completed** | Clean modular directory structure, minimal Streamlit UI, dependency management. |
| **Stage 2: Dataset Upload & Profiling** | **Completed** | CSV validation, memory-aware chunked loading, and structural profiling dashboard. |
| **Stage 3: Automated Preprocessing** | *Planned (Next)* | Missing value handling, duplicate removal, datatype inference. |
| **Stage 4: Exploratory Data Analysis (EDA)** | *Planned* | Descriptive statistics, cardinality, missing value matrix. |
| **Stage 5: Data Visualization** | *Planned* | Interactive Plotly charts (histograms, scatter, box plots, heatmaps). |
| **Stage 6: AI Natural Language Query** | *Planned* | Natural language querying over datasets using LLM. |
| **Stage 7: AI Insight Generation** | *Planned* | Automated narrative generation summarizing trends and anomalies. |
| **Stage 8: Voice-Based Interaction** | *Planned* | Speech-to-text queries and text-to-speech audio feedback. |
| **Stage 9: Predictive Analytics** | *Planned* | Baseline machine learning regression and classification workflows. |
| **Stage 10: Report Generation** | *Planned* | Automated downloadable PDF report generation. |

---

## 4. Project Directory Structure

```text
DATAPILOT/
│
├── app.py                   # Main Streamlit application entrypoint
├── requirements.txt         # Project dependencies for the current stage
├── README.md                # Project documentation and guide
│
├── data/                    # Storage directory for sample and uploaded datasets
│   ├── .gitkeep
│   └── sample_sales.csv     # Sample sales dataset for immediate testing
│
├── modules/                 # Functional modules package
│   ├── __init__.py
│   └── dataset_loader.py    # CSV validation, loading strategies & profiling logic
│
├── utils/                   # Shared utility functions and configuration
│   ├── __init__.py
│   └── config.py            # Centralized engineering thresholds and parameters
│
├── tests/                   # Verification and test suites
│   └── test_stage2.py       # Automated unit tests for Stage 2
│
└── reports/                 # Output directory for generated PDF reports (Future stage)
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

## 6. How to Run the Application

### Step 1: Navigate to the Workspace
```powershell
cd c:\Users\jnsge\OneDrive\Desktop\DATAPILOT
```

### Step 2: Install Required Dependencies
```powershell
pip install -r requirements.txt
```

### Step 3: Run the Automated Stage 2 Test Suite
```powershell
python tests/test_stage2.py
```

### Step 4: Launch the Streamlit Web Application
```powershell
streamlit run app.py
```

The application opens automatically in your browser at:
```text
http://localhost:8501
```

You can test the system by uploading `data/sample_sales.csv` directly in the web UI.
