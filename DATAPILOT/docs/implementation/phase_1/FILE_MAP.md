# DataPilot 2.0 — Phase 1 File Mapping

This document provides a complete mapping of all files comprising **Phase 1** (internally designated as **Stage 2: Dataset Upload, Validation, Profiling & Memory-Aware Processing**) of DataPilot 2.0.

---

## 1. `modules/dataset_loader.py`

- **File Path**: `modules/dataset_loader.py`
- **Purpose**: Core functional module for CSV validation, memory-aware processing mode determination, UTF-8/Latin-1 encoding fallback, in-memory dataset loading, chunk-based streaming for large datasets, structural profiling, datetime heuristic detection, and metadata extraction.
- **Phase**: Phase 1 (Stage 2)
- **Functions / Classes**:
  - `validate_uploaded_file(file_obj, filename=None, file_size_bytes=None) -> Tuple[bool, str, dict]`: Validates existence, extension (`.csv`), file size (> 0 bytes), and readability of content.
  - `determine_processing_mode(file_size_bytes, threshold_mb=MAX_IN_MEMORY_SIZE_MB) -> str`: Compares file size against threshold to select `"In-Memory"` or `"Chunk-Based"`.
  - `detect_datetime_columns(df, sample_size=5) -> list[str]`: Inspects column names and sample values to detect datetime candidates without type mutation.
  - `load_dataset(file_obj) -> Tuple[Optional[pd.DataFrame], Optional[str]]`: Loads small/medium CSV into a Pandas DataFrame with UTF-8 and Latin-1 fallback.
  - `profile_dataset(df, dataset_name="", file_size_bytes=0) -> dict`: Computes row count, column count, missing value analysis, duplicate row count, column classifications, and memory usage for in-memory DataFrames.
  - `load_large_dataset_in_chunks(file_obj, chunk_size=DEFAULT_CHUNK_SIZE, dataset_name="", file_size_bytes=0) -> Tuple[Optional[dict], Optional[str]]`: Incrementally reads CSV in chunks, accumulates row counts and missing value totals, releases chunk memory immediately, and defers duplicate detection.
  - `get_dataset_metadata(profile: dict) -> dict`: Extracts high-level summary metadata dictionary suitable for Streamlit session state and future pipeline modules.
- **Dependencies**:
  - `typing`: `Any`, `Optional`, `Tuple`, `Union`
  - `io`
  - `os`
  - `pandas` (`pd`)
  - `numpy` (`np`)
  - `utils.config`: `MAX_IN_MEMORY_SIZE_MB`, `MAX_IN_MEMORY_ROWS`, `DEFAULT_CHUNK_SIZE`, `PREVIEW_ROW_LIMIT`, `SUPPORTED_FILE_EXTENSIONS`
- **Used By**:
  - `app.py`: Called during file upload to validate, load, profile, and retrieve metadata.
  - `tests/test_stage2.py`: Automated unit tests verify all functions.

---

## 2. `utils/config.py`

- **File Path**: `utils/config.py`
- **Purpose**: Central repository for engineering thresholds, constants, and default operating parameters governing memory-aware processing and UI presentation.
- **Phase**: Phase 1 (Stage 2)
- **Functions / Classes**:
  - *Constants & Parameters*:
    - `MAX_IN_MEMORY_SIZE_MB: float = 25.0`: Default threshold above which files trigger chunked ingestion.
    - `MAX_IN_MEMORY_ROWS: int = 100_000`: Recommended row count ceiling for standard in-memory operations.
    - `DEFAULT_CHUNK_SIZE: int = 10_000`: Batch size (rows per chunk) during chunk-based streaming.
    - `PREVIEW_ROW_LIMIT: int = 5`: Row count displayed in data preview UI tables.
    - `SUPPORTED_FILE_EXTENSIONS: list[str] = [".csv"]`: Whitelist of accepted dataset extensions.
- **Dependencies**:
  - None (pure Python primitives and standard typing).
- **Used By**:
  - `modules/dataset_loader.py`: Configures fallback limits and thresholds.
  - `app.py`: Provides default slider values, limits, and supported formats.
  - `tests/test_stage2.py`: Supplies parameters for unit test fixtures.

---

## 3. `app.py`

- **File Path**: `app.py`
- **Purpose**: Main Streamlit user interface entrypoint. Implements sidebar status, roadmap navigation, interactive CSV file uploader, engineering threshold controls expander, loading orchestration, session-state management, and structural profiling metric cards and tables.
- **Phase**: Originated in Phase 0 as application shell; heavily modified in Phase 1 (Stage 2) to implement dataset ingestion & profiling UI.
- **Functions / Classes**:
  - Streamlit procedural application script structured into:
    - Page configuration (`st.set_page_config`)
    - Session state initialization (`dataset_profile`, `dataset_df`, `dataset_metadata`, `current_file_id`)
    - Sidebar rendering (Status, active dataset metrics, pipeline roadmap)
    - Header & intro copy
    - Stage 2 ingestion component (file uploader, review controls expander, validation and loading flow)
    - Profile dashboard rendering (metric cards, preview table, column classification badges, schema & missing values table, duplicate summary)
    - Modular architecture roadmap cards
- **Dependencies**:
  - `streamlit` (`st`)
  - `pandas` (`pd`)
  - `utils.config`: `MAX_IN_MEMORY_SIZE_MB`, `DEFAULT_CHUNK_SIZE`, `PREVIEW_ROW_LIMIT`
  - `modules.dataset_loader`: `validate_uploaded_file`, `determine_processing_mode`, `load_dataset`, `load_large_dataset_in_chunks`, `profile_dataset`, `get_dataset_metadata`
- **Used By**:
  - End users and evaluators launching the system via `streamlit run app.py`.

---

## 4. `tests/test_stage2.py`

- **File Path**: `tests/test_stage2.py`
- **Purpose**: Automated verification test suite implementing 8 targeted unit tests covering all operational and edge-case requirements of Phase 1 / Stage 2.
- **Phase**: Phase 1 (Stage 2)
- **Functions / Classes**:
  - `class MockUploadedFile(io.BytesIO)`: Simulates Streamlit's `UploadedFile` object with `name` and `size` attributes.
  - `class TestStage2DatasetModule(unittest.TestCase)`:
    - `test_01_small_valid_csv()`: Verifies small valid CSV loading, preview, column detection, and metadata.
    - `test_02_csv_with_missing_values()`: Verifies exact missing count and percentage calculations across columns.
    - `test_03_csv_with_duplicates()`: Verifies exact duplicate row detection on in-memory datasets.
    - `test_04_malformed_csv()`: Verifies graceful error reporting on corrupted CSV syntax without application crashes.
    - `test_05_empty_csv()`: Verifies rejection of 0-byte, whitespace-only, and handling of header-only files.
    - `test_06_simulated_large_dataset_chunks()`: Verifies 25,000-row dataset streaming, chunk size adherence, deferred duplicates, and accumulated missing values.
    - `test_07_non_csv_rejection()`: Verifies rejection of non-CSV extensions (`.txt`, `.xlsx`).
    - `test_08_encoding_fallback_latin1()`: Verifies automatic fallback to Latin-1 encoding for non-UTF-8 characters.
- **Dependencies**:
  - `io`, `sys`, `os`, `unittest`, `pandas`, `numpy`
  - `utils.config`
  - `modules.dataset_loader`
- **Used By**:
  - CI/CD pipelines, automated validation workflows, and developers running `python tests/test_stage2.py`.

---

## 5. `data/sample_sales.csv`

- **File Path**: `data/sample_sales.csv`
- **Purpose**: Pre-packaged sample dataset containing realistic e-commerce sales transactions designed for immediate demonstration and manual verification of all Phase 1 capabilities.
- **Phase**: Phase 1 (Stage 2)
- **Functions / Classes**:
  - Raw CSV data file (16 data rows, 8 columns: `order_id`, `customer_name`, `region`, `order_date`, `sales_amount`, `quantity`, `discount_pct`, `is_expedited`).
  - Contains deliberate test scenarios:
    - Missing values (in `region` and `sales_amount`)
    - Missing datetime (in `order_date`)
    - Exact duplicate row (row 1 duplicated as row 11)
    - Mixed datatypes (integer, string, date string, float, boolean)
- **Dependencies**: None.
- **Used By**:
  - Streamlit web interface during interactive testing and evaluation demonstrations.

---

## 6. `requirements.txt`

- **File Path**: `requirements.txt`
- **Purpose**: Defines pin requirements and baseline dependencies needed to execute the application and test suites.
- **Phase**: Originated in Phase 0; verified for Phase 1.
- **Contents**:
  - `streamlit>=1.30.0`
  - `pandas>=2.0.0`
  - `numpy>=1.24.0`
- **Dependencies**: None.
- **Used By**:
  - Python package manager (`pip install -r requirements.txt`).

---

## 7. `README.md`

- **File Path**: `README.md`
- **Purpose**: Comprehensive project documentation covering architectural goals, phase status, directory structure, Stage 2 design principles, flowcharts, testing reports, and setup instructions.
- **Phase**: Originated in Phase 0; significantly expanded in Phase 1 (Stage 2).
- **Contents**: 10 main sections detailing DataPilot 2.0 capabilities and roadmap.
- **Dependencies**: None.
- **Used By**:
  - Developers, evaluators, and project stakeholders.

---

## 8. Package Init Files (`modules/__init__.py`, `utils/__init__.py`)

- **File Paths**: `modules/__init__.py`, `utils/__init__.py`
- **Purpose**: Designate `modules/` and `utils/` as importable Python packages.
- **Phase**: Phase 0.
- **Dependencies**: None.
- **Used By**:
  - Python module resolution system for intra-package imports.
