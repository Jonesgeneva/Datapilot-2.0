"""
DataPilot 2.0 - Configuration Module
Centralized engineering thresholds and parameters for dataset ingestion and preprocessing.
"""

# Maximum file size (in Megabytes) recommended for full in-memory DataFrame loading.
# Datasets with file sizes above this threshold will automatically trigger chunk-based processing.
# Note: This is an engineering guideline for single-machine execution, not a universal hardware limit.
MAX_IN_MEMORY_SIZE_MB: float = 25.0

# Recommended row-count threshold for in-memory operations.
MAX_IN_MEMORY_ROWS: int = 100_000

# Number of rows to read per chunk when processing large datasets incrementally.
DEFAULT_CHUNK_SIZE: int = 10_000

# Number of sample rows displayed in the dataset preview UI.
PREVIEW_ROW_LIMIT: int = 5

# Supported file extensions for dataset ingestion.
SUPPORTED_FILE_EXTENSIONS: list[str] = [".csv"]

# --- Phase 2: Automated Preprocessing Configuration Defaults ---
DEFAULT_NUM_IMPUTATION_STRATEGY: str = "median"
DEFAULT_CAT_IMPUTATION_STRATEGY: str = "mode"
DEFAULT_MAX_CARDINALITY: int = 50
DEFAULT_IQR_FACTOR: float = 1.5

# --- Phase 3: Statistical EDA Configuration Defaults ---
DEFAULT_CORRELATION_METHOD: str = "pearson"
DEFAULT_CORRELATION_THRESHOLD: float = 0.70

# --- Phase 4: Interactive Data Visualization Configuration Defaults ---
DEFAULT_MAX_BAR_CATEGORIES: int = 20
DEFAULT_HISTOGRAM_BINS: int = 20
DEFAULT_SCATTER_SAMPLE_LIMIT: int = 5000

# --- Phase 5: AI Data Analyst Agent Configuration Defaults ---
DEFAULT_SKEW_THRESHOLD: float = 1.0
DEFAULT_OUTLIER_PCT_THRESHOLD: float = 5.0
DEFAULT_HIGH_MISSING_PCT_THRESHOLD: float = 20.0
DEFAULT_MAX_HYPOTHESES_COUNT: int = 5

# --- Phase 6: Natural Language Analytics Configuration Defaults ---
NL_QUERY_MAX_HISTORY: int = 10
NL_TOP_N_DEFAULT: int = 5
NL_TOP_N_MAX: int = 50
NL_FUZZY_MATCH_CUTOFF: float = 0.70
NL_FUZZY_AMBIGUITY_DELTA: float = 0.05



