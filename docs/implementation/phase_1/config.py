"""
DataPilot 2.0 - Configuration Module
Centralized engineering thresholds and parameters for memory-aware dataset ingestion.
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

# Supported file extensions for dataset ingestion in Stage 2.
SUPPORTED_FILE_EXTENSIONS: list[str] = [".csv"]
