"""
DataPilot 2.0 - Stage 2 Automated Verification Suite
Tests CSV validation, memory-aware loading, chunked processing, and profiling metrics.
"""

import io
import sys
import os
import unittest
import pandas as pd
import numpy as np

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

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


class MockUploadedFile(io.BytesIO):
    """Simulates Streamlit's UploadedFile object."""
    def __init__(self, content: bytes, name: str):
        super().__init__(content)
        self.name = name
        self.size = len(content)


class TestStage2DatasetModule(unittest.TestCase):

    def test_01_small_valid_csv(self):
        """TEST 1: Small valid CSV loads, generates preview, and metadata."""
        csv_data = b"id,name,age,salary,join_date\n1,Alice,25,50000,2022-01-15\n2,Bob,30,60000,2021-06-20\n3,Charlie,35,75000,2020-03-10\n"
        mock_file = MockUploadedFile(csv_data, "employees.csv")

        # Validate
        is_valid, msg, info = validate_uploaded_file(mock_file)
        self.assertTrue(is_valid, f"Validation failed: {msg}")
        self.assertEqual(info["filename"], "employees.csv")

        # Determine mode
        mode = determine_processing_mode(mock_file.size, threshold_mb=25.0)
        self.assertEqual(mode, "In-Memory")

        # Load
        df, err = load_dataset(mock_file)
        self.assertIsNone(err)
        self.assertIsNotNone(df)
        self.assertEqual(len(df), 3)
        self.assertEqual(len(df.columns), 5)

        # Profile
        profile = profile_dataset(df, dataset_name="employees.csv", file_size_bytes=mock_file.size)
        self.assertEqual(profile["row_count"], 3)
        self.assertEqual(profile["col_count"], 5)
        self.assertEqual(len(profile["preview_df"]), 3)
        self.assertEqual(profile["duplicate_count"], 0)
        self.assertIn("age", profile["numerical_columns"])
        self.assertIn("join_date", profile["datetime_columns"])

        # Metadata
        meta = get_dataset_metadata(profile)
        self.assertEqual(meta["dataset_name"], "employees.csv")
        self.assertEqual(meta["row_count"], 3)
        print("\n[PASS] Test 1: Small Valid CSV")

    def test_02_csv_with_missing_values(self):
        """TEST 2: CSV containing missing values accurately reports counts and percentages."""
        csv_data = b"colA,colB,colC\n1,apple,10.5\n2,,20.0\n,banana,\n4,date,40.0\n"
        mock_file = MockUploadedFile(csv_data, "missing_test.csv")

        is_valid, _, _ = validate_uploaded_file(mock_file)
        self.assertTrue(is_valid)

        df, err = load_dataset(mock_file)
        self.assertIsNone(err)

        profile = profile_dataset(df, dataset_name="missing_test.csv", file_size_bytes=mock_file.size)
        missing_tbl = profile["missing_table"].set_index("Column")

        # Expected missing: colA has 1, colB has 1, colC has 1
        self.assertEqual(missing_tbl.loc["colA", "Missing Count"], 1)
        self.assertEqual(missing_tbl.loc["colB", "Missing Count"], 1)
        self.assertEqual(missing_tbl.loc["colC", "Missing Count"], 1)
        self.assertEqual(profile["total_missing_cells"], 3)
        self.assertEqual(missing_tbl.loc["colA", "Missing %"], "25.00%")
        print("[PASS] Test 2: CSV with Missing Values")

    def test_03_csv_with_duplicates(self):
        """TEST 3: CSV containing duplicate rows correctly calculates duplicate count."""
        csv_data = b"id,val\n1,A\n2,B\n1,A\n3,C\n2,B\n"
        mock_file = MockUploadedFile(csv_data, "duplicates.csv")

        df, err = load_dataset(mock_file)
        self.assertIsNone(err)

        profile = profile_dataset(df, dataset_name="duplicates.csv", file_size_bytes=mock_file.size)
        # Rows 1,A and 2,B are duplicated once each -> 2 duplicate rows
        self.assertEqual(profile["duplicate_count"], 2)
        print("[PASS] Test 3: CSV with Duplicate Rows")

    def test_04_malformed_csv(self):
        """TEST 4: Malformed CSV with unparsable / inconsistent structure is handled gracefully."""
        # A file with inconsistent delimiter quotes that trigger ParserError
        malformed_bytes = b'col1,col2\n"unclosed quote line 1\nval1,val2,val3,val4\n'
        mock_file = MockUploadedFile(malformed_bytes, "corrupt.csv")

        df, err = load_dataset(mock_file)
        # Should gracefully return error without raising unhandled exception
        if df is None:
            self.assertIsNotNone(err)
            self.assertTrue("parse" in err.lower() or "error" in err.lower())
        print("[PASS] Test 4: Malformed CSV Handled Gracefully")

    def test_05_empty_csv(self):
        """TEST 5: Empty CSV (0 bytes or whitespace only) displays warning/rejection."""
        # Subtest A: 0 bytes
        empty_file = MockUploadedFile(b"", "empty.csv")
        is_valid_0, msg_0, _ = validate_uploaded_file(empty_file)
        self.assertFalse(is_valid_0)
        self.assertIn("empty", msg_0.lower())

        # Subtest B: Whitespace only
        whitespace_file = MockUploadedFile(b"   \n\t  \n  ", "spaces.csv")
        is_valid_ws, msg_ws, _ = validate_uploaded_file(whitespace_file)
        self.assertFalse(is_valid_ws)
        self.assertIn("whitespace", msg_ws.lower())

        # Subtest C: Headers only with no rows
        header_only = MockUploadedFile(b"colA,colB,colC\n", "header_only.csv")
        is_valid_hdr, _, _ = validate_uploaded_file(header_only)
        self.assertTrue(is_valid_hdr)
        df_hdr, _ = load_dataset(header_only)
        self.assertEqual(len(df_hdr), 0)
        self.assertEqual(len(df_hdr.columns), 3)
        print("[PASS] Test 5: Empty CSV Validation")

    def test_06_simulated_large_dataset_chunks(self):
        """TEST 6: Chunk-based processing on a larger dataset preserves memory and accumulates stats."""
        # Generate a simulated dataset of 25,000 rows
        n_rows = 25000
        data_lines = ["id,feature1,feature2,category,timestamp"]
        for i in range(n_rows):
            f1 = str(i * 1.5) if i % 10 != 0 else ""  # 10% missing in feature1
            f2 = str(i * 10)
            cat = "TypeA" if i % 2 == 0 else "TypeB"
            ts = "2024-01-01"
            data_lines.append(f"{i},{f1},{f2},{cat},{ts}")
        
        csv_str = "\n".join(data_lines)
        csv_bytes = csv_str.encode("utf-8")
        mock_file = MockUploadedFile(csv_bytes, "large_simulation.csv")

        # Test determine_processing_mode with small threshold
        threshold_mb = 0.5  # file is ~800 KB, so 0.5 MB triggers chunk mode
        mode = determine_processing_mode(mock_file.size, threshold_mb=threshold_mb)
        self.assertEqual(mode, "Chunk-Based")

        # Process in chunks of 5,000 rows
        profile, err = load_large_dataset_in_chunks(
            file_obj=mock_file,
            chunk_size=5000,
            dataset_name="large_simulation.csv",
            file_size_bytes=mock_file.size,
        )

        self.assertIsNone(err)
        self.assertIsNotNone(profile)
        self.assertEqual(profile["row_count"], 25000)
        self.assertEqual(profile["col_count"], 5)
        self.assertEqual(len(profile["preview_df"]), PREVIEW_ROW_LIMIT)
        self.assertEqual(profile["processing_mode"], "Chunk-Based")
        self.assertIsNone(profile["duplicate_count"])
        self.assertIsNotNone(profile["duplicate_note"])

        # Check missing values count: 2,500 missing in feature1 (since 25000 / 10 = 2500)
        missing_tbl = profile["missing_table"].set_index("Column")
        self.assertEqual(missing_tbl.loc["feature1", "Missing Count"], 2500)
        self.assertEqual(missing_tbl.loc["id", "Missing Count"], 0)
        print("[PASS] Test 6: Chunk-based Large Dataset Processing")

    def test_07_non_csv_rejection(self):
        """TEST 7: Non-CSV file formats (JSON, TXT, XLSX) are rejected."""
        mock_txt = MockUploadedFile(b"Hello World", "document.txt")
        is_valid_txt, msg_txt, _ = validate_uploaded_file(mock_txt)
        self.assertFalse(is_valid_txt)
        self.assertIn("unsupported", msg_txt.lower())

        mock_xlsx = MockUploadedFile(b"PK...", "spreadsheet.xlsx")
        is_valid_xlsx, msg_xlsx, _ = validate_uploaded_file(mock_xlsx)
        self.assertFalse(is_valid_xlsx)
        self.assertIn("unsupported", msg_xlsx.lower())
        print("[PASS] Test 7: Non-CSV Files Rejected")

    def test_08_encoding_fallback_latin1(self):
        """TEST 8: Non-UTF8 (Latin-1) encoded CSV is handled seamlessly via fallback."""
        # \xe9 is 'é' in Latin-1/ISO-8859-1
        latin1_bytes = b"id,name,role\n1,Ren\xe9,Ing\xe9nieur\n2,Jos\xe9,D\xe9veloppeur\n"
        mock_file = MockUploadedFile(latin1_bytes, "latin1_test.csv")

        # Validate
        is_valid, _, _ = validate_uploaded_file(mock_file)
        self.assertTrue(is_valid)

        # In-memory load
        df, err = load_dataset(mock_file)
        self.assertIsNone(err)
        self.assertEqual(len(df), 2)
        self.assertEqual(df.loc[0, "name"], "René")

        # Chunk-based load
        profile, chunk_err = load_large_dataset_in_chunks(mock_file, chunk_size=1, dataset_name="latin1_test.csv", file_size_bytes=mock_file.size)
        self.assertIsNone(chunk_err)
        self.assertEqual(profile["row_count"], 2)
        print("[PASS] Test 8: Non-UTF8 (Latin-1) Encoding Fallback")


if __name__ == "__main__":
    unittest.main()

