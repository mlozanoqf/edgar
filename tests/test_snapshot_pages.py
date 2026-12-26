"""A bulk export must include every requested cell exactly once."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import annual_sources


class SnapshotPagesTests(unittest.TestCase):
    def test_concurrent_snapshot_readers_use_different_temporary_files(self):
        def directory(db):
            return Path(db.execute("SELECT current_setting('temp_directory')").fetchone()[0])

        with annual_sources.snapshot_database() as left:
            first = directory(left)
            with annual_sources.snapshot_database() as right:
                second = directory(right)
                self.assertNotEqual(first, second)
                self.assertTrue(first.is_dir() and second.is_dir())
            self.assertFalse(second.exists())
            self.assertTrue(first.is_dir())
        self.assertFalse(first.exists())

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.path = self.folder / "annual.parquet"
        self.ciks = ("03", "01", "02")
        self.years = (2023, 2024)
        self.accounts = ("assets", "liabilities")
        self.periods = ("Q1", "Q4", "FY")
        self.keys = ["cik", "fiscal_year", "account", "period"]
        self.data = pd.MultiIndex.from_product(
            [sorted(self.ciks), self.years, self.accounts, self.periods], names=self.keys).to_frame(index=False)
        self.data["value"] = [str(i) if i % 3 else None for i in self.data.index]

    def pages(self):
        return list(annual_sources.snapshot_pages(
            self.folder, self.ciks, self.years, self.accounts, self.periods, page_size=2))

    def assert_complete(self, parts):
        result = pd.concat(parts).sort_values(self.keys).reset_index(drop=True)
        expected = self.data.sort_values(self.keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(result.convert_dtypes(), expected.convert_dtypes(), check_dtype=False)
        self.assertEqual(sum(part.cik.nunique() for part in parts), len(self.ciks))

    def test_one_pass_including_partial_last_page(self):
        self.data.to_parquet(self.path, row_group_size=7, index=False)
        with patch.object(annual_sources, "snapshot_rows", side_effect=AssertionError("extra scan")):
            parts = self.pages()
        self.assertEqual([len(frame) for frame in parts], [24, 12])
        self.assert_complete(parts)

    def test_interleaved_records_do_not_split_a_fiscal_year(self):
        self.data.sort_values(["period", "cik"]).to_parquet(self.path, index=False)
        self.assert_complete(self.pages())

    def test_no_partial_archive_or_duplicate_even_if_row_count_matches(self):
        for bad in (self.data.iloc[:-1], pd.concat([self.data.iloc[:-1], self.data.iloc[[-2]]]),
                    pd.concat([self.data, self.data.iloc[[0]]])):
            bad.to_parquet(self.path, index=False)
            with self.assertRaises(ValueError):
                self.pages()
