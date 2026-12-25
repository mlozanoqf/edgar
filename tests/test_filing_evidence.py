"""Verify the SEC evidence lookup without contacting EDGAR."""
import unittest

from verify_sec_filings import annual_exhibit


class FilingEvidenceTests(unittest.TestCase):
    def test_split_annual_report_keeps_the_same_accession(self):
        link = '<a href="report-2025.htm#part1">2025 <b>Annual Report</b> to Shareholders</a>'
        self.assertEqual(annual_exhibit(f"<html>{link}{link}</html>"), "report-2025.htm")
        self.assertIsNone(annual_exhibit(f"<html><context/>{link}</html>"))
        other = '<a href="other.htm">Annual Report</a>'
        self.assertIsNone(annual_exhibit(f"<html>{link}{other}</html>"))

    def test_no_unrelated_or_external_attachments(self):
        for target in ("../prior.htm", "https://example.org/report.htm", "/a.htm", "x.htm?a=b"):
            with self.subTest(target=target):
                self.assertIsNone(annual_exhibit(f'<html><a href="{target}">Annual Report</a></html>'))
        self.assertIsNone(annual_exhibit('<html><a href="pay.htm">Compensation</a></html>'))
