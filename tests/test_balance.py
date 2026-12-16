"""Issuer-independent balance reconstruction and fiscal date evidence."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from annual_data import extract_statements
from coverage_audit import audit_liabilities
from financial_query import apply_policy, live_coverage, table_for
from ifrs_data import extract_ifrs
from tests.test_ifrs import AS_OF, CIK, FILINGS, fact, fixture


class BalanceTests(unittest.TestCase):
    def setUp(self):
        self.report = ("id", "10-K", "2025-05-31", "2025-06-20")
        self.raw = dict(zip(("accn", "form", "end", "filed"), self.report), fy=2025, fp="FY")
        self.tags = {}
        for tag, value in {"Assets": 100, "LiabilitiesAndStockholdersEquity": 100,
                           "StockholdersEquity": 26, "LiabilitiesCurrent": 30, "LiabilitiesNoncurrent": 40,
                           "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest": 30}.items():
            self.add(tag, value)

    def add(self, tag, value, unit="USD", **extra):
        self.tags.setdefault(tag, {"units": {}})["units"].setdefault(unit, []).append(
            self.raw | {"val": value} | extra)

    def rows(self, periods=("FY",)):
        facts = {"cik": 1, "facts": {"us-gaap": self.tags}}
        return extract_statements(1, facts, [self.report], [2025], ["liabilities"], "2026-01-01", periods)

    def test_same_balance_and_traceable_calculation(self):
        data = pd.DataFrame(self.rows(["FY", "Q4"])).assign(ticker="Test")
        self.assertEqual(data.value.tolist(), ["70", "70"])
        self.assertTrue(data.status.eq("calculado_balance").all())
        self.assertTrue(data.tag.isna().all())
        self.assertTrue(data.balance_formula.eq("LiabilitiesCurrent + LiabilitiesNoncurrent").all())
        self.assertEqual(live_coverage(data, ["FY"]).calculated.tolist(), [1])
        self.assertTrue(apply_policy(data, False).value.isna().all())
        self.assertEqual(table_for(data, ["liabilities"], "USD").iloc[0, -1], "70 *")
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            data.iloc[:0].to_parquet(folder / "ifrs.parquet")
            data.to_parquet(folder / "annual.parquet")
            self.assertEqual(audit_liabilities(folder)[0], ("us-gaap", 1, 1, 0, 0))
            data.loc[1, "value"] = "71"
            data.to_parquet(folder / "annual.parquet")
            with self.assertRaisesRegex(ValueError, "pasivos"):
                audit_liabilities(folder)

    def test_direct_total_has_priority_even_when_the_breakdown_disagrees(self):
        self.add("Liabilities", 69)
        row, = self.rows()
        self.assertEqual((row["value"], row["tag"], row["status"]), ("69", "Liabilities", "observado"))
        self.assertEqual(row["balance_control"], "Diferencia con el desglose")
        self.add("Liabilities", 70)
        self.assertEqual(self.rows()[0]["status"], "valor_ambiguo")

    def test_no_inference_from_equity_or_mixed_sources(self):
        del self.tags["LiabilitiesNoncurrent"]
        clean = deepcopy(self.tags)
        for extra in ({"unit": "EUR"}, {"accn": "other"}, {"filed": "2025-06-19"}, {"end": "2025-04-30"},
                      {"segment": "other"}, {"scenario": "other"}, {"start": "2024-06-01"}):
            self.tags = deepcopy(clean)
            self.add("LiabilitiesNoncurrent", 40, **extra)
            self.assertIsNone(self.rows()[0]["value"], extra)
        self.tags = clean
        self.add("LiabilitiesNoncurrent", 44)
        self.assertIsNone(self.rows()[0]["value"])  # Parent equity alone would give 74.
        self.add("LiabilitiesNoncurrent", 40)
        self.assertIsNone(self.rows()[0]["value"])

    def test_itemized_noncurrent_amount_must_tie_without_selecting_a_subset(self):
        del self.tags["LiabilitiesNoncurrent"]
        self.add("LongTermDebtNoncurrent", 31)
        self.add("OtherLiabilitiesNoncurrent", 4)
        self.assertIsNone(self.rows()[0]["value"])
        self.add("OperatingLeaseLiabilityNoncurrent", 5)
        self.assertEqual(self.rows()[0]["value"], "70")
        self.add("FinanceLeaseLiabilityNoncurrent", 1)
        self.assertIsNone(self.rows()[0]["value"])

    def test_redeemable_interest_is_separate_from_liabilities_and_equity(self):
        del self.tags["LiabilitiesNoncurrent"]
        self.add("LongTermDebtNoncurrent", 15)
        self.add("OperatingLeaseLiabilityNoncurrent", 10)
        self.add("FinanceLeaseLiabilityNoncurrent", 3)
        self.add("DeferredIncomeTaxesAndOtherLiabilitiesNoncurrent", 8)
        self.assertIsNone(self.rows()[0]["value"])
        tag = "RedeemableNoncontrollingInterestEquityCarryingAmount"
        self.add(tag, 4)
        row, = self.rows()
        self.assertEqual((row["value"], row["balance_check_redeemable"]), ("66", "4"))
        self.assertNotIn(tag, row["balance_formula"])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            data = pd.DataFrame([row])
            data.iloc[:0].to_parquet(folder / "ifrs.parquet")
            data.to_parquet(folder / "annual.parquet")
            self.assertEqual(audit_liabilities(folder)[0], ("us-gaap", 1, 1, 0, 0))
            data.loc[0, "balance_check_redeemable"] = "0"
            data.to_parquet(folder / "annual.parquet")
            with self.assertRaisesRegex(ValueError, "pasivos"):
                audit_liabilities(folder)
        self.add(tag, 5)
        self.assertIsNone(self.rows()[0]["value"])

    def test_combined_debt_does_not_add_lease_notes_twice(self):
        del self.tags["LiabilitiesNoncurrent"]
        self.add("LongTermDebtAndCapitalLeaseObligations", 31)
        self.add("OperatingLeaseLiabilityNoncurrent", 5)
        self.add("OtherLiabilitiesNoncurrent", 4)
        self.assertIsNone(self.rows()[0]["value"])
        self.add("DeferredIncomeTaxLiabilitiesNet", 5)
        row, = self.rows()
        self.assertEqual(row["value"], "70")
        self.assertNotIn("OperatingLease", row["balance_formula"])
        del self.tags["OtherLiabilitiesNoncurrent"]
        self.add("DeferredIncomeTaxesAndOtherLiabilitiesNoncurrent", 9)
        self.assertEqual(self.rows()[0]["value"], "70")
        self.assertNotIn("DeferredIncomeTaxLiabilitiesNet", self.rows()[0]["balance_formula"])

    def test_distinct_noncurrent_lines_and_explicit_ex_debt_subtotal(self):
        del self.tags["LiabilitiesNoncurrent"]
        self.add("LongTermDebtNoncurrent", 30)
        self.add("OtherLiabilitiesNoncurrent", 4)
        self.add("DeferredTaxAndOtherLiabilitiesNoncurrent", 6)
        self.add("FinanceLeaseLiabilityNoncurrent", 3)
        self.assertEqual(self.rows()[0]["value"], "70")
        del self.tags["DeferredTaxAndOtherLiabilitiesNoncurrent"]
        self.add("OperatingLeaseLiabilityNoncurrent", 3)
        self.add("LiabilitiesOtherThanLongtermDebtNoncurrent", 4)
        self.assertEqual(self.rows()[0]["value"], "70")
        self.assertNotIn("LiabilitiesOtherThan", self.rows()[0]["balance_formula"])
        del self.tags["OtherLiabilitiesNoncurrent"]
        del self.tags["LiabilitiesOtherThanLongtermDebtNoncurrent"]
        self.add("LiabilitiesOtherThanLongtermDebtNoncurrent", 10)
        self.assertEqual(self.rows()[0]["balance_formula"],
                         "LiabilitiesCurrent + LongTermDebtNoncurrent + LiabilitiesOtherThanLongtermDebtNoncurrent")
        self.add("LiabilitiesOtherThanLongtermDebtNoncurrent", 11)
        self.assertIsNone(self.rows()[0]["value"])

    def test_ifrs_components_share_currency(self):
        _, facts = fixture()
        tags = facts["facts"]["ifrs-full"]
        for name, value in {"EquityAndLiabilities": 17507000000, "CurrentLiabilities": 8400000000,
                            "NoncurrentLiabilities": 2070100000}.items():
            tags[name] = {"units": {"EUR": [fact(value)]}}

        def total():
            return next(r for r in extract_ifrs(CIK, facts, FILINGS, [2025], AS_OF) if r["account"] == "Liabilities")

        row = total()
        self.assertEqual((row["value"], row["unit"], row["status"]), ("10470100000", "EUR", "calculado_balance"))
        tags["NoncurrentLiabilities"] = {"units": {"USD": [fact(2070100000)]}}
        self.assertIsNone(total()["value"])

    def test_wrong_index_date_requires_exact_balance_and_cumulative_income(self):
        reports = [("a", "10-K", "2024-05-31", "2024-06-25", 2024, "FY"),
                   ("b", "10-Q", "2024-11-30", "2024-12-18", 2025, "Q2"),
                   ("c", "10-Q", "2025-01-31", "2025-03-20", 2025, "Q3")]
        keys = ("accn", "form", "end", "filed", "fy", "fp")
        a, b, c = [dict(zip(keys, item), val=100) for item in reports]
        c["end"] = "2025-02-28"
        cumulative = c | {"val": 15, "start": "2024-06-01"}
        facts = {"cik": 1, "facts": {"us-gaap": {
            "Assets": {"units": {"USD": [a, b, c]}},
            "LiabilitiesAndStockholdersEquity": {"units": {"USD": [c]}},
            "NetIncomeLoss": {"units": {"USD": [b | {"val": 11, "start": "2024-06-01"},
                                                 c | {"val": 4, "start": "2024-12-01"}, cumulative]}}}}}

        def read():
            return extract_statements(1, facts, [r[:4] for r in reports], [2025], ["assets"],
                                      "2025-03-25", ["Q3"])[0]
        self.assertEqual(read()["end"], "2025-02-28")
        self.assertIn("2025-01-31", read()["period_evidence"])
        cumulative["val"] = 16
        self.assertIsNone(read()["value"])
        cumulative["val"] = 15
        del facts["facts"]["us-gaap"]["LiabilitiesAndStockholdersEquity"]
        self.assertIsNone(read()["value"])
