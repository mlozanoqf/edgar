"""A reported total, a distinct component, and changes to the SEC reporting history."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from annual_data import PERIODS, extract_statements
from annual_sources import add_issuer_history, history
from coverage_audit import audit_headlines, review_queue
from build_annual_snapshot import check_direct_gaps
from financial_query import export_periods, reconciliations, table_for


class ContinuityTests(unittest.TestCase):
    def setUp(self):
        self.tags = {}
        self.reports = []
        self.previous = self.report("a", "10-K", "2023-12-31", "2024-02-10", 2023, "FY")
        self.third = self.report("b", "10-Q", "2024-09-30", "2024-11-14", 2024, "Q3")
        self.annual = self.report("c", "10-K", "2024-12-31", "2025-02-26", 2024, "FY")

    def report(self, accn, form, end, filed, fy, fp):
        self.reports.append((accn, form, end, filed))
        row = dict(accn=accn, form=form, end=end, filed=filed, fy=fy, fp=fp)
        self.add(row, "Assets", 500)
        return row

    def add(self, report, tag, val, start=None, unit="USD"):
        self.tags.setdefault(tag, {"units": {}})["units"].setdefault(unit, []).append(
            dict(report, val=val, start=start))

    def read(self, accounts=("revenue",)):
        return extract_statements(1, {"cik": 1, "facts": {"us-gaap": self.tags}},
                                  self.reports, [2024], accounts, "2025-05-01", PERIODS)

    def revenues(self, year=100, ytd=85):
        tag = "RevenueFromContractWithCustomerExcludingAssessedTax"
        for report, value in ((self.annual, year), (self.third, ytd)):
            self.add(report, "Revenues", value, "2024-01-01")
            self.add(report, tag, 120, "2024-01-01")

    def test_total_has_priority_even_when_the_component_is_larger(self):
        self.revenues()
        rows = pd.DataFrame(self.read(["revenue", "revenues_total", "contract_revenue"]))
        fy = rows[rows.period.eq("FY")].set_index("account")
        self.assertEqual(fy.at["revenue", "value"], "100")
        self.assertEqual(fy.at["contract_revenue", "value"], "120")
        self.assertEqual(self.read()[4]["value"], "15")
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "annual.parquet"
            rows.to_parquet(target, index=False)
            self.assertEqual(audit_headlines(Path(tmp))[0], 2)
            rows.loc[rows.account.eq("revenue") & rows.period.eq("FY"), "value"] = None
            rows.to_parquet(target, index=False)
            with self.assertRaisesRegex(ValueError, "ingresos totales"):
                audit_headlines(Path(tmp))
        self.add(self.annual, "Revenues", 101, "2024-01-01")
        self.assertEqual(self.read()[0]["status"], "valor_ambiguo")
        self.assertIsNone(self.read()[4]["value"])

    def test_negative_residual_is_withheld_but_reported_negative_is_kept(self):
        self.revenues(year=80)
        q4 = self.read()[4]
        self.assertEqual((q4["status"], q4["value"]), ("ingreso_t4_no_verificado", None))
        self.assertEqual((q4["annual_value"], q4["ytd_value"]), ("80", "85"))
        self.add(self.annual, "Revenues", -5, "2024-10-01")
        self.assertEqual((self.read()[4]["status"], self.read()[4]["value"]), ("observado", "-5"))

    def test_cash_requires_independent_check_and_same_unit(self):
        self.add(self.annual, "Cash", 25)
        wider = "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"
        self.add(self.annual, wider, 25, unit="EUR")
        self.assertIsNone(self.read(["cash"])[0]["value"])
        self.add(self.annual, wider, 25)
        self.assertEqual(self.read(["cash"])[0]["cash_check_tag"], wider)
        self.add(self.annual, "RestrictedCash", 2)
        self.assertIsNone(self.read(["cash"])[0]["value"])
        self.add(self.annual, "CashEquivalentsAtCarryingValue", 0)
        self.assertEqual(self.read(["cash"])[0]["value"], "25")
        self.add(self.annual, "CashAndCashEquivalentsAtCarryingValue", 29)
        self.assertEqual(self.read(["cash"])[0]["value"], "29")

    def test_all_current_balance_requires_both_sides(self):
        self.tags["Assets"]["units"]["USD"].pop()
        self.add(self.annual, "AssetsCurrent", 70)
        self.add(self.annual, "LiabilitiesCurrent", 80)
        self.add(self.annual, "StockholdersEquity", -10)
        self.assertIsNone(self.read(["assets"])[0]["value"])
        self.assertIsNone(self.read(["liabilities"])[0]["value"])
        self.add(self.annual, "LiabilitiesAndStockholdersEquity", 70)
        assets, debt = self.read(["assets", "liabilities"])[:2]
        self.assertEqual((assets["value"], assets["asset_check_tag"]), ("70", "LiabilitiesAndStockholdersEquity"))
        self.assertEqual((debt["value"], debt["balance_formula"]), ("80", "LiabilitiesCurrent"))
        self.add(self.annual, "LongTermDebtNoncurrent", 4)
        self.assertIsNone(self.read(["liabilities"])[0]["value"])
        self.add(self.annual, "AssetsNoncurrent", 4)
        self.assertIsNone(self.read(["assets"])[0]["value"])

    def test_q4_common_concept_must_match_both_headlines(self):
        tag = "RevenueFromContractWithCustomerExcludingAssessedTax"
        self.add(self.annual, "Revenues", 100, "2024-01-01")
        self.add(self.annual, tag, 100, "2024-01-01")
        self.add(self.third, tag, 75, "2024-01-01")
        self.assertEqual((self.read()[4]["tag"], self.read()[4]["value"]), (tag, "25"))
        self.add(self.annual, tag, 80, "2024-01-01")
        self.assertEqual(self.read()[4]["status"], "sin_base_q4_compatible")

    def test_omission_check_reads_raw_facts_and_queue_keeps_accession(self):
        rows = self.read(["assets", "liabilities"])
        facts = {"facts": {"us-gaap": self.tags}}
        self.assertGreater(check_direct_gaps(rows, facts), 0)
        rows[0].update(value=None, status="cuenta_ausente")
        with self.assertRaisesRegex(ValueError, "Assets"):
            check_direct_gaps(rows, facts)
        self.add(self.annual, "Assets", 123)
        self.assertGreater(check_direct_gaps(rows, facts), 0)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            pd.DataFrame(rows).to_parquet(folder / "annual.parquet", index=False)
            pd.DataFrame([{"cik": rows[0]["cik"], "ticker": "EX"}]).to_parquet(folder / "issuers.parquet")
            q = review_queue(folder)
            self.assertTrue(q.accession.notna().all())
            self.assertIn("assets", q[q.period.eq("FY")].iloc[0].absent)

    def test_transition_requires_two_verified_windows_and_excludes_stub(self):
        self.reports[0] = ("a", "10-K", "2023-06-30", "2023-08-10")
        self.tags["Assets"]["units"]["USD"][0].update(end="2023-06-30", filed="2023-08-10")
        self.report("d", "10-Q", "2023-09-30", "2023-11-10", 2024, "Q1")
        first = self.report("e", "10-Q", "2024-03-31", "2024-05-10", 2024, "Q1")
        bridge = self.report("f", "10-KT", "2023-12-31", "2024-03-30", 2023, "FY")
        self.add(first, "Revenues", 31, "2024-01-01")
        self.revenues()
        self.assertIsNone(self.read()[1]["value"])
        self.add(bridge, "Revenues", 41, "2023-07-01")
        rows = self.read()
        self.assertEqual((rows[1]["accession"], rows[1]["value"]), ("e", "31"))
        self.assertIn("10-KT", rows[1]["period_evidence"])
        self.assertEqual(rows[4]["value"], "15")
        self.assertNotIn("f", {r["accession"] for r in rows})

    def test_control_change_blocks_mixed_calculations_not_reported_data(self):
        self.revenues()
        rows = self.read()
        sub = {"name": "New", "formerNames": [{"name": "Old", "from": "2020-01-01", "to": "2024-11-30"}]}
        controls = []
        page = dict(accessionNumber=["x", "y"], form=["8-K", "8-K"],
                    reportDate=["2024-12-01", "2024-12-10"], filingDate=["2024-12-03", "2024-12-11"],
                    items=["2.01, 5.01,5.02", "5.02"])
        history({"recent": page, "files": []}, 2024, None, controls=controls)
        self.assertEqual(controls, [("2024-12-01", "2024-12-03", "x")])
        add_issuer_history(rows, sub, controls, "2025-05-01")
        self.assertEqual(rows[0]["value"], "100")
        self.assertEqual((rows[4]["status"], rows[4]["value"]), ("cambio_control_t4", None))
        self.assertIn("x", rows[4]["control_filing_url"])
        frame = pd.DataFrame(rows).assign(ticker="EX", company="New")
        data = export_periods(frame, ("Q3", "Q4"), reconciliations(frame))
        self.assertTrue(data.control_anual.eq("Cambio de control").all())
        self.assertTrue(data.diferencia_anual_usd.isna().all())
        self.assertEqual(set(table_for(data, ["revenue"], "USD")["Nombre al cierre"]), {"Old", "New"})
        earlier = self.read()
        add_issuer_history(earlier, sub, controls, "2024-12-02")
        self.assertEqual(earlier[4]["value"], "15")
