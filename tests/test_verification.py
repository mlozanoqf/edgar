"""Negative controls for presentation, dates, currency, revision and publication."""
from datetime import date
from decimal import Decimal
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import pandas as pd
import requests

from annual_data import QUARTERS, PERIODS, extract_statements
from annual_sources import add_issuer_history, history, live_rows
from balance_evidence import layout, valid_layout
from coverage_audit import audit_intervals
from financial_query import (annotate, export_periods, reconciliations, csv_for, ifrs_export,
                             ifrs_table, quality_summary, table_for)
from ifrs_data import extract_ifrs
from snapshot_release import audit_statements, audit_verified
from source_checks import DERIVED, DIRECT, verify_sources
from statement_evidence import (INDEX_FILE, Line, archive_keys, prepare_index,
                                quarter_id, read_index, rounded_end, statement_lines)

NET = "RevenueFromContractWithCustomerExcludingAssessedTax"
REGULATED = "RegulatedAndUnregulatedOperatingRevenue"
TOTAL = "LiabilitiesAndStockholdersEquity"
YEAR = "2024-01-01"
CUTOFF = "2025-04-01"
CIK = "0000000001"


class Cases(unittest.TestCase):
    def test_counts_follow_csv_even_when_flagged_numbers_are_also_reported_or_calculated(self):
        frame = pd.DataFrame({
            "value": ["0", "70", "69", "-5", None],
            "status": ["observado", "calculado_balance", "observado", "calculado_q4", "cuenta_ausente"],
            "balance_control": [None, "Calculado y conciliado", "Diferencia con el desglose", None, None],
            "quality_flag": [None, None, None, "Otro acumulado", None],
        })
        data = annotate(frame)
        self.assertEqual(data.estado_dato.tolist(), ["Reportado", "Calculado", "Revisar", "Revisar", "Faltante"])
        self.assertEqual(data.at[2, "value"], "69")
        self.assertIn("desglose de pasivos", data.at[2, "revision"])
        self.assertEqual(quality_summary(data), "1 reportado · 1 calculado · 2 para revisar · 1 faltante")
        self.assertEqual(quality_summary(data.head(1)), "1 reportado · 0 calculados · 0 faltantes")

    def setUp(self):
        self.raw = {}
        self.facts = {"cik": 1, "facts": {"us-gaap": self.raw}}
        self.reports = []
        self.prior = self.report(2023, "FY", "2023-12-31", "2024-02-15")
        self.one = self.report(2024, "Q1", "2024-03-31", "2024-05-01")
        self.two = self.report(2024, "Q2", "2024-06-30", "2024-08-01")
        self.three = self.report(2024, "Q3", "2024-09-30", "2024-11-01")
        self.year = self.report(2024, "FY", "2024-12-31", "2025-02-15")

    def report(self, year, fp, end, filed, form=None, assets=500):
        acc = f"0000000001-{filed[2:4]}-{len(self.reports)+1:06d}"
        form = form or ("10-K" if fp == "FY" else "10-Q")
        self.reports.append((acc, form, end, filed))
        item = dict(fy=year, fp=fp, end=end, filed=filed, accn=acc, form=form)
        if assets is not None:
            self.add(item, "Assets", assets)
        return item

    def add(self, report, tag, value, start=None, unit="USD", **fields):
        container = self.raw.setdefault(tag, {"units": {}})["units"]
        item = report | dict(val=value, start=start) | fields
        container.setdefault(unit, []).append(item)
        return item

    def line(self, report, tag, amount, count="4", label="Net sales", **fields):
        return Line(CIK, report["accn"], report["form"], report["filed"], rounded_end(report["end"]),
                    str(report["fy"]), report["fp"], "2", "4", tag, label, count, str(amount),
                    quarter_id(report["filed"]))._replace(**fields)

    def rows(self, accounts=("revenue",), periods=PERIODS, index=None, cutoff=CUTOFF, years=(2024,)):
        return extract_statements(1, self.facts, self.reports, years, accounts, cutoff,
                                  periods, statement_index=index)

    def verify(self, rows, index=None, day=CUTOFF):
        return verify_sources(1, rows, self.facts, self.reports, day, statement_index=index)

    def revenue_change(self, annual_tag=NET, earlier="Revenues", common="Revenues"):
        self.add(self.year, annual_tag, 100, YEAR)
        self.add(self.three, earlier, 73, YEAR)
        quarter = self.report(2025, "Q3", "2025-09-30", "2025-11-01")
        annual = self.report(2025, "FY", "2025-12-31", "2026-02-15")
        prev = self.add(quarter, common, 73, YEAR, end=self.three["end"])
        whole = self.add(annual, common, 100, YEAR, end=self.year["end"])
        return prev, whole

    def test_identical_revenue_comparatives_authorize_only_the_original_difference(self):
        prior, total = self.revenue_change()
        day = total["filed"]
        for cutoff in (CUTOFF, prior["filed"], "2026-02-14"):
            self.assertIsNone(self.rows(cutoff=cutoff)[4]["value"])
        rows = self.rows(cutoff=day)
        q4 = rows[4]
        self.assertEqual((q4["status"], q4["value"], q4["tag"], q4["ytd_tag"]),
                         ("calculado_q4", "27", NET, "Revenues"))
        self.assertEqual((q4["accession"], q4["ytd_accession"]), (self.year["accn"], self.three["accn"]))
        self.assertEqual((q4["confirmation_tag"], q4["confirmation_accession"], q4["confirmation_ytd_accession"]),
                         ("Revenues", total["accn"], prior["accn"]))
        self.assertEqual(self.verify(rows, day=day)["confirmed_revenue_quarters"], 1)
        frame = pd.DataFrame(rows).assign(ticker="EX", company="Example")
        result = export_periods(frame, QUARTERS, reconciliations(frame))
        last = result.loc[result.period.eq("Q4")].iloc[0]
        self.assertEqual((last.value, last.estado_dato), ("27", "Revisar"))
        self.assertIn(total["accn"], last.confirmation_url)
        self.assertIn(prior["accn"], last.confirmation_ytd_url)
        self.assertIn(prior["accn"], csv_for(result).decode())
        for field, wrong in (("confirmation_tag", NET), ("confirmation_ytd_accession", self.three["accn"]),
                             ("confirmation_filed", "2026-02-16"), ("ytd_tag", NET)):
            bad = [r.copy() for r in rows]
            bad[4][field] = wrong
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.verify(bad, day=day)
            changed = frame.copy()
            changed.loc[4, field] = wrong
            with self.subTest(field=field), self.assertRaises(ValueError):
                export_periods(changed, QUARTERS, reconciliations(changed))
        for field, wrong in (("annual_value", "101"), ("quality_flag", " "), ("unit", "EUR"),
                             ("confirmation_accession", ""), ("value", None)):
            changed = frame.copy()
            changed.loc[4, field] = wrong
            with self.subTest(field=field), self.assertRaises(ValueError):
                export_periods(changed, QUARTERS, reconciliations(changed))
        for changed in (frame.drop(columns=["confirmation_tag", "ytd_tag"]),
                        frame.assign(tag=frame.tag.mask(frame.period.eq("9M"), pd.NA))):
            with self.assertRaises(ValueError):
                export_periods(changed, QUARTERS, reconciliations(changed))
        prior["val"] = 72
        self.assertIsNone(self.rows(cutoff=day)[4]["value"])
        with self.assertRaises(ValueError):
            self.verify(rows, day=day)

    def test_annual_and_nine_month_confirmations_need_exact_original_periods_and_currency(self):
        # A request for Q4 alone must load both original tags even when
        # both comparative disclosures use the annual tag.
        _, total = self.revenue_change(common=NET)
        day = total["filed"]
        quarter = self.rows(periods=("Q4",), cutoff=day)
        self.assertEqual(quarter[0]["value"], "27")
        self.assertEqual(self.verify(quarter, day=day)["confirmed_revenue_quarters"], 1)
        for change in ({"start": "2024-01-02"}, {"end": "2024-09-29"}, {"fp": "Q2"}, {"fy": 2024},
                       {"segment": "Other"}, {"scenario": "Plan"}, {"form": "8-K"}, {"val": 73000}):
            self.setUp()
            prior, total = self.revenue_change(annual_tag="Revenues", earlier=NET)
            self.assertEqual(self.rows(cutoff=total["filed"])[4]["value"], "27")
            prior.update(change)
            with self.subTest(change=change):
                self.assertIsNone(self.rows(cutoff=total["filed"])[4]["value"])
        self.setUp()
        prior, total = self.revenue_change()
        self.raw["Revenues"]["units"]["USD"].remove(prior)
        self.raw["Revenues"]["units"]["EUR"] = [prior]
        self.assertIsNone(self.rows(cutoff=total["filed"])[4]["value"])

    def test_revenue_confirmation_rejects_changes_in_basis_control_and_original_filings(self):
        for tag in ("RevenueFromContractWithCustomerIncludingAssessedTax", "RevenuesNetOfInterestExpense"):
            self.setUp()
            _, total = self.revenue_change(annual_tag=tag)
            self.assertIsNone(self.rows(cutoff=total["filed"])[4]["value"])
        self.setUp()
        prior, total = self.revenue_change()
        day = total["filed"]
        rows = self.rows(cutoff=day)
        add_issuer_history(rows, {"name": "New"}, [("2025-11-02", "2025-11-04", "x")], day)
        self.assertEqual(rows[4]["status"], "cambio_control_confirmacion")
        self.assertIsNone(rows[4]["value"])
        self.assertIsNone(rows[4]["confirmation_tag"])
        self.verify(rows, day=day)
        self.report(2025, "Q3", "2025-09-30", "2025-11-15", "10-Q/A")
        self.assertIsNone(self.rows(cutoff=day)[4]["value"])
        self.setUp()
        prior, total = self.revenue_change()
        self.add(total, NET, 101, YEAR)
        self.assertIsNone(self.rows(cutoff=day)[4]["value"])

    def test_cover_date_cannot_displace_a_corroborated_quarter(self):
        acc, form, close, filed = self.reports[1]
        self.reports[1] = acc, form, filed, filed
        cover = self.one | dict(end=filed, val=998)
        self.facts["facts"]["dei"] = {"EntityCommonStockSharesOutstanding": {"units": {"shares": [cover]}}}
        total = self.add(self.one, TOTAL, 500)
        first = self.add(self.one, "Revenues", 12, YEAR)
        second = self.add(self.two, "Revenues", 16, "2024-04-01")
        half = self.add(self.two, "Revenues", 28, YEAR)
        rows = self.rows(["assets", "revenue"], ["Q1"])
        self.assertEqual([r["value"] for r in rows], ["500", "12"])
        for r in rows:
            self.assertEqual((r["end"], r["submissions_end"], r["accession"]), (close, filed, acc))
            self.assertIn(self.two["accn"], r["period_evidence"])
        self.verify(rows)
        for item in (total, first, second, half):
            item["val"] += 1
            self.assertIsNone(self.rows(["assets"], ["Q1"])[0]["value"])
            item["val"] -= 1
        cover["fp"] = "Q2"
        self.assertIsNone(self.rows(["assets"], ["Q1"])[0]["value"])
        cover["fp"] = "Q1"
        self.add(self.one, "CashAndCashEquivalentsAtCarryingValue", 8, end=filed)
        assets, cash = self.rows(["assets", "cash"], ["Q1"])
        self.assertIsNone(assets["value"])
        self.assertEqual((cash["value"], cash["end"]), ("8", filed))

    def test_usd_subcent_is_flagged_without_changing_the_download(self):
        item = self.add(self.one, "Revenues", "0.005", YEAR)
        rows = self.rows(periods=["Q1"])
        self.verify(rows)
        self.verify(rows)
        self.assertEqual(rows[0]["quality_flag"].count("fracciones de centavo"), 1)
        data = annotate(pd.DataFrame(rows).assign(ticker="ABC", company="Issuer"))
        self.assertEqual(data.at[0, "estado_dato"], "Revisar")
        self.assertIn(",0.005,USD,", csv_for(data).decode("utf-8-sig"))
        item["val"] = "0.0100"
        rows = self.rows(periods=["Q1"])
        self.verify(rows)
        self.assertIsNone(rows[0]["quality_flag"])

    def test_zero_sum_cannot_resolve_a_disputed_close_but_the_filing_remains_visible(self):
        acc, form, close, filed = self.reports[1]
        self.reports[1] = acc, form, filed, filed
        self.add(self.one, TOTAL, 500)
        for report, start in [(self.one, YEAR), (self.two, "2024-04-01"), (self.two, YEAR)]:
            self.add(report, NET, 0, start)
        row = self.rows(["assets"], ["Q1"])[0]
        self.assertEqual((row["status"], row["value"], row["accession"]), ("cierre_sin_confirmar", None, acc))
        self.assertIn(acc, row["filing_url"])
        self.assertIn(close, row["period_evidence"])
        self.assertIn(filed, row["period_evidence"])
        # One shared concept is insufficient. Later standalone figures must
        # not be lost when the next report independently establishes both intervals.
        self.assertIsNone(self.rows(["revenue"], ["Q2"])[0]["value"])
        self.add(self.two, "OperatingIncomeLoss", 33, "2024-04-01")
        self.add(self.two, "OperatingIncomeLoss", 44, YEAR)
        self.add(self.two, "NetIncomeLoss", 36, YEAR)
        rows = self.rows(["operating_income", "net_income"], ["Q1", "Q2"])
        first, missing, second, no_subtraction = rows
        self.assertEqual(first["status"], "cierre_sin_confirmar")
        self.assertIsNone(missing["value"])
        self.assertEqual((second["status"], second["value"], second["start"], second["accession"]),
                         ("observado", "33", "2024-04-01", self.two["accn"]))
        self.assertIn("Trimestre desde 2024-04-01", second["period_evidence"])
        self.assertIsNone(no_subtraction["value"])
        self.verify(rows)

    def test_submissions_times_resolve_same_day_strictly_and_preserve_amendment_scope(self):
        revised = self.report(2024, "Q1", self.one["end"], self.one["filed"], "10-Q/A", assets=820)
        self.add(self.one, "Revenues", 87, YEAR)
        original, amendment = self.one["accn"], revised["accn"]
        first, last = "2024-04-30T23:14:53.000Z", "2024-05-01T17:00:13.000Z"
        fields = ("accessionNumber", "form", "reportDate", "filingDate")
        recent = dict(zip(fields, zip(self.reports[-1])))
        older = dict(zip(fields, zip(*self.reports[:-1])))
        recent["acceptanceDateTime"] = [last]
        older["acceptanceDateTime"] = [None, first, None, None, None]
        page = "CIK0000000001-submissions-001.json"
        source = {"cik": CIK, "filings": {"recent": recent, "files": [{"name": page}]}}

        def fetch(url, contact):
            return older if url.endswith(page) else self.facts if "companyfacts" in url else source

        rows = live_rows(CIK, [2024], ["assets", "revenue"], CUTOFF, "", fetch, ["Q1"])
        self.assertEqual([r["value"] for r in rows], ["820", None])
        self.assertEqual(rows[0]["accession"], amendment)
        for text in (original, amendment, first, last):
            self.assertIn(text, rows[0]["period_evidence"])
        accepted = {amendment: last, original: first}
        with self.assertRaises(ValueError):
            verify_sources(1, rows, self.facts, self.reports, CUTOFF, accepted_at=accepted | {original: last})
        for invalid in (None, {}, {original: first}, {original: last, amendment: first},
                        {original: last, amendment: last}, {original: "malformed", amendment: last},
                        {original: first[:-1], amendment: last}, {original: first, amendment: "2024-06-05T10:00:00Z"}):
            row, = extract_statements(1, self.facts, self.reports, [2024], ["assets"], CUTOFF, ["Q1"],
                                      accepted_at=invalid)
            self.assertEqual(row["status"], "filing_ambiguo")
            self.assertIsNone(row["value"])
        # An overlapping historical page with a contradictory time cannot break a tie.
        stamps = {original: last}
        history(source["filings"], 2024, lambda name: older, accepted_at=stamps)
        self.assertIsNone(stamps[original])
        duplicate = self.report(2024, "Q1", self.one["end"], self.one["filed"])
        row, = extract_statements(1, self.facts, self.reports, [2024], ["assets"], CUTOFF, ["Q1"],
                                  accepted_at=accepted | {duplicate["accn"]: "2024-05-01T13:33:05Z"})
        self.assertEqual(row["status"], "filing_ambiguo")

    def quarterly_proof(self, *, q2_year=2024, annual_year=2024):
        """Deliberately reuse Q1 on the June 10-Q. All facts keep their actual intervals."""
        self.two.update(fy=q2_year, fp="Q1")
        self.year.update(fy=annual_year)
        for item in self.raw["Assets"]["units"]["USD"]:
            if item["accn"] == self.two["accn"]:
                item.update(fy=q2_year, fp="Q1", val=760)
            if item["accn"] == self.year["accn"]:
                item.update(fy=annual_year)
        for report, amount, start in ((self.one, 12, YEAR), (self.two, 28, YEAR), (self.two, 16, "2024-04-01"),
                                      (self.three, 50, YEAR), (self.three, 22, "2024-07-01"), (self.year, 76, YEAR)):
            self.add(report, NET, amount, start)
        return self.raw[NET]["units"]["USD"]

    def test_calendar_stress_test_uses_an_unchanged_answer_key_and_withholds_unproven_cases(self):
        from tests.verify_calendar_recovery import exercise
        self.quarterly_proof()
        for concept in self.raw.values():
            for fact in concept["units"]["USD"]:
                if fact["accn"] == self.two["accn"]:
                    fact["fp"] = "Q2"
        baseline = json.dumps(self.facts)
        reports = {a: (f, e, d) for a, f, e, d in self.reports}
        result = exercise(CIK, self.facts, reports, CUTOFF)
        # This fixture has no comparative balance totals. The independent
        # challenge with an untagged prior 10-K must stay unresolved.
        # This fixture has no matching liabilities-and-equity total. Neither
        # a Q4-labelled annual nor a base-form amendment may be accepted.
        self.assertEqual(result, {"ejercicios": 1, "trimestre_recuperado": 1, "sin_evidencia_retenido": 1,
                                  "etiqueta_FY_retenida": 1, "etiqueta_FY_sin_evidencia_retenida": 1,
                                  "anual_Q4_retenido": 1, "anual_Q4_sin_evidencia_retenido": 1,
                                  "enmienda_retenida": 1, "enmienda_sin_evidencia_retenida": 1})
        self.assertEqual(baseline, json.dumps(self.facts))
        reports["additional"] = ("10-Q/A", self.two["end"], "2024-08-12")
        self.assertFalse(exercise(CIK, self.facts, reports, CUTOFF))

    def test_calendar_stress_test_challenges_untagged_and_duplicate_annual_reports(self):
        from tests.verify_calendar_recovery import exercise
        self.raw.clear()
        self.reports.clear()
        self.report(2022, "FY", "2022-12-31", "2023-02-15")
        for year in (2023, 2024, 2025):
            for fp, end, filed, value in (("Q1", "03-31", "05-01", 10), ("Q2", "06-30", "08-01", 26),
                                          ("Q3", "09-30", "11-01", 42), ("FY", "12-31", "02-15", 60)):
                r = self.report(year, fp, f"{year}-{end}", f"{year + (fp == 'FY')}-{filed}")
                self.add(r, NET, value, f"{year}-01-01")
                if fp in ("Q2", "Q3"):
                    self.add(r, NET, 16, f"{year}-04-01" if fp == "Q2" else f"{year}-07-01")
        reports = {a: (f, e, d) for a, f, e, d in self.reports}
        result = exercise(CIK, self.facts, reports, "2026-02-28")
        self.assertEqual(result["ejercicios"], 3)
        for key in ("salto", "duplicado"):
            self.assertEqual(result[key + "_recuperado"], 1)
            self.assertEqual(result[key + "_sin_evidencia_retenido"], 1)

    def test_repeated_fiscal_labels_require_actual_dates_and_both_exact_reconciliations(self):
        amounts = self.quarterly_proof()
        self.assertIsNone(self.rows(periods=["Q1"], cutoff="2024-12-31")[0]["value"])
        rows = self.rows(periods=(*QUARTERS, "H1", "9M", "FY"))
        self.assertEqual([r["value"] for r in rows], ["12", "16", "22", "26", "28", "50", "76"])
        self.assertEqual([r["reported_fp"] for r in rows[:3]], ["Q1", "Q1", "Q3"])
        self.assertEqual(rows[1]["start"], "2024-04-01")
        self.assertIn(self.year["accn"], rows[1]["period_evidence"])
        self.assertIn(self.one["accn"], rows[4]["period_evidence"])
        self.assertEqual(self.verify(rows)["corroborated_labels"], 2)
        self.assertEqual(self.rows(["assets"], ["Q2"])[0]["value"], "760")
        with self.assertRaises(ValueError):
            self.verify([rows[1] | {"reported_fp": "Q2"}])
        with self.assertRaises(ValueError):
            self.verify([rows[1] | {"period": "Q3"}])
        with tempfile.TemporaryDirectory() as path:
            file = Path(path) / "annual.parquet"
            pd.DataFrame(rows).to_parquet(file, index=False)
            self.assertTrue(audit_statements(Path(path)))
            pd.DataFrame([rows[4] | {"period_evidence": None}]).to_parquet(file, index=False)
            with self.assertRaises(ValueError):
                audit_statements(Path(path))
        for position, key, wrong in ((0, "val", 13), (3, "val", 51), (4, "start", "2024-07-02"),
                                     (5, "start", "2024-01-02"), (2, "segment", "Branch")):
            original = amounts[position]
            amounts[position] = original | {key: wrong}
            self.assertTrue(all(r["value"] is None for r in self.rows(["assets"], ["Q1", "Q2"])))
            amounts[position] = original
        amounts.append(amounts[2] | {"val": 15})
        self.assertIsNone(self.rows(periods=["Q1"])[0]["value"])
        amounts.pop()
        self.reports.append(("other", "10-Q", "2024-05-31", "2024-07-01"))
        self.assertIsNone(self.rows(periods=["Q2"])[0]["value"])
        self.reports[-1] = ("other", "10-KT", "2024-03-31", "2024-07-01")
        self.assertIsNone(self.rows(periods=["Q2"])[0]["value"])

    def test_reported_and_verified_focus_cannot_be_crossed_in_presentation(self):
        self.quarterly_proof(q2_year=2023)
        line = self.line(self.two, NET, 16, "1")
        for year, fp, usable in (("2023", "Q1", True), ("2024", "Q2", True), ("2024", "Q1", False),
                                 ("2023", "Q2", False), ("2023", "Q3", False)):
            index = {line.accession: {"1": line._replace(fy=year, fp=fp)}}
            found, = self.rows(periods=["Q2"], index=index)
            self.assertEqual((found["reported_fy"], found["reported_fp"]), ("2023", "Q1"))
            self.assertEqual(bool(found["statement_file"]), usable)
            self.verify([found], index)

    def test_cross_year_collision_keeps_only_the_truly_proven_period(self):
        self.quarterly_proof()
        self.report(2024, "Q1", "2025-06-30", "2025-08-05", assets=112)
        # The late 10-Q is outside the proven year. It cannot be assigned a
        # new label merely by eliminating the two successfully resolved ones.
        rows = self.rows(["assets"], ["Q1", "Q2"], cutoff="2025-10-01", years=(2024, 2025))
        self.assertEqual([r["value"] for r in rows], ["500", "760", None, None])
        self.assertIn(self.reports[-1][0], rows[0]["period_evidence"])

    def test_amendment_cannot_move_the_quarter_or_fill_its_own_missing_items(self):
        amounts = self.quarterly_proof()
        for fact in self.raw["Assets"]["units"]["USD"] + amounts:
            if fact["accn"] == self.two["accn"]:
                fact["fp"] = "Q2"
        self.add(self.two | {"fp": "Q2"}, "Liabilities", 38)
        amendment = self.report(2024, "Q1", self.two["end"], "2024-12-04", "10-Q/A", assets=792)
        self.add(amendment, NET, 28, YEAR)
        quarter = self.add(amendment, NET, 16, "2024-04-01")
        self.reports.reverse()
        rows = self.rows(["assets", "liabilities", "revenue"], ["Q2"])
        self.assertEqual([r["value"] for r in rows], ["792", None, "16"])
        for r in rows:
            self.assertEqual((r["reported_fp"], r["accession"]), ("Q1", amendment["accn"]))
            self.assertIn(self.two["accn"], r["period_evidence"])
        self.verify(rows)
        quarter["val"] = 17
        self.assertIsNone(self.rows(["assets"], ["Q2"])[0]["value"])
        quarter["val"] = 16
        amounts[2]["val"] = 17
        self.assertIsNone(self.rows(["assets"], ["Q2"])[0]["value"])

    def test_lower_cumulative_sales_warn_on_a_different_account_even_without_selecting_sales(self):
        self.add(self.year, "Revenues", 110, YEAR)
        self.add(self.three, "Revenues", 140, YEAR)
        self.add(self.year, "OperatingIncomeLoss", -23, YEAR)
        self.add(self.three, "OperatingIncomeLoss", -18, YEAR)
        for periods in (["Q4"], PERIODS):
            rows = self.rows(["operating_income"], periods)
            counts = self.verify(rows)
            self.assertEqual(counts["declining_sales_residuals"], 1)
            last, = [row for row in rows if row["period"] == "Q4"]
            self.assertEqual((last["value"], last["status"]), ("-5", "calculado_q4"))
            self.assertIn("Revenues, de 140 a 110 USD", last["quality_flag"])
            self.assertEqual(annotate(pd.DataFrame([last])).iloc[0].estado_dato, "Revisar")
            self.assertFalse(any(row["quality_flag"] for row in rows if row["period"] != "Q4"))
        self.add(self.year, "OperatingIncomeLoss", -5, "2024-10-01")
        rows = self.rows(["operating_income"], ["Q4"])
        self.assertFalse(self.verify(rows)["declining_sales_residuals"])
        self.assertEqual(rows[0]["status"], "observado")

    def test_decline_warning_needs_a_common_concept_and_both_exact_intervals(self):
        self.add(self.year, "OperatingIncomeLoss", 10, YEAR)
        self.add(self.three, "OperatingIncomeLoss", 9, YEAR)
        self.add(self.three, NET, 280, YEAR)
        self.add(self.year, "Revenues", 200, YEAR)
        self.add(self.year, NET, 200, YEAR, unit="EUR")
        self.add(self.year, NET, 200, "2024-01-02")
        self.add(self.year, NET, 200, YEAR, segment="product")

        def check():
            return self.verify(self.rows(["operating_income"], ["Q4"]))["declining_sales_residuals"]

        self.assertFalse(check())
        self.add(self.year, NET, 200, YEAR)
        self.assertEqual(check(), 1)
        self.add(self.three, "Revenues", 100, YEAR)
        self.assertFalse(check())

    def test_decline_warning_skips_a_prior_period_represented_in_the_same_report(self):
        self.add(self.year, NET, 120, YEAR)
        self.add(self.three, NET, 180, YEAR)
        self.add(self.year, "OperatingIncomeLoss", 29, YEAR)
        self.add(self.three, "OperatingIncomeLoss", 16, YEAR)
        self.add(self.year, "OperatingIncomeLoss", 13, YEAR, end=self.three["end"])
        rows = self.rows(["operating_income"], ["Q4"])
        self.assertFalse(self.verify(rows)["declining_sales_residuals"])
        self.assertEqual((rows[0]["value"], rows[0]["ytd_accession"]), ("16", self.year["accn"]))
        self.assertEqual(rows[0]["original_ytd_value"], "16")

    def test_amendment_interval_is_not_confirmed_by_an_equal_amount(self):
        self.add(self.year, NET, 110, YEAR)
        original = self.add(self.year, NET, 40, "2024-10-02")
        revised = self.report(2024, "FY", self.year["end"], "2025-03-02", "10-K/A")
        self.add(revised, NET, 110, YEAR)
        self.add(revised, NET, 40, "2024-10-01")
        rows = self.rows(periods=["FY", "Q4"])
        checks = self.verify(rows)
        self.assertEqual(checks["amendment_interval_alerts"], 1)
        annual, last = rows
        self.assertIsNone(annual["quality_flag"])
        self.assertEqual((last["value"], last["start"], last["status"]), ("40", "2024-10-01", "observado"))
        for text in (self.year["accn"], revised["accn"], original["start"], last["start"]):
            self.assertIn(text, last["quality_flag"])
        result = annotate(pd.DataFrame(rows))
        self.assertEqual(result.estado_dato.tolist(), ["Reportado", "Revisar"])
        self.assertIn("Company Facts", result.revision.iloc[-1])
        # An earlier cutoff cannot inherit a warning from an amendment.
        day = "2025-02-20"
        past = self.rows(periods=["FY"], cutoff=day)
        self.assertFalse(self.verify(past, day=day)["amendment_interval_alerts"])
        self.assertEqual(past[0]["accession"], self.year["accn"])

    def test_amendment_compares_one_issuer_tag_currency_and_duration(self):
        amended = self.report(2024, "Q2", self.two["end"], "2024-09-10", "10-Q/A")
        self.add(amended, NET, 70, YEAR)
        self.add(amended, NET, 38, "2024-04-01")
        self.add(self.two, NET, 75, YEAR)  # two quarters, no date conflict
        self.add(self.two, NET, 38, "2024-04-02", unit="EUR")
        self.add(self.two, NET, 38, "2024-04-02", segment="product")
        self.add(self.two, "NetIncomeLoss", 38, "2024-04-02")
        self.add(self.year, NET, 38, "2024-04-02", end=self.two["end"])
        pair = self.rows(periods=["H1", "Q2"])
        self.assertEqual([r["value"] for r in pair], ["70", "38"])
        self.assertFalse(self.verify(pair)["amendment_interval_alerts"])
        self.add(self.two, NET, 39, "2024-04-02")
        pair = self.rows(periods=["H1", "Q2"])
        self.assertEqual(self.verify(pair)["amendment_interval_alerts"], 1)
        self.assertIn("2024-04-02", pair[1]["quality_flag"])
        self.add(self.two, NET, 39, "2024-04-01")
        self.assertFalse(self.verify(self.rows(periods=["Q2"]))["amendment_interval_alerts"])

    def test_verify_each_unchanged_amended_operand_and_keep_all_evidence(self):
        original_nine = self.add(self.three, NET, 70, YEAR)
        original_total = self.add(self.year, NET, 110, YEAR)
        quarter = self.report(2024, "Q3", self.three["end"], "2024-12-03", "10-Q/A")
        annual = self.report(2024, "FY", self.year["end"], "2025-03-02", "10-K/A")
        self.add(quarter, NET, 70, YEAR)
        self.add(annual, NET, 110, YEAR)
        rows = self.rows()
        checks = self.verify(rows)
        self.assertEqual(checks["amended_residuals"], 1)
        last = next(r for r in rows if r["period"] == "Q4")
        self.assertEqual((last["status"], last["value"]), ("calculado_q4", "40"))
        self.assertEqual((last["accession"], last["ytd_accession"]), (annual["accn"], quarter["accn"]))
        frame = pd.DataFrame(rows).assign(ticker="Ejemplo")
        exported = export_periods(frame, QUARTERS, reconciliations(frame))
        self.assertEqual(exported.loc[exported.period.eq("Q4"), "ytd_form"].item(), "10-Q/A")
        for report in (self.year, self.three, annual, quarter):
            self.assertIn(report["accn"], last["value_evidence"])
        for fact in (original_nine, original_total):
            fact["val"] -= 1
            with self.assertRaises(ValueError):
                self.verify([last.copy()])
            self.assertIsNone(self.rows(periods=["Q4"])[0]["value"])
            fact["val"] += 1
        earlier = self.report(2024, "FY", self.year["end"], "2025-02-28", "10-K/A")
        other = self.add(earlier, NET, 109, YEAR)
        self.assertIsNone(self.rows(periods=["Q4"])[0]["value"])
        other["val"] = 110
        restored = self.rows(periods=["Q4"])
        self.verify(restored)
        self.assertIn(earlier["accn"], restored[0]["value_evidence"])
        self.add(earlier, NET, 71, YEAR, end=self.three["end"])
        self.assertIsNone(self.rows(periods=["Q4"])[0]["value"])
        with self.assertRaises(ValueError):
            self.verify(restored)

    def test_amended_total_must_not_hide_a_quarter_or_mix_a_later_amendment(self):
        self.add(self.three, "NetIncomeLoss", 45, YEAR)
        self.add(self.year, "NetIncomeLoss", 60, YEAR)
        updated = self.report(2024, "FY", self.year["end"], "2025-03-18", "10-K/A")
        self.add(updated, "NetIncomeLoss", 60, YEAR)
        original_quarter = self.add(self.year, "NetIncomeLoss", 14, "2024-10-01")
        query = lambda: self.rows(["net_income"], ["Q4"])[0]
        self.assertIsNone(query()["value"])
        original_quarter["val"] = None
        self.assertEqual(query()["value"], "15")
        revised = self.report(2024, "Q3", self.three["end"], "2025-03-02", "10-Q/A")
        self.add(revised, "NetIncomeLoss", 45, YEAR)
        self.assertIsNone(query()["value"])

    def test_matching_amended_first_quarter_can_support_a_verified_second_quarter(self):
        self.add(self.one, "Revenues", 25, YEAR)
        changed = self.report(2024, "Q1", self.one["end"], self.one["filed"], "10-Q/A")
        self.add(changed, "Revenues", 25, YEAR)
        self.add(self.two, "Revenues", 57, YEAR)
        times = {self.one["accn"]: "2024-05-01T12:03:00Z", changed["accn"]: "2024-05-01T12:04:00Z"}
        rows = extract_statements(1, self.facts, self.reports, [2024], ["revenue"], CUTOFF,
                                  ["Q2"], accepted_at=times)
        self.assertEqual((rows[0]["value"], rows[0]["status"]), ("32", "calculado_acumulados"))
        verify_sources(1, rows, self.facts, self.reports, CUTOFF, accepted_at=times)
        with self.assertRaises(ValueError):
            self.verify(rows)
        self.assertIsNone(self.rows(periods=["Q2"])[0]["value"])

    def test_annual_amendment_with_conflicting_year_requires_both_boundaries(self):
        amounts = self.quarterly_proof()
        for fact in self.raw["Assets"]["units"]["USD"] + amounts:
            if fact["accn"] == self.two["accn"]:
                fact["fp"] = "Q2"
        amended = self.report(2025, "FY", self.year["end"], "2025-03-02", "10-K/A", assets=518)
        self.add(amended, NET, 81, YEAR)
        self.assertIsNone(self.rows(["assets"], ["FY"])[0]["value"])
        self.report(2025, "FY", "2025-12-31", "2026-02-06")
        rows = self.rows(["assets", "revenue"], ["FY"], cutoff="2026-02-07")
        self.assertEqual([r["value"] for r in rows], ["518", "81"])
        self.assertEqual(rows[1]["reported_fy"], "2025")
        self.assertIn(self.year["accn"], rows[0]["period_evidence"])
        self.verify(rows, day="2026-02-07")
        amounts[5]["start"] = "2024-02-01"
        self.assertIsNone(self.rows(["assets"], ["FY"], cutoff="2026-02-07")[0]["value"])

    def test_misplaced_balance_is_not_exported_as_a_six_month_first_quarter(self):
        self.reports.remove(self.reports[1])
        self.raw["Assets"]["units"]["USD"][2]["fp"] = "Q1"
        gap, = self.rows(["assets"], ["Q1"])
        self.assertIsNone(gap["value"])
        self.assertEqual(gap["status"], "cronologia_incompatible")
        self.assertEqual(gap["accession"], self.two["accn"])

    def test_colliding_annual_and_quarter_require_the_following_year_as_well(self):
        self.quarterly_proof(annual_year=2023)
        self.assertIsNone(self.rows(periods=["FY"])[0]["value"])
        later = []
        for fp, end, filed, value in (("Q1", "03-31", "2025-05-05", 18), ("Q2", "06-30", "2025-08-07", 34),
                                      ("Q3", "09-30", "2025-11-04", 50), ("FY", "12-31", "2026-02-08", 72)):
            item = self.report(2025, fp, f"2025-{end}", filed)
            later.append(self.add(item, NET, value, "2025-01-01"))
            if fp in ("Q2", "Q3"):
                self.add(item, NET, 16, "2025-04-01" if fp == "Q2" else "2025-07-01")
        cutoff = "2026-03-01"
        rows = self.rows(periods=("FY", "Q1", "Q2", "Q3", "Q4"), cutoff=cutoff)
        self.assertEqual([r["value"] for r in rows], ["76", "12", "16", "22", "26"])
        self.assertEqual(rows[0]["reported_fy"], "2023")
        self.assertIn(later[-1]["accn"], rows[0]["period_evidence"])
        self.verify(rows, day=cutoff)
        later[2]["val"] += 1
        self.assertIsNone(self.rows(periods=["FY"], cutoff=cutoff)[0]["value"])

    def test_untagged_year_is_not_filled_from_the_following_report(self):
        amounts = self.quarterly_proof(annual_year=2023)
        for concept in self.raw.values():
            values = concept["units"]["USD"]
            values[:] = [fact for fact in values if fact["accn"] != self.prior["accn"]]
            for fact in values:
                if fact["accn"] == self.two["accn"]:
                    fact["fp"] = "Q2"
        self.report(2022, "FY", "2022-12-31", "2023-02-15")
        self.report(2025, "FY", "2025-12-31", "2026-02-15")
        cutoff = "2026-03-01"
        old, current = self.rows(["assets"], ["FY"], years=(2023, 2024), cutoff=cutoff)
        self.assertIsNone(old["value"])
        self.assertEqual((old["accession"], old["status"]), (self.prior["accn"], "sin_contexto_anual"))
        self.assertEqual((current["accession"], current["reported_fy"]), (self.year["accn"], "2023"))
        self.assertIn(self.prior["accn"], current["period_evidence"])
        rows = self.rows(cutoff=cutoff)
        self.assertEqual([r["value"] for r in rows], ["76", "12", "16", "22", "26", "28", "50"])
        self.verify(rows, day=cutoff)
        before = self.rows(["assets"], ["FY"], years=(2023, 2024))
        self.assertTrue(all(r["value"] is None for r in before))
        amounts[0]["val"] += 1
        self.assertIsNone(self.rows(periods=["FY"], cutoff=cutoff)[0]["value"])
        both = self.rows(["assets"], ["FY"], years=(2023, 2024), cutoff=cutoff)
        self.assertTrue(all(r["value"] is None and r["status"] == "ejercicio_ambiguo" for r in both))
        self.assertIn(self.prior["accn"], both[0]["period_evidence"])

    def test_two_annual_reports_with_the_same_label_cannot_move_the_next_three_quarters(self):
        amounts = self.quarterly_proof()
        for concept in self.raw.values():
            for fact in concept["units"]["USD"]:
                if fact["form"] == "10-Q":
                    fact["fy"] = 2025
        self.report(2023, "FY", "2022-12-31", "2023-02-15")
        self.report(2025, "FY", "2025-12-31", "2026-02-15")
        early = self.report(2024, "Q3", "2023-09-30", "2023-11-03")
        cutoff = "2026-03-01"
        rows = self.rows(cutoff=cutoff)
        self.assertEqual([r["value"] for r in rows], ["76", "12", "16", "22", "26", "28", "50"])
        self.assertEqual(rows[3]["accession"], self.three["accn"])
        self.assertIn(early["accn"], rows[3]["period_evidence"])
        self.verify(rows, day=cutoff)
        gap, = self.rows(["assets"], ["FY"], years=(2023,), cutoff=cutoff)
        self.assertIsNone(gap["value"])
        amounts[3]["val"] += 1
        wrong, = self.rows(["assets"], ["Q3"], cutoff=cutoff)
        self.assertEqual((wrong["value"], wrong["status"]), (None, "cronologia_incompatible"))

    def test_half_year_cannot_reuse_the_opening_of_an_out_of_year_first_quarter(self):
        self.raw.clear()
        self.reports.clear()
        self.report(2023, "FY", "2023-09-30", "2023-12-01")
        old = self.report(2024, "Q1", "2023-12-31", "2024-02-15")
        self.add(old, "NetIncomeLoss", 14, "2023-10-01")
        half = self.report(2024, "Q2", "2024-03-31", "2024-05-15")
        self.add(half, "NetIncomeLoss", 9, "2024-01-01")
        self.add(half, "NetIncomeLoss", 23, "2023-10-01")
        year = self.report(2024, "FY", "2024-12-31", "2025-02-15")
        self.add(year, "NetIncomeLoss", 46, "2024-01-01")
        rows = self.rows(["assets"], ["Q1", "Q2", "FY"])
        self.assertEqual([r["value"] for r in rows], [None, None, "500"])
        self.assertEqual(rows[1]["accession"], half["accn"])
        self.assertEqual(rows[1]["status"], "cronologia_incompatible")

    def test_new_opening_after_fiscal_change_requires_three_balances_and_reconciliation(self):
        self.raw.clear()
        self.reports.clear()
        self.report(2023, "FY", "2023-10-31", "2024-01-15")
        old = self.report(2024, "Q1", "2024-01-31", "2024-03-05")
        self.add(old, "Revenues", 66, "2023-11-01")
        second = self.report(2024, "Q2", "2024-06-30", "2024-08-05")
        third = self.report(2024, "Q3", "2024-09-30", "2024-11-06")
        annual = self.report(2024, "FY", "2024-12-31", "2025-02-15")
        for item, amount in ((second, 170), (third, 254), (annual, 360)):
            self.add(item, TOTAL, 500)
            self.add(item, "Assets", 400, end="2023-12-31")
            control = self.add(item, TOTAL, 400, end="2023-12-31")
            for tag in ("Revenues", "NetIncomeLoss"):
                self.add(item, tag, amount, YEAR)
                if item is not annual:
                    self.add(item, tag, 84, "2024-04-01" if item is second else "2024-07-01")
        rows = self.rows()
        self.assertEqual([r["value"] for r in rows], ["360", None, "84", "84", "106", "170", "254"])
        self.assertEqual((rows[1]["status"], rows[1]["accession"]), ("fuera_ejercicio_transicion", old["accn"]))
        self.assertIn(third["accn"], rows[0]["period_evidence"])
        self.verify(rows)
        control["val"] = 401
        self.assertIsNone(self.rows(periods=["FY"])[0]["value"])
        control["val"] = 400
        for tag in ("Revenues", "NetIncomeLoss"):
            self.raw[tag]["units"]["USD"][-2]["val"] = 83
        self.assertIsNone(self.rows(periods=["FY"])[0]["value"])

    def test_face_line_overrides_notes_but_preserves_explicit_concepts(self):
        self.add(self.year, "Revenues", 11, YEAR)
        self.add(self.year, NET, 182, YEAR)
        line = self.line(self.year, NET, 182)
        index = {line.accession: {"4": line}}
        rows = self.rows(("revenue", "revenues_total", "contract_revenue"), ("FY",), index)
        self.assertEqual([r["value"] for r in rows], ["182", "11", "182"])
        self.assertEqual(rows[0]["statement_caption"], "Net sales")
        self.assertEqual(self.verify(rows, index)["presentation_inputs"], 1)
        self.assertEqual(rows[0]["source_check"], DIRECT)
        for wrong in (line._replace(fy="2023"), line._replace(fp="Q3")):
            with self.assertRaises(ValueError):
                self.verify(rows, {line.accession: {"4": wrong}})
        rows[0]["statement_row"] = "2/5"
        with self.assertRaises(ValueError):
            self.verify(rows, index)
        for field, bad in (("cik", "0000000002"), ("form", "10-Q"), ("period", "20240930"),
                           ("fy", "2023"), ("fp", "Q3"), ("filed", "2025-02-16"),
                           ("archive", "2025q2"), ("quarters", "1"), ("amount", "182000")):
            with self.subTest(field=field):
                wrong = {line.accession: {"4": line._replace(**{field: bad})}}
                row = self.rows(periods=("FY",), index=wrong)[0]
                self.assertIsNone(row["statement_file"])
                self.assertTrue(row["quality_flag"])
                self.assertEqual(row["value"], "11")
        self.add(self.year, NET, 181, YEAR)
        self.assertIsNone(self.rows(periods=("FY",), index=index)[0]["statement_file"])

    def test_regulated_total_requires_same_statement_proof(self):
        self.add(self.year, REGULATED, 500, YEAR)
        self.add(self.year, NET, 450, YEAR)
        self.add(self.three, REGULATED, 325, YEAR)
        self.add(self.three, NET, 300, YEAR)
        raw = self.rows()[0]
        self.assertEqual(raw["value"], "450")
        self.assertIn("Varias bases", raw["quality_flag"])
        index = {self.year["accn"]: {"4": self.line(self.year, REGULATED, 500, label="Total revenues")},
                 self.three["accn"]: {"3": self.line(self.three, REGULATED, 325, "3", "Operating revenues")}}
        rows = self.rows(index=index)
        self.assertEqual((rows[0]["value"], rows[4]["value"]), ("500", "175"))
        self.assertIsNone(rows[0]["quality_flag"])
        self.assertEqual(rows[4]["prior_statement_tag"], REGULATED)
        self.verify(rows, index)
        self.add(self.year, REGULATED, 500, "2024-10-01")
        self.add(self.year, NET, 450, "2024-10-01")
        index[self.year["accn"]]["1"] = self.line(self.year, REGULATED, 500, "1", "Total revenues")
        corrected = self.rows(index=index)
        self.assertEqual((corrected[4]["reported_value"], corrected[4]["value"]), ("500", "175"))
        self.verify(corrected, index)

    def test_bank_fees_cannot_be_promoted_even_with_a_sales_caption(self):
        for tag, number in ((NET, 18), ("NoninterestIncome", 25), ("InterestIncomeExpenseNet", 33)):
            self.add(self.year, tag, number, YEAR)
        line = self.line(self.year, NET, 18)
        row = self.rows(periods=("FY",), index={line.accession: {"4": line}})[0]
        self.assertEqual(row["status"], "solo_componente_bancario")
        self.assertIsNone(row["value"])

    def test_alternative_bank_controls_are_not_relabelled_as_standard_accounts(self):
        from sector_data import PRETAX, PRETAX_BEFORE_INVESTMENTS, LOAN_PROVISION, PROVISION
        for report, multiple in ((self.year, 4), (self.three, 3)):
            for name, value in (("InterestIncomeExpenseNet", 7), ("NoninterestIncome", 3),
                                ("NoninterestExpense", 4), (LOAN_PROVISION, 1),
                                (PRETAX_BEFORE_INVESTMENTS, 5)):
                self.add(report, name, value * multiple, YEAR)
        rows = self.rows(["bank_income", "credit_provision", "pretax"], ["FY", "Q4"])
        self.assertEqual([r["value"] for r in rows], ["40", None, None, "10", None, None])
        self.assertIn(PRETAX_BEFORE_INVESTMENTS, rows[0]["component_inputs"])
        self.assertIn(LOAN_PROVISION, rows[3]["ytd_component_inputs"])
        self.verify(rows)
        for name in (PRETAX, PROVISION):
            with self.subTest(name=name):
                self.add(self.year, name, 99, YEAR)
                self.assertIsNone(self.rows(["bank_income"], ["FY"])[0]["value"])
                with self.assertRaises(ValueError):
                    self.verify(rows)
                self.raw.pop(name)
        self.raw[PRETAX_BEFORE_INVESTMENTS]["units"]["USD"][0]["val"] = 21
        self.assertIsNone(self.rows(["bank_income"], ["FY"])[0]["value"])

    def test_absent_alternative_does_not_erase_a_cumulative_bank_check(self):
        from sector_data import PRETAX, PROVISION, AFTER_PROVISION
        for report, multiple in ((self.year, 4), (self.three, 3)):
            for tag, amount in (("InterestIncomeExpenseNet", 7), ("NoninterestIncome", 3),
                                ("NoninterestExpense", 4), (PRETAX, 5), (PROVISION, 1)):
                self.add(report, tag, amount * multiple, YEAR)
        for tag, amount in (("InterestIncomeExpenseNet", 7), ("NoninterestIncome", 3),
                            ("NoninterestExpense", 4)):
            self.add(self.year, tag, amount, "2024-10-01")
        for control in ("cumulative_pretax", "cumulative_provision", "cumulative_after"):
            with self.subTest(control=control):
                if control == "cumulative_provision":
                    self.add(self.year, PRETAX, 5, "2024-10-01")
                if control == "cumulative_after":
                    self.raw.pop(PROVISION)
                    self.add(self.year, AFTER_PROVISION, 24, YEAR)
                    self.add(self.three, AFTER_PROVISION, 18, YEAR)
                rows = self.rows(["bank_income"])
                self.verify(rows)
                self.assertEqual((rows[4]["value"], rows[4]["status"]), ("10", "calculado_q4"))
                self.assertIsNone(rows[4]["quality_flag"])
        self.raw["NoninterestIncome"]["units"]["USD"][-1]["val"] = 2
        rows = self.rows(["bank_income"])
        self.verify(rows)
        self.assertIn("NoninterestIncome", rows[4]["quality_flag"])
        self.assertIsNone(rows[0]["quality_flag"])
        frame = pd.DataFrame(rows).assign(ticker="TEST")
        result = export_periods(frame, QUARTERS, reconciliations(frame))
        self.assertEqual(result.iloc[-1].estado_dato, "Revisar")

    def test_unconfirmed_revenue_different_from_bank_basis_is_flagged_in_both_sources(self):
        from sector_data import BANK_DIFFERENCE, PRETAX, PROVISION
        from financial_query import account_coverage, live_coverage, suggested_accounts
        from annual_sources import snapshot_coverage
        for name, value in (("InterestIncomeExpenseNet", 7), ("NoninterestIncome", 3),
                            ("NoninterestExpense", 4), (PROVISION, 1), (PRETAX, 5),
                            ("Revenues", 2)):
            self.add(self.year, name, value, YEAR)
        accounts = ("revenue", "revenues_total", "bank_income", "net_interest", "noninterest_income")
        rows = self.rows(accounts, ["FY"])
        self.verify(rows)
        self.assertEqual([r["value"] for r in rows], ["2", "2", "10", "7", "3"])
        self.assertTrue(all(BANK_DIFFERENCE in r["quality_flag"] for r in rows[:2]))
        data = pd.DataFrame(rows)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            data.to_parquet(path / "annual.parquet", index=False)
            for coverage in (live_coverage(data, ["FY"]), snapshot_coverage(path, [CIK], [2024], ["FY"])):
                defaults = suggested_accounts(account_coverage(coverage, 1)[0])
                self.assertTrue({"revenue", "bank_income"} <= set(defaults))
        line = self.line(self.year, "Revenues", 2, label="Total revenues")
        self.assertIsNone(self.rows(periods=["FY"], index={line.accession: {"4": line}})[0]["quality_flag"])
        self.raw["Revenues"]["units"]["USD"][0]["val"] = 10
        self.assertIsNone(self.rows(periods=["FY"])[0]["quality_flag"])

    def test_preserve_the_tagged_q4_and_validate_both_inputs(self):
        self.add(self.year, NET, 42440, YEAR)
        self.add(self.three, NET, 30600, YEAR)
        self.add(self.year, "Revenues", 42440, "2024-10-01")
        line = self.line(self.year, NET, 42440)
        index = {line.accession: {"4": line}}
        without = self.rows()[4]
        self.assertTrue(without["quality_flag"])
        rows = self.rows(index=index)
        row = rows[4]
        self.assertEqual((row["value"], row["reported_tag"], row["reported_value"]), ("11840", "Revenues", "42440"))
        self.assertEqual(self.verify(rows, index)["repeated_annual"], 1)
        self.assertEqual(row["source_check"], DERIVED)
        for key, bad in (("reported_value", "42"), ("ytd_accession", self.one["accn"]),
                         ("ytd_value", "30601"), ("start", "2024-10-02"), ("value", "42440")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.verify([row | {key: bad}], index)
        add_issuer_history(rows, {}, [("2024-12-01", "2024-12-03", "change")], CUTOFF)
        self.assertIsNone(rows[4]["value"])

    def test_never_recalculate_zero_prior_or_a_different_standalone(self):
        self.add(self.year, "NetIncomeLoss", 80, YEAR)
        nine = self.add(self.three, "NetIncomeLoss", 0, YEAR)
        direct = self.add(self.year, "NetIncomeLoss", 80, "2024-10-01")
        self.assertEqual(self.rows(["net_income"])[4]["status"], "observado")
        nine["val"] = 25
        direct["val"] = -8
        self.assertEqual(self.rows(["net_income"])[4]["value"], "-8")

    def test_nonfinancial_amendment_does_not_rescale_loss(self):
        self.add(self.year, "NetIncomeLoss", -5489000, YEAR)
        other = self.report(2024, "FY", "2024-12-31", "2025-03-28", "10-K/A", assets=None)
        self.add(other, "NetIncomeLoss", -5489000000000, YEAR)
        rows = self.rows(["assets", "net_income"], ["FY"])
        self.assertEqual([r["value"] for r in rows], ["500", "-5489000"])
        self.assertIn(other["accn"], rows[1]["period_evidence"])
        self.verify(rows)
        self.add(other, "Assets", 489)
        self.assertEqual(self.rows(["assets"], ["FY"])[0]["value"], "489")

    def test_later_comparative_does_not_mutate_the_original_or_leak_across_cutoff(self):
        self.add(self.year, "NetIncomeLoss", 104, YEAR)
        later = self.report(2025, "FY", "2025-12-31", "2026-02-01")
        self.add(later, "NetIncomeLoss", 97, YEAR, end="2024-12-31")
        self.add(later, "NetIncomeLoss", 201, YEAR, end="2024-12-31", segment="Unit A")
        self.add(later, "NetIncomeLoss", 520, YEAR, unit="MXN", end="2024-12-31")
        earlier = self.rows(["net_income"], ["FY"])
        self.verify(earlier)
        self.assertIsNone(earlier[0]["comparative_value"])
        day = "2026-03-01"
        rows = self.rows(["net_income"], ["FY"], cutoff=day)
        self.verify(rows, day=day)
        row = rows[0]
        self.assertEqual((row["value"], row["comparative_value"], row["comparative_accession"]),
                         ("104", "97", later["accn"]))

    def test_corrupt_value_tag_date_currency_or_issuer_is_rejected(self):
        self.add(self.year, "Liabilities", 233)
        self.add(self.year, "Liabilities", 444, unit="EUR")
        row = self.rows(["liabilities"], ["FY"])[0]
        self.verify([row])
        for field, bad in (("value", "233000"), ("unit", "EUR"), ("tag", "Assets"), ("value", "NaN"),
                           ("end", "2024-12-30"), ("filed", "2025-01-01"), ("cik", "0000000003"),
                           ("accession", self.three["accn"]), ("start", "2024-12-01")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.verify([row | {field: bad}])
        self.add(self.year, "Liabilities", 555)
        with self.assertRaises(ValueError):
            self.verify([row])

    def test_unit_factor_in_an_alternative_is_flagged_and_never_rescaled(self):
        self.add(self.year, "Revenues", 103536000, YEAR)
        self.add(self.year, NET, 103536000000, YEAR)
        line = self.line(self.year, "Revenues", 103536000)
        index = {line.accession: {"4": line}}
        rows = self.rows(["revenue", "contract_revenue"], ["FY"], index)
        self.assertEqual(self.verify(rows, index)["scale_alerts"], 1)
        self.assertEqual([r["value"] for r in rows], ["103536000", "103536000000"])
        self.assertIsNone(rows[0]["quality_flag"])
        self.assertIn("escala", rows[1]["quality_flag"])

    def test_revisions_to_residual_inputs_and_changed_definitions_affect_the_export(self):
        self.add(self.one, "Revenues", 8, YEAR)
        self.add(self.two, NET, 10, "2024-04-01")
        self.add(self.three, "Revenues", 28, YEAR)
        self.add(self.year, "Revenues", 40, YEAR)
        later = self.report(2025, "Q3", "2025-09-30", "2025-11-01")
        self.add(later, "Revenues", 29, YEAR, end="2024-09-30")
        rows = self.rows(cutoff=later["filed"])
        self.verify(rows, day=later["filed"])
        frame = pd.DataFrame(rows).assign(ticker="TEST")
        export = export_periods(frame, QUARTERS, reconciliations(frame)).set_index("period")
        self.assertEqual(export.at["Q4", "value"], "12")
        self.assertIn("acumulado usado", export.at["Q4", "revision"])
        self.assertIn("Cambio de etiqueta", export.at["Q1", "revision"])
        self.assertEqual(export.at["Q3", "estado_dato"], "Faltante")

    def test_only_the_verified_scale_can_supply_a_residual_with_competing_revenue_tags(self):
        self.add(self.three, "Revenues", 73, YEAR)
        self.add(self.three, NET, 73, YEAR)
        self.add(self.year, "Revenues", 103, YEAR)
        self.add(self.year, NET, 103000, YEAR)
        line = self.line(self.year, "Revenues", 103)
        index = {line.accession: {"4": line}}
        accounts = ["revenue", "contract_revenue", "revenues_total"]
        rows = self.rows(accounts, PERIODS, index)
        counts = self.verify(rows, index)
        self.assertEqual(counts["withheld_scale"], 1)
        frame = pd.DataFrame(rows).assign(ticker="TEST")
        q = export_periods(frame, QUARTERS, reconciliations(frame))
        q4 = q[q.period == "Q4"].set_index("account")
        self.assertEqual(q4.at["revenue", "value"], "30")
        self.assertEqual(q4.at["revenues_total", "value"], "30")
        bad = q4.loc["contract_revenue"]
        self.assertTrue(pd.isna(bad.value))
        self.assertEqual(bad.estado_dato, "Faltante")
        self.assertEqual(bad.status, "escala_acumulados_incompatible")
        self.assertEqual((bad.cumulative_value, bad.ytd_value), ("103000", "73"))
        self.assertIn(self.year["accn"], bad.value_evidence)
        single, = self.rows(["contract_revenue"], ["Q4"], index)
        self.assertEqual(single["status"], bad.status)
        self.assertEqual(self.verify([single], index)["withheld_scale"], 1)
        original, = self.rows(["contract_revenue"], ["FY"], index)
        self.verify([original], index)
        self.assertIn("escala", original["quality_flag"])
        self.assertEqual(original["value"], "103000")
        # Even correct arithmetic must be rejected if the original inputs have incompatible scales.
        single.update(status="calculado_q4", value="102927", tag=NET, unit="USD", value_evidence=None)
        with self.assertRaisesRegex(ValueError, "respaldo"):
            self.verify([single], index)

    def test_no_scale_inference_from_magnitude_or_from_another_currency_or_segment(self):
        self.add(self.three, "Revenues", 100, YEAR)
        self.add(self.year, "Revenues", 100000, YEAR)
        self.add(self.year, NET, 100, YEAR, unit="EUR")
        self.add(self.year, NET, 100, YEAR, segment="subset")
        self.add(self.year, NET, 100, "2024-04-01")
        alternate = self.add(self.year, NET, 101, YEAR)
        q4, = self.rows(periods=["Q4"])
        self.assertEqual(q4["value"], "99900")
        self.verify([q4])
        alternate["val"] = 100
        q4, = self.rows(periods=["Q4"])
        self.assertIsNone(q4["value"])
        self.assertEqual(q4["status"], "escala_acumulados_incompatible")

    def test_scale_alert_is_visible_without_changing_the_raw_amount_or_the_empty_quarter(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from build_annual_snapshot import SCHEMA

        self.add(self.three, NET, 8304000, YEAR)
        self.add(self.three, "Revenues", 8304, YEAR)
        self.add(self.year, "Revenues", 8316000, YEAR)
        self.add(self.year, NET, 8316000000, YEAR)
        rows = self.rows(["revenues_total"])
        counts = self.verify(rows)
        self.assertEqual(counts["withheld_scale"], 1)
        frame = pd.DataFrame(rows).assign(ticker="TEST", company="Example")
        checks = reconciliations(frame)
        annual = export_periods(frame, ["FY"], checks)
        selected = export_periods(frame, QUARTERS, checks)
        self.assertEqual(table_for(annual, ["revenues_total"], "Millones de USD").iloc[0, -1], "8.316 ⚠")
        self.assertEqual(table_for(selected, ["revenues_total"], "Millones de USD").iloc[-1, -1], "—")
        self.assertIn(",8316000,USD,", csv_for(annual).decode("utf-8-sig"))
        payload = csv_for(selected).decode("utf-8-sig")
        self.assertNotIn("⚠", payload)
        self.assertNotIn("8307696", payload)
        self.assertIn("Escala dudosa", payload)
        with tempfile.TemporaryDirectory() as path:
            folder = Path(path)
            meta = {"verification_policy": 2, "verified": dict(counts)}
            pq.write_table(pa.Table.from_pylist([], schema=SCHEMA), folder / "ifrs.parquet")
            pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), folder / "annual.parquet")
            audit_verified(folder, meta)
            gap = next(r for r in rows if r["period"] == "Q4")
            gap["value"] = "8307696"
            pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), folder / "annual.parquet")
            with self.assertRaisesRegex(ValueError, "controles"):
                audit_verified(folder, meta)

    def test_later_exact_scale_conflict_stops_only_derivation_after_its_filing_date(self):
        self.add(self.three, "OperatingIncomeLoss", -21, YEAR)
        self.add(self.year, "OperatingIncomeLoss", -60670, YEAR)
        later = self.report(2025, "Q3", "2025-09-30", "2025-11-03")
        later_value = self.add(later, "OperatingIncomeLoss", -21000, YEAR, end=self.three["end"])
        before, = self.rows(["operating_income"], ["Q4"], cutoff="2025-11-02")
        self.assertEqual(before["value"], "-60649")
        self.verify([before], day="2025-11-02")
        original, after = self.rows(["operating_income"], ["9M", "Q4"], cutoff=later["filed"])
        self.assertEqual(original["value"], "-21")
        self.assertIsNone(after["value"])
        self.assertIn(later["accn"], after["value_evidence"])
        self.assertEqual(self.verify([original, after], day=later["filed"])["withheld_scale"], 1)
        self.assertIn("escala", original["quality_flag"])
        before["as_of"] = later["filed"]
        with self.assertRaisesRegex(ValueError, "respaldo"):
            self.verify([before], day=later["filed"])
        later_value["val"] = -22
        allowed, = self.rows(["operating_income"], ["Q4"], cutoff=later["filed"])
        self.assertEqual(allowed["value"], "-60649")
        self.verify([allowed], day=later["filed"])

    def test_scale_warnings_follow_only_the_actual_inputs_to_a_calculated_quarter(self):
        self.add(self.three, "Revenues", 30, YEAR)
        self.add(self.year, "Revenues", 44, YEAR)
        frame = pd.DataFrame(self.rows()).assign(ticker="TEST")
        checks = reconciliations(frame)
        for p in ("FY", "9M"):
            frame["quality_flag"] = None
            frame.loc[frame.period.eq(p), "quality_flag"] = "Posible diferencia de escala"
            q4 = export_periods(frame, QUARTERS, checks).set_index("period").loc["Q4"]
            self.assertEqual(q4.estado_dato, "Revisar")
            self.assertIn("Acumulado " + p, q4.revision)
            self.assertIn("diferencia de escala", q4.revision)
            self.assertEqual(q4.value, "14")
        self.add(self.year, "Revenues", 31, YEAR, end=self.three["end"])
        revised = pd.DataFrame(self.rows()).assign(ticker="TEST")
        revised.loc[revised.period.eq("9M"), "quality_flag"] = "Alerta del importe anterior"
        q4 = export_periods(revised, QUARTERS, reconciliations(revised)).set_index("period").loc["Q4"]
        self.assertEqual(q4.value, "13")
        self.assertNotIn("Alerta del importe anterior", q4.revision)
        self.assertIn("actualiza el acumulado", q4.revision)

    def test_publication_detects_omitted_residual_without_filling_a_conflict(self):
        self.add(self.one, "Revenues", 20, YEAR)
        self.add(self.two, "Revenues", 50, YEAR)
        frame = pd.DataFrame(self.rows())
        self.assertEqual(frame.loc[frame.period.eq("Q2"), "value"].item(), "30")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "annual.parquet"
            for status in ("cuenta_ausente", "periodo_incompatible"):
                frame.loc[frame.period.eq("Q2"), ["value", "status"]] = [None, status]
                frame.to_parquet(path, index=False)
                with self.assertRaisesRegex(ValueError, "omitieron"):
                    audit_intervals(path.parent)
            frame.loc[frame.period.eq("Q2"), "status"] = "acumulado_previo_ambiguo"
            frame.to_parquet(path, index=False)
            self.assertEqual(audit_intervals(path.parent)[0], ("H1", 0, 0, 0))

    def test_catalog_control_rejects_a_residual_that_only_matches_embedded_inputs(self):
        for report, amount, start in ((self.one, 10, YEAR), (self.two, 15, "2024-04-01"),
                                      (self.two, 26, YEAR), (self.three, 5, "2024-07-01"),
                                      (self.three, 30, YEAR), (self.year, 44, YEAR)):
            self.add(report, "Revenues", amount, start)
        frame = pd.DataFrame(self.rows())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "annual.parquet"
            frame.to_parquet(path, index=False)
            self.assertEqual(audit_intervals(path.parent), [("H1", 1, 0, 1), ("9M", 1, 0, 0), ("FY", 1, 1, 0)])
            frame.loc[frame.period.eq("Q4"), ["value", "ytd_value"]] = ["13", "31"]
            frame.to_parquet(path, index=False)
            with self.assertRaisesRegex(ValueError, "cálculos de Q4"):
                audit_intervals(path.parent)

    def test_equal_amounts_do_not_authorize_an_unrelated_report_in_a_residual(self):
        for report, amount in ((self.one, 21), (self.two, 42), (self.three, 42), (self.year, 97)):
            self.add(report, "Revenues", amount, YEAR)
        frame = pd.DataFrame(self.rows()).assign(ticker="TEST")
        checks = reconciliations(frame)
        export_periods(frame, QUARTERS, checks)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "annual.parquet"
            frame.to_parquet(path, index=False)
            audit_intervals(path.parent)
            for p, wrong in (("Q2", self.three), ("Q3", self.one), ("Q4", self.two)):
                for field, other in (("ytd_accession", wrong["accn"]), ("ytd_filed", wrong["filed"])):
                    altered = frame.copy()
                    altered.loc[altered.period.eq(p), field] = other
                    with self.subTest(period=p, field=field):
                        for frequency in (QUARTERS, ("FY",)):
                            with self.assertRaisesRegex(ValueError, "acumulados"):
                                export_periods(altered, frequency, checks)
                        altered.to_parquet(path, index=False)
                        with self.assertRaisesRegex(ValueError, "cálculos"):
                            audit_intervals(path.parent)
        for field, wrong in (("value", "56"), ("cumulative_value", "98"), ("ytd_value", "43"),
                             ("ytd_start", "2023-12-31"), ("ytd_end", "2024-06-30")):
            altered = frame.copy()
            altered.loc[altered.period.eq("Q4"), field] = wrong
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "acumulados"):
                export_periods(altered, QUARTERS, checks)

    def test_do_not_move_a_new_nine_month_figure_into_fourth_quarter_income(self):
        self.add(self.three, "NetIncomeLoss", 127328000, YEAR)
        self.add(self.year, "NetIncomeLoss", 313747000, YEAR)
        revised = self.add(self.year, "NetIncomeLoss", 202204000, YEAR, end=self.three["end"])
        self.add(self.year, "NetIncomeLoss", 991, YEAR, end=self.three["end"], segment="Segment A")
        self.add(self.year, "NetIncomeLoss", 777, YEAR, end=self.three["end"], unit="EUR")
        rows = self.rows(["net_income"])
        q4 = rows[4]
        self.assertEqual((q4["value"], q4["ytd_value"], q4["original_ytd_value"]),
                         ("111543000", "202204000", "127328000"))
        self.assertEqual(q4["original_ytd_accession"], self.three["accn"])
        self.assertEqual(q4["ytd_accession"], self.year["accn"])
        self.assertEqual(rows[6]["value"], "127328000")
        self.assertEqual(self.verify(rows)["revised_inputs"], 1)
        frame = pd.DataFrame(rows).assign(ticker="TEST")
        self.assertEqual(export_periods(frame, QUARTERS, reconciliations(frame)).iloc[3].estado_dato, "Revisar")
        for field, bad in (("original_ytd_accession", self.two["accn"]), ("original_ytd_value", "1"),
                           ("original_ytd_filed", self.year["filed"]), ("ytd_accession", self.three["accn"])):
            altered = frame.copy()
            altered.loc[altered.period.eq("Q4"), field] = bad
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "acumulados"):
                export_periods(altered, QUARTERS, reconciliations(frame))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "annual.parquet"
            frame.to_parquet(path, index=False)
            audit_intervals(path.parent)
            frame.loc[frame.period.eq("Q4"), "original_ytd_value"] = "127328001"
            frame.to_parquet(path, index=False)
            with self.assertRaisesRegex(ValueError, "cálculos de Q4"):
                audit_intervals(path.parent)
        for field, bad in (("original_ytd_value", "1"), ("original_ytd_filed", self.year["filed"]),
                           ("ytd_accession", self.three["accn"]), ("ytd_filing_url", "incorrecto")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.verify([q4 | {field: bad}])
        revised["end"] = "2024-09-29"
        self.assertEqual(self.rows(["net_income"])[4]["value"], "186419000")
        revised["end"] = self.three["end"]
        self.add(self.year, "NetIncomeLoss", 9, YEAR, end=self.three["end"])
        ambiguous = self.rows(["net_income"])[4]
        self.assertEqual((ambiguous["status"], ambiguous["value"]), ("acumulado_previo_ambiguo", None))

    def test_represented_half_year_applies_only_to_a_calculated_quarter(self):
        self.add(self.two, "OperatingIncomeLoss", 14, YEAR)
        self.add(self.three, "OperatingIncomeLoss", 29, YEAR)
        earlier = self.add(self.three, "OperatingIncomeLoss", 19, YEAR, end=self.two["end"])
        rows = self.rows(["operating_income"])
        self.assertEqual(rows[3]["value"], "10")
        self.verify(rows)
        earlier["val"] = 14000
        self.assertIsNone(self.rows(["operating_income"])[3]["value"])
        self.add(self.three, "OperatingIncomeLoss", 12, "2024-07-01")
        self.assertEqual(self.rows(["operating_income"])[3]["value"], "12")

    def test_fiscal_boundaries_for_mixed_twelve_and_sixteen_week_quarters(self):
        self.raw.clear()
        self.reports.clear()
        self.report(2023, "FY", "2023-12-31", "2024-02-01")
        for fp, end, filed, start, val, agg in (
                ("Q1", "2024-03-24", "2024-05-01", YEAR, 12, 12),
                ("Q2", "2024-06-16", "2024-08-01", "2024-03-25", 12, 24),
                ("Q3", "2024-09-08", "2024-11-01", "2024-06-17", 12, 36),
                ("FY", "2024-12-29", "2025-02-15", None, None, 52)):
            report = self.report(2024, fp, end, filed)
            for tag in ("Revenues", "NetIncomeLoss"):
                self.add(report, tag, agg, YEAR)
                if start and start != YEAR:
                    self.add(report, tag, val, start)
        rows = self.rows()
        self.assertEqual([r["value"] for r in rows], ["52", "12", "12", "12", "16", "24", "36"])
        self.assertEqual(rows[4]["start"], "2024-09-09")
        self.verify(rows)
        self.raw.pop("NetIncomeLoss")
        self.assertIsNone(self.rows()[1]["value"])

    def test_transition_excludes_the_old_calendar_even_when_a_quarter_label_is_repeated(self):
        self.raw.clear()
        self.reports.clear()
        self.report(2023, "FY", "2023-09-30", "2023-11-20")
        for quarter, end, filed in (("Q1", "2023-12-31", "2024-02-10"),
                                    ("Q2", "2024-03-31", "2024-05-10"),
                                    ("Q3", "2024-06-30", "2024-08-10")):
            older = self.report(2024, quarter, end, filed)
            self.add(older, "Revenues", 90, "2023-10-01")
        bridge = self.report(2023, "FY", "2023-12-31", "2024-10-30", "10-KT")
        self.add(bridge, "Revenues", 90, "2023-10-01")
        corrected = self.report(2024, "Q3", "2024-09-30", "2024-11-10")
        self.add(corrected, "Revenues", 91, "2024-07-01")
        self.add(corrected, "NetIncomeLoss", 12, "2024-07-01")
        self.add(corrected, "NetIncomeLoss", 35, YEAR)
        cumulative = self.add(corrected, "Revenues", 277, YEAR)
        full = self.report(2024, "FY", "2024-12-31", "2025-02-15")
        self.add(full, "Revenues", 410, YEAR)
        rows = self.rows()
        self.assertEqual([r["value"] for r in rows], ["410", None, None, "91", "133", None, "277"])
        self.assertEqual(rows[2]["status"], "fuera_ejercicio_transicion")
        self.assertEqual(rows[3]["accession"], corrected["accn"])
        self.assertIn(bridge["accn"], rows[3]["period_evidence"])
        self.verify(rows)
        cumulative["start"] = "2023-10-01"
        self.raw.pop("NetIncomeLoss")
        self.assertTrue(all(r["value"] is None for r in self.rows()[1:]))

    def test_first_financial_year_requires_both_balance_sheets(self):
        self.reports = self.reports[-1:]
        self.add(self.year, "Revenues", 3, YEAR)
        self.add(self.year, "NetIncomeLoss", -2, YEAR)
        self.add(self.year, TOTAL, 500)
        self.add(self.year, "Assets", 400, end="2023-12-31")
        control = self.add(self.year, TOTAL, 399, end="2023-12-31")
        self.assertIsNone(self.rows()[0]["value"])
        control["val"] = 400
        self.assertEqual(self.rows()[0]["value"], "3")
        control["segment"] = "Other"
        self.assertIsNone(self.rows()[0]["value"])

    def test_original_currency_for_first_foreign_annual(self):
        self.raw.clear()
        self.facts["facts"] = {"ifrs-full": self.raw}
        self.reports.clear()
        report = self.report(2024, "FY", "2024-12-31", "2025-03-01", "20-F", assets=None)
        for tag in ("Assets", "EquityAndLiabilities"):
            self.add(report, tag, 12, unit="EUR")
            self.add(report, tag, 9, unit="EUR", end="2023-12-31")
        self.add(report, "Revenue", 333, YEAR, unit="EUR")
        self.add(report, "ProfitLoss", 44, YEAR, unit="EUR")
        rows = extract_ifrs(CIK, self.facts, self.reports, [2024], CUTOFF)
        self.assertEqual((rows[0]["value"], rows[0]["unit"]), ("333", "EUR"))
        self.assertIn("EUR", rows[0]["period_evidence"])
        self.verify(rows)
        self.raw["ProfitLoss"]["units"] = {"USD": self.raw["ProfitLoss"]["units"]["EUR"]}
        self.assertIsNone(extract_ifrs(CIK, self.facts, self.reports, [2024], CUTOFF)[0]["value"])

    def test_foreign_comparative_shown_only_for_the_same_currency(self):
        self.raw.clear()
        self.facts["facts"] = {"ifrs-full": self.raw}
        self.reports.clear()
        first = self.report(2024, "FY", "2024-12-31", "2025-03-01", "20-F", assets=None)
        second = self.report(2025, "FY", "2025-12-31", "2026-03-01", "20-F", assets=None)
        self.add(first, "Assets", 163, unit="EUR")
        self.add(second, "Assets", 180, unit="EUR")
        self.add(second, "Assets", 200, unit="USD", end=first["end"])
        self.add(second, "Assets", 171, unit="EUR", end=first["end"])
        rows = extract_ifrs(CIK, self.facts, self.reports, [2024, 2025], second["filed"])
        self.verify(rows, day=second["filed"])
        data = ifrs_export(pd.DataFrame(rows).assign(company="Prueba", ticker="ABC"))
        asset = data[data.account.eq("Assets") & data.fiscal_year.eq(2024)].iloc[0]
        self.assertEqual((asset.unit, asset.value, asset.comparative_value), ("EUR", "163", "171"))
        self.assertEqual(asset.estado_dato, "Revisar")
        self.assertEqual(ifrs_table(data)["Revisar"].tolist(), [asset.cuenta, ""])
        self.assertEqual(ifrs_table(data)["Cierre"].tolist(), ["2024-12-31", "2025-12-31"])
        self.assertEqual(asset.reported_fy, "2024")

    def test_download_refuses_mixed_filings_and_closes_even_when_both_values_are_reported(self):
        self.add(self.one, "Revenues", 70, YEAR)
        rows = self.rows(["assets", "revenue"])
        self.verify(rows)
        frame = pd.DataFrame(rows).assign(company="Prueba", ticker="ABC")
        checks = reconciliations(frame)
        for column, changed in (("accession", self.two["accn"]), ("end", self.two["end"]), ("end", None),
                                ("accession", ""), ("unit", "EUR")):
            altered = frame.copy()
            altered.loc[altered.account.eq("assets") & altered.period.eq("Q1"), column] = changed
            with self.assertRaisesRegex(ValueError, "cierre"):
                export_periods(altered, QUARTERS, checks)
        with self.assertRaisesRegex(ValueError, "cierre"):
            export_periods(frame.drop(columns="accession"), QUARTERS, checks)

    def test_download_refuses_a_quarter_a_year_away_even_without_flows(self):
        frame = pd.DataFrame(self.rows(["assets"])).assign(ticker="TEST")
        checks = reconciliations(frame)
        frame.loc[frame.period.eq("Q1"), "end"] = "2023-12-31"
        with self.assertRaisesRegex(ValueError, "cierre"):
            export_periods(frame, QUARTERS, checks)

    def test_download_requires_same_report_for_quarter_and_cumulative(self):
        for report, amount, start in ((self.one, 10, YEAR), (self.two, 15, "2024-04-01"),
                                      (self.two, 25, YEAR)):
            self.add(report, "Revenues", amount, start)
        frame = pd.DataFrame(self.rows()).assign(ticker="TEST")
        checks = reconciliations(frame)
        export_periods(frame, QUARTERS, checks)
        altered = frame.copy()
        altered.loc[altered.period.eq("H1"), "accession"] = self.one["accn"]
        with self.assertRaisesRegex(ValueError, "cierre"):
            export_periods(altered, QUARTERS, checks)
        with self.assertRaisesRegex(ValueError, "Moneda"):
            export_periods(frame.assign(unit="EUR"), QUARTERS, checks)

    def test_download_checks_flow_boundaries_before_using_cumulative_controls(self):
        for report, amount, start in ((self.one, 10, YEAR), (self.two, 15, "2024-04-01"),
                                      (self.two, 25, YEAR), (self.year, 46, YEAR)):
            self.add(report, "Revenues", amount, start)
        frame = pd.DataFrame(self.rows(["assets", "revenue"])).assign(ticker="TEST")
        checks = reconciliations(frame)
        export_periods(frame, QUARTERS, checks)
        for account, period, changed in (("assets", "Q2", YEAR), ("revenue", "Q1", None),
                                         ("revenue", "H1", "2024-01-02"), ("revenue", "Q2", "2024-03-31"),
                                         ("revenue", "Q2", "2024-04-02"), ("revenue", "FY", "2024-02-30")):
            altered = frame.copy()
            altered.loc[altered.account.eq(account) & altered.period.eq(period), "start"] = changed
            for selected in (QUARTERS, ("FY",)):
                with self.assertRaisesRegex(ValueError, "inicio"):
                    export_periods(altered, selected, checks)
        altered = frame.copy()
        altered.loc[altered.period.isin(["Q2", "H1"]), "accession"] = self.one["accn"]
        with self.assertRaisesRegex(ValueError, "cierres"):
            export_periods(altered, QUARTERS, checks)

    def test_half_year_difference_survives_a_matching_full_year_in_both_exports(self):
        for report, amount, start in ((self.one, 10, YEAR), (self.two, 15, "2024-04-01"),
                                      (self.two, 26, YEAR), (self.three, 5, "2024-07-01"),
                                      (self.three, 30, YEAR), (self.year, 44, YEAR)):
            self.add(report, "Revenues", amount, start)
        rows = self.rows()
        self.verify(rows)
        frame = pd.DataFrame(rows).assign(company="Prueba", ticker="ABC")
        checks = reconciliations(frame)
        for periods in (("FY",), QUARTERS):
            export = export_periods(frame, periods, checks)
            self.assertEqual(export.iloc[0].control_semestre, "Diferencia")
            self.assertEqual(export.iloc[0].diferencia_semestre_usd, "-1")
            self.assertEqual(export.iloc[0].diferencia_anual_usd, "0")
            self.assertEqual(export.iloc[0].estado_dato, "Revisar")
            self.assertIn("Revisar", table_for(export, ["revenue"], "Millones de USD"))
            self.assertIn("Diferencia en el semestre", csv_for(export).decode("utf-8-sig"))

    def test_previous_accumulation_still_exposes_conflicts_when_a_quarter_is_missing(self):
        for report, amount, start in ((self.two, 26, YEAR), (self.three, 5, "2024-07-01"),
                                      (self.three, 30, YEAR), (self.year, 11, "2024-10-01"),
                                      (self.year, 44, YEAR)):
            self.add(report, "Revenues", amount, start)
        frame = pd.DataFrame(self.rows()).assign(company="Prueba", ticker="ABC")
        checks = reconciliations(frame)
        self.assertTrue(checks.control.eq("Faltan datos").all())
        q = export_periods(frame, QUARTERS, checks).set_index("period")
        self.assertEqual(q.at["Q1", "estado_dato"], "Faltante")
        self.assertEqual(q.at["Q3", "value"], "5")
        self.assertEqual(q.at["Q4", "value"], "11")
        self.assertIn("Semestre más T3", q.at["Q3", "revision"])
        self.assertIn("Nueve meses más T4", q.at["Q4", "revision"])
        y = export_periods(frame, ("FY",), checks).iloc[0]
        self.assertEqual(y.diferencia_semestre_t3_usd, "1")
        self.assertEqual(y.diferencia_nueve_meses_t4_usd, "-3")
        self.assertEqual(y.estado_dato, "Revisar")
        # A different reporting entity must not be used as a prior.
        frame.loc[frame.period.isin(["Q4", "FY"]), "control_report_date"] = "2024-10-12"
        self.assertTrue(pd.isna(reconciliations(frame).iloc[-1].diferencia_acumulado_usd))

    def make_balance(self, amounts, with_direct=False):
        rows = [(str(n), name, "us-gaap/2024", name) for n, name in enumerate(amounts, 1)]
        for tag, number in amounts.items():
            if tag != "Assets" and (tag != "Liabilities" or with_direct):
                self.add(self.year, tag, number)
        number, label, plan = layout(rows)
        line = self.line(self.year, "LiabilitiesCurrent", None, "0", label, line=number, layout=plan)
        return {line.accession: {"0": line}}

    def test_only_the_entire_presented_liability_section_can_be_used(self):
        amounts = {"Assets": 500, "LiabilitiesCurrent": 220, "LongTermDebtAndCapitalLeaseObligations": 90,
                   "DeferredIncomeTaxLiabilitiesNet": 6, "OperatingLeaseLiabilityNoncurrent": 20,
                   "SelfInsuranceReserveNoncurrent": 4, "OtherLiabilitiesNoncurrent": 10,
                   "StockholdersEquity": 150, TOTAL: 500}
        index = self.make_balance(amounts)
        self.assertIsNone(self.rows(["liabilities"], ["FY"])[0]["value"])
        rows = self.rows(["liabilities"], ["FY", "Q4"], index)
        self.assertEqual([r["value"] for r in rows], ["350", "350"])
        self.assertEqual(self.verify(rows, index)["balance_presentations"], 2)
        self.assertEqual(rows[0]["status"], "calculado_balance")
        self.assertIn("SelfInsuranceReserveNoncurrent", rows[0]["balance_formula"])
        with self.assertRaises(ValueError):
            self.verify([rows[0] | {"balance_report": "34"}], index)
        inputs = self.raw["SelfInsuranceReserveNoncurrent"]["units"]
        inputs["EUR"] = inputs.pop("USD")
        self.assertIsNone(self.rows(["liabilities"], ["FY"], index)[0]["value"])
        inputs["USD"] = inputs.pop("EUR")
        inputs["USD"][0]["val"] = 7
        self.assertIsNone(self.rows(["liabilities"], ["FY"], index)[0]["value"])
        self.add(self.year, "Liabilities", 353)
        self.assertEqual(self.rows(["liabilities"], ["FY"], index)[0]["value"], "353")

    def test_utility_debt_needs_its_own_capitalization_identity(self):
        index = self.make_balance({"Assets": 500, "StockholdersEquity": 100,
            "LongTermDebtAndCapitalLeaseObligations": 140, "CapitalizationLongtermDebtAndEquity": 240,
            "LiabilitiesCurrent": 160, "LiabilitiesNoncurrent": 100, TOTAL: 500})
        rows = self.rows(["liabilities"], ["FY"], index)
        self.assertEqual(rows[0]["value"], "400")
        self.verify(rows, index)
        self.raw["CapitalizationLongtermDebtAndEquity"]["units"]["USD"][0]["val"] = 250
        self.assertIsNone(self.rows(["liabilities"], ["FY"], index)[0]["value"])

    def test_separate_redeemable_interest_is_not_utility_debt(self):
        index = self.make_balance({"Assets": 500, "StockholdersEquity": 100,
            "RedeemableNoncontrollingInterestEquityCarryingAmount": 10,
            "LongTermDebtNoncurrent": 140, "CapitalizationLongtermDebtAndEquity": 250,
            "LiabilitiesCurrent": 150, "LiabilitiesNoncurrent": 100, TOTAL: 500})
        rows = self.rows(["liabilities"], ["FY"], index)
        self.assertEqual(rows[0]["value"], "390")
        self.assertEqual(rows[0]["balance_check_redeemable"], "10")
        self.assertEqual(self.verify(rows, index)["balance_presentations"], 1)
        self.raw["CapitalizationLongtermDebtAndEquity"]["units"]["USD"][0]["val"] = 240
        self.assertIsNone(self.rows(["liabilities"], ["FY"], index)[0]["value"])

    def test_equity_classes_must_tie_and_cannot_be_guessed_from_a_segment(self):
        index = self.make_balance({"Assets": 500, "LiabilitiesCurrent": 200,
            "DueToRelatedPartiesNoncurrent": 10, "OperatingLeaseLiabilityNoncurrent": 90,
            "TemporaryEquityCarryingAmount": 40, "PartnersCapital": 160, TOTAL: 500})
        rows = self.rows(["liabilities"], ["FY"], index)
        self.assertEqual(rows[0]["value"], "300")
        self.assertEqual(rows[0]["balance_check_tag"], "PartnersCapital")
        self.assertEqual(self.verify(rows, index)["balance_presentations"], 1)
        self.raw["TemporaryEquityCarryingAmount"]["units"]["USD"][0]["segment"] = "ClassOfStock"
        self.assertIsNone(self.rows(["liabilities"], ["FY"], index)[0]["value"])

    def test_redeemable_classes_require_a_single_unsegmented_outside_equity_line(self):
        for kind in ("Preferred", "Common", "Other"):
            with self.subTest(kind=kind):
                self.setUp()
                name = f"RedeemableNoncontrollingInterestEquity{kind}CarryingAmount"
                data = {"Assets": 500, "LiabilitiesCurrent": 200, "LongTermDebtNoncurrent": 100,
                        name: 40, "StockholdersEquity": 160, TOTAL: 500}
                index = self.make_balance(data)
                rows = self.rows(["liabilities"], ["FY", "Q4"], index)
                self.assertEqual([r["value"] for r in rows], ["300", "300"])
                self.assertEqual(self.verify(rows, index)["balance_presentations"], 2)
                part = self.raw[name]["units"]["USD"][0]
                part.update(segment="SeriesA", val=35)
                self.add(self.year, name, 5, segment="SeriesB")
                self.assertIsNone(self.rows(["liabilities"], ["FY"], index)[0]["value"])
                tags = [*data, "RedeemableNoncontrollingInterestEquityCarryingAmount"]
                self.assertIsNone(layout([(str(i), t, "us-gaap/2024", t) for i, t in enumerate(tags, 1)]))

    def test_stock_series_only_check_the_full_consolidated_liability_section(self):
        name = "RedeemableNoncontrollingInterestEquityPreferredCarryingAmount"
        index = self.make_balance({"Assets": 500, "LiabilitiesCurrent": 200, "LongTermDebtNoncurrent": 100,
                                   name: 40, "StockholdersEquity": 160, TOTAL: 500})
        self.raw.pop(name)
        entry = index[self.year["accn"]]
        original = entry["0"]
        series = {"ClassOfStock=SeriesAStock;": "35", "ClassOfStock=SeriesBStock;": "5"}

        def use(parts):
            plan = json.loads(original.layout)
            plan.update(stock_classes=parts)
            entry["0"] = original._replace(layout=json.dumps(plan))
            return self.rows(["liabilities"], ["FY"], index)

        self.assertIsNone(self.rows(["liabilities"], ["FY"], index)[0]["value"])
        rows = use(series)
        self.assertEqual(rows[0]["value"], "300")
        self.assertEqual(rows[0]["balance_check_redeemable"], "40")
        self.assertNotIn(name, rows[0]["balance_inputs"])
        self.assertEqual(self.verify(rows, index)["stock_class_controls"], 1)
        for invalid in ({"ClassOfStock=SeriesAStock;": "35"}, {"Segment=SeriesAStock;": "40"},
                        {"ClassOfStock=SeriesAStock;Entity=Subsidiary;": "40"},
                        {"ClassOfStock=SeriesAStock;": "-1", "ClassOfStock=SeriesBStock;": "41"},
                        {}, {"ClassOfStock=SeriesAStock;": "NaN"}):
            self.assertIsNone(use(invalid)[0]["value"])
            with self.assertRaises(ValueError):
                self.verify(rows, index)
        self.add(self.year, name, 40)
        self.assertIsNone(use(series)[0]["value"])

    def test_balance_anchors_must_appear_in_statement_order(self):
        plan = {"parts": ["OperatingLeaseLiabilityNoncurrent"], "equity": "StockholdersEquity",
                "redeemable": None, "capital": False, "rows": {"Assets": "1", "LiabilitiesCurrent": "3",
                "OperatingLeaseLiabilityNoncurrent": "8", "StockholdersEquity": "16", TOTAL: "17"}}
        tags = ["LiabilitiesCurrent", *plan["parts"]]
        self.assertTrue(valid_layout(plan, tags, plan["equity"], None))
        for value in ("3", "17", "2", "invalid"):
            plan["rows"]["OperatingLeaseLiabilityNoncurrent"] = value
            self.assertFalse(valid_layout(plan, tags, plan["equity"], None))

    def test_unknown_line_between_liabilities_is_not_silently_omitted(self):
        for unknown in ("PreferredEquityComponent", "NewExtension", "WarrantsAndRightsOutstanding"):
            rows = [(str(n), name, "us-gaap/2024", name) for n, name in enumerate((
                "Assets", "LiabilitiesCurrent", "LongTermDebtNoncurrent", unknown,
                "OtherLiabilitiesNoncurrent", "StockholdersEquity", TOTAL), 1)]
            self.assertIsNone(layout(rows))

    def test_skipped_year_and_duplicate_require_all_intervening_10qs(self):
        self.raw.clear()
        self.reports.clear()
        self.report(2022, "FY", "2022-12-31", "2023-02-01")
        for year in (2023, 2024):
            for quarter, end, filed in (("Q1", "03-31", "05-05"), ("Q2", "06-30", "08-05"), ("Q3", "09-30", "11-05")):
                q = self.report(year, quarter, f"{year}-{end}", f"{year}-{filed}")
                self.add(q, "Revenues", 30, f"{year}-01-01")
            closing = self.report(2024, "FY", f"{year}-12-31", f"{year+1}-02-01")
            self.add(closing, "Revenues", year, f"{year}-01-01")
        rows = self.rows(periods=("FY",), years=(2023, 2024))
        self.assertEqual([r["value"] for r in rows], ["2023", "2024"])
        self.assertEqual(rows[0]["reported_fy"], "2024")
        self.assertIn("tres 10-Q", rows[0]["period_evidence"])
        self.verify(rows)
        declared = self.raw["Revenues"]["units"]["USD"][3]
        line = self.line(declared, "Revenues", 2023, fy="2023")
        for fy, fp, expected in (("2023", "FY", True), ("2024", "FY", True),
                                 ("2022", "FY", False), ("2023", "Q3", False)):
            with self.subTest(fy=fy, fp=fp):
                index = {line.accession: {"4": line._replace(fy=fy, fp=fp)}}
                found = self.rows(periods=("FY",), years=(2023,), index=index)
                self.assertEqual(bool(found[0]["statement_file"]), expected)
                self.verify(found, index)
        self.raw["Revenues"]["units"]["USD"][1]["start"] = "2023-01-02"
        self.assertTrue(all(r["value"] is None for r in self.rows(periods=("FY",), years=(2023, 2024))))


class ArchiveTests(unittest.TestCase):
    quarter = "2009q2"
    accession = "0000000001-09-000002"

    def test_outside_equity_requires_a_complete_unambiguous_one_axis_disclosure(self):
        from balance_evidence import stock_class_total
        acc = self.accession
        tag = "RedeemableNoncontrollingInterestEquityPreferredCarryingAmount"
        names = ["Assets", "LiabilitiesCurrent", "LongTermDebtNoncurrent", tag, "StockholdersEquity", TOTAL]
        data = "adsh\ttag\tversion\tddate\tqtrs\tuom\tsegments\tcoreg\tvalue\n"
        prefix = f"{acc}\t{tag}\tus-gaap/2009\t20090331\t0\tUSD\t"
        one = prefix + "ClassOfStock=SeriesAStock;\t\t35\n"
        two = prefix + "ClassOfStock=SeriesBStock;\t\t5\n"
        for extra in ("", one, prefix + "\t\t40\n", two.replace("USD", "EUR"),
                      prefix + "GeographicArea=US;\t\t8\n", two.replace("Stock;\t\t", "Stock;\tsub\t")):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "file.zip"
                with ZipFile(path, "w") as z:
                    z.writestr("sub.txt", "adsh\tcik\tform\tfiled\tperiod\tfy\tfp\n" +
                               f"{acc}\t1\t10-Q\t20090510\t20090331\t2009\tQ1\n")
                    z.writestr("pre.txt", "adsh\treport\tline\tstmt\tinpth\ttag\tversion\tplabel\tnegating\n" +
                               "".join(f"{acc}\t2\t{i}\tBS\t0\t{t}\tus-gaap/2009\t{t}\t0\n"
                                       for i, t in enumerate(names, 1)))
                    z.writestr("num.txt", data + one + two + extra)
                sheet, = statement_lines(path, self.quarter)
                check = json.loads(sheet.layout).get("stock_classes")
                self.assertEqual(stock_class_total(check), None if extra else Decimal(40))

    def archive(self, path, *, duplicate=False, negated=False, custom=False, note=False):
        acc = self.accession
        heading = "us-gaap/2009" if not custom else acc
        with ZipFile(path, "w") as z:
            z.writestr("sub.txt", "adsh\tcik\tform\tfiled\tperiod\tfy\tfp\n" +
                       f"{acc}\t1\t10-Q\t20090510\t20090331\t2009\tQ1\n")
            z.writestr("pre.txt", "adsh\treport\tline\tstmt\tinpth\ttag\tversion\tplabel\tnegating\n" +
                       f"{acc}\t4\t1\t{'BS' if note else 'IS'}\t0\t{NET}\t{heading}\tNet sales\t{int(negated)}\n" +
                       f"{acc}\t4\t2\tIS\t0\tNetIncomeLoss\tus-gaap/2009\tProfit\t0\n")
            prefix = f"{acc}\t{NET}\t{heading}\t20090331\t1\t"
            z.writestr("num.txt", "adsh\ttag\tversion\tddate\tqtrs\tuom\tsegments\tcoreg\tvalue\n" +
                       prefix + "USD\t\t\t132.000\n" + prefix + "USD\tother\t\t1000\n" +
                       prefix + "USD\t\tother\t250\n" + prefix + "EUR\t\t\t55\n" +
                       (prefix + "USD\t\t\t45\n" if duplicate else ""))

    def test_never_use_custom_negated_or_conflicting_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.zip"
            self.archive(path)
            lines = list(statement_lines(path, self.quarter))
            self.assertEqual(len(lines), 1)
            self.assertEqual((lines[0].tag, Decimal(lines[0].amount)), (NET, Decimal(132)))
            for bad in ("duplicate", "custom", "note", "negated"):
                self.archive(path, **{bad: True})
                self.assertEqual(list(statement_lines(path, self.quarter)), [])

    def test_closed_quarters_only_reuse_checked_index_and_refuse_damage(self):
        from statement_evidence import INDEX_POLICY
        from snapshot_release import digest
        self.assertEqual(archive_keys(date(2009, 6, 30)), ["2009q1"])
        self.assertEqual(archive_keys(date(2009, 7, 1)), ["2009q1", "2009q2"])
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            path = directory / INDEX_FILE
            archive = lambda url, output: self.archive(output)
            hashes = prepare_index(path, date(2009, 7, 1), archive)
            self.assertEqual(read_index(path, CIK)[self.accession]["1"].tag, NET)
            self.assertFalse(read_index(path, "2"))
            info = {"presentation": dict(policy=INDEX_POLICY, archives=hashes, sha256=digest(path))}
            def fail(url, output):
                raise AssertionError("Se volvió a descargar el historial")
            other = directory / "new.parquet"
            self.assertEqual(prepare_index(other, date(2009, 7, 1), fail, previous=(directory, info)), hashes)
            self.assertEqual(read_index(path), read_index(other))
            def pending(url, output):
                response = requests.Response()
                response.status_code = 404
                raise requests.HTTPError(response=response)
            self.assertEqual(prepare_index(other, date(2009, 10, 1), pending, previous=(directory, info)), hashes)
            with self.assertRaises(requests.HTTPError):
                prepare_index(other, date(2010, 1, 1), pending, previous=(directory, info))
            path.write_bytes(b"incorrecto")
            with self.assertRaises(ValueError):
                prepare_index(other, date(2009, 7, 1), fail, previous=(directory, info))
