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
from annual_sources import add_issuer_history
from balance_evidence import layout, valid_layout
from coverage_audit import audit_intervals
from financial_query import (annotate, export_periods, reconciliations, csv_for, ifrs_export,
                             ifrs_table, quality_summary, table_for)
from ifrs_data import extract_ifrs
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
