"""Cross-sector controls, including the earliest XBRL years and changed reporting bases."""
from collections import Counter
from decimal import Decimal
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from xml.etree.ElementTree import fromstring

import test_verification as fixtures
import pandas as pd
import sales_focus
from annual_data import ACCOUNTS, BASIC
from annual_sources import snapshot_database
from balance_evidence import EQUITY, EX_DEBT, REDEEMABLE, TEMPORARY_TOTALS, TOTAL, layout, linked_layout
from calculation_links import HEADER, read_links, validate_link
from coverage_audit import audit_migration
from coverage_overview import company_guide, overview
from coverage_reports import sector_report
from face_review import LEADS, ORIGINAL, Review, compact, sales_controls
from financial_query import ifrs_choices
from filing_recovery import amount_of, candidate, corroborates, read_original, recover_originals
from missing_evidence import missing_cells
from recovery_audit import audit_xml_pair, check_link, disclosure, sales
from sector_profiles import (BANK, BROKER, INSURANCE, MIXED, PROPERTY, PRIORITIES, SECONDARY, SOURCES, UNKNOWN,
                             choose_series, industry, selection_profile)
from statement_evidence import HEADINGS, RESULTS, TAGS
from test_verification import CIK, CUTOFF, YEAR
from verify_snapshot_sample import document_inputs


class Profiles(unittest.TestCase):
    def test_ifrs_cannot_trade_away_an_issuer_or_guess_which_revenue_is_total(self):
        operating = "ProfitLossFromOperatingActivities"
        other = "ProfitLossBeforeTax"
        sales = "RevenueFromContractsWithCustomers"
        data = pd.DataFrame([("a", operating, 0), ("b", other, 5), ("c", other, 3),
                             ("c", "InsuranceRevenue", 20), ("b", sales, 50), ("c", sales, 60),
                             ("a", "Revenue", None)], columns=["cik", "account", "value"])
        counts, options, default = ifrs_choices(data)
        self.assertEqual(counts["Revenue"], 0)
        self.assertIn("Revenue", options)
        self.assertEqual(default, [sales, operating])
        data.loc[len(data)] = ["a", other, 3]
        data.loc[len(data)] = ["b", "Revenue", 1]
        self.assertEqual(ifrs_choices(data)[2], ["Revenue", other])
        self.assertEqual(ifrs_choices(data.iloc[-2:-1])[2], [other])
        self.assertEqual(ifrs_choices(data[data.value.isna()])[2], [])

    def test_guide_counts_periods_across_all_accounts_and_keeps_ifrs_separate(self):
        profiles = pd.DataFrame([
            dict(cik=c, ticker=c, company=c, sic=None, perfil=UNKNOWN, frecuencia=f,
                 primer_periodo="", ultimo_periodo="", esperados=0, basicas=0, disponibles_perfil=0,
                 cuentas_completas_basicas=0, cuentas_completas_perfil=0,
                 historial_continuo_sin_alertas_basicas=False, historial_continuo_sin_alertas_perfil=False)
            for c in ("a", "b", "c") for f in ("Anual", "Trimestral")])
        catalog = pd.DataFrame(dict(cik=["a", "b", "c"], coverage_gap=[None, None, "sin_companyfacts"]))
        index = pd.DataFrame([
            ("a", 2012, 1, 4, 0, None), ("b", 2020, 0, 0, 1, "CNY"), ("b", 2022, 0, 0, 1, "CAD")
        ], columns=["cik", "fiscal_year", "us_years", "us_quarters", "ifrs_years", "currency"])
        guide = company_guide(profiles, index, catalog, CUTOFF).set_index("cik")
        self.assertEqual(guide.loc["a", "trimestres_us_gaap"], 4)
        self.assertEqual(guide.loc["a", "trimestral_disponibles_basicas"], 0)
        self.assertEqual(guide.loc["b", "ejercicios_ifrs"], 2)
        self.assertEqual(guide.loc["b", "ejercicios_us_gaap"], 0)
        self.assertEqual(guide.loc["b", "monedas_ifrs"], "CAD | CNY")
        self.assertEqual(guide.sin_cifras.notna().tolist(), [False, False, True])
        self.assertEqual(guide.loc["c", "sic"], "Sin SIC")
        for invalid in (index.iloc[1:], pd.concat([index, index]), index.assign(currency=None)):
            with self.assertRaises(ValueError):
                company_guide(profiles, invalid, catalog, CUTOFF)

    def test_sector_counts_include_earliest_facts_zeros_and_missing_classifications(self):
        with snapshot_database() as db:
            db.execute("""CREATE TABLE cat AS SELECT * FROM (VALUES
                       ('a','6021','Banks'), ('b','0','Invalid'), ('c',NULL,NULL))
                       AS data(cik,sic,sicDescription)""")
            db.execute("""CREATE TABLE after_full AS SELECT * FROM (VALUES
                       ('a','assets',2009,'FY','1','0','observado'),
                       ('a','assets',2025,'FY','2','80','observado'),
                       ('b','assets',2009,'Q1','3','7','observado'),
                       ('c','assets',2019,'Q2','4',NULL,'cuenta_ausente'),
                       ('c','assets',2024,'Q4',NULL,NULL,'sin_10k_identificado'),
                       ('c','assets',2024,'9M','5','9','observado'))
                       AS data(cik,account,fiscal_year,period,accession,"value",status)""")
            table = sector_report(db, (2009, 2027)).set_index("sic")
        self.assertEqual(set(table.index), {"6021", "Sin SIC"})
        self.assertEqual(table.loc["6021", "reportados"], 2)
        self.assertEqual(table.loc["Sin SIC", "emisores"], 2)
        self.assertEqual(table.loc["Sin SIC", "con_datos"], 1)
        self.assertEqual(table.loc["Sin SIC", "periodos_con_informe"], 2)
        self.assertEqual(table.loc["Sin SIC", "sin_dato_en_informe"], 1)

    def test_overview_partitions_firms_and_requires_actual_quarters(self):
        rows = []
        for cik, industry_code, nq, covered in (("a", "6000", 4, 7), ("b", "", 1, 7), ("c", "0", 0, 0)):
            for period, n in (("Anual", int(bool(nq))), ("Trimestral", nq)):
                valid = n > 0 and (period == "Anual" or n > 1)
                rows.append(dict(cik=cik, sic=industry_code, perfil=industry(industry_code), frecuencia=period,
                                 esperados=7*n, basicas=covered*n, disponibles_perfil=covered*n,
                                 sin_alertas_basicas=covered*n, sin_alertas_perfil=covered*n,
                                 historial="Con informes" if valid else ("Solo cierres anuales" if n else "Sin informes asignados"),
                                 historial_continuo_sin_alertas_basicas=valid, historial_continuo_sin_alertas_perfil=valid))
        report = overview(pd.DataFrame(rows), CUTOFF)
        total = report[report.nivel.eq("Catálogo")].set_index("frecuencia")
        self.assertEqual(total.at["Anual", "completas_basicas"], 2)
        for freq in ("Trimestral", "Ambas"):
            self.assertEqual(total.loc[freq, ["completas_basicas", "parciales_basicas", "sin_cifras_basicas"]].tolist(),
                             [1, 1, 1])
        self.assertEqual(total.at["Ambas", "esperados"], 49)
        self.assertEqual(report[report.nivel.eq("SIC")].groupby("frecuencia").empresas.sum().tolist(), [3, 3, 3])
        self.assertEqual(set(report[report.nivel.eq("SIC")].grupo), {"6000", "Sin SIC"})
        with self.assertRaises(ValueError):
            overview(pd.DataFrame(rows[:-1]), CUTOFF)
        rows[3]["historial_continuo_sin_alertas_perfil"] = True
        with self.assertRaises(ValueError):
            overview(pd.DataFrame(rows), CUTOFF)

    def test_all_sector_lists_have_stable_account_keys(self):
        for choices in (*PRIORITIES.values(), *SOURCES.values(), *SECONDARY.values()):
            self.assertFalse(set(choices) - set(ACCOUNTS))
        self.assertEqual([industry(s) for s in ("6021", "6321", "6798", None, "0")],
                         [BANK, INSURANCE, PROPERTY, UNKNOWN, UNKNOWN])
        self.assertEqual(selection_profile(["6311", "6321"]), INSURANCE)
        self.assertEqual(selection_profile(["6021", "6321"]), MIXED)

    def test_one_basis_per_series_in_a_bank_panel_and_no_cross_sector_substitution(self):
        n = dict(assets=8, revenue=1, net_interest=8, noninterest_income=7, pretax=8, bank_cash=6)
        plan = choose_series(BANK, n)
        self.assertEqual(plan.slots[3:6], ("bank_cash", "net_interest", "noninterest_income"))
        self.assertEqual(plan.chosen, ("assets", "bank_cash", "net_interest", "noninterest_income"))
        self.assertEqual(choose_series(MIXED, n).slots, BASIC)
        self.assertEqual(choose_series(MIXED, n).chosen, ("assets", "revenue"))
        self.assertEqual(choose_series(UNKNOWN, {}).chosen, ())
        self.assertEqual(choose_series(INSURANCE, {"assets": 1, "premiums": 3}).slots[4], "premiums")

    def test_funds_and_interest_keep_independent_account_names(self):
        n = dict(assets=8, net_assets=8, fund_income=7, investment_interest=8,
                 cash_equivalents=3, net_interest=6)
        for profile in (UNKNOWN, BROKER):
            plan = choose_series(profile, n)
            self.assertEqual(plan.chosen, ("assets", "net_assets", "cash_equivalents", "fund_income"))
            self.assertEqual(len(set(plan.slots)), 7)
        self.assertEqual(choose_series(PROPERTY, n).slots[4], "net_interest")
        self.assertEqual(choose_series(PROPERTY, n | dict(lease_income=1)).slots[4], "lease_income")
        self.assertEqual(choose_series(BROKER, n | dict(brokerage=1)).slots[4], "brokerage")
        self.assertEqual(choose_series(MIXED, n).chosen, ("assets",))
        for profile in (UNKNOWN, BROKER, PROPERTY):
            direct = n | dict(equity=1, cash=1, revenue=1)
            self.assertEqual(choose_series(profile, direct).chosen, ("assets", "equity", "cash", "revenue"))

    def test_more_periods_cannot_hide_an_issuer(self):
        plan = choose_series(BANK, {"cash": 3, "bank_cash": 4, "net_interest": 4,
                                     "revenue": 2, "noninterest_income": 4},
                             {"cash": 2, "bank_cash": 1, "revenue": 2, "net_interest": 1})
        self.assertEqual(plan.slots[3:5], ("cash", "revenue"))
        n = {"cash": 4, "bank_cash": 6, "revenue": 1, "net_interest": 3, "noninterest_income": 3}
        members = {"cash": {"a", "b"}, "revenue": {"b"}, "bank_cash": {"a", "c"},
                   "net_interest": {"a", "c"}, "noninterest_income": {"a", "b", "c"}}
        plan = choose_series(BANK, n, {k: len(v) for k, v in members.items()}, coverage=members)
        self.assertEqual(plan.slots[3:5], ("cash", "revenue"))


class Migration(unittest.TestCase):
    def test_confirmation_error_cannot_bypass_audit_or_erase_a_supplement(self):
        ref = "0000000001-23-000111"
        old = dict(sector_policy=1, sources_sha256={"x": "y"}, as_of="2025-01-03",
                   feed_alignment={CIK: {"submissions": dict(requested=[ref], confirmed=[ref])}})
        failed = old | dict(as_of="2025-01-04", feed_alignment={
            CIK: {"submissions": dict(requested=[ref], confirmed=[], error="declarante_no_verificado")}})
        with self.assertRaisesRegex(ValueError, ref):
            audit_migration(None, failed, None, old)
        # After the report enters the archive a separate API call is unnecessary.
        self.assertEqual(audit_migration(None, failed | dict(feed_alignment={}), None, old), 0)
        with self.assertRaisesRegex(ValueError, "mismas comprobaciones"):
            audit_migration(None, old | dict(sector_policy=2, feed_alignment={}), None, old)

    def test_missing_export_preserves_internal_gaps_and_only_lists_same_filing_alternatives(self):
        fixture = dict(cik=CIK, fiscal_year=2015, account="revenue", status="cuenta_ausente",
                       form="10-K", accession="acc", start="2015-10-01", end="2015-12-31",
                       reported_fy="2015", filed="2016-02-01", unit="USD", period="Q4",
                       value=None, posterior_value="0", filing_url="sec")
        rows = [fixture, fixture | dict(value="0", period="FY", start="2015-01-01", status="observado"),
                fixture | dict(value="1", period="9M", start="2015-01-01", end="2015-09-30", accession="prior"),
                fixture | dict(value="0", period="Q2", accession="second"),
                fixture | dict(period="Q3", accession=None, reported_fy=None, posterior_value=None),
                fixture | dict(period="Q1", accession=None, reported_fy=None, posterior_value=None),
                fixture | dict(account="service_sales", value="0"),
                fixture | dict(account="goods_sales", value="27", start="2015-10-02"),
                fixture | dict(account="premiums", value="19", accession="other"),
                fixture | dict(account="noninterest_income", value="10", unit="EUR")]
        counts = [dict(cik=CIK, frecuencia="Anual", faltantes=0), dict(cik=CIK, frecuencia="Trimestral", faltantes=2)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            pd.DataFrame([dict(cik=CIK, ticker="=1+2", sic="6000")]).to_parquet(path / "issuers.parquet")
            pd.DataFrame(rows).to_parquet(path / "annual.parquet")
            pd.DataFrame([fixture | dict(account="Revenue", value="5", period="FY", unit="EUR")]).to_parquet(
                path / "ifrs.parquet")
            out, = missing_cells(path, counts)
            self.assertEqual(list(out.periodo), ["Q3", "Q4"])
            last = out.iloc[-1]
            self.assertEqual(last.otras_series, ACCOUNTS["service_sales"][0])
            self.assertTrue(last.comparativo_posterior and last.anual_mismo_informe and last.nueve_meses_contiguos)
            self.assertEqual(last.ticker, "'=1+2")
            self.assertTrue(out.cuenta_ifrs.isna().all())
            self.assertNotIn("value", out)
            pd.DataFrame(rows + [fixture | dict(account="assets", start=None, period="FY")]).to_parquet(
                path / "annual.parquet")
            pd.DataFrame([fixture | dict(account="Assets", value="20", start=None, period="FY", unit="EUR")]).to_parquet(
                path / "ifrs.parquet")
            counts[0]["faltantes"] = 1
            all_rows, = missing_cells(path, counts)
            self.assertEqual(all_rows.loc[all_rows.periodo.eq("FY"), "moneda_ifrs"].item(), "EUR")
            counts[1]["faltantes"] = 1
            with self.assertRaises(ValueError):
                list(missing_cells(path, counts))

    def test_verified_numbering_preserves_each_input_and_rejects_other_changes(self):
        accession = "0000000001-15-000012"
        row = dict(cik=CIK, fiscal_year=2015, period="H1", account="net_income", status="observado",
                   form="10-Q", accession=accession, start="2015-02-01", end="2015-07-31",
                   reported_fy="2015", reported_fp="Q2", filed="2015-09-02", unit="USD",
                   taxonomy="us-gaap", tag="NetIncomeLoss", value="0", period_evidence=None)
        reassigned = row | dict(fiscal_year=2016,
                                period_evidence=f"Secuencia fiscal verificada para {accession}. Cambio de numeración fiscal.")
        meta = dict(sector_policy=1, sources_sha256={"facts": "test"}, as_of="2025-12-31")
        with tempfile.TemporaryDirectory() as tmp:
            now, before = Path(tmp) / "current", Path(tmp) / "previous"
            for folder in (before, now):
                folder.mkdir()
                pd.DataFrame([row])[["cik"]].to_parquet(folder / "issuers.parquet")
                pd.DataFrame([row]).to_parquet(folder / "annual.parquet")
                pd.DataFrame([row]).iloc[0:0].to_parquet(folder / "ifrs.parquet")
            def check(candidate):
                pd.DataFrame([candidate]).to_parquet(now / "annual.parquet")
                stats = {}
                self.assertEqual(audit_migration(now, meta | {"sector_policy": 2}, before, meta, counts=stats), 1)
                return stats["fiscal_renumbering"]
            self.assertEqual(check(row), 0)
            self.assertEqual(check(reassigned), 1)
            for k, v in (("unit", "CAD"), ("period_evidence", ""), ("fiscal_year", 2017), ("tag", "ProfitLoss"),
                         ("accession", "other"), ("value", "0.000000001"), ("reported_fy", "2016"),
                         ("start", "2015-02-02")):
                with self.subTest(key=k), self.assertRaises(ValueError):
                    check(reassigned | {k: v})


class Statements(unittest.TestCase):
    def setUp(self):
        self.f = fixtures.Cases()
        self.f.setUp()

    def shared_opening(self):
        f = self.f
        f.reports.pop(0)
        f.add(f.two, TOTAL, 500)
        f.add(f.two, "Assets", 400, end="2023-12-31")
        f.add(f.two, TOTAL, 400, end="2023-12-31")
        for report, income, op in ((f.two, 31, 46), (f.three, 54, 80), (f.year, 73, 104)):
            f.add(report, "NetIncomeLoss", income, YEAR)
            f.add(report, "OperatingIncomeLoss", op, YEAR)
        f.add(f.three, "NetIncomeLoss", 23, "2024-07-01")
        f.add(f.three, "OperatingIncomeLoss", 34, "2024-07-01")
        return f

    def test_first_year_can_share_a_verified_date_without_sharing_amounts(self):
        f = self.shared_opening()
        rows = f.rows(["net_income"], ["H1", "9M", "FY", "Q4"])
        self.assertEqual({r["period"]: r["value"] for r in rows}, {"H1": "31", "9M": "54", "FY": "73", "Q4": "19"})
        self.assertEqual(f.verify(rows)["verified_shared_openings"], 2)
        fourth = next(r for r in rows if r["period"] == "Q4")
        self.assertEqual((fourth["accession"], fourth["ytd_accession"]), (f.year["accn"], f.three["accn"]))
        self.assertIn(f.two["accn"], fourth["period_evidence"])
        self.assertEqual(fourth["period_evidence"].count("Inicio declarado en ambos informes"), 2)
        changed = fourth["period_evidence"].replace(f.two["accn"], f.one["accn"])
        with self.assertRaises(ValueError):
            f.verify([fourth | dict(period_evidence=changed)])
        f.add(f.two, TOTAL, 401, end="2023-12-31")
        with self.assertRaises(ValueError):
            f.verify(rows)
        self.assertIsNone(f.rows(["net_income"], ["FY"])[0]["value"])

    def test_standalone_quarter_keeps_the_filing_that_proved_its_ytd_start(self):
        f = self.f
        f.reports = f.reports[2:]
        f.add(f.three, TOTAL, 500)
        f.add(f.three, "Assets", 400, end="2023-12-31")
        f.add(f.three, TOTAL, 400, end="2023-12-31")
        for report, income, op in ((f.two, 31, 46), (f.three, 54, 80)):
            f.add(report, "NetIncomeLoss", income, YEAR)
            f.add(report, "OperatingIncomeLoss", op, YEAR)
        f.add(f.two, "NetIncomeLoss", 16, "2024-04-01")
        f.add(f.two, "OperatingIncomeLoss", 25, "2024-04-01")
        row, = f.rows(["net_income"], ["Q2"])
        self.assertEqual((row["status"], row["value"], row["start"]), ("observado", "16", "2024-04-01"))
        self.assertIn(f.three["accn"], row["period_evidence"])
        self.assertEqual(f.verify([row])["verified_shared_openings"], 1)
        for old, new in (("acumulado desde 2024-01-01", "acumulado desde 2023-12-31"),
                         ("OperatingIncomeLoss", "GrossProfit"), (f.three["accn"], f.year["accn"])):
            with self.subTest(old=old), self.assertRaises(ValueError):
                f.verify([row | dict(period_evidence=row["period_evidence"].replace(old, new, 1))])
        f.add(f.two, "OperatingIncomeLoss", 26, "2024-04-01")
        with self.assertRaises(ValueError):
            f.verify([row])

    def test_common_fiscal_start_rejects_conflicting_unit_dates_and_unbalanced_controls(self):
        for kind in ("currency", "opening", "changed", "balance", "alias", "focus", "missing"):
            with self.subTest(kind=kind):
                self.f.setUp()
                f = self.shared_opening()
                if kind == "currency":
                    f.add(f.year, "OperatingIncomeLoss", 104, YEAR, unit="EUR")
                elif kind == "opening":
                    f.add(f.year, "OperatingIncomeLoss", 99, "2024-01-02")
                elif kind == "changed":
                    f.add(f.year, "OperatingIncomeLoss", 99, YEAR)
                elif kind == "balance":
                    f.add(f.year, "Assets", 399, end="2023-12-31")
                elif kind == "focus":
                    f.add(f.year, "OperatingIncomeLoss", 104, YEAR, fy=2023)
                elif kind == "alias":
                    f.raw["OperatingIncomeLoss"]["units"]["USD"][2]["val"] = 73
                else:
                    del f.raw[TOTAL]
                self.assertIsNone(f.rows(["net_income"], ["FY"])[0]["value"])

    def sale(self, report, total=100, expense=70, tag="HomeBuildingRevenue", count="4", caption="Net sales"):
        f = self.f
        for name, value in ((tag, total), ("CostsAndExpenses", expense), ("OperatingIncomeLoss", total - expense)):
            f.add(report, name, value, YEAR)
        evidence = compact(dict(cost_tag="CostsAndExpenses", cost=str(expense), operating=str(total - expense),
                                cost_line=7, operating_line=8))
        return f.line(report, tag, total, count, caption, layout=evidence)

    def test_proof_is_needed_at_both_dates_of_a_derived_quarter(self):
        f = self.f
        annual = self.sale(f.year)
        partial = self.sale(f.three, 75, 48, count="3")
        index = {annual.accession: {"4": annual}, partial.accession: {"3": partial}}
        actual = f.rows(periods=["FY", "Q4"], index=index)
        self.assertEqual([row["value"] for row in actual], ["100", "25"])
        self.assertEqual(f.verify(actual, index)["verified_sales"], 3)
        self.assertTrue(sales(actual[1], index, {}, Counter()))
        control = document_inputs(actual[1:])
        self.assertEqual(set(control), {(a, "USD") for a in index})
        self.assertEqual({r["tag"]: r["value"] for r in control[partial.accession, "USD"]},
                         {partial.tag: "75", "CostsAndExpenses": "48", "OperatingIncomeLoss": "27"})
        self.assertFalse(sales(actual[1] | {"prior_sales_proof": None}, index, {}, Counter()))
        self.assertIsNone(f.rows(periods=["Q4"], index={annual.accession: {"4": annual}})[0]["value"])
        with self.assertRaises(ValueError):
            f.verify([actual[1] | {"prior_sales_proof": None}], index)

    def test_never_promote_a_product_a_bank_line_or_a_mismatched_context(self):
        f = self.f
        line = self.sale(f.year, tag="SalesRevenueGoodsNet")
        def amount(candidate):
            return f.rows(periods=["FY"], index={candidate.accession: {"4": candidate}})[0]["value"]
        self.assertEqual(amount(line), "100")
        self.assertIsNone(amount(line._replace(label="Product sales")))
        self.assertIsNone(amount(line._replace(cik="0000000002")))
        self.assertIsNone(amount(line._replace(line="9")))
        self.assertIsNone(amount(line._replace(amount="101")))
        cost = f.raw["CostsAndExpenses"]["units"]["USD"][0]
        for name, value in (("fy", 2023), ("fp", "Q3"), ("val", 69), ("segment", "SeriesA"),
                            ("start", "2024-01-02"), ("end", "2024-12-30")):
            old = cost.copy()
            cost[name] = value
            self.assertIsNone(amount(line))
            cost.clear()
            cost.update(old)
        f.add(f.year, "InterestIncomeExpenseNet", 12, YEAR)
        self.assertIsNone(amount(line))

    def test_verified_quarter_end_retains_its_own_focus_for_the_income_statement(self):
        f = self.f
        acc, form, end, filed = f.reports[1]
        f.reports[1] = acc, form, filed, filed
        f.add(f.one, TOTAL, 500)
        for report, start, value in ((f.one, YEAR, 12), (f.two, "2024-04-01", 16), (f.two, YEAR, 28)):
            f.add(report, "NetIncomeLoss", value, start)
        face = self.sale(f.one, count="1")
        index = {acc: {"1": face}}
        row, = f.rows(periods=["Q1"], index=index)
        self.assertEqual((row["end"], row["submissions_end"], row["value"]), (end, filed, "100"))
        self.assertEqual(f.verify([row], index)["verified_sales"], 1)
        for rejected in (face._replace(fp="Q2"), face._replace(fy="2025"), face._replace(amount="99")):
            self.assertIsNone(f.rows(periods=["Q1"], index={acc: {"1": rejected}})[0]["value"])
        f.add(f.one, TOTAL, 501)
        self.assertIsNone(f.rows(periods=["Q1"], index=index)[0]["value"])

    def test_verified_annual_heading_does_not_replace_a_distinct_direct_fourth_quarter(self):
        f = self.f
        annual = self.sale(f.year)
        partial = self.sale(f.three, 75, 50, count="3")
        index = {annual.accession: {"4": annual}, partial.accession: {"3": partial}}
        fact = f.add(f.year, annual.tag, 24, "2024-10-01")
        row = f.rows(periods=["Q4"], index=index)[0]
        self.assertEqual((row["status"], row["value"], row["sales_basis_value"]), ("observado", "24", "100"))
        self.assertTrue(sales(row, index, {}, Counter()))
        self.assertEqual(f.verify([row], index)["declared_sales_quarters"], 1)
        with self.assertRaises(ValueError):
            f.verify([row | {"sales_basis_value": "99"}], index)
        fact["val"] = 100
        self.assertIsNone(f.rows(periods=["Q4"], index=index)[0]["value"])
        fact.update(val=24, fp="Q1")
        self.assertIsNone(f.rows(periods=["Q4"], index=index)[0]["value"])

    def test_different_label_requires_an_explicit_quarter_and_two_matching_identities(self):
        f = self.f
        tag = "SalesRevenueServicesNet"
        layout = compact(dict(cost_tag="CostOfServices", cost="60", gross="15", no_other_total=True,
                              cost_line=5, gross_line=6, income_line=8))
        partial = f.line(f.three, tag, 75, "3", layout=layout)
        index = {partial.accession: {"3": partial}}
        for report, amount, note, cost in ((f.three, 75, 77, 60), (f.year, 110, 110, 89)):
            for key, value in ((tag, amount), ("CostOfServices", cost), ("Revenues", note),
                               ("GrossProfit", amount - cost)):
                f.add(report, key, value, YEAR)
        def read():
            return f.rows(periods=["Q4"], index=index)[0]
        self.assertIsNone(read()["value"])
        direct = f.add(f.year, tag, 35, "2024-10-01")
        self.assertIsNone(read()["value"])
        gross = f.add(f.year, "GrossProfit", 6, "2024-10-01")
        row = read()
        self.assertEqual((row["status"], row["value"], row["tag"]), ("observado", "35", tag))
        self.assertEqual(f.verify([row], index)["aligned_quarters"], 1)
        anchors = document_inputs([row])[partial.accession, "USD"]
        self.assertEqual({r["tag"]: r["value"] for r in anchors},
                         {tag: "75", "GrossProfit": "15", "CostOfServices": "60"})
        self.assertEqual({(r["start"], r["end"]) for r in anchors}, {(YEAR, "2024-09-30")})
        self.assertTrue(sales(row, index, {}, Counter()))
        self.assertFalse(sales(row | {"value": "33"}, index, {}, Counter()))
        self.assertFalse(sales(row, {}, {}, Counter()))
        for item, key, change in ((gross, "val", 7), (direct, "val", 33), (direct, "start", "2024-10-02"),
                                  (gross, "fp", "Q3")):
            old = item[key]
            item[key] = change
            self.assertIsNone(read()["value"])
            with self.assertRaises(ValueError):
                f.verify([row], index)
            item[key] = old
        f.add(f.year, tag, 35, "2024-10-01", unit="EUR")
        self.assertIsNone(read()["value"])

    def test_common_label_must_equal_both_verified_amounts(self):
        f = self.f
        partial = self.sale(f.three, 75, 50, count="3")
        line = partial._replace(layout=compact({**json.loads(partial.layout), "no_other_total": True}))
        index = {line.accession: {"3": line}}
        f.add(f.year, "Revenues", 110, YEAR)
        amount = f.add(f.three, "Revenues", 75, YEAR)
        q4 = f.rows(periods=["Q4"], index=index)
        self.assertEqual((q4[0]["value"], q4[0]["tag"], q4[0]["prior_sales_proof"]), ("35", "Revenues", None))
        f.verify(q4, index)
        amount["val"] = 74
        self.assertIsNone(f.rows(periods=["Q4"], index=index)[0]["value"])

    def test_direct_total_has_precedence_over_a_supported_component(self):
        f = self.f
        line = self.sale(f.year, tag="ContractsRevenue")
        f.add(f.year, "Revenues", 130, YEAR)
        result = f.rows(periods=["FY"], index={line.accession: {"4": line}})[0]
        self.assertEqual((result["tag"], result["value"], result["sales_proof"]), ("Revenues", "130", None))

    def test_note_zero_is_retained_but_cannot_displace_a_proven_nonzero_statement(self):
        f = self.f
        raw = self.sale(f.year, tag="SalesRevenueGoodsNet")
        zero = f.add(f.year, "Revenues", 0, YEAR)
        def get(line):
            index = {line.accession: {"4": line}}
            rows = f.rows(["revenue", "revenues_total"], ["FY"], index=index)
            f.verify(rows, index)
            return rows
        flagged, original = get(raw)
        self.assertEqual(flagged["value"], "0")
        self.assertIn("Ingreso en cero", flagged["quality_flag"])
        line = raw._replace(layout=compact({**json.loads(raw.layout), "no_other_total": True}))
        headline, original = get(line)
        self.assertEqual((headline["value"], original["value"]), ("100", "0"))
        self.assertEqual(headline["accession"], original["accession"])
        self.assertIn("Revenues", headline["value_evidence"])
        zero["val"] = 120
        self.assertEqual([r["value"] for r in get(line)], ["100", "120"])
        f.add(f.year, "Revenues", 80, YEAR)
        self.assertIsNone(get(line)[0]["value"])
        with self.assertRaises(ValueError):
            f.verify([headline], {line.accession: {"4": line}})

    def test_nonoperating_interest_is_not_a_bank_margin(self):
        f = self.f
        review = Review({}, HEADINGS, TAGS, RESULTS, True)
        tags = [("SalesRevenueGoodsNet", "Sales", 110), ("CostOfGoodsSold", "Cost", 80),
                ("GrossProfit", "Gross profit", 30), ("OperatingIncomeLoss", "Operating profit", 15),
                ("InterestIncomeExpenseNet", "Interest", -4)]
        rows = [(4+n, tag, "us-gaap/2024", label, "0", Decimal(amount), 1)
                for n, (tag, label, amount) in enumerate(tags)]
        for tag, _, value in tags:
            f.add(f.year, tag, value, YEAR)
        first, proof = review.sale(rows)
        line = f.line(f.year, first[1], 110, "4", first[3], layout=proof)
        index = {line.accession: {"4": line}}
        data = f.rows(periods=["FY"], index=index)
        self.assertEqual(data[0]["value"], "110")
        f.verify(data, index)
        self.assertIsNone(review.sale([*rows[:-1], (2, *rows[-1][1:])]))
        f.add(f.year, "NoninterestIncome", 6, YEAR)
        self.assertIsNone(f.rows(periods=["FY"], index=index)[0]["value"])
        with self.assertRaises(ValueError):
            f.verify(data, index)

    def test_amended_residual_checks_totals_but_keeps_unrelated_components_separate(self):
        f = self.f
        f.add(f.three, "Revenues", 75, YEAR)
        f.add(f.year, "Revenues", 100, YEAR)
        updated = f.report(2024, "FY", f.year["end"], "2025-03-02", "10-K/A")
        f.add(updated, "Revenues", 100, YEAR)
        f.add(f.year, "SalesRevenueGoodsNet", 10, "2024-10-01")
        data = f.rows(periods=["Q4"])
        self.assertEqual(data[0]["value"], "25")
        f.verify(data)
        f.add(f.year, "Revenues", 30, "2024-10-01")
        with self.assertRaises(ValueError):
            f.verify(data)

    def test_declared_children_are_indivisible_and_must_come_from_the_right_quarter(self):
        f = self.f
        line = self.sale(f.year)
        rows = [(4, line.tag, "us-gaap/2024", "Sales", "0", Decimal(100), 1),
                (7, "CostsAndExpenses", "us-gaap/2024", "Costs", "0", Decimal(70), 1),
                (8, "OperatingIncomeLoss", "us-gaap/2024", "Operating profit", "0", Decimal(30), 1)]
        review = Review({}, HEADINGS, TAGS, RESULTS, True)
        header = HEADER + b"\r\n"
        def child(tag, number, weight):
            return (f"{line.accession}\t2\t{number}\t{weight}\tOperatingIncomeLoss\tus-gaap/2024\t"
                    f"{tag}\tus-gaap/2024\n").encode()
        body = header + child(line.tag, 1, 1) + child("CostsAndExpenses", 2, -1)
        name = "2025_02_notes.zip"
        links, sha = read_links(BytesIO(body), name)
        group = links[line.accession]
        declared = group["OperatingIncomeLoss"]
        self.assertFalse(validate_link(declared, "OperatingIncomeLoss", declared["weights"], "2025-03-01"))
        self.assertFalse(validate_link(declared, "OperatingIncomeLoss", {line.tag: 1}, line.filed))
        _, proof = review.linked_sale(rows, group, line.filed)
        self.assertEqual(sales_controls(line._replace(layout=proof))["HomeBuildingRevenue"], 100)
        check_link(declared, line, {name: sha})
        with self.assertRaises(ValueError):
            check_link(declared, line, {name: "0" * 64})
        self.assertIsNone(review.linked_sale(rows[:2], group, line.filed))
        for extra in (child("InterestExpense", 3, 1), child("CostsAndExpenses", 3, -1)):
            self.assertFalse(read_links(BytesIO(body + extra), name)[0])
        links, _ = read_links(BytesIO(body + child("OperatingExpenses", 3, -1)), name)
        self.assertIsNone(review.linked_sale(rows, links[line.accession], line.filed))
        self.assertIsNotNone(review.sale(rows))
        self.assertIsNone(review.sale([*rows, (9, "InterestIncomeExpenseNet", "us-gaap/2024", "", "0", 3, 1)]))
        self.assertIsNone(review.sale([*rows, (9, "OtherSales", "other", "Total revenue", "0", 3, 1)]))

    def signed_expenses(self, *, interest=False):
        from statement_evidence import Line
        f = self.f
        tag, total = "ContractsRevenue", "OperatingExpenses"
        caption = "Contract revenue"
        basis = f.line(f.year, tag, 100, label=caption)
        acc, version, name = basis.accession, "us-gaap/2024", "2025_02_notes.zip"
        review = Review({acc: tuple(basis[:7])}, HEADINGS, TAGS, RESULTS, True)
        values = {tag: 100, "ResearchAndDevelopmentExpense": 49, "GeneralAndAdministrativeExpense": 11,
                  total: 60, "OperatingIncomeLoss": 40}
        if interest:
            values["InterestIncomeExpenseNet"] = -3
        values["NetIncomeLoss"] = 24
        for n, (k, v) in enumerate(values.items(), 4):
            f.add(f.year, k, v, YEAR)
            review.present(acc, "2", str(n), "IS", k, version, caption if k == tag else k, "0")
            review.number(acc, k, version, basis.period, "4", "USD", "", "", str(v))

        def link(parent, child, number, weight=1):
            return (f"{acc}\t2\t{number}\t{weight}\t{parent}\t{version}\t{child}\t{version}\n").encode()
        src = (HEADER + b"\n" + link("OperatingIncomeLoss", tag, 1) + link("OperatingIncomeLoss", total, 2, -1)
               + link(total, "ResearchAndDevelopmentExpense", 3) + link(total, "GeneralAndAdministrativeExpense", 4))
        links, digest = read_links(BytesIO(src), name)

        def select(links):
            return [s for s in review.lines(Line, basis.archive, {}, links) if s.quarters == "4"]
        line, = select(links)
        self.assertEqual(sales_controls(line), values)
        self.assertEqual(select({acc: {"OperatingIncomeLoss": links[acc]["OperatingIncomeLoss"]}}), [])
        for extra in (link(total, "UnreportedItem", 5), link(total, "OtherExpense", 5, -1),
                      link(total, "ResearchAndDevelopmentExpense", 5)):
            new, _ = read_links(BytesIO(src + extra), name)
            self.assertEqual(select(new), [])
        index = {acc: {"4": line}}
        actual = f.rows(periods=["FY"], index=index)
        self.assertEqual(actual[0]["value"], "100")
        self.assertTrue(sales(actual[0], index, {name: digest}, Counter()))
        f.verify(actual, index)
        from source_facts import sales_inputs
        self.assertEqual({k: Decimal(v) for k, v in sales_inputs(line.layout)}, values)
        return line, review, select, links, actual

    def test_custom_cost_supports_only_a_standard_total_with_an_independent_xml_match(self):
        from source_facts import sales_inputs
        from statement_evidence import Line, exclusive_controls
        f = self.f
        tag, total, own = "AdvertisingRevenue", "CostsAndExpenses", "ChannelCosts"
        basis = f.line(f.year, tag, 100, label="Ad income")
        acc, version, name = basis.accession, "us-gaap/2024", "2025_02_notes.zip"
        review = Review({acc: tuple(basis[:7])}, HEADINGS, TAGS, RESULTS, True)
        values = {tag: 100, own: 49, "GeneralAndAdministrativeExpense": 11, total: 60,
                  "OperatingIncomeLoss": 40, "NetIncomeLoss": 24}
        for n, (k, v) in enumerate(values.items(), 4):
            if k != own:
                f.add(f.year, k, v, YEAR)
            tx = acc if k == own else version
            review.present(acc, "2", str(n), "IS", k, tx, basis.label if k == tag else k, "0")
            review.number(acc, k, tx, basis.period, "4", "USD", "", "", str(v))

        def link(parent, child, number, weight=1):
            tx = acc if child == own else version
            return (f"{acc}\t2\t{number}\t{weight}\t{parent}\t{version}\t{child}\t{tx}\n").encode()
        src = (HEADER + b"\n" + link("OperatingIncomeLoss", tag, 1) + link("OperatingIncomeLoss", total, 2, -1)
               + link(total, own, 3) + link(total, "GeneralAndAdministrativeExpense", 4))

        def proposals(body):
            links, digest = read_links(BytesIO(body), name)
            return [s for s in review.lines(Line, basis.archive, {}, links) if s.quarters == "4"], digest

        (line,), digest = proposals(src)
        self.assertIsNone(sales_controls(line))
        self.assertFalse(proposals(src.replace(b"\tChannelCosts\t" + acc.encode(), b"\tChannelCosts\tother"))[0])
        self.assertFalse(proposals(src.replace(b"\t2\t3\t", b"\t8\t3\t"))[0])
        self.assertFalse(proposals(src + link(total, "Other", 7))[0])
        xml = self.standalone(values, duration=True).replace(
            "<xbrl ", '<xbrl xmlns:a="https://issuer.example/20241231" ').replace("g:ChannelCosts", "a:ChannelCosts")

        def attempt(body):
            idx = {acc: {"4": line}}
            def replay(index):
                return f.rows(periods=["FY"], index=index)
            before = replay(idx)
            self.assertIsNone(before[0]["value"])
            actual, changed = sales_focus.reconcile(before, f.facts, f.reports, idx, self.document_reader(body),
                                                    replay, Counter())
            return actual, changed, idx

        rows, changed, index = attempt(xml)
        self.assertEqual(changed, {acc})
        self.assertEqual(rows[0]["value"], "100")
        self.assertTrue(sales(rows[0], index, {name: digest}, Counter()))
        self.assertEqual(f.verify(rows, index)["sole_source_inputs"], 1)
        checked = index[acc]["4"]
        required = {k: Decimal(v) for k, v in values.items() if k != own}
        self.assertEqual(sales_controls(checked), required)
        self.assertEqual({k: Decimal(v) for k, v in sales_inputs(checked.layout)}, required)
        self.assertFalse(exclusive_controls(checked, "2024-01-02", f.year["end"], f.raw))
        for old, new in ((">49<", ">48<"), ("a:ChannelCosts", "g:ChannelCosts"),
                         ("issuer.example", "fasb.org"), ('id="r"', 'id="s"'), ("iso:USD", "iso:CAD"),
                         (">40<", ">39<"), (">2024<", ">2023<"), (">24<", ">25<")):
            with self.subTest(old=old, new=new):
                self.assertFalse(attempt(xml.replace(old, new))[1])
        for k, new in (("namespace", "https://fasb.org/us-gaap/2024"), ("value", "52"), ("context", "s")):
            layout = json.loads(checked.layout)
            layout["cost_instance"]["extension_inputs"][own][k] = new
            self.assertIsNone(sales_controls(checked._replace(layout=compact(layout))))
        f.add(f.year, "SalesRevenueGoodsNet", 25, YEAR)
        self.assertFalse(attempt(xml)[1])
        with self.assertRaises(ValueError):
            f.verify(rows, index)

    def test_nested_expenses_require_exact_secondary_calculation_and_no_omitted_detail(self):
        line, review, select, links, actual = self.signed_expenses()
        for prop, key, change in (("rows", "GeneralAndAdministrativeExpense", 4),
                                  ("values", "ResearchAndDevelopmentExpense", "42"),
                                  ("calculation", "sha256", "0" * 64)):
            proof = json.loads(line.layout)
            proof["expense_detail"][prop][key] = change
            self.assertFalse(sales_controls(line._replace(layout=compact(proof))))
        review.present(line.accession, "2", "5", "IS", "UnverifiedCost", "custom", "Extra", "0")
        self.assertEqual(select(links), [])
        self.f.add(self.f.year, "ResearchAndDevelopmentExpense", 50, YEAR)
        index = {line.accession: {"4": line}}
        self.assertIsNone(self.f.rows(periods=["FY"], index=index)[0]["value"])
        with self.assertRaises(ValueError):
            self.f.verify(actual, index)

    def test_signed_operating_income_keeps_interest_outside_the_sales_total(self):
        line, review, select, links, actual = self.signed_expenses(interest=True)
        proof = json.loads(line.layout)
        proof["nonoperating"]["InterestIncomeExpenseNet"]["row"] = 6
        self.assertFalse(sales_controls(line._replace(layout=compact(proof))))
        review.present(line.accession, "2", "14", "IS", "InterestIncomeExpenseNet", "us-gaap/2024", "", "0")
        self.assertEqual(select(links), [])
        self.f.add(self.f.year, "NoninterestIncome", 15, YEAR)
        index = {line.accession: {"4": line}}
        self.assertIsNone(self.f.rows(periods=["FY"], index=index)[0]["value"])
        with self.assertRaises(ValueError):
            self.f.verify(actual, index)

    def test_sector_caption_needs_one_complete_signed_calculation_and_bottom_line(self):
        from statement_evidence import Line
        f = self.f
        tag = "SalesRevenueServicesNet"
        caption = "Net service revenues"
        basis = f.line(f.year, tag, 100, label=caption)
        acc = basis.accession
        name = "2025_02_notes.zip"
        review = Review({acc: tuple(basis[:7])}, HEADINGS, TAGS, RESULTS, True)
        statements = ((tag, 100), ("CostOfServices", 60), ("GrossProfit", 40), ("NetIncomeLoss", 27))
        for row, (key, value) in enumerate(statements, 4):
            f.add(f.year, key, value, YEAR)
            review.present(acc, "2", str(row), "IS", key, "us-gaap/2024", caption if key == tag else key, "0")
            review.number(acc, key, "us-gaap/2024", basis.period, "4", "USD", "", "", str(value))
        def child(key, weight):
            return (f"{acc}\t2\t{1 if weight == 1 else 2}\t{weight}\tGrossProfit\tus-gaap/2024\t"
                    f"{key}\tus-gaap/2024\n").encode()
        links, digest = read_links(BytesIO(HEADER + b"\n" + child(tag, 1) + child("CostOfServices", -1)), name)
        def choose(relations):
            return [line for line in review.lines(Line, basis.archive, {}, relations) if line.quarters == "4"]
        self.assertEqual(choose({}), [])
        line, = choose(links)
        expected = dict(statements)
        self.assertEqual(sales_controls(line), expected)
        self.assertFalse(sales_controls(line._replace(label="Sales")))
        index = {acc: {"4": line}}
        actual = f.rows(periods=["FY"], index=index)
        self.assertEqual(actual[0]["value"], "100")
        self.assertEqual(actual[0]["statement_caption"], caption)
        self.assertTrue(sales(actual[0], index, {name: digest}, Counter()))
        self.assertEqual(f.verify(actual, index)["sole_source_inputs"], 1)
        self.assertEqual({q["tag"] for q in document_inputs(actual)[acc, "USD"]}, expected.keys())
        review.present(acc, "2", "1", "IS", "Revenues", "us-gaap/2024", "Other", "0")
        self.assertEqual(choose(links), [])
        f.add(f.year, "CostOfServices", 60, YEAR, unit="CAD")
        self.assertIsNone(f.rows(periods=["FY"], index=index)[0]["value"])
        del f.raw["CostOfServices"]["units"]["CAD"]
        f.add(f.year, "SalesRevenueGoodsNet", 25, YEAR)
        self.assertIsNone(f.rows(periods=["FY"], index=index)[0]["value"])
        f.add(f.year, "Revenues", 125, YEAR)
        self.assertEqual(f.rows(periods=["FY"], index=index)[0]["value"], "125")

    def test_row_after_detail_requires_every_component_in_order(self):
        f = self.f
        review = Review({}, HEADINGS, TAGS, RESULTS, True)
        rows = [(n, tag, "us-gaap/2024", label, "0", Decimal(value), 1)
                for n, tag, label, value in ((2, "LicenseRevenue", "Licenses", 60),
                        (3, "OtherRevenue", "Other", 50), (4, "ContractsRevenue", "Total sales", 110),
                        (5, "CostOfRevenue", "Costs", 80), (6, "GrossProfit", "Gross margin", 30),
                        (7, "OperatingIncomeLoss", "Operating profit", 21))]
        first, proof = review.sale(rows)
        line = f.line(f.year, first[1], 110, "4", first[3], layout=proof)
        self.assertEqual(sales_controls(line)["LicenseRevenue"], 60)
        self.assertFalse(sales_controls(line._replace(label="Licenses")))
        for tag in ("Revenues", "NoninterestIncome", "OtherRevenue"):
            self.assertIsNone(review.sale([(2, tag, *rows[0][2:]), *rows[1:]]))
        self.assertIsNone(review.sale([(2, *rows[0][1:5], Decimal(61), 1), *rows[1:]]))
        self.assertIsNone(review.sale(rows[1:]))

    def test_unclassified_earnings_statement_must_be_unique_and_linked(self):
        review = Review({}, HEADINGS, TAGS, RESULTS, True)
        labels = ["SalesRevenueGoodsNet", "CostOfGoodsSold", "GrossProfit", "OperatingIncomeLoss", "NetIncomeLoss"]
        rows = [(4+n, tag, "us-gaap/2024", "Sales" if not n else tag, "0") for n, tag in enumerate(labels)]
        review.unidentified("a", {"1": rows, "2": rows})
        review.unidentified("b", {"1": rows[:-1]})
        review.present("c", "1", 3, "IS", "Revenues", "us-gaap/2024", "Sales", "0")
        review.unidentified("c", {"2": rows})
        review.unidentified("d", {"1": rows})
        self.assertEqual(review.unclassified, {"d"})
        amounts = [110, 80, 30, 25, 19]
        items = [(*r, Decimal(n), 1) for r, n in zip(rows, amounts)]
        self.assertIsNone(review.linked_sale(items, {}, self.f.year["filed"]))
        line = self.f.line(self.f.year, labels[0], 110)
        def child(number, weight):
            return (f"{line.accession}\t2\t{number}\t{weight}\tGrossProfit\tus-gaap/2024\t"
                    f"{labels[number - 1]}\tus-gaap/2024\n").encode()
        links, _ = read_links(BytesIO(HEADER + b"\n" + child(1, 1) + child(2, -1)), "2025_02_notes.zip")
        _, linked = review.linked_sale(items, links[line.accession], line.filed)
        extra = {r[1]: dict(value=str(r[5]), row=r[0]) for r in items[-2:]}
        proof = json.loads(linked) | {"unclassified": extra}
        self.assertEqual(sales_controls(line._replace(layout=compact(proof)))["NetIncomeLoss"], 19)
        extra["NetIncomeLoss"]["row"] = 6
        self.assertIsNone(sales_controls(line._replace(layout=compact(proof))))

    def test_capitalization_before_or_after_liabilities(self):
        for order in (("C", "N", "D", "E", "K"), ("C", "E", "D", "K", "N"), ("E", "D", "K", "C", "N")):
            self.f.setUp()
            parts = dict(C=("LiabilitiesCurrent", 150), N=("LiabilitiesNoncurrent", 100),
                         D=("LongTermDebt", 150), E=("StockholdersEquity", 100),
                         K=("CapitalizationLongtermDebtAndEquity", 250))
            index = self.f.make_balance({"Assets": 500, **dict(parts[k] for k in order), TOTAL: 500})
            rows = self.f.rows(["liabilities"], ["FY"], index)
            self.assertEqual(rows[0]["value"], "400")
            self.f.verify(rows, index)
            self.f.raw[parts["K"][0]]["units"]["USD"][0]["val"] = 248
            self.assertIsNone(self.f.rows(["liabilities"], ["FY"], index)[0]["value"])

    def test_noncurrent_inputs_require_the_actual_taxonomy_and_full_issuer_equation(self):
        from balance_evidence import NONCURRENT_EDITIONS, supported_liability_lines

        f = self.f
        extra = "AccruedInsuranceNoncurrent"
        self.assertIn(extra, NONCURRENT_EDITIONS)
        self.assertFalse(supported_liability_lines([extra], {"taxonomy": "us-gaap/2013"}))
        self.assertFalse(supported_liability_lines([extra], {"taxonomy": "issuer/2024"}))
        self.assertFalse(supported_liability_lines([extra], None))
        self.assertFalse(supported_liability_lines(["OtherNoncurrentExample"], {"taxonomy": "us-gaap/2024"}))
        self.assertTrue(supported_liability_lines([extra], {"taxonomy": "us-gaap/2024"}))
        self.assertTrue(supported_liability_lines(["CustomerLoyaltyProgramLiabilityNoncurrent"],
                                                   {"taxonomy": "us-gaap/2015"}))
        self.assertFalse(supported_liability_lines(["CustomerLoyaltyProgramLiabilityNoncurrent"],
                                                    {"taxonomy": "us-gaap/2026"}))
        amounts = {"Assets": 500, "LiabilitiesCurrent": 210, extra: 50, "StockholdersEquity": 240, TOTAL: 500}
        rows = [(str(n), k, "us-gaap/2024", k) for n, k in enumerate(amounts, 1)]
        self.assertIsNone(layout(rows))
        children = list(amounts)[1:-1]
        arcs = b"".join(f"a\t1\t{j}\t1\t{TOTAL}\tus-gaap/2024\t{k}\tus-gaap/2024\n".encode()
                        for j, k in enumerate(children, 1))
        links, _ = read_links(BytesIO(HEADER + b"\n" + arcs), "2025q1_notes.zip")
        link = links["a"][TOTAL]
        self.assertIsNone(linked_layout(rows, None, f.year["filed"]))
        self.assertIsNone(linked_layout(rows, link, f.year["filed"], ("2", "existing", "{}")))
        self.assertIsNone(linked_layout(rows[:2] + rows[3:], link, f.year["filed"]))
        number, label, plan = linked_layout(rows, link, f.year["filed"])
        for tag in children:
            f.add(f.year, tag, amounts[tag])
        f.add(f.year, TOTAL, 500)
        line = f.line(f.year, "LiabilitiesCurrent", None, "0", label, line=number, layout=plan)
        index = {line.accession: {"0": line}}
        result = f.rows(["liabilities"], ["FY", "Q4"], index)
        self.assertEqual([item["value"] for item in result], ["260", "260"])
        self.assertEqual(f.verify(result, index)["balance_links"], 2)
        f.raw[extra]["units"]["USD"][0]["val"] = 51
        self.assertIsNone(f.rows(["liabilities"], ["FY"], index)[0]["value"])

    def test_incomplete_calculation_cannot_hide_a_presented_lease(self):
        tags = ("Assets", "LiabilitiesCurrent", "LongTermDebtNoncurrent",
                "OperatingLeaseLiabilityNoncurrent", "StockholdersEquity", TOTAL)
        rows = [(str(n), key, "us-gaap/2024", key) for n, key in enumerate(tags, 1)]
        base = layout(rows)
        self.assertIsNotNone(base)
        def declared(children):
            arcs = b"".join(f"acc\t1\t{n}\t1\t{TOTAL}\tus-gaap/2024\t{key}\tus-gaap/2024\n".encode()
                            for n, key in enumerate(children, 1))
            links, _ = read_links(BytesIO(HEADER + b"\n" + arcs), "2024q2_notes.zip")
            return linked_layout(rows, links["acc"][TOTAL], "2024-05-20", base)
        self.assertIsNone(declared((tags[1], tags[2], tags[4])))
        self.assertIsNotNone(declared(tags[1:-1]))

    def test_explicit_zero_temporary_equity_is_evidence_but_not_a_liability(self):
        f = self.f
        index = f.make_balance({"Assets": 500, "LiabilitiesCurrent": 180, "LongTermDebt": 360,
                                "SelfInsuranceReserveNoncurrent": 10, "StockholdersEquity": -50, TOTAL: 500})
        tag = "TemporaryEquityCarryingAmountAttributableToParent"
        control = f.add(f.year, tag, 0)
        rows = f.rows(["liabilities"], ["FY"], index)
        self.assertEqual(rows[0]["value"], "550")
        self.assertEqual(json.loads(rows[0]["balance_corroboration"]), {tag: "0"})
        self.assertNotIn(tag, json.loads(rows[0]["balance_inputs"]))
        self.assertEqual(f.verify(rows, index)["balance_corroborations"], 1)
        with self.assertRaises(ValueError):
            f.verify([rows[0] | {"balance_corroboration": compact({tag: "1"})}], index)
        control["val"] = 1
        self.assertIsNone(f.rows(["liabilities"], ["FY"], index)[0]["value"])
        f.add(f.year, tag, 0)
        self.assertIsNone(f.rows(["liabilities"], ["FY"], index)[0]["value"])

    def test_temporary_total_checks_outside_equity_only_once(self):
        f = self.f
        index = f.make_balance({"Assets": 500, "StockholdersEquity": 100, REDEEMABLE: 10,
                                "LongTermDebtNoncurrent": 140, "CapitalizationLongtermDebtAndEquity": 250,
                                "LiabilitiesCurrent": 150, "LiabilitiesNoncurrent": 100, TOTAL: 500})
        total = f.add(f.year, sorted(TEMPORARY_TOTALS)[0], 10)
        rows = f.rows(["liabilities"], ["FY"], index)
        self.assertEqual(rows[0]["value"], "390")
        f.verify(rows, index)
        total["val"] = 11
        self.assertIsNone(f.rows(["liabilities"], ["FY"], index)[0]["value"])

    def test_supplemental_equity_is_a_control_only_for_a_matching_consolidated_total(self):
        f = self.f
        index = f.make_balance({"Assets": 500, "LiabilitiesCurrent": 180, "LongTermDebt": 160,
                                "SelfInsuranceReserveNoncurrent": 10, "StockholdersEquity": 150, TOTAL: 500})
        check = f.add(f.year, EQUITY, 150)
        rows = f.rows(["liabilities"], ["FY"], index)
        self.assertEqual(rows[0]["value"], "350")
        self.assertEqual(json.loads(rows[0]["balance_corroboration"]), {EQUITY: "150"})
        self.assertEqual(f.verify(rows, index)["balance_corroborations"], 1)
        with self.assertRaises(ValueError):
            f.verify([rows[0] | {"balance_corroboration": compact({EQUITY: "149"})}], index)
        check["val"] = 149
        self.assertIsNone(f.rows(["liabilities"], ["FY"], index)[0]["value"])
        check["val"] = 150
        f.add(f.year, "MinorityInterest", 1)
        self.assertIsNone(f.rows(["liabilities"], ["FY"], index)[0]["value"])

    def test_ex_debt_subtotal_confirms_every_detail_exactly_once(self):
        f = self.f
        index = f.make_balance({"Assets": 500, "LiabilitiesCurrent": 180, "LongTermDebt": 160,
                                "SelfInsuranceReserveNoncurrent": 7, "OtherLiabilitiesNoncurrent": 3,
                                EX_DEBT: 10, "StockholdersEquity": 150, TOTAL: 500})
        rows = f.rows(["liabilities"], ["FY"], index)
        self.assertEqual(rows[0]["value"], "350")
        self.assertEqual(json.loads(rows[0]["balance_corroboration"]), {EX_DEBT: "10"})
        self.assertNotIn(EX_DEBT, json.loads(rows[0]["balance_inputs"]))
        self.assertEqual(f.verify(rows, index)["balance_corroborations"], 1)
        for check in (None, compact({EX_DEBT: "11"}), compact({"LongTermDebt": "160"})):
            with self.assertRaises(ValueError):
                f.verify([rows[0] | {"balance_corroboration": check}], index)
        for incorrect in (9, 11, -1):
            f.raw[EX_DEBT]["units"]["USD"][0]["val"] = incorrect
            self.assertIsNone(f.rows(["liabilities"], ["FY"], index)[0]["value"])
        f.raw[EX_DEBT]["units"]["USD"][0]["val"] = 0
        explicit_zero = f.rows(["liabilities"], ["FY"], index)[0]
        self.assertEqual(json.loads(explicit_zero["balance_inputs"])[EX_DEBT], "0")
        self.assertEqual(explicit_zero["value"], "350")

    def test_non_debt_summary_needs_the_entire_detail_and_both_balance_totals(self):
        f = self.f
        control = "DeferredCreditsAndOtherLiabilitiesNoncurrent"
        index = f.make_balance({"Assets": 500, "LiabilitiesCurrent": 180, "LongTermDebt": 160,
                                "RegulatoryLiabilityNoncurrent": 7, "OtherLiabilitiesNoncurrent": 3,
                                control: 10, "StockholdersEquity": 150, TOTAL: 500})
        rows = f.rows(["liabilities"], ["FY"], index)
        self.assertEqual(rows[0]["value"], "350")
        self.assertEqual(json.loads(rows[0]["balance_corroboration"]), {control: "10"})
        self.assertNotIn(control, json.loads(rows[0]["balance_inputs"]))
        self.assertEqual(f.verify(rows, index)["balance_corroborations"], 1)
        with self.assertRaises(ValueError):
            f.verify([rows[0] | {"balance_corroboration": compact({control: "9"})}], index)
        f.raw[control]["units"]["USD"][0]["val"] = 11
        self.assertIsNone(f.rows(["liabilities"], ["FY"], index)[0]["value"])
        f.raw[control]["units"]["USD"][0]["val"] = 10
        annual, = [fact for fact in f.raw["Assets"]["units"]["USD"] if fact["accn"] == f.year["accn"]]
        annual["val"] = 510
        self.assertIsNone(f.rows(["liabilities"], ["FY"], index)[0]["value"])
        f.raw[TOTAL]["units"]["USD"][0]["val"] = 510
        separate = f.rows(["liabilities"], ["FY"], index)
        self.assertEqual(separate[0]["value"], "360")
        self.assertIsNone(separate[0]["balance_corroboration"])
        f.verify(separate, index)

    def test_matching_a_single_non_debt_amount_does_not_prove_a_generic_subtotal(self):
        f = self.f
        index = f.make_balance({"Assets": 500, "LiabilitiesCurrent": 180, "LongTermDebt": 160,
                                "RegulatoryLiabilityNoncurrent": 10, "OtherLiabilitiesNoncurrent": 10,
                                "StockholdersEquity": 150, TOTAL: 500})
        self.assertIsNone(f.rows(["liabilities"], ["FY"], index)[0]["value"])

    def test_ex_debt_line_may_be_separate_when_the_whole_face_ties(self):
        f = self.f
        index = f.make_balance({"Assets": 500, "LiabilitiesCurrent": 180, "LongTermDebt": 160,
                                "SelfInsuranceReserveNoncurrent": 7, EX_DEBT: 3,
                                "StockholdersEquity": 150, TOTAL: 500})
        rows = f.rows(["liabilities"], ["FY"], index)
        self.assertEqual(rows[0]["value"], "350")
        self.assertIsNone(rows[0]["balance_corroboration"])
        self.assertIn(EX_DEBT, json.loads(rows[0]["balance_inputs"]))
        f.verify(rows, index)

    def test_later_disclosure_keeps_the_original_missing_and_rejects_conflict(self):
        f = self.f
        later = f.report(2025, "FY", "2025-12-31", "2026-02-01")
        f.add(later, "Liabilities", 0, end=f.year["end"])
        cutoff = "2026-03-01"
        def lookup():
            rows = f.rows(["liabilities"], ["FY"], cutoff=cutoff)
            f.verify(rows, day=cutoff)
            return rows[0]
        result = lookup()
        self.assertEqual((result["value"], result["status"], result["posterior_value"]), (None, "cuenta_ausente", "0"))
        self.assertTrue(disclosure(result))
        self.assertFalse(disclosure(result | {"value": "0"}))
        self.assertFalse(disclosure(result | {"posterior_unit": "GBP"}))
        f.add(later, "Liabilities", 3, end=f.year["end"])
        self.assertIsNone(lookup()["posterior_value"])
        with self.assertRaises(ValueError):
            f.verify([result], day=cutoff)

    def xml_pair(self, period="Q4", *, first=False, amount=480, prior=350, edited=False,
                 control=False, explicit=None, wrong_unit=False):
        f = self.f
        p, y = {"Q2": (f.one, f.two), "Q3": (f.two, f.three), "Q4": (f.three, f.year)}[period]
        a, b, count, before = {"Q2": ("H1", "Q1", "2", "1"), "Q3": ("9M", "H1", "3", "2"),
                               "Q4": ("FY", "9M", "4", "3")}[period]
        concept = "OperatingIncomeLoss"
        if edited:
            f.add(y, concept, amount, YEAR)
            y = f.report(2024, "FY", y["end"], "2025-03-01", "10-K/A")
        if first:
            f.add(y, concept, amount, YEAR)
        else:
            f.add(p, concept, prior, YEAR)
        if explicit is not None:
            f.add(y, concept, explicit, {"Q2": "2024-04-01", "Q3": "2024-07-01", "Q4": "2024-10-01"}[period])
        if wrong_unit:
            f.add(y, concept, amount, YEAR, unit="CAD")
        face = f.line(p if first else y, "", None, LEADS,
                      layout=compact([[before if first else count, concept, str(prior if first else amount), "1", 8]]))
        index = {face.accession: {LEADS: face}}
        rows = f.rows(["operating_income"], [a, b, period], index)
        if control:
            rows[-1]["control_report_date"] = "2024-12-10"

        def reader(code, acc, targets):
            return [dict(**x, value=x["amount"], context="ctx", sha256="a"*64, files={"issuer.xml": "b"*64})
                    for x in targets]
        recover_originals(CIK, rows, f.facts, f.reports, CUTOFF, index, read=reader)
        return rows, index

    def test_xml_and_company_facts_enter_the_same_quarter_rules_in_either_order(self):
        for p in ("Q2", "Q3", "Q4"):
            for first in (False, True):
                with self.subTest(p=p, first=first):
                    self.setUp()
                    rows, index = self.xml_pair(p, first=first)
                    self.assertEqual(rows[-1]["value"], "130")
                    self.assertIn("ctx", rows[-1]["value_evidence"])
                    self.assertEqual(self.f.verify(rows, index)["xml_accumulations"], 1)
                    sources = {(s["cik"], s["fiscal_year"], s["period"], s["account"]): s
                               for s in rows if s.get("original_proof")}
                    self.assertEqual(audit_xml_pair(rows[-1], sources), 1)
                    with self.assertRaises(ValueError):
                        audit_xml_pair(rows[-1], {})
                    source_key = next(iter(sources))
                    for key, changed in (("unit", "CAD"), ("accession", "other"), ("value", "18"),
                                         ("context_ref", "other"), ("start", "2024-01-02")):
                        with self.assertRaises(ValueError):
                            audit_xml_pair(rows[-1], {source_key: sources[source_key] | {key: changed}})
                    for field, bad in (("ytd_value", "240"), ("value_evidence", None), ("cumulative_value", "489")):
                        with self.assertRaises(ValueError):
                            self.f.verify([*rows[:-1], rows[-1] | {field: bad}], index)
                    with self.assertRaises(ValueError):
                        self.f.verify(rows[-1:], index)

    def test_xml_changes_never_override_a_quarter_a_unit_or_a_control_event(self):
        for params in (dict(explicit=131), dict(wrong_unit=True), dict(control=True)):
            with self.subTest(params=params):
                self.setUp()
                rows, index = self.xml_pair(**params)
                self.assertEqual(rows[-1]["value"], "131" if "explicit" in params else None)
                self.assertEqual(self.f.verify(rows, index)["xml_accumulations"], 0)

    def test_xml_amendment_still_needs_the_chain_and_original_numbers(self):
        rows, index = self.xml_pair(edited=True)
        self.assertEqual(rows[-1]["value"], "130")
        self.assertEqual(self.f.verify(rows, index)["amended_residuals"], 1)
        self.f.raw["OperatingIncomeLoss"]["units"]["USD"][0]["val"] = 479
        with self.assertRaises(ValueError):
            self.f.verify(rows, index)
        rows = self.f.rows(["operating_income"], ["FY", "9M", "Q4"], index)
        recover_originals(CIK, rows, self.f.facts, self.f.reports, CUTOFF, index)
        self.assertIsNone(rows[-1]["value"])

    def test_original_only_after_both_face_and_exact_xbrl_confirm(self):
        f = self.f
        line = f.line(f.year, "", None, LEADS, layout=compact([["0", "Liabilities", "310", "1", 8]]))
        index = {line.accession: {LEADS: line}}
        def lookup():
            return f.rows(["liabilities"], ["FY"], index)
        def reader(code, acc, targets):
            return [dict(**target, value="310", context="ctx", sha256="a" * 64, files={"issuer.xml": "b" * 64})
                    for target in targets]
        rows = lookup()
        self.assertEqual(recover_originals(CIK, rows, f.facts, f.reports, CUTOFF, index, read=reader), {line.accession})
        self.assertEqual(f.verify(rows, index)["original_facts"], 1)
        self.assertIn(ORIGINAL, index[line.accession])
        copied = lookup()
        recover_originals(CIK, copied, f.facts, f.reports, CUTOFF, index)
        self.assertEqual(copied[0]["value"], "310")
        with self.assertRaises(ValueError):
            f.verify([copied[0] | {"value": "311"}], index)
        f.add(f.year, "Liabilities", 310, unit="EUR")
        rows = lookup()
        recover_originals(CIK, rows, f.facts, f.reports, CUTOFF, index)
        self.assertIsNone(rows[0]["value"])

    def test_multiple_revenue_facts_require_a_reported_reconciled_total_in_one_context(self):
        f = self.f
        offers = [["4", "SalesRevenueNet", "93", "2", 4], ["4", "Revenues", "100", "2", 7],
                  ["4", "OperatingIncomeLoss", "-7", "2", 13]]
        face = f.line(f.year, "", None, LEADS, layout=compact(offers))
        row, = f.rows(periods=["FY"])
        item = candidate(row, face, offers)
        self.assertEqual(item["tag"], "Revenues")
        self.assertIsNone(candidate(row, face, offers[:2]))
        self.assertIsNone(candidate(row, face, [*offers, offers[1]]))
        self.assertIsNone(candidate(row, face, [offers[0], ["4", "Revenues", "100", "2", 3], offers[2]]))
        template = """<xbrl xmlns="http://www.xbrl.org/2003/instance"
          xmlns:i="http://www.xbrl.org/2003/iso4217" xmlns:g="http://fasb.org/us-gaap/2024">
          <unit id="u"><measure>i:USD</measure></unit><context id="a"><entity><identifier>1</identifier></entity>
          <period><startDate>2024-01-01</startDate><endDate>2024-12-31</endDate></period></context>
          <g:SalesRevenueNet unitRef="u" contextRef="a">93</g:SalesRevenueNet>
          <g:Revenues unitRef="u" contextRef="a">100</g:Revenues>
          <g:OperatingIncomeLoss unitRef="u" contextRef="a">-7</g:OperatingIncomeLoss>
          <g:CostsAndExpenses unitRef="u" contextRef="a">107</g:CostsAndExpenses></xbrl>"""
        def original(doc):
            def payload(*args, sources, **kwargs):
                sources["original.xml"] = "b" * 64
                return doc.encode()
            with patch("filing_recovery.document", new=payload):
                return read_original(CIK, face.accession, [item], cache=None, contact=None, submissions=None, download=None)
        record, = original(template)
        self.assertTrue(corroborates(record, item))
        record["total_inputs"]["CostsAndExpenses"]["value"] = "106"
        self.assertFalse(corroborates(record, item))
        for token, replacement in ((">107<", ">106<"), (">93<", ">92<"), (">-7<", ">7<"), (">100<", ">99<"),
                                   ('contextRef="a">107', 'contextRef="b">107')):
            self.assertFalse(original(template.replace(token, replacement)))

    def test_original_document_unit_cik_taxonomy_period_nil_and_scale(self):
        template = """<xbrl xmlns="http://www.xbrl.org/2003/instance"
          xmlns:iso="http://www.xbrl.org/2003/iso4217" xmlns:g="http://xbrl.us/us-gaap/2008-03-31">
          <unit id="usd"><measure>iso:USD</measure></unit>
          <context id="e"><entity><identifier>0000000001</identifier></entity>
          <period><instant>2009-01-31</instant></period></context>
          <g:Assets contextRef="e" unitRef="usd" decimals="0">300</g:Assets></xbrl>"""
        def extract(body):
            with patch("filing_recovery.document", return_value=body.encode()):
                return read_original(CIK, "acc", [dict(tag="Assets", start=None, end="2009-01-31", amount="300")],
                                     cache=None, contact=None, submissions=None, download=None)
        self.assertEqual(extract(template)[0]["value"], "300")
        for token, replacement in (("iso:USD", "iso:CAD"), ("0000000001", "0000000002"),
                                   ("2009-01-31", "2008-12-31"), ("xbrl.us", "issuer.invalid"),
                                   ("</entity>", "<segment/></entity>"), ("300", "301")):
            self.assertFalse(extract(template.replace(token, replacement)))
        self.assertEqual(amount_of(fromstring('<v format="i:num-dot-decimal" scale="6" sign="-">1,234.5</v>')),
                         Decimal("-1234500000"))
        self.assertIsNone(amount_of(fromstring('<v xmlns:x="http://www.w3.org/2001/XMLSchema-instance" x:nil="true">0</v>')))
        self.assertIsNone(amount_of(fromstring("<v/>")))
        with self.assertRaises(ValueError):
            amount_of(fromstring('<v format="i:guess">12</v>'))

    def standalone(self, facts, *, duration=False):
        period = ("<startDate>2024-01-01</startDate><endDate>2024-12-31</endDate>" if duration
                  else "<instant>2024-12-31</instant>")
        labels = dict(DocumentFiscalYearFocus="2024", DocumentFiscalPeriodFocus="FY",
                      EntityCentralIndexKey=CIK, DocumentPeriodEndDate="2024-12-31",
                      DocumentType="10-K", AmendmentFlag="false")
        return (f'<xbrl xmlns="http://www.xbrl.org/2003/instance" xmlns:d="http://xbrl.sec.gov/dei/2024" '
                f'xmlns:g="http://fasb.org/us-gaap/2024" xmlns:iso="http://www.xbrl.org/2003/iso4217">'
                f'<unit id="usd"><measure>iso:USD</measure></unit>'
                f'<context id="r"><entity><identifier>{CIK}</identifier></entity><period>{period}</period></context>'
                + "".join(f'<d:{tag} contextRef="r">{v}</d:{tag}>' for tag, v in labels.items())
                + "".join(f'<g:{tag} unitRef="usd" contextRef="r">{v}</g:{tag}>' for tag, v in facts.items())
                + "</xbrl>")

    def document_reader(self, xml):
        def fetch(*args, sources, **kwargs):
            sources["filing.xml"] = "d" * 64
            return xml.encode()
        def read(cik, acc, items):
            with patch("filing_recovery.document", side_effect=fetch):
                return read_original(cik, acc, items, cache=None, contact=None, submissions=None, download=None)
        return read

    def liability_focus_fixture(self):
        f = self.f
        amounts = {"Assets": 500, "LiabilitiesCurrent": 220, "LongTermDebtAndCapitalLeaseObligations": 90,
                   "DeferredIncomeTaxLiabilitiesNet": 6, "OperatingLeaseLiabilityNoncurrent": 20,
                   "StockholdersEquity": 164, TOTAL: 500}
        table = f.make_balance(amounts)
        line = next(iter(table.values()))["0"]._replace(fy="2023")
        return amounts, line

    def test_balance_label_needs_cover_and_all_inputs_before_replay(self):
        import balance_focus

        f = self.f
        amounts, line = self.liability_focus_fixture()
        idx = {line.accession: {"0": line}}
        def replay(index):
            return f.rows(["assets", "liabilities"], ["FY", "Q4"], index)
        initial = replay(idx)
        self.assertIsNone(initial[1]["value"])
        checked, changed = balance_focus.reconcile(initial, f.facts, f.reports, idx,
                                                   self.document_reader(self.standalone(amounts)), replay, Counter())
        self.assertEqual(changed, {line.accession})
        self.assertEqual(checked, replay(idx))
        self.assertEqual([r["value"] for r in checked], ["500", "336", "500", "336"])
        self.assertEqual(f.verify(checked, idx)["balance_focus_inputs"], 2)
        proof = idx[line.accession]["0"]
        self.assertEqual((proof.fy, proof.focus), ("2023", ("2024", "FY")))
        self.assertTrue(balance_focus.supported(proof, checked[1]))
        self.assertFalse(balance_focus.supported(proof, dict(checked[1], value="335")))
        self.assertFalse(balance_focus.supported(proof, dict(checked[1], end="2024-12-30")))
        self.assertTrue(all(r["fiscal_year"] == 2024 for r in checked))
        f.raw["LongTermDebtAndCapitalLeaseObligations"]["units"]["USD"][0]["val"] = 91
        self.assertIsNone(replay(idx)[1]["value"])

    def test_mismatched_balance_cannot_override_identity_amount_context_or_entity(self):
        import balance_focus

        f = self.f
        amounts, line = self.liability_focus_fixture()
        doc = self.standalone(amounts)
        def replay(index):
            return f.rows(["liabilities"], ["FY", "Q4"], index)
        for text, blocked in ((doc.replace(">2024<", ">2023<"), ()),
                              (doc.replace(">FY<", ">Q1<"), ()),
                              (doc.replace(">220<", ">221<"), ()),
                              (doc.replace('contextRef="r">90', 'contextRef="other">90'), ()),
                              (doc.replace(">500<", ">501<"), ()),
                              (self.standalone({**amounts, "Liabilities": 336}), ()),
                              (self.standalone({**amounts, "MinorityInterest": 1}), ()),
                              (doc, {line.accession})):
            idx = {line.accession: {"0": line}}
            initial = replay(idx)
            result, updates = balance_focus.reconcile(initial, f.facts, f.reports, idx, self.document_reader(text),
                                                     replay, Counter(), excluded=blocked)
            self.assertEqual(result, initial)
            self.assertFalse(updates)
            self.assertEqual(idx[line.accession]["0"], line)

    def test_quarterly_dei_namespace_is_accepted_only_for_valid_releases(self):
        import balance_focus

        f = self.f
        amounts, line = self.liability_focus_fixture()
        def replay(index):
            return f.rows(["liabilities"], ["FY"], index)
        for release, expected in (("2021q4", "336"), ("2021q0", None), ("2021q5", None), ("2021q4/not-dei", None)):
            idx = {line.accession: {"0": line}}
            doc = self.standalone(amounts).replace("/dei/2024", "/dei/" + release)
            result, _ = balance_focus.reconcile(replay(idx), f.facts, f.reports, idx, self.document_reader(doc),
                                                 replay, Counter())
            self.assertEqual(result[0]["value"], expected)

    def fund_fixture(self):
        import fund_totals as ft
        from calculation_links import BASE
        from statement_evidence import Line

        f = self.f
        f.raw["Assets"]["units"]["USD"].pop()
        f.add(f.year, "NetIncomeLoss", 51, YEAR)
        amounts = dict(zip(ft.TITLES, (900, 320, 580)))
        for tag, number in amounts.items():
            f.add(f.year, tag, number)
        link = dict(parent=ft.NET, weights=ft.NET_WEIGHTS.copy(), file=BASE + "2025q1_notes.zip",
                    group="1", taxonomy="us-gaap/2024", sha256="5" * 64)
        rows = [(str(i), tag, link["taxonomy"], label.title()) for i, (tag, label) in enumerate(ft.TITLES.items(), 1)]
        line = ft.statement(Line, f.line(f.year, "", None)[:7], "2", rows, link, "2025q1")
        self.assertIsNotNone(line)
        return amounts, rows, link, line

    def test_corrected_quarter_preserves_the_fund_cover_and_both_year_ends(self):
        import fund_totals as ft
        from calculation_links import BASE

        f = self.f
        f.raw["Assets"]["units"]["USD"] = [i for i in f.raw["Assets"]["units"]["USD"] if i["fp"] != "Q1"]
        one = dict(f.one, fy=2023)
        f.add(one, "NetIncomeLoss", 28, YEAR)
        amounts = dict(zip(ft.TITLES, (900, 320, 580)))
        for tag, number in amounts.items():
            f.add(one, tag, number)
        link = dict(parent=ft.NET, weights=ft.NET_WEIGHTS.copy(), file=BASE + "2024q2_notes.zip",
                    group="1", taxonomy="us-gaap/2024", sha256="5" * 64)
        lines = [(str(i), tag, link["taxonomy"], label.title()) for i, (tag, label) in enumerate(ft.TITLES.items(), 1)]
        from statement_evidence import Line
        line = ft.statement(Line, f.line(one, "", None)[:7], "2", lines, link, "2024q2")
        idx = {line.accession: {ft.BASIS: line}}
        doc = (self.standalone(amounts).replace("2024-12-31", "2024-03-31")
               .replace(">2024<", ">2023<").replace(">10-K<", ">10-Q<").replace(">FY<", ">Q1<"))
        def load():
            return f.rows(["liabilities"], ["Q1"], idx)
        rows = load()
        self.assertEqual((rows[0]["fiscal_year"], rows[0]["reported_fy"]), (2024, "2023"))
        self.assertIsNone(rows[0]["value"])
        original = self.document_reader(doc)
        recover_originals(CIK, rows, f.facts, f.reports, CUTOFF, idx, read=original)
        self.assertEqual(rows[0]["value"], "320")
        self.assertEqual(f.verify(rows, idx)["original_facts"], 1)
        for filings in (f.reports[1:], f.reports[:-1]):
            missing = load()
            recover_originals(CIK, missing, f.facts, filings, CUTOFF, idx)
            self.assertIsNone(missing[0]["value"])
        altered = load()
        altered[0]["period_evidence"] = "sin respaldo"
        recover_originals(CIK, altered, f.facts, f.reports, CUTOFF, idx)
        self.assertIsNone(altered[0]["value"])

    def test_only_a_verified_full_statement_qualifies_as_fair_value_totals(self):
        import fund_totals as ft

        f = self.f
        amounts, _, _, line = self.fund_fixture()
        idx = {line.accession: {ft.BASIS: line}}
        def load(reader=None):
            rows = f.rows(list(ft.TAGS), ("FY", "Q4"), idx)
            self.assertTrue(all(r["value"] is None for r in rows))
            recover_originals(CIK, rows, f.facts, f.reports, CUTOFF, idx, read=reader)
            return rows
        rows = load(self.document_reader(self.standalone(amounts)))
        self.assertEqual(len(rows), 6)
        self.assertEqual(f.verify(rows, idx)["original_facts"], 6)
        self.assertEqual([r["value"] for r in rows], [r["value"] for r in load()])
        for row in rows:
            self.assertEqual(row["value"], str(amounts[ft.TAGS[row["account"]]]))
            self.assertEqual(row["tag"], ft.TAGS[row["account"]])
            self.assertEqual(row["value_evidence"], ft.EVIDENCE)
        for modified in (line._replace(cik="0000000002"), line._replace(period="20240930"),
                         line._replace(form="10-Q"), line._replace(fp="Q3")):
            idx[line.accession][ft.BASIS] = modified
            with self.assertRaises(ValueError):
                f.verify(rows, idx)
        idx[line.accession][ft.BASIS] = line
        f.raw[ft.NET]["units"]["USD"][0]["val"] = 581
        with self.assertRaises(ValueError):
            f.verify(rows, idx)

    def test_a_note_a_partial_sheet_or_mixed_context_never_fill_balance_totals(self):
        import fund_totals as ft

        f = self.f
        amounts, rows, link, line = self.fund_fixture()
        for changed in (rows[:2], rows + [rows[0]], rows + [("4", "Assets", link["taxonomy"], "Total assets")],
                        [(*rows[0][:3], "Assets measured at fair value")] + rows[1:],
                        [("4", *rows[0][1:])] + rows[1:]):
            self.assertIsNone(ft.presentation(changed, link, line.filed))
        for malformed in (link | {"weights": dict.fromkeys(link["weights"], 1)},
                          link | {"weights": {**link["weights"], "Other": -1}},
                          link | {"taxonomy": "us-gaap/2023"}):
            self.assertIsNone(ft.presentation(rows, malformed, line.filed))
        xml = self.standalone(amounts)
        duplicate = xml.replace("</context>", "</context>" + xml[xml.index("<context "):xml.index("</context>")]
                                .replace('id="r"', 'id="s"') + "</context>")
        duplicate = duplicate.replace('contextRef="r">320', 'contextRef="s">320')
        for source in (duplicate, xml.replace("iso:USD", "iso:EUR"), self.standalone(amounts | {ft.NET: 581}),
                       self.standalone(amounts | {"Assets": 900}), xml.replace(CIK, "0000000002"),
                       xml.replace('>2024-12-31<', '>2024-09-30<')):
            idx = {line.accession: {ft.BASIS: line}}
            results = f.rows(list(ft.TAGS), ("FY",), idx)
            recover_originals(CIK, results, f.facts, f.reports, CUTOFF, idx, read=self.document_reader(source))
            self.assertTrue(all(r["value"] is None for r in results))
        f.add(f.year, "Assets", 900, unit="CAD")
        self.assertIsNone(ft.api_values(results[0], f.facts))

    def test_competing_standard_sales_keep_both_downloads_and_require_an_independent_witness(self):
        import pyarrow.parquet as pq
        from statement_evidence import read_index, save_originals, table
        f = self.f
        amounts = {"Revenues": 15, "SalesRevenueNet": 100, "OperatingIncomeLoss": 30}
        for tag, value in amounts.items():
            f.add(f.year, tag, value, YEAR)
        line = f.line(f.year, "SalesRevenueNet", 100, fy="2023")
        sibling = f.line(f.year, "Revenues", 15, count="1")
        prior = f.line(f.prior, "Revenues", 90)
        xml = self.standalone(amounts, duration=True)

        def replay(idx):
            return f.rows(["revenue", "net_sales", "revenues_total"], ["FY"], index=idx)

        def trial(body, choice=line):
            idx = {line.accession: {"4": choice, "1": sibling}, prior.accession: {"4": prior}}
            initial = replay(idx)
            self.assertEqual(initial[0]["value"], "15")
            actual, changed = sales_focus.reconcile(initial, f.facts, f.reports, idx, self.document_reader(body),
                                                    replay, Counter())
            self.assertEqual(bool(changed), actual[0]["tag"] == line.tag)
            self.assertEqual(actual, replay(idx))
            return actual, idx

        for old, new in ((">2024<", ">2023<"), (">100<", ">90<"), (">15<", ">91<"), (">30<", ">28<"),
                         (">false<", ">true<"), (CIK, "0000000002"), ("iso:USD", "iso:EUR")):
            self.assertEqual(trial(xml.replace(old, new))[0][0]["tag"], "Revenues")
        self.assertEqual(trial(xml, line._replace(label="Product sales"))[0][0]["tag"], "Revenues")
        actual, index = trial(xml)
        self.assertEqual({r["account"]: r["value"] for r in actual},
                         {"revenue": "100", "net_sales": "100", "revenues_total": "15"})
        self.assertIn("Revenues", actual[0]["value_evidence"])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "index.parquet"
            pq.write_table(table([line, sibling, prior]), path)
            save_originals(path, index, {line.accession})
            saved = read_index(path)
            self.assertEqual(saved, index)
            self.assertEqual(actual, replay(saved))
        self.assertEqual(f.verify(actual, index)["verified_standard_inputs"], 1)
        from coverage_audit import proven_headline_change
        migration = actual[0] | dict(old_tag="Revenues", old_value="15", old_flag="Varias bases de ingresos")
        self.assertTrue(proven_headline_change(migration, index))
        for change in (dict(old_value="11"), dict(old_tag=line.tag), dict(old_flag=None),
                       dict(start="2024-01-02"), dict(statement_row="2/87"), dict(reported_fy="2023")):
            self.assertFalse(proven_headline_change(migration | change, index))
        f.add(f.year, "Revenues", 15, YEAR, unit="CAD")
        self.assertEqual(trial(xml)[0][0]["tag"], "Revenues")

    def test_existing_amount_loses_its_warning_only_after_confirming_both_series(self):
        f = self.f
        amounts = {"Revenues": 100, "SalesRevenueNet": 20, "OperatingIncomeLoss": 30}
        for tag, value in amounts.items():
            f.add(f.year, tag, value, YEAR)
        line = f.line(f.year, "Revenues", 100, label="Total revenue", fy="2023")
        xml = self.standalone(amounts, duration=True)
        def replay(idx):
            return f.rows(["revenue", "revenues_total", "net_sales"], ["FY"], index=idx)

        for body, cleared in ((xml.replace(">20<", ">21<"), False), (xml, True)):
            index = {line.accession: {"4": line}}
            rows = replay(index)
            counts = Counter()
            self.assertIn("Varias bases de ingresos", rows[0]["quality_flag"])
            result, used = sales_focus.reconcile(rows, f.facts, f.reports, index, self.document_reader(body),
                                                 replay, counts)
            self.assertEqual(bool(used), cleared)
            self.assertEqual(counts["sales_replay_confirmed"], int(cleared))
            self.assertEqual([r["value"] for r in result], ["100", "100", "20"])
            self.assertEqual(bool(result[0]["quality_flag"]), not cleared)
            self.assertEqual(result, replay(index))
            f.verify(result, index)

    def test_verified_new_annual_total_does_not_inherit_a_quarter_on_a_different_basis(self):
        for net, expected in ((100, "25"), (60, None)):
            f = fixtures.Cases()
            f.setUp()
            amounts = {"Revenues": 120, "SalesRevenueNet": net, "OperatingIncomeLoss": 30}
            for tag, value in amounts.items():
                f.add(f.year, tag, value, YEAR)
            for tag in ("Revenues", "SalesRevenueNet"):
                f.add(f.three, tag, 75, YEAR)
            line = f.line(f.year, "SalesRevenueNet", net, fy="2023")
            prior = f.line(f.three, "SalesRevenueNet", 75, count="3")
            xml = self.standalone(amounts, duration=True)
            index = {line.accession: {"4": line}, prior.accession: {"3": prior}}

            def replay(idx):
                return f.rows(["revenue", "revenues_total", "net_sales"], ["FY", "9M", "Q4"], index=idx)

            def panel(rows):
                return {(r["fiscal_year"], r["period"], r["account"]): r for r in rows}

            initial = replay(index)
            key = (2024, "Q4", "revenue")
            old = panel(initial)[key]
            self.assertEqual(old["value"], "45")
            actual, changed = sales_focus.reconcile(initial, f.facts, f.reports, index, self.document_reader(xml),
                                                    replay, Counter())
            self.assertEqual(changed, {line.accession})
            rows = panel(actual)
            self.assertEqual(rows[key]["value"], expected)
            self.assertEqual(rows[2024, "Q4", "revenues_total"]["value"], "45")
            self.assertTrue(sales_focus.confirmed_residual(old, rows[key], rows, index))
            self.assertFalse(sales_focus.confirmed_residual(old, rows[key], rows, {line.accession: {"4": line}}))
            for field in ("ytd_value", "cumulative_value", "value", "original_ytd_value", "tag", "filed", "unit"):
                self.assertFalse(sales_focus.confirmed_residual(old | {field: "1"}, rows[key], rows, index))
            f.verify(actual, index)

    def test_sales_label_mismatch_needs_the_original_cover_and_all_three_amounts(self):
        f = self.f
        line = self.sale(f.year)._replace(fy="2023")
        doc = self.standalone({line.tag: 100, "CostsAndExpenses": 70, "OperatingIncomeLoss": 30}, duration=True)

        def replay(index):
            return f.rows(periods=["FY"], index=index)

        def test(xml, candidate=line, reports=None):
            index = {line.accession: {"4": candidate}}
            initial = replay(index)
            self.assertIsNone(initial[0]["value"])
            actual, changed = sales_focus.reconcile(initial, f.facts, reports or f.reports, index,
                                                    self.document_reader(xml), replay, Counter())
            self.assertEqual(bool(changed), actual[0]["value"] is not None)
            return actual[0], index

        for old, new in ((">2024<", ">2023<"), (">FY<", ">Q3<"), (">10-K<", ">10-Q<"),
                         (">false<", ">true<"), (CIK, "0000000002"), ("iso:USD", "iso:CAD"),
                         (YEAR, "2024-01-02"), ("2024-12-31", "2024-12-30"),
                         (">70<", ">69<"), (">100<", ">101<"), (">30<", ">28<")):
            with self.subTest(field=old):
                self.assertIsNone(test(doc.replace(old, new))[0]["value"])
        amendment = ("0000000001-25-000045", "10-K/A", "2024-12-31", "2025-03-15")
        self.assertIsNone(test(doc, reports=f.reports + [amendment])[0]["value"])
        self.assertIsNone(test(doc, line._replace(filed="2025-02-16"))[0]["value"])
        self.assertIsNone(test(doc, line._replace(label="Product sales"))[0]["value"])
        self.assertIsNone(test(doc, line._replace(fp="", fy=""))[0]["value"])
        row, index = test(doc)
        self.assertEqual(row["value"], "100")
        proven = index[line.accession]["4"]
        self.assertEqual((proven.fy, proven.focus), ("2023", ("2024", "FY")))
        self.assertTrue(sales(row, index, {}, Counter()))
        self.assertEqual(f.verify([row], index)["sales_focus_inputs"], 1)
        self.assertFalse(sales(row | {"start": "2024-01-02"}, index, {}, Counter()))
        tampered = json.loads(proven.layout)
        tampered["filing_focus"]["instance_inputs"]["CostsAndExpenses"]["context"] = "wrong"
        index[line.accession]["4"] = proven._replace(layout=compact(tampered))
        self.assertIsNone(replay(index)[0]["value"])
        with self.assertRaises(ValueError):
            f.verify([row | {"sales_proof": compact(tampered)}], index)
        f.add(f.year, "CostsAndExpenses", 70, YEAR, unit="CAD")
        self.assertIsNone(test(doc)[0]["value"])

    def test_reconciled_cover_is_checked_again_for_an_accumulated_quarter(self):
        f = self.f
        full = self.sale(f.year)._replace(fy="2023")
        partial = self.sale(f.three, 75, 48, count="3")
        doc = self.standalone({full.tag: 100, "CostsAndExpenses": 70, "OperatingIncomeLoss": 30}, duration=True)
        index = {full.accession: {"4": full}, partial.accession: {"3": partial}}
        def replay(idx):
            return f.rows(periods=["FY", "Q4"], index=idx)
        rows = replay(index)
        self.assertEqual([r["value"] for r in rows], [None, None])
        ans, changed = sales_focus.reconcile(rows, f.facts, f.reports, index, self.document_reader(doc), replay, Counter())
        self.assertEqual(changed, {full.accession})
        self.assertEqual([r["value"] for r in ans], ["100", "25"])
        self.assertEqual(ans, replay(index))
        self.assertEqual(f.verify(ans, index)["sales_focus_inputs"], 2)
        self.assertTrue(sales(ans[1], index, {}, Counter()))
        self.assertFalse(sales(ans[1] | {"ytd_start": "2024-01-02"}, index, {}, Counter()))

    def test_unaggregated_balance_needs_identity_and_two_accounting_controls(self):
        f = self.f
        accounts = ["assets", "liabilities", "equity", "cash"]
        f.facts["facts"]["dei"] = {"EntityCommonStockSharesOutstanding": {
            "units": {"shares": [dict(f.year, val=5)]}}}
        assets = f.raw["Assets"]["units"]["USD"]
        assets[:] = [r for r in assets if r["accn"] != f.year["accn"]]
        xml = self.standalone({"Assets": 500, "Liabilities": 330, "StockholdersEquity": 160,
                               "MinorityInterest": 10, EQUITY: 170, TOTAL: 500,
                               "CashAndCashEquivalentsAtCarryingValue": 0})
        def read(body):
            rows = f.rows(accounts, ["FY"])
            index = {}
            recover_originals(CIK, rows, f.facts, f.reports, CUTOFF, index, read=self.document_reader(body))
            return rows, index
        rows, index = read(xml)
        self.assertEqual([r["value"] for r in rows], ["500", "330", "160", "0"])
        self.assertEqual(f.verify(rows, index)["original_facts"], 4)
        for token, value in ((">170<", ">169<"), (">330<", ">300<"), ("iso:USD", "iso:EUR"),
                             ("FY", "Q4"), ("10-K", "10-Q"), ("false", "true"), ("xbrl.sec.gov", "other")):
            self.assertTrue(all(r["value"] is None for r in read(xml.replace(token, value))[0]))
        f.add(f.year, "Liabilities", 325, unit="CAD")
        with self.assertRaises(ValueError):
            f.verify(rows, index)

    def test_incomplete_api_balance_needs_two_matches_and_the_original_fiscal_context(self):
        f = self.f
        assets = f.raw["Assets"]["units"]["USD"]
        assets[:] = [r for r in assets if r["accn"] != f.year["accn"]]
        f.add(f.year, EQUITY, 170)
        f.add(f.year, "Deposits", 124)
        xml = self.standalone({"Assets": 500, "Liabilities": 330, "StockholdersEquity": 160,
                               "MinorityInterest": 10, EQUITY: 170, TOTAL: 500, "Deposits": 124})
        legacy = xml.replace('<d:DocumentFiscalYearFocus contextRef="r">2024</d:DocumentFiscalYearFocus>', '')
        legacy = legacy.replace('<d:DocumentFiscalPeriodFocus contextRef="r">FY</d:DocumentFiscalPeriodFocus>', '')
        cover = (f'<context id="cover"><entity><identifier>{CIK}</identifier></entity>'
                 '<period><startDate>2024-01-01</startDate><endDate>2024-12-31</endDate></period></context>')
        headers, values = legacy.split("<g:Assets")
        legacy = headers.replace('contextRef="r"', 'contextRef="cover"') + cover + "<g:Assets" + values

        def read(body, fp=""):
            rows = f.rows(["assets", "liabilities", "equity", "cash"], ["FY"])
            face = f.line(f.year, "", "", "face")._replace(
                fy="", fp=fp, report="", line="", label="", amount=None, layout="[]")
            table = {f.year["accn"]: {"face": face}}
            recover_originals(CIK, rows, f.facts, f.reports, CUTOFF, table, read=self.document_reader(body))
            return rows, table

        for body in (xml, legacy):
            rows, table = read(body)
            self.assertEqual([r["value"] for r in rows], ["500", "330", "160", None])
            self.assertEqual(f.verify(rows, table)["original_facts"], 3)
            self.assertEqual(table[f.year["accn"]]["face"].fy, "")
        self.assertTrue(all(r["value"] is None for r in read(legacy, fp="Q1")[0]))
        for token, replacement in ((">124<", ">123<"), (">170<", ">169<"), (">330<", ">300<"),
                                   ("2024-01-01", "2024-02-01"), ("iso:USD", "iso:CAD"),
                                   ("10-K", "10-Q"), (">false<", ">true<"),
                                   ("</endDate>", "0</endDate>"), ("<instant>", "<instant>1")):
            with self.subTest(token=token):
                self.assertTrue(all(r["value"] is None for r in read(legacy.replace(token, replacement))[0]))
        f.add(f.year, "Deposits", 125)
        self.assertTrue(all(r["value"] is None for r in read(legacy)[0]))
        with self.assertRaises(ValueError):
            f.verify(rows, table)
        del f.raw["Deposits"]
        self.assertTrue(all(r["value"] is None for r in read(legacy)[0]))
        f.add(f.year, "Deposits", 124)
        f.add(f.year, "Liabilities", 330, unit="CAD")
        self.assertTrue(all(r["value"] is None for r in read(legacy)[0]))

    def test_original_annual_context_is_not_a_date_tolerance(self):
        f = self.f
        tags = {"OperatingIncomeLoss": 72, "NetIncomeLoss": 51}
        for tag, value in tags.items():
            f.add(f.year, tag, value, "2023-12-31")
        xml = self.standalone(tags, duration=True)
        def read(body):
            rows = f.rows(["operating_income", "net_income"], ["FY"])
            # The foreign annual path excludes facts starting on the prior close.
            for row in rows:
                row.update(status="cuenta_ausente", start=YEAR, value=None, tag=None, reported_units=None)
            index = {}
            recover_originals(CIK, rows, f.facts, f.reports, CUTOFF, index, read=self.document_reader(body))
            return rows, index
        rows, index = read(xml)
        self.assertEqual([r["value"] for r in rows], ["72", "51"])
        self.assertTrue(all(r["quality_flag"] and r["start"] == YEAR for r in rows))
        self.assertEqual(f.verify(rows, index)["original_facts"], 2)
        for token, value in ((">72<", ">71<"), ("2024-01-01", "2023-12-31"), ("2024-12-31", "2024-12-30")):
            self.assertTrue(all(r["value"] is None for r in read(xml.replace(token, value))[0]))
        f.add(f.year, "NetIncomeLoss", 52, "2023-12-31")
        with self.assertRaises(ValueError):
            f.verify(rows, index)
