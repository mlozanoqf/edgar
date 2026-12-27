import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from copy import deepcopy

import pandas as pd

from annual_data import ACCOUNTS, PERIODS, QUARTERS, extract_statements, statement_filings
from annual_sources import current_snapshot, snapshot_coverage
from financial_query import apply_policy, csv_for, display_value, export_periods, reconciliations, select_periods, zipped_csv
from snapshot_release import BUNDLE, audit_statements, install, package
from build_annual_snapshot import build


SAMPLES = json.loads(Path(__file__).with_name("fixtures").joinpath("statement_periods.json").read_text())


def sample(ticker, accounts, years=(2025,), cutoff="2026-12-10"):
    case = SAMPLES[ticker]
    facts = case["companyfacts"]
    rows = extract_statements(facts["cik"], facts, statement_filings(case["recent"]), years, accounts, cutoff)
    return pd.DataFrame(rows).assign(ticker=ticker)


class StatementTests(unittest.TestCase):
    def test_fiscal_focus_needs_consecutive_closes_and_an_exact_ytd_context(self):
        # August year-end. The 10-Q uses the closing calendar year, not the fiscal year.
        reports = [("a", "10-K", "2024-08-31", "2024-10-01", 2024, "FY"),
                   ("b", "10-K", "2025-08-31", "2025-10-01", 2025, "FY"),
                   ("q", "10-Q", "2025-11-30", "2026-01-05", 2025, "Q1")]
        filings = [r[:4] for r in reports]
        entries = [dict(zip(("accn", "form", "end", "filed", "fy", "fp"), r), val=100) for r in reports]
        flow = entries[-1] | {"start": "2025-09-01", "val": 30}
        facts = {"cik": 1, "facts": {"us-gaap": {"Assets": {"units": {"USD": entries}},
                                                  "NetIncomeLoss": {"units": {"USD": [flow]}}}}}
        def extract(year, cutoff="2026-01-10"):
            return extract_statements(1, facts, filings, [year], ["assets", "net_income"], cutoff, ["Q1"])

        balance, income = extract(2026)
        self.assertEqual((income["value"], balance["value"], income["reported_fp"]), ("30", "100", "Q1"))
        self.assertIn("declarado 2025", income["period_evidence"])
        self.assertIsNone(extract(2025)[0]["value"])
        self.assertIsNone(extract(2026, "2026-01-04")[0]["value"])
        flow["start"] = "2025-09-02"
        self.assertIsNone(extract(2026)[0]["value"])
        rejected = extract(2025)[0]
        self.assertEqual(rejected["status"], "cronologia_incompatible")
        self.assertEqual(rejected["accession"], "q")
        self.assertIsNone(rejected["value"])
        flow["start"] = "2025-09-01"
        filings.pop(0)
        self.assertIsNone(extract(2026)[0]["value"])

    def test_later_annual_label_prevents_extrapolating_an_old_naming_convention(self):
        reports = [("a", "10-K", "2023-03-31", "2023-05-01", 2022, "FY"),
                   ("b", "10-K", "2024-03-31", "2024-05-01", 2023, "FY"),
                   ("c", "10-Q", "2024-06-30", "2024-07-31", 2025, "Q1"),
                   ("d", "10-K", "2025-03-31", "2025-05-01", 2025, "FY")]
        entries = [dict(zip(("accn", "form", "end", "filed", "fy", "fp"), r), val=1) for r in reports]
        flow = entries[2] | {"start": "2024-04-01", "val": 2}
        facts = {"cik": 1, "facts": {"us-gaap": {"Assets": {"units": {"USD": entries}},
                                                  "NetIncomeLoss": {"units": {"USD": [flow]}}}}}
        previous, reported = extract_statements(1, facts, [r[:4] for r in reports], [2024, 2025],
                                                ["assets"], "2025-06-01", ["Q1"])
        self.assertIsNone(previous["value"])
        self.assertEqual(reported["accession"], "c")
        self.assertEqual(reported["value"], "1")

    def test_unresolved_reverse_quarters_and_impossible_annual_label_are_not_exported(self):
        reports = [("a", "10-Q", "2025-06-30", "2025-07-15", 2025, "Q1"),
                   ("b", "10-Q", "2025-03-31", "2025-04-15", 2025, "Q2"),
                   ("c", "10-K", "2025-12-31", "2026-03-10", 2027, "FY")]
        entries = [dict(zip(("accn", "form", "end", "filed", "fy", "fp"), r), val=1) for r in reports]
        facts = {"cik": 1, "facts": {"us-gaap": {"Assets": {"units": {"USD": entries}}}}}
        data = extract_statements(1, facts, [r[:4] for r in reports], [2025, 2027], ["assets"], "2026-06-01")
        self.assertTrue(all(row["value"] is None for row in data))
        self.assertEqual({row["accession"] for row in data if row["status"] == "cronologia_incompatible"},
                         {"a", "b", "c"})

    def test_publication_rejects_a_bad_residual_anywhere_in_the_grid(self):
        rows = pd.concat([sample("AAPL", ["revenue"]), sample("AMZN", ["revenue"])])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            rows.to_parquet(path / "annual.parquet", index=False)
            self.assertTrue(audit_statements(path))
            rows.loc[rows.ticker.eq("AMZN") & rows.period.eq("Q4"), "value"] = "0"
            rows.to_parquet(path / "annual.parquet", index=False)
            with self.assertRaises(ValueError):
                audit_statements(path)

    def test_toll_brothers_recovers_only_a_corroborated_q1_and_keeps_original_fp(self):
        raw = sample("TOL", ["revenue", "net_sales", "net_income", "assets"], years=(2021,))
        sales = raw[raw.account.eq("revenue")].set_index("period")
        self.assertEqual(sales.loc[list(QUARTERS), "value"].tolist(),
                         ["1563376000", "1930124000", "2255481000", "3041380000"])
        self.assertTrue(sales.tag.eq("RevenueFromContractWithCustomerIncludingAssessedTax").all())
        self.assertEqual(sales.at["Q1", "reported_fp"], "FY")
        self.assertEqual(sales.at["Q1", "form"], "10-Q")
        self.assertEqual(sales.at["Q2", "start"], "2021-02-01")
        self.assertEqual(sales.at["FY", "form"], "10-K")
        self.assertEqual(sales.at["FY", "value"], "8790361000")
        self.assertEqual(sales.at["Q4", "status"], "calculado_q4")
        for q in ("Q1", "Q2"):
            self.assertIn(sales.at["Q2", "accession"], sales.at[q, "period_evidence"])
        self.assertTrue(raw[raw.account.eq("net_sales")].value.isna().all())
        self.assertTrue(raw[raw.account.eq("assets")].value.notna().all())
        self.assertTrue(reconciliations(raw[raw.account.eq("revenue")]).diferencia_usd.eq("0").all())
        early = sample("TOL", ["revenue", "assets"], years=(2021,), cutoff="2021-04-01")
        self.assertTrue(early[early.period.eq("Q1")].value.isna().all())

    def test_disputed_period_with_inconsistent_amounts_is_not_recovered(self):
        item = deepcopy(SAMPLES["TOL"])
        facts = item["companyfacts"]
        for concept in facts["facts"]["us-gaap"].values():
            for fact in concept["units"]["USD"]:
                if fact.get("start") == "2020-11-01" and fact["end"] == "2021-04-30":
                    fact["val"] += 1
        rows = extract_statements(794170, facts, statement_filings(item["recent"]), [2021],
                                  ["revenue", "assets"], "2026-12-10", ("Q1",))
        self.assertTrue(all(row["value"] is None for row in rows))

    def test_revenue_keeps_net_and_tax_inclusive_definitions_separate(self):
        case = deepcopy(SAMPLES["TOL"])
        facts = case["companyfacts"]
        tags = facts["facts"]["us-gaap"]
        pair = deepcopy(tags["RevenueFromContractWithCustomerIncludingAssessedTax"])
        for fact in pair["units"]["USD"]:
            fact["val"] -= 1
        tags["RevenueFromContractWithCustomerExcludingAssessedTax"] = pair
        combined, before, after = extract_statements(
            794170, facts, statement_filings(case["recent"]), [2021],
            ["revenue", "contract_revenue", "contract_revenue_incl_tax"], "2026-12-10", ("FY",))
        self.assertEqual(combined["status"], "observado")
        self.assertEqual((combined["tag"], combined["value"]), (before["tag"], before["value"]))
        self.assertEqual((before["value"], after["value"]), ("8790360999", "8790361000"))

    def test_mislabeled_amendment_requires_original_contexts_and_respects_cutoff(self):
        case = deepcopy(SAMPLES["TOL"])
        block = case["recent"]
        facts = case["companyfacts"]
        amended = "0000794170-22-000001"
        for key, value in (("accessionNumber", amended), ("form", "10-Q/A"),
                           ("reportDate", "2021-07-31"), ("filingDate", "2022-01-02")):
            block[key].append(value)
        net = facts["facts"]["us-gaap"]["NetIncomeLoss"]["units"]["USD"]
        copies = [f | {"accn": amended, "form": "10-Q/A", "fp": "FY", "filed": "2022-01-02", "val": f["val"] - 1000}
                  for f in net if f["end"] == "2021-07-31"]
        net.extend(copies)

        def query(cutoff):
            return extract_statements(794170, facts, statement_filings(block), [2021],
                                      ["net_income", "revenue"], cutoff, ("Q3",))

        original, _ = query("2021-12-31")
        corrected, missing = query("2022-01-02")
        self.assertEqual(corrected["accession"], amended)
        self.assertEqual(int(corrected["value"]), int(original["value"]) - 1000)
        self.assertEqual(corrected["reported_fp"], "FY")
        self.assertIn(original["accession"], corrected["period_evidence"])
        self.assertIsNone(missing["value"])
        copies[0]["start"] = "2020-09-01"
        self.assertIsNone(query("2022-01-02")[0]["value"])

    def test_industry_export_matches_uncompressed_csv_including_gaps(self):
        raw = pd.concat([sample(t, ["assets", "liabilities", "revenue"]) for t in ("JPM", "TSN", "WMT")])
        data = select_periods(apply_policy(raw, False), QUARTERS).assign(company="Test")
        parts = [data.iloc[:3], data.iloc[3:13], data.iloc[13:]]
        bundle = zipped_csv(parts, "panel.csv", len(data))
        with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
            self.assertEqual(archive.read("panel.csv"), csv_for(data))
        with self.assertRaises(ValueError):
            zipped_csv(parts[:-1], "panel.csv", len(data))

    def test_download_checks_each_requested_cell_and_column_across_issuer_pages(self):
        accounts = ["assets", "liabilities", "revenue"]
        raw = pd.concat([sample(t, accounts) for t in ("JPM", "WMT")])
        data = select_periods(apply_policy(raw, False), QUARTERS).assign(company="Test")
        first, last = [page for _, page in data.groupby("cik", sort=False)]
        selection = (data.cik.unique(), [2025], QUARTERS, accounts)

        def bundle(page):
            return zipped_csv([first, page], "panel.csv", len(data), selection=selection)

        with zipfile.ZipFile(io.BytesIO(bundle(last[last.columns[::-1]]))) as archive:
            self.assertEqual(archive.read("panel.csv"), csv_for(data))
        # The total row count still matches in each of these invalid panels.
        duplicate = pd.concat([last.iloc[1:], last.iloc[1:2]])
        for bad in (first, duplicate, last.assign(cik="0000000001"), last.assign(fiscal_year=2024),
                    last.assign(period="FY"), last.assign(account="cash"), last.drop(columns="unit"),
                    pd.concat([last, last[["value"]]], axis=1)):
            with self.assertRaises(ValueError):
                bundle(bad)

    def test_coverage_tracks_each_issuer_period_and_calculation_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            data = pd.concat([sample(t, ["revenue", "assets"]) for t in ("AAPL", "WMT")])
            data.to_parquet(folder / "annual.parquet", index=False)
            for allow in (False, True):
                counts = snapshot_coverage(folder, data.cik.unique(), [2025], QUARTERS, allow).set_index("account")
                rows = select_periods(apply_policy(data, allow), QUARTERS).dropna(subset=["value"])
                self.assertEqual(counts.available.to_dict(), rows.groupby("account").size().to_dict())
                self.assertEqual(counts.issuers.to_dict(), rows.groupby("account").cik.nunique().to_dict())
                self.assertEqual(counts.issuer_ids.to_dict(),
                                 rows.groupby("account").cik.apply(lambda x: ",".join(sorted(set(x)))).to_dict())
                self.assertEqual(counts.at["revenue", "available"], 8 if allow else 6)

    def test_release_install_and_failed_update_preserve_current_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cik = SAMPLES["AAPL"]["companyfacts"]["cik"]
            facts, subs, tickers = [folder / name for name in ("f.zip", "s.zip", "t.json")]
            sub = {"cik": cik, "filings": {"recent": SAMPLES["AAPL"]["recent"], "files": []}}
            for path, doc in [(facts, SAMPLES["AAPL"]["companyfacts"]), (subs, sub)]:
                with zipfile.ZipFile(path, "w") as zip_file:
                    zip_file.writestr(f"CIK{int(cik):010}.json", json.dumps(doc))
            tickers.write_text(json.dumps({"0": {"cik_str": int(cik), "ticker": "AAPL", "title": "Apple"}}))
            build(folder / "original", facts, subs, tickers, 2025, 2025, "2026-12-10")
            version = package(folder / "original", folder)
            pointer = json.loads((folder / "current.json").read_text())
            target = folder / "app"
            install(target, folder / BUNDLE, pointer)
            self.assertEqual(current_snapshot(target)[1]["version"], version)
            with self.assertRaises(ValueError):
                install(target, folder / BUNDLE, pointer | {"sha256": "0" * 64})
            with self.assertRaises(ValueError):
                install(target, folder / BUNDLE, pointer | {"as_of": "2026-12-11"})
            self.assertEqual(current_snapshot(target)[1]["version"], version)

    def test_quarter_and_ytd_are_distinct(self):
        data = sample("AAPL", ["revenue"])
        q2 = data[data.period.eq("Q2")].iloc[0]
        self.assertEqual((q2.start, q2.end, q2.value), ("2024-12-29", "2025-03-29", "95359000000"))
        ytd = select_periods(data, ["H1"], True).iloc[0]
        self.assertEqual((ytd.period, ytd.value, ytd.start), ("Q2", "219659000000", "2024-09-29"))
        self.assertEqual(q2.accession, ytd.accession)

    def test_q4_is_labeled_and_can_be_excluded(self):
        raw = sample("AAPL", ["revenue"])
        row = apply_policy(raw, False).iloc[4]
        self.assertTrue(pd.isna(row.value))
        self.assertEqual(row.status, "solo_reportados")
        calc = apply_policy(raw).iloc[4]
        self.assertEqual((calc.value, calc.annual_value, calc.ytd_value), ("102466000000", "416161000000", "313695000000"))
        self.assertNotEqual(calc.accession, calc.ytd_accession)
        self.assertEqual(calc.start, "2025-06-29")
        self.assertEqual(calc.ytd_end, "2025-06-28")

    def test_balances_use_identical_annual_and_fourth_quarter_close(self):
        data = sample("JPM", ["assets"])
        rows = data.set_index("period")
        for a, b in [("FY", "Q4"), ("H1", "Q2"), ("9M", "Q3")]:
            for field in ("value", "accession", "end"):
                self.assertEqual(rows.at[a, field], rows.at[b, field])
        self.assertEqual(rows.at["FY", "value"], "4424900000000")
        check = reconciliations(data).iloc[0]
        self.assertEqual(check.diferencia_usd, "0")
        self.assertEqual(check.componentes, "Q4")

    def test_real_missing_and_alternative_tags(self):
        missing = sample("TSN", ["liabilities"]).iloc[0]
        self.assertEqual(missing.status, "cuenta_ausente")
        self.assertTrue(missing.filing_url)
        walmart = sample("WMT", ["revenue", "revenues_total", "contract_revenue"])
        report = walmart[walmart.period.eq("FY")].set_index("account")
        self.assertEqual(report.at["revenue", "status"], "observado")
        self.assertEqual(report.at["revenue", "tag"], "Revenues")
        self.assertEqual(report.at["revenue", "value"], "680985000000")
        self.assertEqual(report.at["revenues_total", "value"], "680985000000")
        self.assertEqual(report.at["contract_revenue", "value"], "674538000000")

    def test_q3_rounding_difference_is_preserved(self):
        data = sample("GOOGL", ["revenue"])
        checks = reconciliations(data).set_index("referencia")
        self.assertEqual(checks.at["9M", "diferencia_usd"], "1000000")
        self.assertEqual(checks.at["FY", "control"], "Diferencia")
        self.assertTrue(checks.at["FY", "cambio_etiqueta"])
        self.assertTrue(checks.at["FY", "t4_calculado"])
        self.assertEqual(reconciliations(apply_policy(data, False)).iloc[-1].control, "Faltan datos")

    def test_csv_includes_the_same_exact_annual_check_in_both_frequencies(self):
        raw = pd.concat([sample("GOOGL", ["revenue"]), sample("JPM", ["assets"]),
                         sample("TSN", ["liabilities"])]).assign(company="Test")
        checks = reconciliations(raw)
        for periods in (QUARTERS, ["FY"]):
            data = export_periods(raw, periods, checks)
            before = select_periods(raw, periods)
            self.assertEqual(data.value.tolist(), before.value.tolist())
            exported = pd.read_csv(io.BytesIO(csv_for(data)), dtype=str, keep_default_na=False)
            by_ticker = exported.groupby("ticker")
            self.assertTrue(by_ticker.control_anual.nunique().eq(1).all())
            self.assertTrue(exported[exported.ticker.eq("GOOGL")].cambio_etiqueta_anual.eq("True").all())
            self.assertEqual(by_ticker.get_group("GOOGL").diferencia_anual_usd.unique().tolist(), ["1000000"])
            self.assertEqual(by_ticker.get_group("JPM").diferencia_anual_usd.unique().tolist(), ["0"])
            self.assertEqual(by_ticker.get_group("TSN").diferencia_anual_usd.unique().tolist(), [""])
            self.assertTrue(by_ticker.get_group("TSN").control_anual.eq("Faltan datos").all())
        raw.loc[raw.period.eq("Q1"), "value"] = None
        incomplete = export_periods(raw, QUARTERS, reconciliations(raw))
        self.assertTrue(incomplete[incomplete.ticker.eq("GOOGL")].t4_calculado.all())

    def test_scaling_never_changes_csv_or_small_numbers(self):
        data = sample("PPC", ["income_tax"])
        row = data[data.period.eq("Q1")].copy()
        value = row.value.iloc[0]
        self.assertEqual(display_value(value, "Miles de USD"), "94,099")
        self.assertEqual(display_value(value, "Millones de USD"), "94.099")
        self.assertEqual(display_value("1", "Millones de USD"), "0.000001")
        self.assertEqual(display_value("0", "USD"), "0")
        self.assertEqual(display_value(None, "USD"), "—")
        saved = pd.read_csv(io.BytesIO(csv_for(row.assign(company="PPC"))))
        self.assertEqual((saved.value.iloc[0], saved.unit.iloc[0]), (94099000, "USD"))

    def test_cutoff_and_gaps_keep_a_full_grid(self):
        data = sample("AAPL", ["revenue", "assets"], cutoff="2025-05-03")
        self.assertEqual(len(data), 2 * len(PERIODS))
        self.assertFalse(data[data.period.isin(["Q3", "Q4", "FY"])].value.notna().any())
        self.assertEqual(len(select_periods(data, QUARTERS)), 8)
        earlier = sample("JPM", ["assets"], years=(2015,)).assign(first_sec_filing="2018-12-31")
        self.assertTrue(apply_policy(earlier, False).status.eq("antes_del_historial_sec").all())
