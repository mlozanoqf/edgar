import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import pandas as pd

from annual_data import ACCOUNTS, PERIODS, QUARTERS, extract_statements, statement_filings
from annual_sources import current_snapshot, snapshot_coverage
from financial_query import apply_policy, csv_for, display_value, reconciliations, select_periods, zipped_csv
from snapshot_release import BUNDLE, install, package
from build_annual_snapshot import build


SAMPLES = json.loads(Path(__file__).with_name("fixtures").joinpath("statement_periods.json").read_text())


def sample(ticker, accounts, years=(2025,), cutoff="2026-12-10"):
    case = SAMPLES[ticker]
    facts = case["companyfacts"]
    rows = extract_statements(facts["cik"], facts, statement_filings(case["recent"]), years, accounts, cutoff)
    return pd.DataFrame(rows).assign(ticker=ticker)


class StatementTests(unittest.TestCase):
    def test_industry_export_matches_uncompressed_csv_including_gaps(self):
        raw = pd.concat([sample(t, ["assets", "liabilities", "revenue"]) for t in ("JPM", "TSN", "WMT")])
        data = select_periods(apply_policy(raw, False), QUARTERS).assign(company="Test")
        parts = [data.iloc[:3], data.iloc[3:13], data.iloc[13:]]
        bundle = zipped_csv(parts, "panel.csv", len(data))
        with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
            self.assertEqual(archive.read("panel.csv"), csv_for(data))
        with self.assertRaises(ValueError):
            zipped_csv(parts[:-1], "panel.csv", len(data))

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
                self.assertEqual(counts.at["revenue", "available"], 4 if allow else 3)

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
        self.assertEqual(report.at["revenue", "status"], "valor_ambiguo")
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
