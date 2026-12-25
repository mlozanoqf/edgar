from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

import financial_query
from annual_sources import current_snapshot
from build_annual_snapshot import coverage_gap
from coverage_audit import availability_notes, by_issuer, coverage_index, live_index, other_periods, summary
from tests.test_ifrs import CIK, make_snapshot
from snapshot_release import digest


def update_fixture_hashes(folder):
    """Only for fixtures intentionally edited to simulate a different issuer or report."""
    path = folder / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["file_hashes"] = {name: digest(folder / name) for name in manifest["file_hashes"]}
    path.write_text(json.dumps(manifest))


@contextmanager
def installed():
    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"EDGAR_SNAPSHOT_ROOT": tmp}):
        for k in ("SEC_USER_AGENT", "SEC_CONTACT_EMAIL"):
            os.environ.pop(k, None)
        make_snapshot(Path(tmp))
        yield current_snapshot(Path(tmp))


def query(symbol):
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=30)
    app.query_params.update(ticker=symbol, desde="2024", hasta="2025", frecuencia="trimestral")
    app.run()
    return app


class CoverageTests(unittest.TestCase):
    def test_local_data_change_blocks_download_even_with_the_same_shape(self):
        with installed() as (folder, _):
            path = folder / "annual.parquet"
            data = pd.read_parquet(path)
            data.loc[data.value.notna(), "value"] = "0"
            data.to_parquet(path, index=False)
            app = query("AAPL")
            self.assertFalse(app.exception)
            self.assertIn("verificar la versión local", app.error[0].value)
            self.assertFalse(app.get("download_button"))

    def test_multiple_symbols_share_one_issuer_but_keep_the_requested_label(self):
        with installed() as (folder, _):
            issuers = pd.read_parquet(folder / "issuers.parquet")
            issuers.loc[issuers.ticker.eq("AAPL"), "ticker"] = "AAA / AAPL / AAPL-P"
            issuers.to_parquet(folder / "issuers.parquet", index=False)
            update_fixture_hashes(folder)
            with patch.object(financial_query, "csv_for", wraps=financial_query.csv_for) as download:
                app = query("AAPL")
                self.assertFalse(app.exception)
                self.assertTrue(any(c.value.startswith("AAPL · ") for c in app.caption))
                self.assertTrue(app.multiselect[0].options[0].startswith("AAPL · "))
                app.text_area[0].input("AAPL-P, AAPL").run()
                self.assertTrue(any(c.value.startswith("AAPL-P · ") for c in app.caption))
                data = download.call_args.args[0]
                self.assertEqual(data.ticker.unique().tolist(), ["AAA / AAPL / AAPL-P"])
                self.assertFalse(data.duplicated(["cik", "account", "fiscal_year", "period"]).any())

    def test_tags_depend_on_fiscal_interval_and_do_not_drop_empty_issuers(self):
        with installed() as (folder, info):
            index = coverage_index(folder)
            totals = by_issuer(index, [CIK, "0000320193", "0000000001"], [2024, 2025])
            self.assertEqual(availability_notes(totals, True)[CIK], "Solo anual IFRS")
            self.assertEqual(availability_notes(totals, False)[CIK], "Anual IFRS")
            self.assertEqual(availability_notes(totals, True)["0000000001"], "Sin datos en el intervalo")
            self.assertEqual(totals.loc[CIK, "ifrs_revenue"], 1)
            earlier = by_issuer(index, [CIK], [2024])
            self.assertEqual(availability_notes(earlier, True)[CIK], "Sin datos en el intervalo")
            self.assertIn("2 emisores comunes", summary(folder, info, (folder, info)))
            with tempfile.TemporaryDirectory() as tmp:
                other = Path(tmp)
                for source in folder.glob("*.parquet"):
                    if source.name == "ifrs.parquet":
                        data = pd.read_parquet(source)
                        data.iloc[:0].to_parquet(other / source.name)
                    else:
                        (other / source.name).write_bytes(source.read_bytes())
                with patch("builtins.print"), self.assertRaisesRegex(ValueError, "IFRS"):
                    summary(other, info, (folder, info))

    def test_every_interval_and_frequency_and_suggested_year(self):
        with installed() as (folder, info):
            index = coverage_index(folder)
            self.assertIn("verificadas · 12", summary(folder, info))
            self.assertEqual(other_periods(index, [2024], True), {CIK: (2025, False)})
            with patch("coverage_audit.other_periods", return_value={CIK: (2024, True)}):
                with self.assertRaisesRegex(ValueError, "Alternativa fiscal"):
                    summary(folder, info)
            with patch("coverage_audit.coverage_index", return_value=index.assign(us_quarters=0)):
                with self.assertRaisesRegex(ValueError, "descargables"):
                    summary(folder, info)

    def test_offline_audit_finds_duplicate_keys_and_wrong_q4_balance(self):
        with installed() as (folder, info):
            path = folder / "annual.parquet"
            frame = pd.read_parquet(path)
            q4 = frame.account.eq("assets") & frame.period.eq("Q4") & frame.value.notna()
            self.assertTrue(q4.any())
            frame.loc[q4, "value"] = "1"
            frame.to_parquet(path, index=False)
            with self.assertRaisesRegex(ValueError, "saldos"):
                summary(folder, info)
            frame.loc[q4, "account"] = "liabilities"
            frame.to_parquet(path, index=False)
            with self.assertRaisesRegex(ValueError, "Cuadrícula"):
                summary(folder, info)

    def test_audit_prevents_publishing_inverted_fiscal_dates(self):
        with installed() as (folder, info):
            path = folder / "annual.parquet"
            frame = pd.read_parquet(path)
            frame.loc[frame.fiscal_year.eq(2025), "end"] = "2024-01-01"
            frame.to_parquet(path, index=False)
            with self.assertRaisesRegex(ValueError, "orden fiscal"):
                summary(folder, info)

    def test_non_basic_zero_is_downloadable_and_manual_choices_are_preserved(self):
        with installed() as (folder, info):
            path = folder / "annual.parquet"
            frame = pd.read_parquet(path)
            mask = frame.cik.eq("0000320193") & frame.fiscal_year.eq(2025)
            frame.loc[mask, ["value", "status"]] = [None, "cuenta_ausente"]
            frame.loc[mask & frame.account.eq("goodwill") & frame.period.isin(["Q4", "FY"]),
                      ["value", "status", "tag", "unit", "taxonomy"]] = ["0", "observado", "Goodwill", "USD", "us-gaap"]
            frame.to_parquet(path, index=False)
            self.assertIn("otras cuentas US GAAP · 2", summary(folder, info))
            update_fixture_hashes(folder)
            a = query("AAPL")
            self.assertEqual(len(a.multiselect[0].options), 1)
            a.selectbox(key="first_fy").set_value(2025).run()
            self.assertFalse(a.exception)
            self.assertTrue(a.checkbox(key="pick_goodwill").value)
            self.assertFalse(a.checkbox(key="pick_assets").value)
            self.assertEqual(a.dataframe[0].value["Crédito mercantil"].tolist(), ["—", "—", "—", "0"])
            a.checkbox(key="pick_assets").check().run()
            a.selectbox(key="first_fy").set_value(2024).run()
            self.assertTrue(a.checkbox(key="pick_goodwill").value)
            self.assertTrue(a.checkbox(key="pick_assets").value)

    def test_export_uses_first_filing_from_catalog_for_early_gaps(self):
        with installed() as (folder, _):
            issuers = pd.read_parquet(folder / "issuers.parquet")
            issuers.loc[issuers.ticker.eq("AAPL"), "first_sec_filing"] = "2025-01-01"
            issuers.to_parquet(folder / "issuers.parquet", index=False)
            rows = pd.read_parquet(folder / "annual.parquet")
            early = rows.cik.eq("0000320193") & rows.fiscal_year.eq(2024)
            rows.loc[early, ["value", "status"]] = [None, "sin_10q_identificado"]
            rows.to_parquet(folder / "annual.parquet", index=False)
            update_fixture_hashes(folder)
            with patch.object(financial_query, "csv_for", wraps=financial_query.csv_for) as download:
                app = query("AAPL")
                self.assertFalse(app.exception)
                export = download.call_args.args[0]
            prior = export.loc[export.fiscal_year.eq(2024)]
            self.assertGreater(len(prior), 0)
            self.assertTrue(prior.value.isna().all())
            self.assertTrue(prior.status.eq("antes_del_historial_sec").all())
            self.assertTrue(export.loc[export.fiscal_year.eq(2025), "value"].notna().any())

    def test_hidden_issuer_is_preserved_by_link_paste_and_year_shortcut(self):
        with installed():
            a = query("AAPL")
            self.assertEqual(len(a.multiselect[0].options), 1)
            next(b for b in a.button if b.label == "Ver todas").click().run()
            self.assertEqual(len(a.multiselect[0].options), 2)
            next(b for b in a.button if b.label == "Solo con datos").click().run()
            a.selectbox(key="last_fy").set_value(2024).run()
            a.text_area[0].input("RYAAY").run()
            self.assertFalse(a.exception)
            self.assertFalse(a.get("download_button"))
            next(b for b in a.button if b.label == "Ver datos anuales de 2025").click().run()
            self.assertFalse(a.exception)
            self.assertEqual(a.sidebar.radio[-1].value, "Anual")
            self.assertEqual(a.dataframe[0].value.Ingresos.tolist(), ["13,948.5"])

    def test_live_alternative_excludes_cumulative_periods(self):
        data = pd.DataFrame([
            ("1", 2025, "9M", "us-gaap", "10"), ("2", 2026, "Q1", "us-gaap", "0"),
            ("3", 2024, "FY", "ifrs-full", "25"), ("4", 2025, "Q2", None, None),
        ], columns=["cik", "fiscal_year", "period", "taxonomy", "value"])
        self.assertEqual(other_periods(live_index(data), [2024], True),
                         {"2": (2026, True), "3": (2024, False)})
        self.assertFalse(other_periods(live_index(data.iloc[-1:]), [2025], True))

    def test_full_history_diagnosis_distinguishes_source_from_form(self):
        row = {"status": "sin_companyfacts", "value": None, "period": "FY"}
        self.assertEqual(coverage_gap([row], [], [], "2025-12-31"), "sin_companyfacts")
        row["status"] = "sin_10k_identificado"
        self.assertEqual(coverage_gap([row], [], [], "2025-12-31"), "sin_formulario_compatible")
        filings = [("id", "20-F", "2025-01-31", "2025-03-31")]
        extra = [row | {"status": "moneda_ifrs_incompatible"}]
        self.assertEqual(coverage_gap([row], extra, filings, "2025-12-31"), "moneda_ifrs_incompatible")
        extra[0].update(value="0", status="observado_ifrs")
        self.assertIsNone(coverage_gap([row], extra, filings, "2025-12-31"))

    def test_unchanged_sources_cannot_lose_one_account_even_if_totals_hold(self):
        with installed() as (folder, info), tempfile.TemporaryDirectory() as tmp:
            other = Path(tmp)
            for path in folder.glob("*.parquet"):
                (other / path.name).write_bytes(path.read_bytes())
            path = other / "annual.parquet"
            frame = pd.read_parquet(path)
            mask = frame.account.eq("contract_revenue") & frame.fiscal_year.eq(2025) & frame.period.eq("FY")
            frame.loc[mask, ["value", "status"]] = [None, "cuenta_ausente"]
            frame.to_parquet(path, index=False)
            with self.assertRaisesRegex(ValueError, "mismas fuentes"):
                summary(other, info, (folder, info))
            with patch("builtins.print"):
                report = summary(other, info | {"as_of": "2026-02-02"}, (folder, info))
                self.assertIn("| US GAAP | contract_revenue | 1 | 1 |", report)

    def test_foreign_quarterly_query_and_switch_to_annual(self):
        with installed():
            a = query("RYAAY")
            self.assertFalse(a.exception)
            self.assertIn("Solo anual IFRS", a.multiselect[0].options[-1])
            self.assertEqual(a.subheader[0].value, "Sin serie trimestral compatible")
            self.assertFalse(a.checkbox)
            self.assertFalse(a.get("download_button"))
            next(b for b in a.button if b.label == "Ver datos anuales IFRS").click().run()
            self.assertFalse(a.exception)
            self.assertEqual(a.sidebar.radio[-1].value, "Anual")
            self.assertEqual(a.dataframe[0].value.Ingresos.tolist(), ["—", "13,948.5"])
            self.assertEqual(a.dataframe[0].value.Moneda.tolist(), ["—", "EUR"])
            self.assertEqual([b.label for b in a.get("download_button")], ["Descargar CSV anual IFRS · EUR"])
            a.text_area[0].input("RYAAY, AAPL").run()
            self.assertFalse(a.exception)
            self.assertEqual(len(a.get("download_button")), 2)
            self.assertEqual(a.dataframe[-1].value.query("Empresa == 'RYAAY'").Ingresos.tolist(), ["—", "—"])
