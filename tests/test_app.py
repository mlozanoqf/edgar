"""Offline end-to-end checks with reduced SEC filings, including Amazon's Q4."""
from contextlib import contextmanager
from datetime import date
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
import requests
from streamlit import cache_data
from streamlit.testing.v1 import AppTest

import annual_sources
import snapshot_release
from annual_data import ACCOUNTS, QUARTERS, extract_statements, statement_filings
from financial_query import account_coverage, live_coverage


SAMPLES = json.loads(Path(__file__).with_name("fixtures").joinpath("statement_periods.json").read_text())


@contextmanager
def direct_app(ticker, year="2025", *, unavailable=False, classification=None):
    # AppTest sessions share Streamlit's data cache. A previous successful
    # response must never mask a network failure in an independent fixture.
    cache_data.clear()
    samples = {str(s["companyfacts"]["cik"]).zfill(10): s for s in SAMPLES.values()}
    issuers = pd.DataFrame([dict(cik=str(s["companyfacts"]["cik"]).zfill(10),
                                 ticker=t, company=t, sic=None) for t, s in SAMPLES.items()])

    def catalog(contact, folder):
        assert folder is None
        return issuers

    def load(url, contact):
        if unavailable == "index":
            response = requests.Response()
            response.status_code = 404
            raise requests.HTTPError(response=response)
        if unavailable:
            raise requests.Timeout()
        cik = url.split("CIK")[-1].split(".")[0]
        sample = samples[cik]
        if "companyfacts" in url:
            return sample["companyfacts"]
        result = {"cik": cik, "filings": {"recent": sample["recent"], "files": []}}
        if classification:
            result["sic"], result["sicDescription"] = classification
        return result

    with (tempfile.TemporaryDirectory() as tmp,
          patch.dict(os.environ), patch.object(annual_sources, "DEFAULT_ROOT", Path(tmp)),
          patch.object(annual_sources, "valid_contact", return_value=True),
          patch.object(annual_sources, "live_catalog", catalog), patch.object(annual_sources, "get_json", load),
          patch.object(snapshot_release, "refresh", side_effect=AssertionError("Unexpected download")) as fetch):
        os.environ.pop("EDGAR_SNAPSHOT_ROOT", None)
        app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=15)
        app.query_params.update(fuente="sec", ticker=ticker, desde=year, hasta=year)
        app.run()
        app.button[0].click().run()
        yield app
        fetch.assert_not_called()
        assert not list(Path(tmp).iterdir())


class AppTests(unittest.TestCase):
    def test_show_the_sec_classification_instead_of_the_account_template(self):
        with direct_app("TOL", "2021", classification=("6199", "Finance Services")) as app:
            for freq in ("Anual", "Trimestral"):
                if app.sidebar.radio[1].value != freq:
                    app.sidebar.radio[1].set_value(freq).run()
                self.assertFalse(app.exception or app.error)
                labels = [c.value for c in app.caption]
                self.assertEqual(sum("SIC actual 6199 (Finance Services)" in v for v in labels), 1)
                self.assertFalse(any("Crédito" in v for v in labels))
                self.assertTrue(app.get("download_button"))

    def test_current_sic_requires_one_unambiguous_code(self):
        from app import sic_caption

        base = pd.DataFrame({"sic": ["6199"] * 2, "sicDescription": ["Finance Services"] * 2})
        self.assertEqual(sic_caption(base), "SIC actual 6199 (Finance Services)")
        for value in ("6021", "0", "0000", "", None, pd.NA):
            self.assertEqual(sic_caption(base.assign(sic=["6199", value])), "")
        for missing in (None, "0000", "0", " ", "-123", "12345", "6199a", pd.NA):
            self.assertEqual(sic_caption(base.assign(sic=missing)), "")
        self.assertEqual(sic_caption(base.assign(sicDescription=["One", "Two"])), "SIC actual 6199")
        self.assertEqual(sic_caption(base.drop(columns="sicDescription")), "SIC actual 6199")
        self.assertEqual(sic_caption(base.drop(columns="sic")), "")
        self.assertEqual(sic_caption(base.iloc[:0]), "")

    def test_full_history_shortcut_respects_selection_and_keeps_empty_quarters(self):
        with direct_app("TOL", "2021") as app:
            self.assertTrue(any("Ejercicio fiscal 2021 · Anual" in c.value for c in app.caption))
            self.assertTrue(any("1 observación por cuenta" in c.value for c in app.caption))
            app.sidebar.radio[1].set_value("Trimestral").run()
            self.assertTrue(any("4 observaciones por cuenta" in c.value for c in app.caption))
            self.assertEqual(app.selectbox(key="first_fy").value, 2021)
            self.assertEqual(len(app.dataframe[0].value), 4)
            button = app.button(key="full_history")
            self.assertEqual(button.label, "Ver historial 2020–2021")
            button.click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.selectbox(key="first_fy").value, 2020)
            self.assertEqual(app.selectbox(key="last_fy").value, 2021)
            self.assertTrue(any("Ejercicios fiscales 2020–2021" in c.value for c in app.caption))
            self.assertEqual(app.radio(key="frequency").value, "Trimestral")
            self.assertFalse(any(b.key == "full_history" for b in app.button))
            self.assertTrue(app.get("download_button"))
            data = app.dataframe[0].value
            self.assertEqual(len(data), 8)
            self.assertEqual(data["Ingresos"].iloc[:3].tolist(), ["—"] * 3)
            self.assertEqual(data["Ingresos"].iloc[4], "1,563.376")

    def test_live_foreign_404_retains_blank_rows_and_network_errors_block_download(self):
        from tests.test_ifrs import CIK, fixture
        import financial_query

        sub, facts = fixture()
        missing = "0000000003"
        companies = pd.DataFrame([dict(cik=c, ticker=t, company=t, sic=None)
                                  for c, t in ((CIK, "RYAAY"), (missing, "NOFACTS"))])
        outputs = []
        export = financial_query.ifrs_export
        failure = 404

        def capture(frame):
            outputs.append(export(frame))
            return outputs[-1]

        def load(url, contact):
            if missing in url:
                if "companyfacts" in url:
                    response = requests.Response()
                    response.status_code = failure
                    raise requests.HTTPError(response=response)
                return sub | {"cik": missing}
            return facts if "companyfacts" in url else sub

        cache_data.clear()
        self.addCleanup(cache_data.clear)
        with (tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ),
              patch.object(annual_sources, "DEFAULT_ROOT", Path(tmp)),
              patch.object(annual_sources, "valid_contact", return_value=True),
              patch.object(annual_sources, "live_catalog", lambda contact, folder: companies),
              patch.object(annual_sources, "get_json", load), patch.object(financial_query, "ifrs_export", capture)):
            os.environ.pop("EDGAR_SNAPSHOT_ROOT", None)
            app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=30)
            app.query_params.update(fuente="sec", ticker="RYAAY", desde="2025", hasta="2025")
            app.run()
            app.text_area[0].input("RYAAY NOFACTS").run()
            next(b for b in app.button if b.label == "Consultar la SEC").click().run()
            self.assertFalse(app.exception or app.error)
            self.assertEqual(len(outputs[-1]), 2 * len(financial_query.IFRS_ACCOUNTS))
            blanks = outputs[-1].loc[outputs[-1].cik.eq(missing)]
            self.assertEqual(len(blanks), len(financial_query.IFRS_ACCOUNTS))
            self.assertTrue(blanks.status.eq("sin_companyfacts").all())
            self.assertTrue(blanks.value.isna().all() and blanks.unit.isna().all())
            failure = 503
            cache_data.clear()
            next(b for b in app.button if b.label == "Consultar la SEC").click().run()
            self.assertFalse(app.exception)
            self.assertTrue(app.error)
            self.assertFalse(app.get("download_button"))

    def test_cutoff_changes_only_the_available_filings_never_the_requested_panel(self):
        with direct_app("TOL", "2021") as app:
            today = app.date_input[0].value
            app.selectbox(key="last_fy").set_value(2025).run()
            app.sidebar.radio[1].set_value("Trimestral").run()
            self.assertEqual(len(app.dataframe[0].value), 20)
            for day in (date(2022, 3, 18), today):
                app.date_input[0].set_value(day).run()
                self.assertFalse(app.get("download_button"))
                self.assertEqual(app.selectbox(key="first_fy").value, 2021)
                self.assertEqual(app.selectbox(key="last_fy").value, 2025)
                next(b for b in app.button if b.label == "Consultar la SEC").click().run()
                self.assertFalse(app.exception)
                data = app.dataframe[0].value
                self.assertEqual(len(data), 20)
                self.assertEqual(data["Ingresos"].iloc[0], "1,563.376")
                if day.year == 2022:
                    self.assertEqual(data["Ingresos"].iloc[-1], "—")

    def test_live_results_expire_when_fiscal_rules_change(self):
        with direct_app("WMT") as app:
            self.assertTrue(app.get("download_button"))
            with patch("period_evidence.FISCAL_POLICY", 999):
                app.run()
                self.assertFalse(app.exception)
                self.assertFalse(app.get("download_button"))
                self.assertIn("Consultar la SEC", app.info[0].value)

    def test_live_results_expire_when_new_statement_evidence_is_installed(self):
        from statement_evidence import INDEX_FILE, INDEX_POLICY
        with direct_app("WMT") as app, tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(app.get("download_button"))
            path = Path(tmp) / INDEX_FILE
            path.write_bytes(b"new evidence")
            meta = {"presentation": {"policy": INDEX_POLICY, "sha256": snapshot_release.digest(path)}}
            with patch.object(annual_sources, "current_snapshot", return_value=(path.parent, meta)):
                app.run()
                self.assertFalse(app.exception)
                self.assertFalse(app.get("download_button"))
                self.assertIn("Consultar la SEC", app.info[0].value)

    def test_failed_request_disables_download_instead_of_reporting_gaps(self):
        for failure in (True, "index"):
            with self.subTest(failure=failure), direct_app("TOL", "2021", unavailable=failure) as app:
                self.assertFalse(app.exception)
                self.assertIn("No se pudo verificar", app.error[0].value)
                self.assertFalse(app.get("download_button"))
                self.assertFalse(app.dataframe)

    def test_live_reconciliation_uses_only_verified_precision_and_refreshes_on_change(self):
        from precision_index import FILE, POLICY
        with direct_app("WMT") as app, tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / FILE
            path.write_bytes(b"unverified metadata")
            proof = {"policy": POLICY, "sha256": "0"*64}
            with patch.object(annual_sources, "current_snapshot", return_value=(path.parent, {"precision": proof})):
                app.run()
                self.assertFalse(app.exception)
                self.assertTrue(app.get("download_button"))
                proof["sha256"] = snapshot_release.digest(path)
                app.run()
                self.assertFalse(app.exception)
                self.assertFalse(app.get("download_button"))
                self.assertIn("Consultar la SEC", app.info[0].value)

    def test_toll_brothers_uses_all_four_standalone_quarters(self):
        with direct_app("TOL", "2021") as app:
            app.sidebar.radio[1].set_value("Trimestral").run()
            self.assertFalse(app.exception)
            self.assertNotIn("Ajustar trimestres", [e.label for e in app.expander])
            self.assertFalse(app.sidebar.checkbox)
            data = app.dataframe[0].value
            self.assertEqual(data["Ingresos"].tolist(), ["1,563.376", "1,930.124", "2,255.481", "3,041.38 *"])
            self.assertEqual(data["Cierre"].tolist(), ["2021-01-31", "2021-04-30", "2021-07-31", "2021-10-31"])
            self.assertNotIn(ACCOUNTS["contract_revenue_incl_tax"][0], [c.label for c in app.checkbox])
            app.get("segmented_control")[0].set_value("Fuentes").run()
            source = app.dataframe[0].value
            first = source[source.cuenta.eq("Ingresos")].iloc[0]
            self.assertEqual(first.reported_fp, "FY")
            self.assertIn("10-Q", first.period_evidence)
            self.assertEqual(first.definicion_ingresos, ACCOUNTS["contract_revenue_incl_tax"][0])

    def test_direct_url_never_requests_a_release(self):
        with direct_app("WMT") as app:
            self.assertFalse(app.exception)
            self.assertFalse(app.toggle)
            row = app.dataframe[0].value.iloc[0]
            self.assertEqual((row["Empresa"], row["Ingresos"], row["Activos totales"]), ("WMT", "680,985", "260,823"))
            labels = {c.label for c in app.checkbox}
            self.assertNotIn(ACCOUNTS["revenues_total"][0], labels)
            self.assertIn(ACCOUNTS["contract_revenue"][0], labels)

    def test_amazon_all_four_distinct_income_accounts_are_visible(self):
        with direct_app("AMZN") as app:
            app.sidebar.radio[1].set_value("Trimestral").run()
            self.assertFalse(app.exception)
            labels = {c.label for c in app.checkbox}
            for key in ("revenue", "income_tax", "operating_income", "net_income"):
                self.assertIn(ACCOUNTS[key][0], labels)
            self.assertNotIn(ACCOUNTS["contract_revenue"][0], labels)
            data = app.dataframe[0].value
            self.assertEqual(data.iloc[-1]["Ingresos"], "213,386 *")
            self.assertNotIn("Pasivos totales", data)
            self.assertFalse(app.checkbox(key="pick_liabilities").value)
            next(b for b in app.button if b.label == "Elegir las completas").click().run()
            data = app.dataframe[0].value
            self.assertNotIn("Pasivos totales", data)
            self.assertEqual(data.iloc[-1]["Impuesto a las utilidades"], "4,946 *")
            for key in ("revenue", "income_tax", "operating_income", "net_income"):
                self.assertTrue(app.checkbox(key="pick_" + key).value)
            app.checkbox(key="pick_income_tax").uncheck().run()
            self.assertNotIn("Impuesto a las utilidades", app.dataframe[0].value)
            app.checkbox(key="pick_liabilities").check().run()
            self.assertIn("Pasivos totales", app.dataframe[0].value)
            self.assertEqual(app.dataframe[0].value["Pasivos totales"].tolist(), ["—"] * 4)
            self.assertFalse(app.exception)

    def test_bulk_and_live_collapse_only_the_same_complete_tag(self):
        amzn = SAMPLES["AMZN"]
        facts = amzn["companyfacts"]
        data = pd.DataFrame(extract_statements(facts["cik"], facts, statement_filings(amzn["recent"]),
                                               [2025], ACCOUNTS, "2026-12-10"))
        direct = live_coverage(data, QUARTERS)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            data.to_parquet(path / "annual.parquet", index=False)
            stored = annual_sources.snapshot_coverage(path, data.cik.unique(), [2025], QUARTERS)
        for source in (direct, stored):
            counts, alias = account_coverage(source, 4)
            self.assertEqual(alias, "contract_revenue")
            self.assertEqual(counts.at["revenue", "calculated"], 1)
            self.assertEqual(counts.at["liabilities", "available"], 0)
        data.loc[data.account.eq("revenue") & data.period.eq("Q1"), "tag"] = "Revenues"
        self.assertIsNone(account_coverage(live_coverage(data, QUARTERS), 4)[1])
