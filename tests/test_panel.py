"""The all-company selector must return the exact intersection and never a partial download."""
import csv
from io import BytesIO, TextIOWrapper
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, Mock, patch
from zipfile import ZipFile

import duckdb
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

from annual_data import ACCOUNTS, BASIC
from annual_sources import current_snapshot
from build_annual_snapshot import build
from panel_export import panel_zip, source_rows
from panel_index import FILE, eligibility
from panel_selection import continuous, fiscal_grid, select_panel
from history_export import history_zip
from history_index import FILE as HISTORY
from history_query import Query, display_rows, select_companies
from release_data import history_file, series_file
from statement_charts import chart_data, chart_spec
from snapshot_release import BUNDLE, digest, install, package


QUARTERS = fiscal_grid(2025, 2025, True)
ANNUAL = fiscal_grid(2025, 2025, False)
SAMPLES = json.loads(Path(__file__).with_name("fixtures").joinpath("statement_periods.json").read_text())


def sample_release(root):
    archive = root / "facts.zip"
    reports = root / "subs.zip"
    lookup = root / "tickers.json"
    tickers = {}
    with ZipFile(archive, "w") as facts, ZipFile(reports, "w") as subs:
        for ticker, sic in (("AAPL", "3571"), ("WMT", "5331"), ("JPM", "6021")):
            sample = SAMPLES[ticker]
            cik = int(sample["companyfacts"]["cik"])
            name = f"CIK{cik:010}.json"
            facts.writestr(name, json.dumps(sample["companyfacts"]))
            subs.writestr(name, json.dumps({"cik": cik, "sic": sic, "sicDescription": ticker,
                                           "filings": {"recent": sample["recent"], "files": []}}))
            tickers[str(len(tickers))] = {"cik_str": cik, "ticker": ticker, "title": ticker}
    lookup.write_text(json.dumps(tickers))
    build(root / "original", archive, reports, lookup, 2024, 2025, "2026-12-10")
    package(root / "original", root)
    install(root / "installed", root / BUNDLE, json.loads((root / "current.json").read_text()))
    return current_snapshot(root / "installed")


def read_csv(archive, name):
    with TextIOWrapper(archive.open(name), encoding="utf-8-sig", newline="") as text:
        return list(csv.DictReader(text))


class CompletePanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.folder, cls.info = sample_release(Path(tmp.name))
        cls.issuers = pd.read_parquet(cls.folder / "issuers.parquet")
        cls.index = cls.folder / FILE
        cls.codes = dict(zip(cls.issuers.ticker, cls.issuers.cik))

    def select(self, accounts=("assets", "revenue"), periods=QUARTERS):
        return select_panel(self.index, self.info, accounts, periods)

    def test_exact_intersection_stock_flow_and_alerts(self):
        # The WMT example reports amounts but switches definitions. JPM has assets only.
        for periods in (QUARTERS, ANNUAL):
            assets = self.select(("assets",), periods)
            self.assertEqual(set(assets.sources), set(self.codes.values()))
            self.assertTrue(all(s[1] is None for rows in assets.sources.values() for s in rows))
            self.assertEqual(set(self.select(("assets", "revenue"), periods).sources), {self.codes["AAPL"]})
            self.assertEqual(self.select(BASIC, periods).rows, 0)
        self.assertEqual(self.select(("assets",), fiscal_grid(2024, 2025, True)).rows, 0)
        self.assertEqual(self.select(("assets",), fiscal_grid(2024, 2025, True)[3:6]).rows, 9)

    def test_cannot_skip_quarters_or_mix_frequencies(self):
        for accounts, periods in (((), QUARTERS), (("assets", "assets"), QUARTERS), (("unknown",), ANNUAL),
                                  (BASIC, ()), (BASIC, QUARTERS[::2]), (BASIC, QUARTERS + ANNUAL),
                                  (BASIC, ((2026, "FY"),)), (BASIC, ((2025, "H1"),))):
            with self.subTest(periods=periods, accounts=accounts), self.assertRaises(ValueError):
                self.select(accounts, periods)

    def test_controls_and_unassigned_filings(self):
        first = ("1", 2025, "Q1", "a", "2025-01-01", "2025-03-31", None)
        second = ("1", 2025, "Q2", "b", "2025-04-01", "2025-06-30", None)
        self.assertTrue(continuous([first, second], ["2024-03-31"], True))
        self.assertFalse(continuous([first, second], ["2025-04-22"], True))
        for rest in (("b", "2025-04-02", "2025-06-30", None), ("a", *second[4:]),
                     ("b", None, "2025-06-30", None), (*second[3:-1], "2025-04-01")):
            self.assertFalse(continuous([first, (*second[:3], *rest)], [], True))
        self.assertFalse(continuous([(*first[:-1], "2025-02-05")], [], True))
        self.assertFalse(continuous([first, (*second[:4], None, "2025-12-31", None)], [], False))

    def test_genuine_zero_is_usable_while_missing_and_alert_are_excluded(self):
        row = dict(cik="1", fiscal_year=2025, period="FY", account="assets", accession="a", start=None,
                   end="2025-12-31", unit="USD", status="observado", estado_dato="Reportado", revision=None,
                   value="0", control_report_date=None)
        grid = eligibility(pd.DataFrame([row, dict(row, account="equity", value=None, estado_dato="Faltante"),
                                         dict(row, account="cash", revision="Diferencia", estado_dato="Revisar")]))
        self.assertTrue(grid.assets.item())
        self.assertFalse(grid.equity.item() or grid.cash.item())
        with self.assertRaises(ValueError):
            eligibility(pd.DataFrame([dict(row, unit="EUR")]))

    def test_read_back_each_quarter_and_all_inputs_to_q4(self):
        plan = self.select()
        companies = self.issuers.loc[self.issuers.cik.isin(plan.sources)]
        with ZipFile(BytesIO(panel_zip(self.folder, self.info, plan, companies))) as z:
            self.assertIsNone(z.testzip())
            panel, facts = read_csv(z, "panel.csv"), read_csv(z, "fuentes.csv")
        self.assertEqual([r["period"] for r in panel], ["Q1", "Q2", "Q3", "Q4"])
        self.assertEqual(len(facts), 8)
        self.assertEqual(panel[1]["Ingresos"], "95359000000")
        self.assertEqual(panel[1]["start"], "2024-12-29")
        for r in facts:
            pos = int(r["period"][1]) - 1
            self.assertEqual(r["value"], panel[pos][ACCOUNTS[r["account"]][0]])
            self.assertEqual(r["cik"], self.codes["AAPL"])
            self.assertEqual(r["unit"], "USD")
            self.assertEqual(r["revision"], "")
            self.assertEqual(r["source_version"], self.info["version"])
            self.assertTrue(r["filing_url"] and r["accession"])
        q4 = next(r for r in facts if r["period"] == "Q4" and r["account"] == "revenue")
        self.assertEqual(q4["estado_dato"], "Calculado")
        self.assertTrue(q4["ytd_accession"] and q4["ytd_tag"])
        self.assertEqual(int(q4["value"]), int(q4["annual_value"]) - int(q4["ytd_value"]))

    def test_refuse_partial_duplicate_or_incompatible_download(self):
        plan = self.select(("assets",), ANNUAL)
        for fault in ("missing", "duplicate", "unit", "quality_flag", "accession", "value"):
            def invalid(folder, selection, names, fields):
                rows = list(source_rows(folder, selection, names, fields))
                if fault == "missing":
                    rows.pop()
                elif fault == "duplicate":
                    rows.append(rows[0])
                else:
                    row = list(rows[0])
                    row[fields.index(fault)] = "NaN" if fault == "value" else "invalid"
                    rows[0] = tuple(row)
                return rows

            with self.subTest(fault=fault), patch("panel_export.source_rows", invalid), self.assertRaises(ValueError):
                panel_zip(self.folder, self.info, plan, self.issuers)
        with self.assertRaises(ValueError):
            panel_zip(self.folder, dict(self.info, version="stale"), plan, self.issuers)
        with self.assertRaises(ValueError):
            panel_zip(self.folder, self.info, self.select(), self.issuers)

    def test_index_must_match_source_and_cutoff(self):
        self.assertEqual(series_file(self.folder, remote=False), (self.index, self.info["series_sha256"]))
        for change in ({"as_of": "2026-12-11"}, {"file_hashes": {}}, {"unassigned_xbrl": {"1": []}}):
            with self.assertRaises(ValueError):
                select_panel(self.index, self.info | change, BASIC, ANNUAL)
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp)
            (copy / "manifest.json").write_text(json.dumps(self.info))
            (copy / FILE).write_bytes(b"truncated")
            with self.assertRaises(ValueError):
                series_file(copy, remote=False)

    def test_preexisting_release_fetches_only_its_own_verified_index(self):
        data = self.index.read_bytes()
        release = Mock()
        tag = "sec-" + self.info["version"]
        entry = {"name": FILE, "size": len(data), "digest": "sha256:" + digest(self.index)}
        release.json.return_value = {"tag_name": tag, "assets": [entry]}
        download = MagicMock()
        stream = download.__enter__.return_value
        with tempfile.TemporaryDirectory() as tmp, patch("release_data.requests.get") as get:
            copy = Path(tmp)
            info = self.info.copy()
            info.pop("series_sha256")
            (copy / "manifest.json").write_text(json.dumps(info))
            with self.assertRaises(ValueError):
                series_file(copy, remote=False)
            get.assert_not_called()
            for payload in (data[:-1], data + b"!", b"!" + data[1:]):
                stream.iter_content.return_value = [payload]
                get.side_effect = [release, download]
                with self.assertRaises(ValueError):
                    series_file(copy, remote=True)
                self.assertFalse((copy / FILE).exists())
            get.side_effect = [release, download]
            stream.iter_content.return_value = [data]
            target, sha = series_file(copy, remote=True)
            self.assertEqual(sha, self.info["series_sha256"])
            self.assertEqual(target.read_bytes(), data)
            self.assertIn(f"/{tag}/{FILE}", get.call_args.args[0])
            release.json.return_value = {"tag_name": "wrong", "assets": [entry]}
            get.side_effect = [release]
            with self.assertRaises(ValueError):
                series_file(copy, remote=True)

    def test_streamlit_updates_the_list_and_the_actual_zip(self):
        app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=15)
        app.query_params.update(modo="panel", desde="2025", hasta="2025", frecuencia="trimestral")
        with (patch.dict(os.environ, {"EDGAR_SNAPSHOT_ROOT": str(self.folder.parent)}),
              patch.object(st, "download_button", wraps=st.download_button) as button):
            app.run()
            self.assertFalse(app.exception or app.error)
            self.assertFalse(app.dataframe or app.get("download_button"))
            app.multiselect(key="panel_balance").set_value(["assets"])
            app.multiselect(key="panel_income").set_value([]).run()
            self.assertEqual(set(app.dataframe[0].value.Ticker), set(self.codes))
            app.radio(key="selection_mode").set_value("Industria SIC").run()
            app.selectbox(key="panel_sic").select("6021").run()
            self.assertEqual(app.dataframe[0].value.Ticker.to_list(), ["JPM"])
            with ZipFile(BytesIO(button.call_args.kwargs["data"]())) as z:
                rows = read_csv(z, "panel.csv")
                self.assertEqual(len(rows), 4)
                self.assertEqual({r["ticker"] for r in rows}, {"JPM"})
                self.assertTrue(all(r["Activos totales"] and not r["start"] for r in rows))
            app.selectbox(key="panel_from_q").select("2024 T4").run()
            app.radio(key="panel_frequency").set_value("Anual").run()
            self.assertEqual(app.selectbox(key="panel_from_a").value, "2024")
            self.assertEqual(app.selectbox(key="panel_to_a").value, "2025")
            app.selectbox(key="panel_from_a").select("2025")
            app.selectbox(key="panel_to_a").select("2024").run()
            self.assertTrue(app.warning)
            self.assertFalse(app.get("download_button") or app.dataframe)
            app.selectbox(key="panel_to_a").select("2025")
            app.multiselect(key="panel_balance").set_value([]).run()
            self.assertTrue(app.info)
            self.assertFalse(app.get("download_button") or app.dataframe)
            app.button[0].click().run()
            self.assertEqual(tuple(app.multiselect(key="panel_balance").value), BASIC[:4])
            self.assertFalse(app.get("download_button") or app.exception or app.error)

    def test_history_uses_each_issuers_own_first_and_last_selected_observations(self):
        history, sha = history_file(self.folder, remote=False)
        self.assertEqual(sha, self.info["history_sha256"])
        grid = fiscal_grid(2024, 2025, True)
        query = Query(("assets", "revenue"), grid, True, False)
        firms, plan = select_companies(self.info, query, self.issuers, self.index, history)
        self.assertIsNone(plan)
        self.assertEqual(set(firms.lo), {3})
        self.assertEqual(set(firms.hi), {7})
        self.assertEqual((firms.rows.sum(), firms.observed.sum(), firms.missing.sum(), firms.alerts.sum()),
                         (15, 23, 7, 4))
        displayed = display_rows(history, self.info, query, firms)
        self.assertEqual(displayed.estado_dato.eq("Faltante").sum(), 7)
        with ZipFile(BytesIO(history_zip(history, self.info, query, firms))) as z:
            self.assertIsNone(z.testzip())
            panel, sources = read_csv(z, "panel.csv"), read_csv(z, "fuentes.csv")
        self.assertEqual(len(panel), 15)
        self.assertEqual(sum(not row["Ingresos"] for row in panel), 7)
        self.assertEqual(len(sources), 23)
        self.assertEqual(sum(bool(r["revision"]) for r in sources), 4)
        self.assertTrue(all(r["unit"] == "USD" and r["filing_url"] for r in sources))
        for r in sources:
            row = next(x for x in panel if (x["cik"], x["fiscal_year"], x["period"]) ==
                       (r["cik"], r["fiscal_year"], r["period"]))
            self.assertEqual(row[r["cuenta"]], r["value"])
        with self.assertRaisesRegex(duckdb.InvalidInputException, "El historial no corresponde"):
            history_zip(history, self.info, query, firms.assign(alerts=0))

    def test_strict_history_never_shrinks_past_an_alert_or_a_missing_cell(self):
        grid = fiscal_grid(2024, 2025, True)
        for accounts, tickers in [(("assets", "revenue"), []), (("revenue",), ["AAPL"]),
                                  (("assets",), ["AAPL", "JPM", "WMT"])]:
            query = Query(accounts, grid, True, True)
            firms, _ = select_companies(self.info, query, self.issuers, self.index, self.folder / HISTORY)
            self.assertEqual(sorted(firms.ticker), tickers)
            if accounts == ("revenue",):
                self.assertEqual((firms.lo.item(), firms.hi.item()), (4, 7))
        with self.assertRaises(ValueError):
            Query(("assets",), QUARTERS, True, False).validate(self.info)
        info = dict(self.info, first_year=1990, last_year=2027)
        with self.assertRaises(ValueError):
            Query(("assets",), ((2008, "FY"),), False, True).validate(info)
        Query(("assets",), fiscal_grid(2026, 2026, True)[:3], False, True).validate(info)

    def test_graph_never_interpolates_gaps_or_control_changes(self):
        frame = pd.DataFrame(dict(
            cik=["1"] * 4, ticker=["A"] * 4, account=["assets"] * 4, fiscal_year=[2026] * 4,
            period=["Q1", "Q2", "Q3", "Q4"], end=["2026-03-31", None, "2026-09-30", "2026-12-31"],
            value=["0", None, "1250000.25", "2200"], control_report_date=[None, None, None, "2026-10-31"],
            estado_dato=["Reportado", "Faltante", "Calculado", "Revisar"]))
        data = chart_data(frame, ["assets"])
        self.assertEqual(data.tramo.nunique(), 3)
        self.assertEqual(data.exacto.tolist(), ["0", "1250000.25", "2200"])
        self.assertEqual(data.millones.tolist(), [0, 1.25000025, .0022])
        self.assertEqual(chart_spec(data.iloc[:1], ["2026 T1"])["mark"]["type"], "bar")
        self.assertIn("layer", chart_spec(data, data.periodo.tolist()))

    def test_streamlit_history_and_chart_keep_selection_and_range(self):
        app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=15)
        app.query_params.update(desde="1990", hasta="2025", frecuencia="trimestral")
        with patch.dict(os.environ, {"EDGAR_SNAPSHOT_ROOT": str(self.folder.parent)}):
            app.run()
            self.assertEqual(app.selectbox(key="panel_from_q").value, "2024 T1")
            app.selectbox(key="panel_from_q").select("2025 T2").run()
            app.multiselect(key="panel_balance").set_value(["assets"])
            app.multiselect(key="panel_income").set_value(["revenue"]).run()
            app.segmented_control(key="panel_range").set_value("Todo el historial").run()
            self.assertFalse(app.checkbox(key="clean_history").value)
            self.assertEqual(len(app.dataframe[0].value), 3)
            app.segmented_control(key="panel_view").set_value("Tabla").run()
            self.assertEqual(len(app.dataframe[0].value), 15)
            app.segmented_control(key="panel_view").set_value("Gráficos").run()
            self.assertTrue(app.get("vega_lite_chart"))
            app.multiselect(key="panel_income").set_value([]).run()
            self.assertEqual(app.selectbox(key="chart_metric").value, "assets")
            app.segmented_control(key="panel_range").set_value("Rango").run()
            self.assertEqual(app.selectbox(key="panel_from_q").value, "2025 T2")
            self.assertTrue(app.checkbox(key="clean_range").value)
            self.assertFalse(app.error or app.exception)
