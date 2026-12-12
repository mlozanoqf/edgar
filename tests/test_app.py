"""Offline end-to-end check of the live-only URL with a real SEC fixture."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

import annual_sources
import snapshot_release


class AppTests(unittest.TestCase):
    def test_direct_url_never_requests_a_release(self):
        sample = json.loads(Path(__file__).with_name("fixtures").joinpath("statement_periods.json").read_text())["WMT"]
        cik = sample["companyfacts"]["cik"]

        def catalog(contact, folder):
            self.assertIsNone(folder)
            return pd.DataFrame([dict(cik=str(cik).zfill(10), ticker="WMT", company="Walmart", sic=None)])

        def load(url, contact):
            if "companyfacts" in url:
                return sample["companyfacts"]
            return {"cik": cik, "filings": {"recent": sample["recent"], "files": []}}

        with (tempfile.TemporaryDirectory() as tmp,
              patch.dict(os.environ), patch.object(annual_sources, "DEFAULT_ROOT", Path(tmp)),
              patch.object(annual_sources, "valid_contact", return_value=True),
              patch.object(annual_sources, "live_catalog", catalog), patch.object(annual_sources, "get_json", load),
              patch.object(snapshot_release, "refresh", side_effect=AssertionError("Unexpected download")) as fetch):
            os.environ.pop("EDGAR_SNAPSHOT_ROOT", None)
            app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=15)
            app.query_params["fuente"] = "sec"
            app.run()
            self.assertFalse(app.exception)
            self.assertTrue(app.sidebar.toggle[0].value)
            app.text_area[0].input("WMT").run()
            app.sidebar.selectbox[0].set_value(2025).run()
            app.sidebar.selectbox[1].set_value(2025).run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            row = app.dataframe[0].value.iloc[0]
            self.assertEqual((row["Empresa"], row["Ingresos"], row["Activos totales"]), ("WMT", "—", "260,823"))
            fetch.assert_not_called()
            self.assertFalse(list(Path(tmp).iterdir()))
