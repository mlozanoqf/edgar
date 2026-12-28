"""Joint filing establishes a link, never identity, ticker ownership or continuity."""
import csv
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import pandas as pd
from streamlit.testing.v1 import AppTest

import financial_query
from annual_sources import current_snapshot
from build_annual_snapshot import build
from coverage_audit import coverage_index, search_index
from joint_history import JOINT_FILE, joint_filings, related_issuers
from snapshot_release import BUNDLE, audit_cofilers, install, package, validate


class SeparateRegistrants(unittest.TestCase):
    def test_exact_shared_filing_and_earlier_period_are_required(self):
        first = ("0000000001-25-000100", "10-K", "2024-12-31", "2025-03-01")
        early = ("0000000002-24-000100", "10-K", "2023-12-31", "2024-03-01")
        listed = {"1": [first]}
        older = [("1", [early, first]), ("2", [first]), ("3", [early, first])]
        for i in range(4):
            other = list(first)
            other[i] = "different"
            older.append((str(i + 4), [early, tuple(other)]))
        self.assertEqual(list(joint_filings(listed, older)), [("3", {"1": (first[2], first)})])

    def test_active_grid_unchanged_and_earlier_download_carries_only_second_cik(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            facts, subs, tickers = (root / name for name in ("facts.zip", "subs.zip", "tickers.json"))
            tickers.write_text(json.dumps({"0": {"cik_str": 1, "ticker": "NOW", "title": "Actual"}}))
            with zipfile.ZipFile(subs, "w") as s, zipfile.ZipFile(facts, "w") as f:
                for cik, years in [(1, (2025,)), (2, (2025, 2024, 2023))]:
                    reports = [(f"0000000001-{str(y+1)[-2:]}-000100", "10-K", f"{y}-12-31", f"{y+1}-02-01")
                               for y in years]
                    recent = dict(zip(("accessionNumber", "form", "reportDate", "filingDate"), zip(*reports)))
                    sub = {"cik": cik, "name": "Actual" if cik == 1 else "Otra", "sic": "3000",
                           "filings": {"recent": recent, "files": []}}
                    amounts = [dict(accn=acc, form=form, end=end, filed=day, fy=year, fp="FY", val=100*cik)
                               for year, (acc, form, end, day) in zip(years, reports)]
                    doc = {"cik": cik, "facts": {"us-gaap": {"Assets": {"units": {"USD": amounts}}}}}
                    s.writestr(f"CIK{cik:010}.json", json.dumps(sub))
                    f.writestr(f"CIK{cik:010}.json", json.dumps(doc))
            info = build(root, facts, subs, tickers, 2024, 2025, "2026-03-01", include_joint=True)
            current = "0000000001"
            self.assertEqual((info["issuers"], info["cofilers"]["issuers"]), (1, 1))
            self.assertEqual(related_issuers(info, current, [2025], ["FY"]), [])
            self.assertEqual(related_issuers(info, current, [2024], ["Q1"]), [])
            package(root, root)
            dest = root / "installed"
            install(dest, root / BUNDLE, json.loads((root / "current.json").read_text()))
            folder, meta = current_snapshot(dest)
            a, b = search_index(folder), coverage_index(folder)
            pd.testing.assert_frame_equal(a, b, check_dtype=False)
            self.assertEqual(set(a.cik), {current})
            export = financial_query.csv_for
            files = []

            def save(*args, **kwargs):
                data = export(*args, **kwargs)
                files.append(list(csv.DictReader(io.StringIO(data.decode("utf-8-sig")))))
                return data

            with (patch.dict(os.environ, {"EDGAR_SNAPSHOT_ROOT": str(dest)}),
                  patch.object(financial_query, "csv_for", new=save)):
                for key in ("SEC_USER_AGENT", "SEC_CONTACT_EMAIL"):
                    os.environ.pop(key, None)
                app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=30)
                app.query_params.update(ticker="NOW", desde="2024", hasta="2025")
                app.run()
                self.assertFalse(app.exception)
                self.assertEqual({r["cik"] for r in files[-1]}, {current})
                app.toggle[0].set_value(True).run()
                self.assertFalse(app.exception)
                self.assertEqual({r["cik"] for r in files[-1]}, {"0000000002"})
                self.assertEqual({r["ticker"] for r in files[-1]}, {""})
                self.assertEqual({r["joint_cik"] for r in files[-1]}, {current})
                self.assertEqual({r["value"] for r in files[-1] if r["value"]}, {"200"})
                app.toggle[0].set_value(False).run()
                self.assertEqual({r["value"] for r in files[-1] if r["value"]}, {"100"})
                old = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=30)
                old.query_params.update(desde="2024", hasta="2024")
                old.run()
                old.radio(key="selection_mode").set_value("Empresa").run()
                old.toggle(key="issuer_detail").set_value(True).run()
                self.assertFalse(old.exception)
                self.assertTrue(any("Historial separado de otro CIK" in label for label in old.multiselect[0].options))
                self.assertIn("0 con datos", " ".join(item.value for item in old.markdown))
            meta["cofilers"]["links"][current][0]["joint_cik"] = "0000000002"
            with self.assertRaises(ValueError):
                audit_cofilers(folder, meta)
            (folder / JOINT_FILE).write_bytes((folder / "annual.parquet").read_bytes())
            with self.assertRaises(ValueError):
                validate(folder, meta)
