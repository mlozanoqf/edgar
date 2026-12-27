import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import pandas as pd
import requests

from annual_data import ACCOUNTS, annual_filings, extract_annual
from annual_sources import current_snapshot, issuer_catalog, issuer_source_hash, live_rows, snapshot_rows
from build_annual_snapshot import build


class AnnualTests(unittest.TestCase):
    def setUp(self):
        sample = json.loads(Path(__file__).with_name("fixtures").joinpath("apple_annual.json").read_text())
        self.sub = sample["submissions"]
        self.block = self.sub["filings"]["recent"]
        self.facts = sample["companyfacts"]
        self.us = self.facts["facts"]["us-gaap"]
        self.tag = ACCOUNTS["revenue"][2][0]
        self.cutoff = "2026-02-01"

    def extract(self, accounts=("revenue",), years=(2025,)):
        return extract_annual(320193, self.facts, annual_filings(self.block), years, accounts, self.cutoff)

    def test_filing_comparatives_and_view_invariance(self):
        row, = self.extract()
        self.assertEqual((row["value"], row["start"], row["end"], row["accession"]),
                         ("416161000000", "2024-09-29", "2025-09-27", "0000320193-25-000079"))
        panel = self.extract(("assets", "revenue"), (2024, 2025))
        self.assertEqual([r for r in panel if r["account"] == "revenue" and r["fiscal_year"] == 2025], [row])
        self.assertEqual(panel[1]["value"], "391035000000")

    def test_foreign_unit_missing_zero_and_ambiguity(self):
        units = self.us[self.tag]["units"]
        units["EUR"] = units.pop("USD")
        self.assertEqual(self.extract()[0]["status"], "unidad_incompatible")
        self.assertIsNone(self.extract()[0]["value"])
        self.assertEqual(self.extract(("cash",))[0]["status"], "cuenta_ausente")
        fact = next(f for f in units["EUR"] if f.get("val") == 416161000000)
        units["USD"] = [fact | {"val": 0}]
        self.assertEqual(self.extract()[0]["value"], "0")
        units["USD"].append(fact)
        self.assertEqual(self.extract()[0]["status"], "valor_ambiguo")

    def test_amendments_and_cutoff(self):
        accession = "0000320193-26-000001"
        for key, val in zip(("accessionNumber", "form", "reportDate", "filingDate"),
                            (accession, "10-K/A", "2025-09-27", "2026-01-01")):
            self.block[key].append(val)
        self.assertEqual(self.extract()[0]["form"], "10-K")
        facts = self.us[self.tag]["units"]["USD"]
        fact = next(f for f in facts if f.get("val") == 416161000000)
        facts.append(fact | {"accn": accession, "form": "10-K/A", "filed": "2026-01-01", "val": 10})
        revenue, assets = self.extract(("revenue", "assets"))
        self.assertEqual((revenue["accession"], revenue["value"]), (accession, "10"))
        self.assertEqual(assets["status"], "cuenta_ausente")
        self.cutoff = "2025-12-31"
        self.assertEqual(self.extract()[0]["value"], "416161000000")

    def test_fiscal_year_label_can_differ_from_closing_calendar_year(self):
        for f in self.us[self.tag]["units"]["USD"] + self.us["Assets"]["units"]["USD"]:
            f["fy"] -= 1
        self.assertEqual(self.extract(years=(2024,))[0]["end"], "2025-09-27")

    def test_missing_issuer_identity_in_official_bulk(self):
        del self.facts["cik"]
        row, = self.extract()
        self.assertEqual(row["status"], "cik_no_verificable")
        self.assertIsNone(row["value"])

    def test_no_prior_report_and_shorter_duration(self):
        del self.us[self.tag]["units"]["USD"][:]
        self.us[self.tag]["units"]["USD"].append({
            "accn": "0000320193-25-000079", "form": "10-K", "fp": "FY", "fy": 2025,
            "filed": "2025-10-31", "start": "2025-06-29", "end": "2025-09-27", "val": 100
        })
        self.assertEqual(self.extract()[0]["status"], "periodo_incompatible")
        for values in self.block.values():
            del values[1:]
        rows = self.extract(("revenue", "assets"))
        self.assertEqual([r["status"] for r in rows], ["inicio_anual_no_verificado", "observado"])

    def test_live_and_bulk_use_one_industry_key_even_with_leading_zeroes(self):
        tickers = {"0": dict(cik_str=320193, ticker="TEST", title="Emisor")}

        def load(url, contact):
            return self.facts if "companyfacts" in url else self.sub

        for value, expected in (("0100", "100"), ("0900", "900"), ("6029", "6029"),
                                ("0000", "0"), (0, "0"), ("", None), (None, None)):
            with self.subTest(sic=value):
                self.sub["sic"] = value
                index = issuer_catalog(tickers, pd.DataFrame([dict(cik_str=320193, sic=value)]))
                row, = live_rows("0000320193", [2025], ("revenue",), self.cutoff, "", load)
                self.assertEqual(row["value"], "416161000000")
                self.assertEqual(row["sic"], expected)
                self.assertEqual(index.sic.fillna("").iloc[0], expected or "")

    def test_api_failures_preserve_grid(self):
        def offline(url, contact):
            raise requests.ConnectionError()
        rows = live_rows("0000320193", (2024, 2025), ACCOUNTS, self.cutoff, "", load=offline)
        self.assertEqual(len(rows), 2 * len(ACCOUNTS))
        self.assertEqual({r["status"] for r in rows}, {"error_consulta_red"})

    def test_no_periodic_filing_uses_submission_history_before_requesting_facts(self):
        calls = []
        archive = "CIK0000320193-submissions-001.json"
        recent = dict(accessionNumber=["a", "b"], form=["N-CSR", "10-K"], reportDate=["2024-06-30", "2025-12-31"],
                      filingDate=["2024-08-01", "2026-03-01"])
        older = dict(accessionNumber=["c"], form=["N-2"], reportDate=["2023-09-30"], filingDate=["2023-10-20"])

        def load(url, contact):
            calls.append(url.split("/")[-1])
            if url.endswith(archive):
                return older
            if "companyfacts" in url:
                response = requests.Response()
                response.status_code = 404
                raise requests.HTTPError(response=response)
            return dict(cik=320193, filings=dict(recent=recent, files=[{"name": archive}]))

        def query():
            return live_rows("0000320193", [2023, 2024], ["assets", "revenue"], self.cutoff, "", load,
                             ("Q1", "Q2"), include_ifrs=True)

        rows = query()
        self.assertEqual(calls, ["CIK0000320193.json", archive])
        self.assertEqual(len(rows), 8)
        self.assertTrue(all(r["status"] == "sin_formulario_compatible" and r["value"] is None for r in rows))
        for form in ("10-K", "10-Q", "20-F", "40-F"):
            older["form"] = [form]
            self.assertEqual({r["status"] for r in query()}, {"sin_companyfacts"})

    def test_short_query_keeps_the_same_control_history_as_the_full_panel(self):
        page = "CIK0000320193-submissions-001.json"
        self.sub["filings"]["files"] = [{"name": page, "filingTo": "2010-06-01"}]
        control = {"accessionNumber": ["0000320193-10-000001"], "form": ["8-K"],
                   "reportDate": ["2010-05-25"], "filingDate": ["2010-05-26"], "items": ["5.01"]}

        def load(url, contact):
            if url.endswith(page):
                return control
            return self.facts if "companyfacts" in url else self.sub

        def query(years):
            rows = live_rows("0000320193", years, ("assets",), self.cutoff, "", load)
            return next(row for row in rows if row["fiscal_year"] == 2025)

        single = query([2025])
        self.assertEqual(single["control_report_date"], "2010-05-25")
        self.assertEqual(single, query(range(2009, 2026)))

    def test_live_fingerprint_includes_only_presentation_for_this_issuer(self):
        from statement_evidence import Line

        def load(url, contact):
            return self.facts if "companyfacts" in url else self.sub

        def query(index):
            row, = live_rows("0000320193", [2025], ["revenue"], self.cutoff, "", load,
                             statement_index=index)
            return row

        plain = query(None)
        line = Line("0000320193", plain["accession"], "10-K", plain["filed"], "20250930",
                    "2025", "FY", "1", "2", plain["tag"], "Net sales", "4", plain["value"], "2025q4")
        self.assertEqual(plain, query({"unrelated": {"4": line}}))
        evidence = query({line.accession: {"4": line}})
        self.assertEqual(evidence["statement_caption"], "Net sales")
        self.assertNotEqual(plain["source_sha256"], evidence["source_sha256"])
        self.assertEqual(plain["value"], evidence["value"])

    def test_submissions_history_and_paths_match(self):
        previous = {k: v[1:] for k, v in self.block.items()}
        self.sub["filings"]["recent"] = {k: v[:1] for k, v in self.block.items()}
        page = "CIK0000320193-submissions-001.json"
        self.sub["filings"]["files"] = [{"name": page, "filingFrom": "2023-11-03", "filingTo": "2024-12-01"}]

        def load(url, contact):
            if url.endswith(page):
                return previous
            return self.facts if "companyfacts" in url else self.sub

        live = live_rows("0000320193", (2025,), ("revenue",), self.cutoff, "", load)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            facts, subs, tickers = [root / n for n in ("f.zip", "s.zip", "t.json")]
            for archive, payload in [(facts, self.facts), (subs, self.sub)]:
                with zipfile.ZipFile(archive, "w") as z:
                    z.writestr("CIK0000320193.json", json.dumps(payload))
                    if archive == subs:
                        z.writestr(page, json.dumps(previous))
            tickers.write_text(json.dumps({i: {"cik_str": 320193, "ticker": t, "title": "Apple"}
                                           for i, t in enumerate(("AAPL", "SECOND_CLASS"))}))
            info = build(root, facts, subs, tickers, 2024, 2025, self.cutoff)
            folder, _ = current_snapshot(root)
            stored = snapshot_rows(folder, ["0000320193"], [2025], ["revenue"])
            source = live[0].pop("source_sha256")
            self.assertEqual(len(source), 64)
            self.assertEqual(pd.read_parquet(folder / "issuers.parquet").source_sha256.tolist(), [source])
            self.assertEqual(info["issuer_hash_count"], 1)
            self.assertEqual(live[0].pop("first_sec_filing"), "2023-11-03")
            self.assertIsNone(live[0].pop("foreign_forms"))
            self.assertEqual(live[0].pop("sic"), "3571")
            self.assertEqual(live[0].pop("sicDescription"), "Electronic Computers")
            self.assertEqual(stored.to_dict("records"), live)
            self.assertEqual(info["issuers"], 1)
            with zipfile.ZipFile(facts, "w") as z:
                z.writestr("CIK0000320193.json", "{")
            with self.assertRaises(ValueError):
                build(root, facts, subs, tickers, 2024, 2025, self.cutoff)
            self.assertEqual(current_snapshot(root)[0], folder)

    def test_issuer_hash_tracks_active_reports_and_controls_independently_of_other_issuers(self):
        filings = [("a", "10-K", "2023-12-31", "2024-02-01"), ("b", "10-Q", "2024-03-31", "2024-05-01")]

        def digest(day, index=None, accepted=None, controls=()):
            return issuer_source_hash(self.facts, filings, controls, self.sub, index, accepted or {}, day)

        early = digest("2024-03-10")
        self.assertEqual(early, digest("2024-03-11", index={"unrelated": "line"}, accepted={"b": "12:00"}))
        self.assertNotEqual(early, digest("2024-05-01"))
        self.assertNotEqual(early, digest("2024-03-10", index={"a": "line"}))
        self.assertNotEqual(early, digest("2024-03-10", accepted={"a": "12:00"}))
        event = [("2023-06-30", "2024-03-11", "c")]
        self.assertEqual(early, digest("2024-03-10", controls=event))
        self.assertNotEqual(early, digest("2024-03-11", controls=event))
