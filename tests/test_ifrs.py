import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import pandas as pd

from annual_data import ACCOUNTS, CATALOG_VERSION, PERIODS
from annual_sources import current_snapshot, live_rows, snapshot_ifrs
from build_annual_snapshot import build
from ifrs_data import IFRS_ACCOUNTS, extract_ifrs
from snapshot_release import BUNDLE, audit_ifrs, package, refresh

# Reduced SEC facts for Ryanair's March year-end. The earlier 20-F fixes the start date.
CIK = "0001038683"
AS_OF = "2025-05-19"
FORM = "20-F"
ACC = "0001558370-25-007966"
CLOSE = "2025-03-31"
START = "2024-04-01"
FILINGS = [("0001558370-24-009521", FORM, "2024-03-31", "2024-06-27"),
           (ACC, FORM, CLOSE, AS_OF)]


def fact(value, **kwargs):
    return {"accn": ACC, "form": FORM, "fp": "FY", "fy": 2025, "filed": AS_OF,
            "end": CLOSE, "val": value, **kwargs}


def fixture():
    recent = dict(zip(("accessionNumber", "form", "reportDate", "filingDate"), zip(*FILINGS)))
    sub = {"cik": CIK, "filings": {"recent": recent, "files": []}}
    facts = {"cik": CIK, "facts": {"ifrs-full": {
        "Revenue": {"units": {"EUR": [fact(13948500000, start=START),
                                      fact(13443800000, start="2023-04-01", end="2024-03-31")]}},
        "Assets": {"units": {"EUR": [fact(17507000000)]}},
        "Equity": {"units": {"EUR": [fact(7036900000)]}},
    }}}
    return sub, facts


def make_snapshot(folder, **kwargs):
    sub, facts = fixture()
    for name, doc in (("subs.zip", sub), ("facts.zip", facts)):
        with zipfile.ZipFile(folder / name, "w") as archive:
            archive.writestr(f"CIK{CIK}.json", json.dumps(doc))
    # Provide one US issuer so the publication safety check remains active.
    us = json.loads(Path(__file__).with_name("fixtures").joinpath("apple_annual.json").read_text())
    for name, doc in (("facts.zip", us["companyfacts"]), ("subs.zip", us["submissions"])):
        with zipfile.ZipFile(folder / name, "a") as archive:
            archive.writestr("CIK0000320193.json", json.dumps(doc))
    (folder / "tickers.json").write_text(json.dumps({
        "0": {"cik_str": int(CIK), "ticker": "RYAAY", "title": "Ryanair"},
        "1": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple"}
    }))
    return build(folder, folder / "facts.zip", folder / "subs.zip", folder / "tickers.json",
                 2024, 2025, "2026-02-01", **kwargs)


class ForeignReports(unittest.TestCase):
    def test_inconsistent_annual_close_blocks_publication_even_with_same_currency_and_filing(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_snapshot(Path(tmp))
            folder, _ = current_snapshot(Path(tmp))
            path = folder / "ifrs.parquet"
            frame = pd.read_parquet(path)
            frame.loc[frame.value.notna() & frame.account.eq("Assets"), "end"] = "2025-03-30"
            frame.to_parquet(path, index=False)
            with self.assertRaisesRegex(ValueError, "periodos incompatibles"):
                audit_ifrs(folder)

    def test_install_verifies_data_and_secondary_index_before_changing_versions(self):
        import pyarrow.parquet as pq
        from snapshot_release import install, validate
        from statement_evidence import INDEX_FILE, Line, read_index, table

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            line = Line(CIK, ACC, FORM, AS_OF, "20250331", "2025", "FY", "2", "1", "Revenues",
                        "Total revenues", "4", "1", "2025q2")
            source = root / "evidence.parquet"
            pq.write_table(table([line]), source)
            make_snapshot(root, statement_index_path=source)
            package(root, root)
            target = root / "app"
            pointer = json.loads((root / "current.json").read_text())
            install(target, root / BUNDLE, pointer)
            folder, info = current_snapshot(target)
            self.assertEqual(read_index(folder / INDEX_FILE), {ACC: {"4": line}})
            validate(folder, info)
            with self.assertRaises(ValueError):
                validate(folder, info | {"verified": info["verified"] | {"inputs": 0}})
            for name in (INDEX_FILE, "coverage.parquet", "annual.parquet", "ifrs.parquet", "issuers.parquet"):
                with self.subTest(name=name):
                    path = folder / name
                    content = path.read_bytes()
                    path.write_bytes(content[:10] + bytes([content[10] ^ 1]) + content[11:])
                    with self.assertRaises(ValueError):
                        validate(folder, info)
                    install(target, root / BUNDLE, pointer)
                    self.assertEqual(path.read_bytes(), content)

    def setUp(self):
        _, self.facts = fixture()
        self.tags = self.facts["facts"]["ifrs-full"]

    def extract(self, reports=FILINGS, cutoff=AS_OF):
        return {r["account"]: r for r in extract_ifrs(CIK, self.facts, reports, [2025], cutoff)}

    def test_exact_period_and_currency(self):
        self.tags["Revenue"]["units"]["EUR"].extend([
            fact(50, start="2025-01-01"), fact(22, start=START, segment="Other"),
            fact(12, start=START, filed="2025-05-18"), fact(33, start=START, accn="other")])
        self.tags["Equity"]["units"]["USD"] = [fact(88)]
        result = self.extract()
        self.assertEqual(result["Revenue"]["value"], "13948500000")
        self.assertEqual(result["Equity"]["unit"], "EUR")
        self.assertIsNone(result["Liabilities"]["value"])
        self.assertIsNone(self.extract(cutoff="2025-05-18")["Revenue"]["value"])
        self.assertIsNone(self.extract(FILINGS[1:])["Revenue"]["value"])
        self.assertEqual(self.extract(FILINGS[1:])["Assets"]["value"], "17507000000")
        self.assertFalse(extract_ifrs("0000320193", self.facts, FILINGS, [2025], AS_OF))

    def test_ambiguous_currency_and_value_stay_empty(self):
        self.tags["Revenue"]["units"]["EUR"].append(fact(9, start=START))
        self.assertEqual(self.extract()["Revenue"]["status"], "valor_ambiguo")
        self.tags["Revenue"]["units"] = {"JPY": [fact(42, start=START)]}
        self.assertEqual(self.extract()["Assets"]["status"], "moneda_ifrs_incompatible")
        self.assertFalse(any(r["value"] for r in self.extract().values()))

    def test_form_does_not_imply_taxonomy_or_currency(self):
        sub, _ = fixture()
        us = {"Assets": {"units": {"USD": [fact(200)], "CAD": [fact(275)]}},
              "Revenues": {"units": {"USD": [fact(123, start=START)]}},
              "Liabilities": {"units": {"CAD": [fact(100)]}}}
        facts = {"cik": CIK, "facts": {"us-gaap": us}}
        def fetch():
            return live_rows(CIK, [2025], ACCOUNTS, AS_OF, "", lambda url, _:
                             facts if "companyfacts" in url else sub, PERIODS, include_ifrs=True)
        result = fetch()
        self.assertFalse(any(r["value"] for r in result if r["period"] != "FY" or r["taxonomy"] == "ifrs-full"))
        annual = {r["account"]: r for r in result if r["period"] == "FY"}
        self.assertEqual(annual["assets"]["value"], "200")
        self.assertEqual(annual["liabilities"]["status"], "unidad_incompatible")
        self.assertEqual((annual["revenue"]["form"], annual["revenue"]["value"]), ("20-F", "123"))
        us["Revenues"]["units"]["USD"].append(fact(8, start=START))
        self.assertEqual(next(r for r in fetch() if r["account"] == "revenue" and r["period"] == "FY")["status"],
                         "valor_ambiguo")

    def test_same_closing_amendment_and_40f(self):
        for tag in self.tags.values():
            for row in tag["units"]["EUR"]:
                row["form"] = "40-F"
        original = [(a, "40-F", e, f) for a, _, e, f in FILINGS]
        self.tags["Assets"]["units"]["EUR"].append(fact(10, form="40-F/A", accn="amended", filed="2025-06-10"))
        revised = original + [("amended", "40-F/A", CLOSE, "2025-06-10")]
        self.assertEqual(self.extract(revised)["Revenue"]["unit"], "EUR")
        report = self.extract(revised, "2025-06-10")
        self.assertEqual(report["Assets"]["value"], "10")
        self.assertIsNone(report["Revenue"]["value"])

    def test_foreign_amendment_requires_distinct_acceptance_times_and_preserves_currency(self):
        revised = "0001558370-25-007981"
        self.tags["Assets"]["units"]["EUR"].append(fact(550, form="20-F/A", accn=revised))
        filings = FILINGS + [(revised, "20-F/A", CLOSE, AS_OF)]
        missing = self.extract(filings)["Assets"]
        self.assertEqual(missing["status"], "filing_ambiguo")
        accepted = {ACC: AS_OF + "T17:15:00.000Z", revised: AS_OF + "T19:14:17.000Z"}
        rows = extract_ifrs(CIK, self.facts, filings, [2025], AS_OF, accepted_at=accepted)
        balance = next(r for r in rows if r["account"] == "Assets")
        self.assertEqual((balance["accession"], balance["value"], balance["unit"]), (revised, "550", "EUR"))
        self.assertIn(accepted[ACC], balance["period_evidence"])
        self.assertIsNone(next(r["value"] for r in rows if r["account"] == "Revenue"))
        self.assertEqual(self.extract(filings + [("also", "20-F", CLOSE, AS_OF)])["Assets"]["status"],
                         "filing_ambiguo")

    def test_bulk_matches_live_and_refresh_repairs_stale_installations(self):
        sub, facts = fixture()
        data = live_rows(CIK, (2024, 2025), ACCOUNTS, "2026-02-01", "",
                         lambda url, _: facts if "companyfacts" in url else sub, PERIODS, include_ifrs=True)
        self.assertFalse(any(r["value"] for r in data if r["taxonomy"] != "ifrs-full"))
        annual = [r for r in data if r["taxonomy"] == "ifrs-full"]
        self.assertEqual(len(annual), 2 * len(IFRS_ACCOUNTS))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_snapshot(root)
            folder, _ = current_snapshot(root)
            self.assertEqual(audit_ifrs(folder), (1, 3, 1))
            stored = snapshot_ifrs(folder, [CIK], [2024, 2025])
            local = pd.DataFrame(annual).sort_values(["fiscal_year", "account"])[stored.columns]
            self.assertEqual(stored.to_dict("records"), local.astype(object).where(local.notna(), None).to_dict("records"))
            package(root, root)
            target = root / "app"
            target.mkdir()
            pointer = json.loads((root / "current.json").read_text())
            (target / "current.json").write_text('{"version":"obsolete"}')
            with patch("snapshot_release.requests.get") as get:
                get.return_value.json.return_value = pointer
                get.return_value.__enter__.return_value.iter_content.return_value = [(root / BUNDLE).read_bytes()]
                refresh(target)
                self.assertEqual(get.call_args_list[0].kwargs["params"]["catalog"], CATALOG_VERSION)
                self.assertEqual(current_snapshot(target)[1]["catalog_version"], CATALOG_VERSION)
                self.assertEqual(get.call_count, 2)
                refresh(target)
                self.assertEqual(get.call_count, 3)
                (current_snapshot(target)[0] / "ifrs.parquet").unlink()
                refresh(target)
                self.assertEqual(get.call_count, 5)
                self.assertEqual(audit_ifrs(current_snapshot(target)[0]), (1, 3, 1))
