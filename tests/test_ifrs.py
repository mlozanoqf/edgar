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

    def test_repeated_year_focus_cannot_erase_a_confirmed_full_year(self):
        previous = ("0001558370-23-001234", FORM, "2023-03-31", "2023-05-30")
        a, _, close, day = FILINGS[0]
        for tag in ("Revenue", "Assets"):
            annual = {"start": "2023-04-01"} if tag == "Revenue" else {}
            self.tags[tag]["units"]["EUR"].append(fact(90, accn=a, end=close, filed=day, fy=2024, **annual))
        for end in ("2025-09-30", "2026-03-31"):
            with self.subTest(end=end):
                other = ("0001558370-26-000199", FORM, end, "2026-05-31")
                for tag in ("Revenue", "Assets"):
                    annual = {"start": "2025-04-01"} if tag == "Revenue" else {}
                    self.tags[tag]["units"]["EUR"].append(
                        fact(12, accn=other[0], end=end, filed=other[3], registrant_context="new", **annual))
                # Without a verifiable prior annual, neither candidate may win.
                ambiguous = self.extract(FILINGS + [other], other[3])
                self.assertEqual(ambiguous["Assets"]["status"], "filing_ambiguo")
                reports = [previous, *FILINGS, other]
                result = self.extract(reports, other[3])
                for tag in ("Revenue", "Assets"):
                    self.assertEqual(result[tag]["accession"], ACC)
                    self.assertIn(other[0], result[tag]["period_evidence"])
                    self.tags[tag]["units"]["EUR"].pop()
                self.assertEqual(result["Revenue"]["value"], "13948500000")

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

    def test_dual_currency_requires_two_consecutive_statements_in_the_same_report(self):
        from copy import deepcopy
        from source_checks import verify_sources

        opening, earlier = "2024-03-31", "2023-04-01"
        self.tags["Revenue"]["units"]["USD"] = [fact(15340000000, start=START)]
        for tag in ("Assets", "EquityAndLiabilities"):
            self.tags[tag] = {"units": {"EUR": [fact(17507000000), fact(16100000000, end=opening)],
                                        "USD": [fact(19121000000)]}}
        self.tags["ProfitLoss"] = {"units": {"EUR": [fact(0, start=START),
                                                      fact(-220, start=earlier, end=opening)],
                                              "USD": [fact(0, start=START)]}}
        original = deepcopy(self.facts)
        for reports in (FILINGS, FILINGS[1:]):
            annual = self.extract(reports)
            self.assertEqual(annual["Assets"]["value"], "17507000000")
            self.assertEqual(annual["ProfitLoss"]["value"], "0")
            self.assertEqual(annual["ProfitLoss"]["unit"], "EUR")
            self.assertIn("Moneda comparativa IFRS EUR", annual["Assets"]["period_evidence"])
            stats = verify_sources(CIK, list(annual.values()), self.facts, reports, AS_OF)
            self.assertEqual(stats["verified_currency_reports"], 1)
            self.assertEqual(stats["comparative_currency_values"], 4)
            for change in (dict(period_evidence=None), dict(unit="USD", value="19121000000")):
                with self.assertRaises(ValueError):
                    verify_sources(CIK, [annual["Assets"] | change], self.facts, reports, AS_OF)
        alterations = (
            ("Assets", dict(accn="other")), ("Assets", dict(segment="one product")),
            ("EquityAndLiabilities", dict(val=16100000001)), ("ProfitLoss", dict(end="2024-03-30")),
            ("ProfitLoss", dict(start="2023-07-01")), ("ProfitLoss", dict(filed="2025-05-13")),
        )
        for tag, change in alterations:
            self.facts = deepcopy(original)
            self.facts["facts"]["ifrs-full"][tag]["units"]["EUR"][-1].update(change)
            with self.subTest(tag=tag, change=change):
                self.assertIsNone(self.extract()["Assets"]["value"])
        self.facts = original
        self.facts["facts"]["ifrs-full"]["Assets"]["units"]["USD"].append(fact(100, end=opening))
        self.assertIsNone(self.extract()["Assets"]["value"])

    def test_dual_currency_with_two_complete_balance_equations(self):
        from copy import deepcopy
        from source_checks import verify_sources

        opening, earlier = "2024-03-31", "2023-04-01"
        self.tags["Revenue"]["units"]["USD"] = [fact(15340000000, start=START)]
        self.tags["Assets"] = {"units": {
            "EUR": [fact(17507000000), fact(16100000000, end=opening)], "USD": [fact(19121000000)]}}
        self.tags["ProfitLoss"] = {"units": {
            "EUR": [fact(0, start=START), fact(-220, start=earlier, end=opening)], "USD": [fact(0, start=START)]}}
        self.tags["Liabilities"] = {"units": {"EUR": [fact(10000000000), fact(9000000000, end=opening)]}}
        self.tags["Equity"] = {"units": {"EUR": [fact(7507000000), fact(7100000000, end=opening)]}}
        self.tags["Equity"]["units"]["USD"] = [fact(7200000000, end=opening)]
        self.tags.pop("EquityAndLiabilities", None)
        for reports in (FILINGS, FILINGS[1:]):
            rows = self.extract(reports)
            self.assertEqual(rows["Assets"]["unit"], "EUR")
            self.assertIn("más patrimonio", rows["Assets"]["period_evidence"])
            proof = verify_sources(CIK, list(rows.values()), self.facts, reports, AS_OF)
            self.assertEqual(proof["verified_currency_reports"], 1)
        good = deepcopy(self.facts)
        for change in (dict(val=7100000001), dict(accn="other"), dict(segment="member"), dict(end="2024-03-29")):
            self.facts = deepcopy(good)
            self.facts["facts"]["ifrs-full"]["Equity"]["units"]["EUR"][-1].update(change)
            self.assertIsNone(self.extract()["Assets"]["value"])
        self.facts = deepcopy(good)
        self.facts["facts"]["ifrs-full"]["Liabilities"]["units"]["USD"] = [fact(9100000000, end=opening)]
        self.assertIsNone(self.extract()["Assets"]["value"])
        self.facts = good
        self.facts["facts"]["ifrs-full"]["EquityAndLiabilities"] = {"units": {"EUR": [fact(50)]}}
        self.assertIsNone(self.extract()["Assets"]["value"])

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

    def test_only_an_isolated_first_ifrs_exhibit_can_omit_the_amendment_suffix(self):
        from copy import deepcopy
        from source_checks import verify_sources
        from ifrs_data import IFRS_EXHIBIT

        for tag in ("Assets", "EquityAndLiabilities"):
            self.tags[tag] = {"units": {"EUR": [fact(17507000000), fact(16100000000, end=FILINGS[0][2])]}}
        self.tags["ProfitLoss"] = {"units": {"EUR": [fact(-45, start=START)]}}
        untouched = deepcopy(self.facts)
        for form in ("20-F", "40-F"):
            self.facts = deepcopy(untouched)
            tags = self.facts["facts"]["ifrs-full"]
            for concept in tags.values():
                for row in concept["units"]["EUR"]:
                    row["form"] = form
            reports = [(FILINGS[0][0], form, *FILINGS[0][2:]),
                       ("original", form, CLOSE, "2025-05-12"), (ACC, form + "/A", CLOSE, AS_OF)]
            before = deepcopy(self.facts)
            for group in (reports, reports[1:]):
                output = self.extract(group)
                self.assertEqual(output["ProfitLoss"]["value"], "-45")
                for key in ("Revenue", "Assets", "ProfitLoss"):
                    item = output[key]
                    self.assertEqual((item["form"], item["accession"]), (form + "/A", ACC))
                    self.assertIn("Original original", item["period_evidence"])
                    self.assertIn(IFRS_EXHIBIT, item["period_evidence"])
                stats = verify_sources(CIK, list(output.values()), self.facts, group, AS_OF)
                self.assertEqual(stats["verified_ifrs_exhibits"], 1)
                for change in (dict(period_evidence=None), dict(start="2024-04-02"),
                               dict(form=form), dict(accession="original")):
                    with self.assertRaises(ValueError):
                        verify_sources(CIK, [output["Revenue"] | change], self.facts, group, AS_OF)
            self.assertEqual(self.facts, before)
            for bad in (reports[2:], reports + [("third", form + "/A", CLOSE, AS_OF)],
                        [("prior", form, "2024-04-01", "2024-05-21"), *reports[1:]],
                        [("original", form, CLOSE, AS_OF), reports[2]]):
                self.assertIsNone(self.extract(bad)["Assets"]["value"])
            for key, change in (("EquityAndLiabilities", dict(val=16100000001)),
                                ("ProfitLoss", dict(start="2024-05-01")), ("ProfitLoss", dict(segment="part")),
                                ("ProfitLoss", dict(fp="Q4")), ("Revenue", dict(form=form + "/A")),
                                ("Revenue", dict(filed="2025-05-18"))):
                self.facts = deepcopy(before)
                self.facts["facts"]["ifrs-full"][key]["units"]["EUR"][-1].update(change)
                with self.subTest(form=form, key=key, change=change):
                    self.assertIsNone(self.extract(reports)["Assets"]["value"])
                    with self.assertRaises(ValueError):
                        verify_sources(CIK, [output["Assets"]], self.facts, reports, AS_OF)
            self.facts = deepcopy(before)
            self.facts["facts"]["ifrs-full"]["Revenue"]["units"]["EUR"].append(
                fact(18, start=START, accn="original", form=form, filed="2025-05-12"))
            self.assertNotEqual(self.extract(reports)["Assets"]["accession"], ACC)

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
