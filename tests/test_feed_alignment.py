from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock
from zipfile import ZipFile

import pandas as pd

from annual_sources import COMPANYFACTS, SUBMISSIONS, current_snapshot, snapshot_rows
from build_annual_snapshot import build
from coverage_audit import alignment_summary
from feed_alignment import Index, align


class FeedAlignmentTests(unittest.TestCase):
    def setUp(self):
        sample = json.loads(Path(__file__).with_name("fixtures").joinpath("apple_annual.json").read_text())
        self.sub, self.facts = sample["submissions"], sample["companyfacts"]
        recent = self.sub["filings"]["recent"]
        recent["isXBRL"] = ["1", 1, 1]
        self.acc = recent["accessionNumber"][0]
        self.lagged = deepcopy(self.sub)
        self.lagged["filings"]["recent"] = {k: v[1:] for k, v in recent.items()}
        self.partial = deepcopy(self.facts)
        for concept in self.partial["facts"]["us-gaap"].values():
            values = concept["units"]["USD"]
            values[:] = [v for v in values if v["accn"] != self.acc]
        self.code, self.cutoff = "0000320193", "2026-02-01"
        self.name = f"CIK{self.code}.json"
        self.audit = {}

    def check(self, sub, facts, load, cutoff=None):
        original = Index.read(sub, 2024, self.fail)
        return align(320193, original, facts, 2024, cutoff or self.cutoff, load, self.audit)

    def test_no_lookup_for_an_individual_gap_or_a_later_publication(self):
        asset = self.facts["facts"]["us-gaap"]["Assets"]
        asset["units"]["USD"] = self.partial["facts"]["us-gaap"]["Assets"]["units"]["USD"]
        self.check(self.sub, self.facts, self.fail)
        self.check(self.lagged, self.facts, self.fail, "2025-10-30")
        self.check(self.sub, self.partial, self.fail, "2025-10-30")
        self.assertFalse(self.audit)

    def test_whole_index_only_after_corroborating_the_exact_accession(self):
        load = Mock(return_value=self.sub)
        updated, facts = self.check(self.lagged, self.facts, load)
        load.assert_called_once_with(SUBMISSIONS + self.name)
        self.assertIs(updated.issuer, self.sub)
        self.assertIs(facts, self.facts)
        self.assertIn((self.acc, "10-K", "2025-09-27", "2025-10-31"), updated.structured)
        self.assertEqual(self.audit[self.code]["submissions"], dict(requested=[self.acc], confirmed=[self.acc]))

    def test_missing_report_in_archived_api_page_and_foreign_page_rejected(self):
        for code in (self.code, "0000000001"):
            name = f"CIK{code}-submissions-001.json"
            latest = deepcopy(self.lagged)
            latest["filings"]["files"] = [{"name": name}]
            page = {k: v[:1] for k, v in self.sub["filings"]["recent"].items()}
            load = Mock(side_effect=[latest, page])
            index, _ = self.check(self.lagged, self.facts, load)
            self.assertEqual(index.issuer is latest, code == self.code)
            self.assertEqual(load.call_count, 2 if code == self.code else 1)

    def test_no_replacement_with_wrong_identity_or_lost_history(self):
        for field, value in (("form", "10-Q"), ("filingDate", "2025-11-01"),
                             ("reportDate", "2025-09-30"), ("isXBRL", 0),
                             ("accessionNumber", "unrelated"), ("cik", 1), ("remove", True)):
            with self.subTest(field=field):
                latest = deepcopy(self.sub)
                recent = latest["filings"]["recent"]
                if field == "cik":
                    latest[field] = value
                elif field == "remove":
                    for v in recent.values():
                        v.pop()
                else:
                    recent[field][0] = value
                index, _ = self.check(self.lagged, self.facts, lambda _: latest)
                self.assertIs(index.issuer, self.lagged)
                self.assertFalse(self.audit[self.code]["submissions"]["confirmed"])

    def test_lost_control_or_changed_acceptance_blocks_an_update(self):
        recent = self.lagged["filings"]["recent"]
        recent["acceptanceDateTime"] = ["2024-11-01T14:00:00Z", "2023-11-03T14:00:00Z"]
        index, _ = self.check(self.lagged, self.facts, lambda _: self.sub)
        self.assertIs(index.issuer, self.lagged)
        del recent["acceptanceDateTime"]
        recent["items"] = ["", ""]
        for k, v in dict(accessionNumber="control", form="8-K", filingDate="2024-12-06",
                         reportDate="2024-12-05", isXBRL=0, items="5.01").items():
            recent[k].append(v)
        index, _ = self.check(self.lagged, self.facts, lambda _: self.sub)
        self.assertIs(index.issuer, self.lagged)

    def test_facts_need_matching_end_and_unchanged_prior_observations(self):
        load = Mock(return_value=self.facts)
        _, updated = self.check(self.sub, self.partial, load)
        load.assert_called_once_with(COMPANYFACTS + self.name)
        self.assertIs(updated, self.facts)
        self.assertEqual(self.audit[self.code]["companyfacts"]["confirmed"], [self.acc])
        for reason in ("prior", "wrong_end", "segment", "wrong_issuer", "units", "conflicting_date"):
            with self.subTest(reason=reason):
                latest = deepcopy(self.facts)
                if reason == "wrong_issuer":
                    latest["cik"] = 1
                for concept in latest["facts"]["us-gaap"].values():
                    for v in concept["units"]["USD"]:
                        if v["accn"] != self.acc:
                            if reason == "prior":
                                v["val"] = 0
                        elif reason == "wrong_end":
                            v["end"] = "2025-09-30"
                        elif reason == "segment":
                            v["segment"] = "branch"
                    if reason == "units":
                        concept["units"]["shares"] = concept["units"].pop("USD")
                    if reason == "conflicting_date":
                        values = concept["units"]["USD"]
                        sample = next(v for v in values if v["accn"] == self.acc)
                        values.append(sample | {"filed": "2025-11-01"})
                _, updated = self.check(self.sub, self.partial, lambda _: latest)
                self.assertIs(updated, self.partial)

    def test_unavailable_endpoint_does_not_publish_an_inferred_period_or_error_detail(self):
        index, data = self.check(self.lagged, self.facts, Mock(side_effect=OSError("unpublished detail")))
        self.assertIs(index.issuer, self.lagged)
        self.assertIs(data, self.facts)
        self.assertEqual(self.audit[self.code]["submissions"],
                         dict(requested=[self.acc], confirmed=[], error="OSError"))

    def test_audit_counts_confirmed_and_unavailable_separately(self):
        self.check(self.lagged, self.facts, lambda _: self.sub)
        self.check(self.sub, self.partial, Mock(side_effect=OSError()))
        summary = alignment_summary(self.audit, [self.code])
        self.assertIn("| Submissions | 1 | 1 | 1 | 0 |", summary)
        self.assertIn("| Company Facts | 1 | 1 | 0 | 1 |", summary)
        with self.assertRaises(ValueError):
            alignment_summary(self.audit, ["0000000002"])
        self.audit[self.code]["submissions"]["confirmed"] = ["unrequested"]
        with self.assertRaises(ValueError):
            alignment_summary(self.audit, [self.code])

    def test_bulk_and_confirmed_api_yield_same_financial_rows_and_issuer_hash(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            tickers = root / "tickers.json"
            tickers.write_text(json.dumps({"0": dict(cik_str=320193, ticker="AAPL", title="Apple")}))

            def publish(sub, facts, get=None):
                for name, data in [("sub", sub), ("cf", facts)]:
                    with ZipFile(root / name, "w") as z:
                        z.writestr(self.name, json.dumps(data))
                info = build(root, root / "cf", root / "sub", tickers, 2024, 2025, self.cutoff, load_api=get)
                folder, _ = current_snapshot(root)
                rows = snapshot_rows(folder, [self.code], (2024, 2025), ["assets", "revenue"])
                return info, rows, pd.read_parquet(folder / "issuers.parquet").source_sha256.item()

            _, reference, digest = publish(self.sub, self.facts)
            offline, old, _ = publish(self.lagged, self.facts)
            self.assertIsNone(offline["feed_alignment"])
            self.assertTrue(old.loc[old.fiscal_year.eq(2025), "value"].isna().all())
            for sub, facts, result in ((self.lagged, self.facts, self.sub), (self.sub, self.partial, self.facts)):
                info, rows, hash_value = publish(sub, facts, lambda _: result)
                self.assertTrue(rows.equals(reference))
                self.assertEqual(hash_value, digest)
                self.assertIn(self.code, info["feed_alignment"])
