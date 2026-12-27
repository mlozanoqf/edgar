"""A standalone XML must independently identify the issuer, form and current close."""
from contextlib import contextmanager
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock
from zipfile import ZipFile

from annual_sources import live_rows
from instance_inventory import Inventory, listed_in_notes, missing_financials
import registrant_index as registry
import registrant_live as live
from registrant_scope import resolve
from test_registrants import ACC, CLOSE, DOC, FILE, FILED, KEY, OTHER, PRIMARY, block, header, instance
from verify_registered import match_registry


def bulk(data):
    stream = BytesIO()
    with ZipFile(stream, "w") as out:
        for code, obj in data.items():
            out.writestr(f"CIK{code}.json", json.dumps(obj))
    return ZipFile(stream)


def filings(mark=1):
    return {PRIMARY: dict(cik=PRIMARY, filings=dict(recent=block() | {"isXBRL": [mark]}, files=[]))}


def company(amount):
    return {"cik": PRIMARY, "facts": {"us-gaap": {"Assets": {"units": {"USD": [
        dict(accn=ACC, end=CLOSE, val=amount)]}}}}}


class InventoryTests(unittest.TestCase):
    def test_source_hash_and_tagging_level_does_not_establish_an_amendment(self):
        amended = ACC[:-1] + "2"
        body = f"adsh\tdetail\n{ACC}\t1\n{amended}\t0\n".encode()
        proof = {"sub.tsv": hashlib.sha256(body).hexdigest()}

        @contextmanager
        def source(_name, _contact, _folder, *, members):
            self.assertEqual(members, ("sub.tsv",))
            data = BytesIO()
            with ZipFile(data, "w") as out:
                out.writestr("sub.tsv", body)
            with ZipFile(data) as z:
                yield z

        keys = {ACC.encode(), amended.encode()}
        self.assertEqual(listed_in_notes("a", proof, keys, None, None, tables=source), [ACC, amended])
        with self.assertRaises(ValueError):
            listed_in_notes("a", {"sub.tsv": "0" * 64}, keys, None, None, tables=source)

    def test_marked_amendment_before_notes_publication_needs_both_statements(self):
        catalog = filings()
        catalog[PRIMARY]["filings"]["recent"]["form"] = ["10-Q/A"]
        net = '<gaap:NetIncomeLoss contextRef="p" unitRef="usd">0</gaap:NetIncomeLoss>'
        with TemporaryDirectory() as tmp, bulk(catalog) as docs, bulk({}) as facts:
            for income in ("", net, net.replace('contextRef="p"', 'contextRef="q"')):
                body = instance(extra=income).replace(b">false</dei:", b">true</dei:")
                reader = Mock(return_value=(PRIMARY, FILE, body))
                proof = registry.prepare(Path(tmp) / registry.FILE, docs, [PRIMARY], FILED, None, None,
                                         inventory=Inventory(facts, {}, None, tmp), reader=reader)
                reader.assert_called_once()
                self.assertEqual(proof["rows"], int(income == net))
                self.assertEqual(ACC in proof["skipped"], income != net)
                if income == net:
                    original = json.loads(registry.read(Path(tmp) / registry.FILE, PRIMARY)[ACC])
                    for field, change in ((2, "CAD"), (3, "2021-01-02"), (4, "2021-03-30")):
                        copy = json.loads(json.dumps(original))
                        for fact in copy["roles"][PRIMARY]["facts"]:
                            if fact[1] == "NetIncomeLoss":
                                fact[field] = change
                        self.assertFalse(registry.usable_original(copy))

    def test_zero_or_foreign_currency_is_financial_evidence(self):
        source = company(0)
        self.assertFalse(missing_financials(source, {ACC: CLOSE}))
        usd = source["facts"]["us-gaap"]["Assets"]["units"]
        usd["CAD"] = usd.pop("USD")
        self.assertFalse(missing_financials(source, {ACC: CLOSE}))
        self.assertEqual(missing_financials(company(None), {ACC: CLOSE}), {ACC})

    def test_footnotes_alone_do_not_hide_a_missing_statement(self):
        source = company(12)
        concepts = source["facts"]["us-gaap"]
        concepts["BeneficialConversionFeature"] = concepts.pop("Assets")
        self.assertEqual(missing_financials(source, {ACC: CLOSE}), {ACC})
        concepts["Liabilities"] = company(0)["facts"]["us-gaap"]["Assets"]
        self.assertEqual(missing_financials(source, {ACC: CLOSE}), set())

    def test_comparative_or_rounded_month_end_does_not_supply_the_original_close(self):
        source = company(999)
        values = source["facts"]["us-gaap"]["Assets"]["units"]["USD"]
        values[0]["end"] = "2020-03-31"
        values.append(dict(accn=ACC, end="2021-03-27", val=80))
        self.assertEqual(missing_financials(source, {ACC: CLOSE}), {ACC})
        with TemporaryDirectory() as tmp, bulk(filings()) as docs, bulk({PRIMARY: source}) as data:
            registry.prepare(Path(tmp)/registry.FILE, docs, [PRIMARY], FILED, None, None,
                             inventory=Inventory(data, {}, None, tmp),
                             reader=lambda *_: (PRIMARY, FILE, instance()))
            reports = registry.read(Path(tmp)/registry.FILE, PRIMARY)
            selected, _ = resolve(PRIMARY, source, [KEY], FILED, reports)
            amounts = selected["facts"]["us-gaap"]["Assets"]["units"]["USD"]
            self.assertEqual([(r["end"], r["val"]) for r in amounts], [(CLOSE, "1000000")])
            self.assertEqual(len(values), 2)

    def test_unmarked_report_requires_independent_hint_and_exact_xml(self):
        reader = Mock(return_value=(PRIMARY, FILE, instance()))
        notes = {"archive": {"sub.tsv": "a" * 64}}
        scan = Mock(return_value=[ACC])
        with TemporaryDirectory() as tmp, bulk(filings(0)) as docs, bulk({}) as facts:
            folder = Path(tmp)
            self.assertFalse(registry.shared(docs, [PRIMARY], FILED, inventory=Inventory(facts, {}, None, folder)))
            options = Inventory(facts, notes, None, folder, read=scan)
            path = folder / registry.FILE
            first = registry.prepare(path, docs, [PRIMARY], FILED, None, None, inventory=options, reader=reader)
            self.assertEqual((first["solo"], first["rows"], first["secondary"]), (1, 1, 0))
            self.assertEqual(scan.call_count, 1)
            proof = registry.read(path, PRIMARY)
            self.assertFalse(registry.read(path, OTHER))
            check = match_registry(json.loads(proof[ACC]), instance())
            self.assertEqual(set(check), {PRIMARY})
            recovered, _ = resolve(PRIMARY, None, [KEY], FILED, proof)
            self.assertEqual(recovered["facts"]["us-gaap"]["Assets"]["units"]["USD"][0]["val"], "1000000")
            self.assertIsNone(resolve(PRIMARY, None, [KEY], CLOSE, proof)[0])
            self.assertEqual(resolve(PRIMARY, company(0), [KEY], FILED, proof)[0], company(0))
            unknown = company(2345)
            del unknown["cik"]
            restored, _ = resolve(PRIMARY, unknown, [KEY], FILED, proof)
            self.assertEqual(recovered, restored)
            result = registry.prepare(folder / "next", docs, [PRIMARY], FILED, None, None,
                                      (folder, {"registrants": first}), reader=reader, inventory=options)
            self.assertEqual(result["retained"], 1)
            self.assertEqual(scan.call_count, 1)
            self.assertEqual(reader.call_count, 1)
            options.notes = {"archive": {"sub.tsv": "b" * 64}}
            scan.return_value = []
            self.assertFalse(registry.shared(docs, [PRIMARY], FILED, inventory=options))
            self.assertEqual(scan.call_count, 2)

    def test_skip_partial_companyfacts_and_reject_other_issuer(self):
        with TemporaryDirectory() as tmp, bulk(filings()) as docs:
            with bulk({PRIMARY: company(0)}) as data:
                self.assertFalse(registry.shared(docs, [PRIMARY], FILED, inventory=Inventory(data, {}, None, tmp)))
            with bulk({PRIMARY: {"cik": OTHER}}) as data, self.assertRaises(ValueError):
                registry.shared(docs, [PRIMARY], FILED, inventory=Inventory(data, {}, None, tmp))

    def test_skip_nonfinancial_missing_or_malformed_solo_documents(self):
        malformed = instance().replace(b"2021-03-31</dei:DocumentPeriodEndDate",
                                       b"2021-03-30</dei:DocumentPeriodEndDate")
        for content in (b"<xml", instance(with_facts=False), malformed):
            with TemporaryDirectory() as tmp, bulk(filings()) as docs, bulk({}) as facts:
                meta = registry.prepare(Path(tmp)/registry.FILE, docs, [PRIMARY], FILED, None, None,
                                        inventory=Inventory(facts, {}, None, tmp),
                                        reader=lambda *_: (PRIMARY, FILE, content))
                self.assertEqual(meta["rows"], 0)
                self.assertEqual(list(meta["skipped"]), [ACC])

    def test_live_single_matches_the_original_without_a_monthly_archive(self):
        base = f"/Archives/edgar/data/1/{ACC.replace('-', '')}"
        assets = {ACC + "-index.htm": header(PRIMARY), FILE: instance(),
                  "index.json": json.dumps({"directory": {"name": base, "item": [
                      {"name": DOC}, {"name": FILE}]}}).encode()}

        def download(url, _contact, out):
            self.assertTrue(url.startswith("https://www.sec.gov" + base + "/"))
            out.write_bytes(assets[url.rsplit("/", 1)[1]])

        def load(url, _contact):
            return {"cik": PRIMARY, "facts": {}} if "companyfacts" in url else filings()[PRIMARY]

        row, = live_rows(PRIMARY, [2021], ("assets",), FILED, None, load, ("Q1",),
                         check_report=lambda *args: live.check_report(*args, download=download))
        self.assertEqual(row["value"], "1000000")
        self.assertEqual(json.loads(row["entity_evidence"])[ACC]["cik"], PRIMARY)

