"""Identity and amount tests for shared filings. All CIKs and amounts are synthetic."""
from collections import Counter
from copy import deepcopy
from decimal import Decimal
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock
from zipfile import ZipFile

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from annual_data import empty_row
from annual_sources import history, live_rows
from build_annual_snapshot import SCHEMA
from financial_query import csv_for
from precision_index import ARCHIVE, DECIMALS, attach_precision
import registrant_audit as audit
import registrant_facts as facts
import registrant_index as registry
import registrant_live as live
import registrant_scope as scope
import verify_registered

PRIMARY = "0000000001"
OTHER = "0000000002"
THIRD = "0000000003"
ACC = "0000000001-21-000111"
CLOSE = "2021-03-31"
FILED = "2021-05-10"
KEY = (ACC, "10-Q", CLOSE, FILED)
DOC = "demo-20210331.htm"
FILE = "demo-20210331_htm.xml"
FILING = dict(accession=ACC, form="10-Q", end=CLOSE, filed=FILED, document=DOC, filers=[PRIMARY, OTHER])
MEMBER = '<d:explicitMember dimension="dei:LegalEntityAxis">test:EntityMember</d:explicitMember>'
SINGLE = "http://www.sec.gov/CIK"


def instance(*, member=MEMBER, additional="", extra="", with_facts=True):
    def context(ref, dim, stock=False):
        p = (f"<instant>{CLOSE}</instant>" if stock else
             f"<startDate>2021-01-01</startDate><endDate>{CLOSE}</endDate>")
        return (f'<context id="{ref}"><entity><identifier scheme="{SINGLE}">{PRIMARY}</identifier>'
                + (f"<segment>{dim}</segment>" if dim else "") + f"</entity><period>{p}</period></context>")
    body = f"""<xbrl xmlns="http://www.xbrl.org/2003/instance" xmlns:d="http://xbrl.org/2006/xbrldi"
     xmlns:test="http://example.invalid/company" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
     xmlns:iso="http://www.xbrl.org/2003/iso4217" xmlns:dei="http://xbrl.sec.gov/dei/2021q4"
     xmlns:gaap="http://fasb.org/us-gaap/2021">
    {context("p", "")}{context("q", member)}{context("ps", "", True)}{context("qs", member, True)}
    <unit id="usd"><measure>iso:USD</measure></unit>
    <dei:EntityCentralIndexKey contextRef="p">{PRIMARY}</dei:EntityCentralIndexKey>
    <dei:EntityCentralIndexKey contextRef="q">{OTHER}</dei:EntityCentralIndexKey>
    <dei:DocumentPeriodEndDate contextRef="p">{CLOSE}</dei:DocumentPeriodEndDate>
    <dei:DocumentType contextRef="p">10-Q</dei:DocumentType>
    <dei:DocumentFiscalYearFocus contextRef="p">2021</dei:DocumentFiscalYearFocus>
    <dei:DocumentFiscalPeriodFocus contextRef="p">Q1</dei:DocumentFiscalPeriodFocus>
    <dei:AmendmentFlag contextRef="p">false</dei:AmendmentFlag>
    {additional}"""
    if with_facts:
        body += """
        <gaap:Assets contextRef="ps" unitRef="usd" decimals="-3">1000000</gaap:Assets>
        <gaap:Assets contextRef="qs" unitRef="usd" decimals="-3">90000</gaap:Assets>
        <gaap:LiabilitiesAndStockholdersEquity contextRef="qs" unitRef="usd">90000</gaap:LiabilitiesAndStockholdersEquity>
        <gaap:Revenues contextRef="q" unitRef="usd" decimals="0">124</gaap:Revenues>
        <gaap:OperatingIncomeLoss contextRef="q" unitRef="usd" xsi:nil="true"/>
        <gaap:NetIncomeLoss contextRef="q" unitRef="usd">0</gaap:NetIncomeLoss>
        <test:Assets contextRef="qs" unitRef="usd">999</test:Assets>"""
    return (body + extra + "</xbrl>").encode()


def record(body=None):
    raw = instance() if body is None else body
    data = dict(facts.extract(raw, FILING), **FILING, path_cik=OTHER, file=FILE)
    registry.validate_record(data, FILING)
    return data


def asset(value="90000", code=OTHER):
    return empty_row(code, 2021, "assets", FILED, "observado", "Q1") | dict(
        form="10-Q", accession=ACC, unit="USD", value=value, end=CLOSE, filed=FILED, tag="Assets",
        taxonomy="us-gaap", reported_fy="2021", reported_fp="Q1")


def header(*filers):
    links = "".join(f'<span class="companyName">Example (Filer) <a href="/cgi-bin/browse-edgar?CIK={c}">'
                    f'{c}</a></span>' for c in filers)
    return (f"<strong>Form 10-Q</strong> Accession No. {ACC} Filing Date {FILED}"
            f" Period of Report {CLOSE} {links}").encode()


def block():
    return dict(reportDate=[CLOSE], accessionNumber=[ACC], filingDate=[FILED], form=["10-Q"],
                isXBRL=[1], primaryDocument=[DOC])


def fake_bulk():
    target = BytesIO()
    with ZipFile(target, "w") as z:
        z.writestr(f"CIK{OTHER}.json", json.dumps({"cik": OTHER, "filings": {"recent": block()}}))
        z.writestr(f"CIK{PRIMARY}-submissions-001.json", json.dumps(block()))
        z.writestr(f"CIK{THIRD}.json", json.dumps(dict(cik=THIRD, filings=dict(recent=block() | {"isXBRL": [0]}))))
    return ZipFile(target)


class Identity(unittest.TestCase):
    def test_original_matches_both_only_in_their_respective_contexts(self):
        data = record()
        proof = verify_registered.match_registry(data, instance())
        self.assertEqual(data["primary"], PRIMARY)
        self.assertIn(("us-gaap", "Assets", "USD", None, CLOSE, Decimal(90000)), proof[OTHER])
        self.assertNotIn(("us-gaap", "Assets", "USD", None, CLOSE, Decimal(1000000)), proof[OTHER])
        self.assertIn(("us-gaap", "NetIncomeLoss", "USD", "2021-01-01", CLOSE, Decimal(0)), proof[OTHER])
        self.assertNotIn("OperatingIncomeLoss", {v[1] for v in proof[OTHER]})
        self.assertTrue(verify_registered.verify_registered(data, instance(), [asset()])["verified"])
        with self.assertRaises(AssertionError):
            verify_registered.verify_registered(data, instance(), [asset("1000000")])
        with self.assertRaises(AssertionError):
            verify_registered.match_registry(data, instance().replace(b"90000", b"20000"))

    def test_an_unrelated_or_ambiguous_axis_never_enters_consolidated_data(self):
        for member in (MEMBER * 2, MEMBER.replace("dei:", "test:"), MEMBER.replace("LegalEntity", "Geography"),
                       MEMBER.replace("explicitMember", "typedMember")):
            with self.subTest(member=member):
                self.assertNotIn(OTHER, record(instance(member=member))["roles"])
        for supplement in (
            f'<dei:EntityCentralIndexKey contextRef="q">{THIRD}</dei:EntityCentralIndexKey>',
            '<dei:DocumentFiscalPeriodFocus contextRef="q">Q2</dei:DocumentFiscalPeriodFocus>',
            '<dei:EntityCentralIndexKey contextRef="q" xsi:nil="true"/>',
        ):
            with self.subTest(supplement=supplement):
                self.assertNotIn(OTHER, record(instance(additional=supplement))["roles"])

    def test_calculation_terms_outside_the_menu_retain_their_own_exact_context(self):
        extra = """
        <gaap:PassengerRevenueMainline contextRef="p" unitRef="usd">1200</gaap:PassengerRevenueMainline>
        <gaap:PassengerRevenueMainline contextRef="q" unitRef="usd">31</gaap:PassengerRevenueMainline>
        <test:PassengerRevenueMainline contextRef="q" unitRef="usd">999</test:PassengerRevenueMainline>"""
        body = instance(extra=extra)
        proof = record(body)
        amounts = verify_registered.match_registry(proof, body)
        for code, expected in ((PRIMARY, 1200), (OTHER, 31)):
            self.assertEqual([r[5] for r in amounts[code] if r[1] == "PassengerRevenueMainline"], [expected])

    def test_reject_invalid_unit_scale_identity_and_calendar(self):
        for token, replacement in ((b"0000000001</dei:", b"0000000002</dei:"), (b'id="qs"', b'id="q"'),
                                   (b'decimals="-3"', b'scale="3"'), (b'90000', b'NaN'),
                                   (SINGLE.encode(), b"http://example.invalid/CIK")):
            with self.subTest(token=token), self.assertRaises(ValueError):
                record(instance().replace(token, replacement))
        wrong = record(instance().replace(b"/iso4217", b"/company"))
        self.assertFalse(wrong["roles"][OTHER]["facts"])
        for xml in (instance().replace(b">Q1<", b">FY<"), instance().replace(b">false<", b">true<"),
                    instance().replace(b">2021<", b">x<")):
            self.assertNotIn(OTHER, record(xml)["roles"])

    def test_audit_marker_verifies_existing_quarter_only_without_admitting_other_scenarios(self):
        flag = b"<scenario><test:scenarioName>Unaudited</test:scenarioName></scenario>"
        body = instance().replace(b"</period></context>", b"</period>" + flag + b"</context>")
        data = record(body)
        self.assertFalse(data["confirmed"])
        self.assertEqual(set(data["roles"]), {PRIMARY})
        self.assertEqual(data["unaudited"], ["p", "ps"])
        verify_registered.match_registry(data, body)
        empty, original = scope.resolve(PRIMARY, None, [KEY], FILED, {ACC: facts.compact(data)})
        self.assertIsNone(empty)
        row = asset("1000000", PRIMARY)
        scope.annotate(PRIMARY, [row], original)
        self.assertEqual(json.loads(row["entity_evidence"])[ACC]["unaudited"], ["p", "ps"])
        with self.assertRaises(ValueError):
            scope.annotate(PRIMARY, [row | {"value": "999"}], original)
        for marker in (b"Forecast", b"Unaudited<test:Other/>", b"Unaudited</test:scenarioName><test:scenarioName>"):
            other = body.replace(b"Unaudited", marker)
            with self.assertRaises(ValueError):
                record(other)
            with self.assertRaises(AssertionError):
                verify_registered.match_registry(data, other)
        for other in (body.replace(b">10-Q<", b">10-K<"), body.replace(b">false<", b">true<"),
                      body.replace(b"2021-03-31</dei:", b"2021-03-30</dei:")):
            with self.assertRaises(ValueError):
                record(other)

    def test_verified_close_does_not_violate_another_fiscal_quarter(self):
        other = ACC[:-1] + "2"
        filings = [(ACC, "10-Q", "2021-03-30", FILED), (other, "10-Q", "2021-06-30", "2021-08-04")]
        original = dict(verified_end=CLOSE, identity=dict(DocumentFiscalYearFocus="2021",
                                                         DocumentFiscalPeriodFocus="Q1"))
        next_q = dict(accn=other, form="10-Q", filed="2021-08-04", end="2021-06-30", fy=2021, fp="Q2",
                      start="2021-04-01", val=0)

        def blocked(**updates):
            entries = {ACC: original.copy()}
            data = {"facts": {"us-gaap": {"NetIncomeLoss": {"units": {"USD": [next_q | updates]}}}}}
            scope.protect_periods(data, filings, entries, "2021-09-01")
            return bool(entries[ACC].get("keep_calendar"))

        self.assertFalse(blocked())
        self.assertTrue(blocked(fp="Q1"))
        self.assertTrue(blocked(fy=2020))
        self.assertTrue(blocked(start="2021-04-02"))
        self.assertFalse(blocked(start="2021-04-02", segment="regional"))
        self.assertFalse(blocked(start="2021-04-02", filed="2022-08-01"))

    def test_original_close_requires_cover_balanced_totals_and_two_exact_flows(self):
        earlier = "2021-03-30"
        wrong = FILING | {"filers": [PRIMARY], "end": earlier}
        original = instance(extra="""
            <gaap:LiabilitiesAndStockholdersEquity contextRef="ps" unitRef="usd">1000000</gaap:LiabilitiesAndStockholdersEquity>
            <gaap:Revenues contextRef="p" unitRef="usd">2000</gaap:Revenues>
            <gaap:NetIncomeLoss contextRef="p" unitRef="usd">400</gaap:NetIncomeLoss>""")
        def as_report(body):
            return dict(facts.extract(body, wrong), **wrong, file=FILE, path_cik=PRIMARY)
        doc = as_report(original)
        self.assertTrue(registry.usable_original(doc))
        self.assertEqual(doc["verified_end"], CLOSE)
        registry.validate_record(doc, wrong)
        verify_registered.match_registry(doc, original)
        submitted = [(ACC, KEY[1], earlier, FILED)]
        reports = {ACC: facts.compact(doc)}
        _, roles = scope.resolve(PRIMARY, None, submitted, FILED, reports)
        self.assertEqual(scope.eligible_filings(submitted, roles, PRIMARY), [KEY])
        duplicate = submitted + [(ACC[:-1]+"9", *KEY[1:])]
        occupied = scope.applicable(PRIMARY, reports, duplicate, FILED)
        self.assertEqual(scope.eligible_filings(duplicate, occupied, PRIMARY), duplicate)
        row = asset("1000000", PRIMARY)
        scope.annotate(PRIMARY, [row], roles)
        self.assertEqual(row["submissions_end"], earlier)
        self.assertIn(CLOSE, row["period_evidence"])
        scope.annotate(PRIMARY, [row], roles, recheck=True)
        with self.assertRaises(ValueError):
            scope.annotate(PRIMARY, [row | {"submissions_end": None}], roles, recheck=True)
        for body in (instance(), original.replace(b">400</gaap:", b"></gaap:"),
                     original.replace(b"1000000</gaap:Liabilities", b"1000001</gaap:Liabilities"),
                     original.replace(b"2021-03-31</dei:", b"2021-03-29</dei:")):
            self.assertFalse(registry.usable_original(as_report(body)))
        broken = deepcopy(doc)
        broken["verified_end"] = earlier
        with self.assertRaises(ValueError):
            registry.validate_record(broken, wrong)

    def test_duplicate_cik_requires_same_identifier_and_exact_fiscal_cover(self):
        duplicate = (f'<dei:EntityCentralIndexKey contextRef="ps">{PRIMARY}</dei:EntityCentralIndexKey>')
        data = record(instance(extra=duplicate))
        self.assertEqual(data["context"], "p")
        self.assertTrue(data["confirmed"])
        with self.assertRaises(ValueError):
            record(instance(extra=duplicate.replace(PRIMARY, OTHER)))
        with self.assertRaises(ValueError):
            record(instance(extra=duplicate).replace(b'<dei:DocumentType contextRef="p">',
                                                     b'<dei:DocumentType contextRef="ps">'))

    def test_rewrite_also_erases_wrong_comparatives_and_dei(self):
        imported = {"cik": int(OTHER), "facts": {"us-gaap": {"Assets": {"units": {"USD": [
            dict(accn=ACC, end=CLOSE, val=1000000), dict(accn=ACC, end="2020-12-31", val=700000),
            dict(accn="elsewhere", end="2019-12-31", val=12)]}}}}}
        source = deepcopy(imported)
        current, roles = scope.resolve(OTHER, imported, [KEY], FILED, {ACC: facts.compact(record())})
        self.assertEqual(imported, source)
        values = current["facts"]["us-gaap"]["Assets"]["units"]["USD"]
        self.assertEqual([v["val"] for v in values], [12, "90000"])
        self.assertEqual(values[1]["registrant_context"], "qs")
        self.assertEqual(set(roles), {ACC})
        absent = record(instance(member=MEMBER.replace("dei:", "test:")))
        empty, _ = scope.resolve(OTHER, imported, [KEY], FILED, {ACC: facts.compact(absent)})
        self.assertEqual(empty["facts"]["us-gaap"]["Assets"]["units"]["USD"], [values[0]])
        with self.assertRaises(ValueError):
            scope.resolve(PRIMARY, imported, [KEY], FILED, {ACC: facts.compact(record())})
        self.assertEqual(scope.resolve(OTHER, None, [KEY], "2021-05-09", {ACC: facts.compact(record())}), (None, {}))

    def test_only_compatible_precision_same_context_uses_actual_higher_precision(self):
        extra = '<gaap:Revenues contextRef="q" unitRef="usd" decimals="-1">120</gaap:Revenues>'
        data = record(instance(extra=extra))
        role = data["roles"][OTHER]
        self.assertEqual([r[5] for r in scope.canonical_facts(role) if r[1] == "Revenues"], ["124"])
        row = asset() | dict(account="revenue", tag="Revenues", value="124", start="2021-01-01")
        scope.annotate(OTHER, [row], {ACC: data})
        self.assertEqual(len(json.loads(row["entity_evidence"])[ACC]["reported_precision"]), 2)
        for n, ref, decimals in (("125", "q", "0"), ("126", "q", "0"), ("124", "different", "0"),
                                 ("125", "q", None), ("124", "q", "-1")):
            items = [(Decimal(n), ref, decimals), (Decimal("120"), "q", "-1")]
            self.assertIsNone(scope.consistent_precision(items))

    def test_only_a_proven_duplicate_cover_can_be_excluded(self):
        key2 = ("0000000002-21-000002", *KEY[1:])
        bundle = record(instance(with_facts=False)) | {"accession": key2[0]}
        a, b = [KEY, key2], {ACC: record(), key2[0]: bundle}
        self.assertEqual(scope.eligible_filings(a, b, OTHER), [KEY])
        self.assertEqual(scope.eligible_filings(a, b, PRIMARY), a)
        for change in (dict(dei_only=False), dict(confirmed=False), dict(form="10-Q/A")):
            self.assertEqual(scope.eligible_filings(a, b | {key2[0]: bundle | change}, OTHER), a)
        expanded = instance(with_facts=False, extra='<test:Revenue contextRef="p">0</test:Revenue>')
        self.assertFalse(record(expanded)["dei_only"])

    def test_member_precision_needs_its_own_fact_and_xml_context(self):
        data = record()
        row = asset() | dict(account="revenue", tag="Revenues", start="2021-01-01", value="124")
        scope.annotate(OTHER, [row], {ACC: data})
        frames = [row, row | {"value": "123"}, row | {"cik": PRIMARY}, row | {"tag": "NetIncomeLoss"},
                  row | {"form": "10-Q/A"}, row | {"accession": "0000000001-21-000115"}]
        output = attach_precision(pd.DataFrame(frames, index=[1] * len(frames)), None)
        self.assertEqual(output[DECIMALS].notna().sum(), 1)
        self.assertEqual(output[DECIMALS].iloc[0], "0")
        self.assertEqual(output[ARCHIVE].iloc[0], registry.instance_url(data))
        self.assertEqual(output.value.tolist(), [r["value"] for r in frames])
        stale = json.loads(row["entity_evidence"])
        stale[ACC]["precision"]["context"] = "p"
        changed = row | {"entity_evidence": facts.compact(stale)}
        self.assertIsNone(attach_precision(pd.DataFrame([changed]), None)[DECIMALS].dropna().get(0))
        with self.assertRaises(ValueError):
            scope.annotate(OTHER, [changed], {ACC: data}, recheck=True)
        different = record(instance(extra='<gaap:Revenues contextRef="q" unitRef="usd" decimals="-1">124</gaap:Revenues>'))
        scope.annotate(OTHER, [row], {ACC: different})
        self.assertNotIn("precision", json.loads(row["entity_evidence"])[ACC])

    def test_serialized_amount_and_prior_quarter_are_rechecked(self):
        previous = record()
        roles = {ACC: previous}
        row = asset()
        self.assertEqual(scope.annotate(OTHER, [row], roles), Counter(scoped_rows=1, scoped_values=1, member_values=1))
        self.assertEqual(json.loads(row["entity_evidence"])[ACC]["contexts"], ["qs"])
        csv = csv_for(pd.DataFrame([row | dict(ticker="EX", company="Example")]))
        result = pd.read_csv(BytesIO(csv), dtype=str)
        self.assertEqual(result.entity_evidence.iloc[0], row["entity_evidence"])
        self.assertEqual(scope.annotate(OTHER, [row], roles, recheck=True)["member_values"], 1)
        for change in (dict(entity_evidence=None), dict(unit="EUR"), dict(end="2021-04-01"),
                       dict(value="1000000"), dict(tag="Liabilities")):
            with self.assertRaises(ValueError):
                scope.annotate(OTHER, [row | change], roles, recheck=True)
        residual = asset() | dict(status="calculado_acumulados", account="revenue", tag="Revenues", period="Q2",
                                  start="2021-04-01", end="2021-06-30", accession="0000000002-21-000008",
                                  ytd_accession=ACC, ytd_start="2021-01-01", ytd_end=CLOSE,
                                  ytd_value="124", value="6", cumulative_value="130")
        scope.annotate(OTHER, [residual], roles)
        self.assertEqual(json.loads(residual["entity_evidence"])[ACC]["contexts"], ["q"])
        with self.assertRaises(ValueError):
            scope.annotate(OTHER, [residual | {"ytd_value": "123"}], roles)


class Registry(unittest.TestCase):
    def test_inactive_filers_are_detected_across_all_pages_and_cache_is_revalidated(self):
        read = Mock(return_value=(OTHER, FILE, instance()))
        with fake_bulk() as z, TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / registry.FILE
            self.assertEqual(registry.shared(z, [OTHER], FILED), {ACC: FILING})
            self.assertFalse(registry.shared(z, [OTHER], CLOSE))
            self.assertFalse(registry.shared(z, [THIRD], FILED))
            first = registry.prepare(path, z, [OTHER], FILED, None, None, reader=read)
            self.assertEqual(first["participants"], [OTHER])
            previous = root, dict(registrants=first)
            again = registry.prepare(root / "copy", z, [OTHER], FILED, None, None, previous, reader=read)
            self.assertEqual(again["retained"], 1)
            self.assertEqual(read.call_count, 1)
            self.assertFalse(registry.read(path, THIRD))
            rows = registry.read(path)
            self.assertEqual(set(rows), {PRIMARY, OTHER})
            self.assertEqual(rows[OTHER], registry.read(path, OTHER))
            self.assertEqual(json.loads(rows[OTHER][ACC]), record())
            lost = root, dict(registrants=first | dict(sha256="0" * 64))
            meta = registry.prepare(root / "new", z, [THIRD], FILED, None, None, lost,
                                    related=[OTHER], reader=read)
            self.assertEqual(meta["retained"], 0)
            self.assertEqual(meta["participants"], [])
            self.assertEqual(read.call_count, 2)

    def test_record_cannot_move_between_entities(self):
        for kind in ("wrong_member", "reused_context", "unit", "date", "file", "cover", "digest", "position"):
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                data = record()
                role = data["roles"][OTHER]
                if kind == "wrong_member":
                    role["member"] = ""
                if kind == "reused_context":
                    role["facts"][0][6] = "ps"
                if kind == "unit":
                    role["facts"][0][2] = "USD/shares"
                if kind == "date":
                    data["identity"]["DocumentPeriodEndDate"] = "2019-12-31"
                if kind == "file":
                    data["file"] = "../file-20210331.xml"
                if kind == "cover":
                    data["dei_only"] = True
                if kind == "digest":
                    data["sha256"] = "g" * 64
                if kind == "position":
                    data["path_cik"] = THIRD
                registry.validate_record(data, FILING)

    def test_each_amount_is_replayed_after_serialization(self):
        with fake_bulk() as z, TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / registry.FILE
            meta = registry.prepare(path, z, [OTHER], FILED, None, None, reader=lambda *_: (OTHER, FILE, instance()))
            pq.write_table(pa.table({"cik": [OTHER]}), root / "issuers.parquet")
            pq.write_table(pa.Table.from_pylist([], schema=SCHEMA), root / "ifrs.parquet")
            row = asset()
            amounts = scope.annotate(OTHER, [row], {ACC: record()})
            info = dict(registrants=meta, as_of=FILED, verified=amounts)
            def run(**changes):
                pq.write_table(pa.Table.from_pylist([row | changes], schema=SCHEMA), root / "annual.parquet")
                return audit.audit_registrants(root, info)
            self.assertEqual(run(), amounts)
            for changes in (dict(cik=THIRD, entity_evidence=None), dict(value="1000000"), dict(entity_evidence=None),
                            dict(unit="CAD"), dict(accession="0000000003-21-000111")):
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    run(**changes)
            info["registrants"]["participants"] = []
            with self.assertRaises(ValueError):
                run()

    def test_later_amendment_must_prove_the_very_same_account_and_interval(self):
        from annual_sources import snapshot_database
        amendment = ACC[:-1] + "2"
        filing = FILING | {"accession": amendment, "filed": "2021-08-02", "form": "10-Q/A", "filers": [PRIMARY]}
        body = instance(extra='<gaap:NetIncomeLoss contextRef="p" unitRef="usd">1</gaap:NetIncomeLoss>')
        body = body.replace(b"false</dei:AmendmentFlag>", b"true</dei:AmendmentFlag>")
        report = dict(facts.extract(body, filing), **filing, path_cik=PRIMARY, file=FILE)
        registry.validate_record(report, filing)
        records = {amendment: report}
        old = asset("990000", PRIMARY)
        new = asset("1000000", PRIMARY) | dict(accession=amendment, filed=filing["filed"], form=filing["form"])
        scope.annotate(PRIMARY, [new], records)
        with TemporaryDirectory() as tmp, snapshot_database() as db:
            before, after = (Path(tmp) / f"{k}.parquet" for k in ("old", "new"))
            args = [str(before), PRIMARY, PRIMARY, str(after), PRIMARY, PRIMARY]

            def check(prior, current):
                pq.write_table(pa.Table.from_pylist([prior], schema=SCHEMA), before)
                pq.write_table(pa.Table.from_pylist([current], schema=SCHEMA), after)
                return audit.amended_amounts(db, records, args)

            self.assertEqual(check(old, new), (1, 1, 0))
            self.assertEqual(check(old | {"value": "1000000"}, new), (1, 0, 0))
            for change in (dict(end="2021-03-30"), dict(value="1"), dict(value=None),
                           dict(reported_fy="2020"), dict(tag="Cash"), dict(unit="CAD"), dict(entity_evidence=None)):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    check(old, new | change)
            with self.assertRaises(ValueError):
                check(old | {"filed": new["filed"]}, new)

    def test_an_entity_correction_requires_primary_proof_and_a_verified_replacement(self):
        from annual_sources import snapshot_database
        with TemporaryDirectory() as tmp, snapshot_database() as db:
            first, second = (Path(tmp) / f"{k}.parquet" for k in ("old", "new"))
            args = [str(first), OTHER, OTHER, str(second), OTHER, OTHER]
            registry_data = {ACC: record()}
            def apply(old, new):
                pq.write_table(pa.Table.from_pylist([old], schema=SCHEMA), first)
                pq.write_table(pa.Table.from_pylist([new], schema=SCHEMA), second)
                return audit.corrected_entities(db, registry_data, args, "a.value IS DISTINCT FROM b.value")
            item = asset()
            scope.annotate(OTHER, [item], registry_data)
            self.assertEqual(apply(asset("1000000"), item), (1, 0))
            for pair in ((asset("1000000"), asset()), (asset("1000001"), item),
                         (asset("1000000"), asset(None)), (asset("1000000"), item | {"end": "2020-12-31"})):
                with self.assertRaises(ValueError):
                    apply(*pair)
            registry_data[ACC]["roles"].pop(OTHER)
            self.assertEqual(apply(asset("1000000"), asset(None)), (0, 1))


class Live(unittest.TestCase):
    def test_temporary_index_failure_accepts_only_exact_verified_sec_filing_page(self):
        root = f"/Archives/edgar/data/1/{ACC.replace('-', '')}/"
        links = (f'<a href="/ix?doc={root}{DOC}">report</a>'
                 f'<a href="{root}{FILE}">instance</a>').encode()
        filing = FILING | {"filers": [PRIMARY]}
        page = header(PRIMARY) + links
        visited = []
        status = 504

        def read(url, contact, out):
            self.assertTrue(url.startswith("https://www.sec.gov" + root))
            name = url.rsplit("/", 1)[-1]
            visited.append(name)
            if name == "index.json":
                response = requests.Response()
                response.status_code = status
                raise requests.HTTPError(response=response)
            out.write_bytes({ACC + "-index.htm": page, FILE: instance()}[name])

        self.assertEqual(registry.fetch(filing, {PRIMARY}, None, read), (PRIMARY, FILE, instance()))
        self.assertEqual(visited, ["index.json", ACC + "-index.htm", FILE])
        for page in (header(PRIMARY, OTHER) + links,
                     header(PRIMARY) + links.replace(b"/data/1/", b"/data/2/"),
                     header(PRIMARY) + links.replace(DOC.encode(), b"other.htm"),
                     header(PRIMARY) + links + f'<a href="{root}other_htm.xml">'.encode()):
            with self.assertRaises(ValueError):
                registry.fetch(filing, {PRIMARY}, None, read)
        for status in (403, 429):
            visited.clear()
            with self.assertRaises(requests.HTTPError):
                registry.fetch(filing, {PRIMARY}, None, read)
            self.assertEqual(visited, ["index.json"])

    def test_header_filing_and_complete_list_are_required(self):
        self.assertEqual(live.index_issuers(OTHER, KEY, header(PRIMARY, OTHER)), [PRIMARY, OTHER])
        self.assertEqual(live.index_issuers(OTHER, KEY, header(OTHER)), [OTHER])
        for bad in (header(PRIMARY), header(OTHER, OTHER), header(OTHER).replace(b"Filer", b"Issuer"),
                    header(OTHER).replace(CLOSE.encode(), b"2021-04-30"), header(OTHER).replace(b"10-Q", b"10-Q/A"),
                    header(OTHER).replace(ACC.encode(), b"0000000002-21-000100"),
                    header(OTHER) + b'<span class="companyName">Company B'):
            with self.subTest(page=bad), self.assertRaises(ValueError):
                live.index_issuers(OTHER, KEY, bad)

    def test_live_xml_only_for_joint_filings(self):
        blobs = {ACC + "-index.htm": header(OTHER), FILE: instance()}
        base = f"/Archives/edgar/data/2/{ACC.replace('-', '')}"
        blobs["index.json"] = json.dumps(dict(directory=dict(
            name=base, item=[dict(name=FILE), dict(name=DOC)]))).encode()
        steps = []
        def read(url, contact, out):
            self.assertTrue(url.startswith("https://www.sec.gov" + base + "/"))
            name = url.rsplit("/", 1)[1]
            steps.append(name)
            out.write_bytes(blobs[name])
        self.assertIsNone(live.check_report(OTHER, KEY, DOC, None, download=read))
        self.assertEqual(steps, [ACC + "-index.htm"])
        blobs[ACC + "-index.htm"] = header(PRIMARY, OTHER)
        self.assertEqual(json.loads(live.check_report(OTHER, KEY, DOC, None, download=read)), record())
        self.assertEqual(steps[-2:], ["index.json", FILE])
        blobs["index.json"] = blobs["index.json"].replace(b"/2/", b"/1/")
        with self.assertRaises(ValueError):
            live.check_report(OTHER, KEY, DOC, None, download=read)

    def test_a_stale_release_cannot_certify_a_different_filing_or_issuer(self):
        docs = {}
        listings = dict(recent=block(), files=[])
        history(listings, 2021, None, documents=docs)
        self.assertEqual(docs, {KEY: DOC})
        cert = (OTHER, FILED, live.fingerprint(docs, FILED))
        check = Mock(return_value=facts.compact(record()))
        self.assertFalse(live.complete(OTHER, docs, FILED, None, {}, cert, check))
        check.assert_not_called()
        self.assertFalse(live.complete(OTHER, docs, CLOSE, None, {}, None, check))
        check.assert_not_called()
        for c, doc, stamp in ((OTHER, "other.htm", cert), (PRIMARY, DOC, cert), (OTHER, DOC, None)):
            self.assertIn(ACC, live.complete(c, {KEY: doc}, FILED, None, {}, stamp, check))
        self.assertEqual(check.call_count, 3)
        check.return_value = None
        with self.assertRaises(ValueError):
            live.complete(OTHER, docs, FILED, None, {ACC: facts.compact(record())}, None, check)

    def test_live_wrong_and_missing_companyfacts_resolve_to_the_same_registrant(self):
        indexed = {ACC: facts.compact(record())}
        for response in ({"cik": 2, "facts": {"us-gaap": {"Assets": {"units": {
                "USD": [dict(accn=ACC, end=CLOSE, val=1000000)]}}}}}, None):
            def load(url, contact):
                if "companyfacts" in url:
                    return response
                return dict(cik=OTHER, filings=dict(recent=block(), files=[]))
            values = dict(cik=OTHER, years=[2021], accounts=("assets",), as_of=FILED,
                          contact=None, load=load, periods=["Q1"])
            result, = live_rows(**values, check_report=lambda *_: indexed[ACC])
            self.assertEqual(result["value"], "90000")
            self.assertEqual(json.loads(result["entity_evidence"])[ACC]["cik"], OTHER)
            self.assertEqual(result, live_rows(**values, registrants=indexed)[0])

