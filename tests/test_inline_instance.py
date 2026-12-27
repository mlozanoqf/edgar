"""Strict fallback for an unreadable SEC extraction. All data are synthetic."""
from io import BytesIO
import json
import unittest
from zipfile import ZipFile
from xml.etree import ElementTree as ET

import requests

from registrant_facts import extract
from registrant_index import fetch, read_instance, validate_record
from registrant_scope import resolve, annotate
from test_registrants import ACC, CLOSE, DOC, FILE, FILED, FILING, KEY, OTHER, PRIMARY, asset, instance
from verify_registered import match_registry


def archive(data, name=DOC):
    out = BytesIO()
    with ZipFile(out, "w") as bundle:
        bundle.writestr(name, data)
    return out.getvalue()


def inline():
    return f"""<html xmlns="http://www.w3.org/1999/xhtml" xmlns:x="http://www.xbrl.org/2003/instance"
        xmlns:iso="http://www.xbrl.org/2003/iso4217" xmlns:ix="http://www.xbrl.org/2013/inlineXBRL"
        xmlns:d="http://xbrl.sec.gov/dei/2021q4" xmlns:g="http://fasb.org/us-gaap/2021"
        xmlns:t="http://www.xbrl.org/inlineXBRL/transformation/2020-02-12">
      <body><ix:resources>
       <x:context id="d"><x:entity><x:identifier scheme="http://www.sec.gov/CIK">{PRIMARY}</x:identifier></x:entity>
         <x:period><x:startDate>2021-01-01</x:startDate><x:endDate>{CLOSE}</x:endDate></x:period></x:context>
       <x:context id="s"><x:entity><x:identifier scheme="http://www.sec.gov/CIK">{PRIMARY}</x:identifier></x:entity>
         <x:period><x:instant>{CLOSE}</x:instant></x:period></x:context>
       <x:unit id="u"><x:measure>iso:USD</x:measure></x:unit></ix:resources>
       <ix:nonNumeric name="d:EntityCentralIndexKey" contextRef="d">{PRIMARY}</ix:nonNumeric>
       <ix:nonNumeric name="d:DocumentFiscalYearFocus" contextRef="d">2021</ix:nonNumeric>
       <ix:nonNumeric name="d:DocumentFiscalPeriodFocus" contextRef="d">Q1</ix:nonNumeric>
       <ix:nonNumeric name="d:DocumentType" contextRef="d">10-Q</ix:nonNumeric>
       <ix:nonNumeric name="d:DocumentPeriodEndDate" contextRef="d" format="t:date-monthname-day-year-en">
        <ix:nonNumeric name="d:CurrentFiscalYearEndDate" contextRef="d">March 31</ix:nonNumeric>, 2021</ix:nonNumeric>
       <ix:nonNumeric name="d:AmendmentFlag" contextRef="d" format="t:fixed-false">false</ix:nonNumeric>
       <ix:nonFraction contextRef="s" unitRef="u" name="g:Assets" format="t:num-dot-decimal" scale="3"
        decimals="-3">1,000</ix:nonFraction>
       <ix:nonFraction contextRef="d" unitRef="u" name="g:NetIncomeLoss" sign="-" scale="6"
        decimals="-5">3.4</ix:nonFraction>
       <ix:nonFraction contextRef="d" unitRef="u" name="g:IncomeTaxExpenseBenefit"
        format="t:fixed-zero" scale="3" decimals="-3">—</ix:nonFraction>
      </body></html>""".encode()


class InlineEvidence(unittest.TestCase):
    def test_only_the_primary_in_the_original_archive_supplies_an_amount(self):
        filing = FILING | {"filers": [PRIMARY]}
        name = ACC + "-xbrl.zip"
        body = archive(inline())
        base = f"/Archives/edgar/data/1/{ACC.replace('-', '')}"
        listing = {"directory": {"name": base, "item": [{"name": n} for n in (DOC, FILE, name)]}}
        def download(url, contact, dest):
            self.assertTrue(url.startswith("https://www.sec.gov" + base))
            dest.write_bytes({"index.json": json.dumps(listing).encode(), name: body}[url.rsplit("/", 1)[1]])

        entry = read_instance(filing, PRIMARY, FILE, b"<xbrl", None, download)
        validate_record(entry, filing)
        self.assertEqual(entry["file"], name)
        self.assertEqual(len(match_registry(entry, body)[PRIMARY]), 3)
        facts, roles = resolve(PRIMARY, {}, [KEY], FILED, {ACC: json.dumps(entry)})
        values = {k: v["units"]["USD"][0]["val"] for k, v in facts["facts"]["us-gaap"].items()}
        self.assertEqual(values, {"Assets": "1000000", "NetIncomeLoss": "-3400000", "IncomeTaxExpenseBenefit": "0"})
        observed = asset(values["Assets"], PRIMARY)
        annotate(PRIMARY, [observed], roles)
        self.assertEqual(json.loads(observed["entity_evidence"])[ACC]["inline_document"], DOC)
        self.assertRaises(ET.ParseError, read_instance, FILING, PRIMARY, FILE, b"<xbrl", None, download)
        del listing["directory"]["item"][-1]
        self.assertRaises(ET.ParseError, read_instance, filing, PRIMARY, FILE, b"<xbrl", None, download)
        self.assertRaises(AssertionError, match_registry, entry, archive(inline().replace(b"1,000", b"2,000")))

    def test_no_repairs_ambiguous_numbers_or_unknown_rules(self):
        filing = FILING | {"filers": [PRIMARY]}
        for source in (archive(inline(), "other.htm"), b"other",
                       archive(inline().replace(b"1,000", b"10,00")),
                       archive(inline().replace(b"num-dot-decimal", b"unverified")),
                       archive(inline().replace(b"2020-02-12", b"2000-01-01")),
                       archive(inline().replace(b'sign="-"', b'sign="+"')),
                       archive(inline().replace(b'1,000', b'1,<ix:exclude>999</ix:exclude>000')),
                       archive(inline().replace(b'scale="6"', b'scale="600"'))):
            with self.assertRaises(ValueError):
                extract(source, filing, archive=True)

    def test_only_registered_paths_after_transient_http_error(self):
        calls = []
        def download(url, _, dest):
            calls.append(url)
            if "/data/1/" in url:
                response = requests.Response()
                response.status_code = status
                raise requests.HTTPError(response=response)
            folder = f"/Archives/edgar/data/{int(OTHER)}/{ACC.replace('-', '')}"
            self.assertTrue(url.startswith("https://www.sec.gov" + folder))
            body = json.dumps({"directory": {"name": folder, "item": [{"name": DOC}, {"name": FILE}]}})
            dest.write_bytes(body.encode() if url.endswith("json") else instance())
        status = 504
        self.assertEqual(fetch(FILING, {PRIMARY}, None, download), (OTHER, FILE, instance()))
        self.assertEqual(len(calls), 3)
        for status in (403, 429):
            calls.clear()
            self.assertRaises(requests.HTTPError, fetch, FILING, {PRIMARY}, None, download)
            self.assertEqual(len(calls), 1)

