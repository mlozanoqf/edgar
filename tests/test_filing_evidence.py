"""Verify the SEC evidence lookup without contacting EDGAR."""
import json
import unittest

from verify_sec_filings import annual_exhibit, verify_document
from verify_snapshot_sample import inline_set, original_facts, primary_inputs


class FilingEvidenceTests(unittest.TestCase):
    def test_legacy_instance_in_same_directory_and_official_namespace_only(self):
        accession = "0000000123-16-000001"
        path = "/Archives/edgar/data/123/000000012316000001"
        name = "example-20151231.xml"
        instance = b"""<xbrl xmlns="http://www.xbrl.org/2003/instance"
                xmlns:gaap="http://fasb.org/us-gaap/2015-01-31">
                <context id="c"><entity><identifier>0000000123</identifier></entity>
                <period><instant>2015-12-31</instant></period></context>
                <unit id="usd"><measure>iso4217:USD</measure></unit>
                <gaap:Assets contextRef="c" unitRef="usd" decimals="-3">16000</gaap:Assets></xbrl>"""
        row = dict(cik="123", tag="Assets", status="observado", start=None, end="2015-12-31", value="16000")

        def read(directory=path, files=(name, "example-20151231_cal.xml")):
            listing = {"directory": {"name": directory, "item": [{"name": file} for file in files]}}
            fetch = {"index.json": json.dumps(listing), name: instance}.__getitem__
            return original_facts(b"<html>Report&nbsp;</html>", fetch, "123", accession)

        self.assertEqual(verify_document(read(), [row])["verified"], 1)
        indented = instance.replace(b"2015-12-31", b"\n  2015-12-31\n").replace(
            b"0000000123", b" 0000000123\t").replace(b"iso4217:USD", b"\niso4217:USD\n")
        self.assertEqual(verify_document(indented, [row])["verified"], 1)
        with self.assertRaises(AssertionError):
            verify_document(indented.replace(b"2015-12-31", b"2015-12-30"), [row])
        with self.assertRaises(AssertionError):
            verify_document(instance.replace(b"fasb.org", b"issuer.example"), [row])
        with self.assertRaises(ValueError):
            read(path + "2")
        with self.assertRaises(ValueError):
            read(files=(name, "other-20151231.xml"))
        with self.assertRaises(ValueError):
            read(files=("../" + name,))

    def test_contexts_and_amounts_in_different_documents_of_one_filing(self):
        doc = b"""<html><context id="c"><identifier>123</identifier><instant>2025-06-30</instant></context>
                  <unit id="d"><measure>iso4217:USD</measure></unit><tr><td><a href="report_d2.htm">99.1</a>
                  Consolidated financial statements</td></tr></html>"""
        facts = b'<html><nonFraction name="us-gaap:Assets" contextRef="c" unitRef="d">100</nonFraction></html>'
        row = dict(cik="123", tag="Assets", status="observado", start=None, end="2025-06-30", value="100")
        body = inline_set(doc, {"report_d2.htm": facts}.__getitem__)
        self.assertEqual(verify_document(body, [row])["verified"], 1)
        unsafe = doc.replace(b"report_d2", b"../bad")
        self.assertEqual(inline_set(unsafe, {}.__getitem__), unsafe)

    def test_split_annual_report_keeps_the_same_accession(self):
        link = '<a href="report-2025.htm#part1">2025 <b>Annual Report</b> to Shareholders</a>'
        self.assertEqual(annual_exhibit(f"<html>{link}{link}</html>"), "report-2025.htm")
        self.assertIsNone(annual_exhibit(f"<html><context/>{link}</html>"))
        other = '<a href="other.htm">Annual Report</a>'
        self.assertIsNone(annual_exhibit(f"<html>{link}{other}</html>"))
        statements = '<a href="ex99-2.htm">Audited Consolidated Financial Statements</a>'
        self.assertEqual(annual_exhibit(f"<html>{statements}</html>"), "ex99-2.htm")

    def test_partial_notes_in_cover_and_statements_in_exhibit_share_only_compatible_definitions(self):
        cover = b"""<html><context id="c"><identifier>123</identifier><instant>2020-12-31</instant></context>
        <unit id="u"><measure>iso4217:USD</measure></unit>
        <nonFraction name="us-gaap:OtherAssets" contextRef="c" unitRef="u">4</nonFraction>
        <tr><td><a href="statement.htm">Annual Report to shareholders</a></td></tr></html>"""
        extra = b'<html><nonFraction name="us-gaap:Assets" contextRef="c" unitRef="u">17</nonFraction></html>'
        target = {"us-gaap:Assets"}
        data = inline_set(cover, {"statement.htm": extra}.__getitem__, required=target)
        row = dict(cik="123", tag="Assets", status="observado", start=None, end="2020-12-31", value="17")
        self.assertEqual(verify_document(data, [row])["verified"], 1)
        self.assertEqual(inline_set(cover, {}.__getitem__, required={"us-gaap:OtherAssets"}), cover)
        for bad in (b'<context id="c"><identifier>456</identifier><instant>2020-12-31</instant></context>',
                    b'<context id="c"><identifier>123</identifier><instant>2019-12-31</instant></context>',
                    b'<unit id="u"><measure>iso4217:EUR</measure></unit>'):
            with self.assertRaisesRegex(ValueError, "incompatible"):
                inline_set(cover, lambda _: extra.replace(b"<html>", b"<html>" + bad), required=target)

    def test_word_zero_and_issuer_are_explicit_in_the_context(self):
        xml = """<html><context id="c"><entity><identifier>0000000123</identifier></entity>
                  <period><startDate>2024-01-01</startDate><endDate>2024-12-31</endDate></period></context>
                  <unit id="d"><measure>iso4217:USD</measure></unit>
                  <nonFraction name="us-gaap:CostOfRevenue" contextRef="c" unitRef="d"
                  format="ixt-sec:numwordsen" decimals="0">No</nonFraction></html>"""
        row = dict(cik="123", tag="CostOfRevenue", status="observado", start="2024-01-01",
                   end="2024-12-31", value="0")
        self.assertEqual(verify_document(xml, [row])["verified"], 1)
        with self.assertRaises(AssertionError):
            verify_document(xml, [row | {"cik": "124"}])
        with self.assertRaises(AssertionError):
            verify_document(xml.replace(">No<", "><"), [row])
        dash = xml.replace(">No<", ">—<").replace("ixt-sec:numwordsen", "ixt:fixed-zero")
        self.assertEqual(verify_document(dash, [row])["verified"], 1)
        with self.assertRaises(AssertionError):
            verify_document(dash.replace('format="ixt:fixed-zero"', ""), [row])

    def test_inline_transformation_controls_the_decimal_separator_before_scale(self):
        xml = """<html><context id="c"><entity><identifier>123</identifier></entity>
                 <period><instant>2025-12-31</instant></period></context>
                 <unit id="d"><measure>iso4217:USD</measure></unit>
                 <nonFraction name="us-gaap:Assets" contextRef="c" unitRef="d"
                  format="ixt:{}" scale="3">{}</nonFraction></html>"""
        row = dict(cik="123", tag="Assets", status="observado", start=None, end="2025-12-31")
        for rule, text, expected in (
            ("numunitdecimalin", "160,00", "160000"),
            ("numunitdecimalin", "1,25,000 rupees 5 paise", "125000050"),
            ("numunitdecimal", "３，０００円５銭", "3000050"),
            ("num-comma-decimal", "1.234,56", "1234560"),
            ("numdotdecimal", "1,234.56", "1234560"),
        ):
            with self.subTest(rule=rule, text=text):
                fact = xml.format(rule, text)
                self.assertEqual(verify_document(fact, [row | {"value": expected}])["verified"], 1)
                with self.assertRaises(AssertionError):
                    verify_document(fact, [row | {"value": expected + "00"}])
        for rule, text in (("numunitdecimalin", "160,000"), ("unknown", "16000")):
            with self.assertRaises(ValueError):
                verify_document(xml.format(rule, text), [row | {"value": "16000000"}])

    def test_no_unrelated_or_external_attachments(self):
        for target in ("../prior.htm", "https://example.org/report.htm", "/a.htm", "x.htm?a=b"):
            with self.subTest(target=target):
                self.assertIsNone(annual_exhibit(f'<html><a href="{target}">Annual Report</a></html>'))
        self.assertIsNone(annual_exhibit('<html><a href="pay.htm">Compensation</a></html>'))

    def test_stock_class_cannot_be_confused_with_entity_or_another_dimension(self):
        xml = """<html><context id="a"><entity><identifier>123</identifier><segment>
                <explicitMember dimension="us-gaap:StatementClassOfStockAxis">ex:SeriesAStockMember</explicitMember>
                </segment></entity><period><instant>2025-12-31</instant></period></context>
                <unit id="usd"><measure>iso4217:USD</measure></unit>
                <nonFraction contextRef="a" name="us-gaap:RedeemableNoncontrollingInterestEquityPreferredCarryingAmount"
                unitRef="usd" scale="3">12</nonFraction></html>"""
        row = dict(cik="123", tag="RedeemableNoncontrollingInterestEquityPreferredCarryingAmount",
                   status="observado", value="12000", start=None, end="2025-12-31")
        series = row | {"stock_class": "ClassOfStock=SeriesAStock;"}
        self.assertEqual(verify_document(xml, [series])["verified"], 1)
        with self.assertRaises(AssertionError):
            verify_document(xml, [row])
        with self.assertRaises(AssertionError):
            verify_document(xml.replace("SeriesAStock", "SeriesBStock"), [series])
        with self.assertRaises(AssertionError):
            verify_document(xml.replace("StatementClassOfStockAxis", "BusinessSegmentsAxis"), [series])

    def test_check_units_scale_sign_and_nil_without_coercion(self):
        doc = """<html xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
                 <context id="c"><entity><identifier>123</identifier></entity>
                 <period><instant>2025-12-31</instant></period></context>
                 <unit id="eur"><measure>iso4217:EUR</measure></unit>
                 <nonFraction contextRef="c" name="ifrs-full:Equity" unitRef="eur" sign="-" scale="6"
                  decimals="-6">3.5</nonFraction></html>"""
        row = dict(cik="123", start=None, end="2025-12-31", taxonomy="ifrs-full", unit="EUR",
                   tag="Equity", status="observado_ifrs", value="-3500000")
        self.assertEqual(verify_document(doc, [row])["verified"], 1)
        with self.assertRaises(AssertionError):
            verify_document(doc, [row | {"unit": "USD"}])
        with self.assertRaises(AssertionError):
            verify_document(doc, [row, row | {"value": "-3500"}])
        with self.assertRaises(AssertionError):
            verify_document(doc.replace('sign="-"', 'xsi:nil="true" sign="-"'), [row])

    def test_residual_checks_inputs_not_difference_as_a_reported_number(self):
        from annual_data import empty_row
        row = empty_row(1, 2025, "net_income", "2026-03-01", "calculado_q4", "Q4")
        row.update(tag="NetIncomeLoss", unit="USD", taxonomy="us-gaap", value="12",
                   start="2025-10-01", end="2025-12-31", accession="annual",
                   cumulative_value="42", ytd_start="2025-01-01", ytd_end="2025-09-30",
                   ytd_value="30", ytd_accession="annual")
        facts = primary_inputs([row])
        self.assertEqual([(r["start"], r["end"], r["value"]) for r in facts],
                         [("2025-01-01", "2025-12-31", "42"), ("2025-01-01", "2025-09-30", "30")])
