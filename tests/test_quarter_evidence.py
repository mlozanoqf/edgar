"""Test disputed 10-Q placement before selection of companies, accounts or years."""
from copy import deepcopy
import json
import unittest

from statement_evidence import Line

from annual_data import BASIC, PERIODS, extract_statements
from annual_sources import history
from build_annual_snapshot import unassigned_closes
from filing_identity import AMENDMENT, ANNUAL_CLOSE, FOURTH
from quarter_evidence import ADJACENT, ANNUAL_PROOF, PROOF
from source_checks import verify_sources


class QuarterSequenceTests(unittest.TestCase):
    def setUp(self):
        self.filings = []
        self.tags = {}
        self.facts = {"cik": 1, "facts": {"us-gaap": self.tags}}
        self.first = "2024-01-01"
        self.before = self.filing("prior", "10-K", "2023-12-31", "2024-02-14", 2023, "FY")
        self.q1 = self.filing("one", "10-Q", "2024-03-31", "2024-05-01", 2024, "Q1")
        self.q2 = self.filing("two", "10-Q", "2024-06-30", "2024-08-01", 2024, "FY")
        self.q3 = self.filing("three", "10-Q", "2024-09-30", "2024-11-01", 2024, "Q3")
        self.annual = self.filing("annual", "10-K", "2024-12-31", "2025-02-14", 2024, "FY")
        # The prior 10-K predates the structured history. Its date is
        # independently attested to by both sides of four later balance sheets.
        self.add_year()

    def filing(self, accn, form, end, filed, fy, fp):
        self.filings.append((accn, form, end, filed))
        return dict(accn=accn, form=form, end=end, filed=filed, fy=fy, fp=fp)

    def amount(self, report, tag, value, start=None, end=None, unit="USD"):
        item = dict(report, start=start, val=value, end=end or report["end"])
        self.tags.setdefault(tag, {"units": {}})["units"].setdefault(unit, []).append(item)
        return item

    def add_year(self):
        for i, r in enumerate((self.q1, self.q2, self.q3, self.annual), 1):
            for tag in ("Assets", "LiabilitiesAndStockholdersEquity"):
                self.amount(r, tag, 100, end=self.before["end"])
                self.amount(r, tag, 100+i)
            for tag, step in (("Revenues", 10), ("NetIncomeLoss", 2)):
                self.amount(r, tag, step * i, self.first)
                if i in (2, 3):
                    self.amount(r, tag, step, "2024-04-01" if i == 2 else "2024-07-01")

    def read(self, cutoff="2026-03-01", controls=(), years=(2024,)):
        return extract_statements(1, self.facts, reversed(self.filings), years, BASIC, cutoff, PERIODS,
                                  controls=controls)

    def pick(self, period="Q2", account="revenue", **kwargs):
        return next(r for r in self.read(**kwargs) if r["period"] == period and r["account"] == account)

    def legacy(self, amendment=None, same_day=False):
        self.q2["fp"] = "Q2"
        if amendment:
            item = {"Q2": self.q2, "FY": self.annual}[amendment]
            day = item["filed"] if same_day else {"Q2": "2024-08-05", "FY": "2025-02-20"}[amendment]
            self.filing("exhibit", item["form"] + "/A", item["end"], day, 2024, amendment)
            item.update(accn="exhibit", filed=day)
        else:
            self.annual["fp"] = "Q4"
        self.tags.clear()
        self.add_year()

    def conflicting_annual_date(self):
        self.q2["fp"] = "Q2"
        self.tags.clear()
        self.add_year()
        self.filings[-1] = ("annual", "10-K", "2025-02-01", self.annual["filed"])
        after = self.filing("next", "10-Q", "2025-03-31", "2025-05-02", 2025, "Q1")
        for tag in ("Assets", "LiabilitiesAndStockholdersEquity"):
            self.amount(self.before, tag, 100)
            self.amount(after, tag, 104, end="2024-12-31")
            self.amount(after, tag, 105)
        self.amount(after, "Revenues", 11, "2025-01-01")

    def test_annual_date_requires_five_independent_neighbors_and_keeps_both_closes(self):
        self.conflicting_annual_date()
        rows = self.read()
        for period, start, value in (("FY", self.first, "40"), ("Q4", "2024-10-01", "10")):
            row = self.pick(period)
            self.assertEqual((row["submissions_end"], row["end"], row["start"], row["value"]),
                             ("2025-02-01", "2024-12-31", start, value))
            self.assertTrue(row["period_evidence"].startswith(ANNUAL_CLOSE))
            self.assertIn("2025-03-31 (next)", row["period_evidence"])
            self.assertEqual(self.pick(period, "assets")["value"], "104")
        counts = verify_sources(1, rows, self.facts, self.filings, "2026-03-01")
        self.assertEqual(counts["verified_annual_dates"], 1)
        self.assertIsNone(self.pick("FY", cutoff="2025-05-01")["value"])
        self.assertIsNone(self.pick("FY", controls=[("2025-02-10", "2025-02-15", "control")])["value"])
        self.assertEqual(unassigned_closes(rows, [("annual", "10-K", "2025-02-01", "2025-02-14")],
                                           2024, 2025, "2026-03-01"), [])
        for field, altered in (("submissions_end", None), ("period_evidence", "sin prueba"),
                               ("end", "2025-02-01"), ("reported_fp", "Q4")):
            wrong = deepcopy(rows)
            cell = next(r for r in wrong if r["period"] == "FY" and r["account"] == "revenue")
            cell[field] = altered
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify_sources(1, wrong, self.facts, self.filings, "2026-03-01")

    def test_disputed_annual_date_never_overrides_a_conflicting_filing_or_balance(self):
        for issue in ("extra", "amendment", "original_context", "split", "dates", "balance", "ytd"):
            with self.subTest(issue=issue):
                self.setUp()
                self.conflicting_annual_date()
                rows = self.read()
                if issue == "extra":
                    self.filing("collision", "10-K", "2024-12-31", "2025-02-05", 2024, "FY")
                elif issue == "amendment":
                    self.filing("amendment", "10-K/A", "2025-02-01", "2025-02-21", 2024, "FY")
                elif issue == "original_context":
                    self.amount(self.annual, "OtherAssets", 7, end="2025-02-01")
                elif issue == "split":
                    self.amount(self.annual | {"fy": 2025}, "OtherAssets", 3)
                elif issue == "dates":
                    self.tags["Revenues"]["units"]["USD"][-1]["start"] = "2025-01-02"
                elif issue == "balance":
                    self.tags["Assets"]["units"]["USD"][-2]["val"] = 103
                else:
                    for tag in ("Revenues", "NetIncomeLoss"):
                        for r in self.tags[tag]["units"]["USD"]:
                            if r["accn"] == "three" and r["start"] == self.first:
                                r["val"] += 1
                self.assertIsNone(self.pick("FY", "assets")["value"])
                if issue in ("amendment", "dates", "balance", "ytd"):
                    with self.assertRaises(ValueError):
                        verify_sources(1, rows, self.facts, self.filings, "2026-03-01")

    def test_annual_with_q4_label_has_independent_duration_and_stock(self):
        self.legacy()
        prior = deepcopy(self.facts)
        rows = self.read()
        for period, begin, amount in (("FY", self.first, "40"), ("Q4", "2024-10-01", "10")):
            cell = self.pick(period)
            self.assertEqual((cell["reported_fp"], cell["start"], cell["value"]), ("Q4", begin, amount))
            self.assertTrue(cell["period_evidence"].startswith(FOURTH))
            self.assertEqual(self.pick(period, "assets")["value"], "104")
        verify_sources(1, rows, self.facts, self.filings, "2026-03-01")
        self.assertEqual(prior, self.facts)
        annual = next(r for r in rows if r["period"] == "FY" and r["account"] == "revenue")
        for field, value in (("reported_fp", "FY"), ("period_evidence", "Q4"), ("period", "Q4")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify_sources(1, [annual | {field: value}], self.facts, self.filings, "2026-03-01")

    def test_annual_with_q4_label_cannot_supply_its_own_confirmation(self):
        self.legacy()
        self.assertIsNone(self.pick("FY", controls=[("2024-06-01", "2024-06-02", "sale")])["value"])
        self.assertIsNone(self.pick("FY", cutoff="2025-02-13")["value"])
        self.assertIsNone(self.pick("FY", controls=[("2024-12-31", "2025-01-08", "sale")])["value"])
        self.q2["fp"] = "FY"
        self.tags.clear()
        self.add_year()
        self.assertIsNone(self.pick("FY")["value"])
        self.legacy()
        self.amount(self.q2, "LiabilitiesAndStockholdersEquity", 80, end=self.before["end"])
        self.assertIsNone(self.pick("FY")["value"])
        self.legacy()
        self.filing("transition", "10-KT", "2024-07-31", "2024-08-12", 2024, "FY")
        self.assertIsNone(self.pick("FY")["value"])

    def test_form_of_amended_exhibit_is_traced_without_replacing_an_original(self):
        self.legacy("Q2")
        pristine = deepcopy(self.facts)
        self.assertIsNone(self.pick(cutoff="2024-08-04")["value"])
        self.assertIsNone(self.pick(controls=[("2024-02-01", "2024-02-02", "change")])["value"])
        rows = self.read()
        cell = self.pick()
        self.assertEqual((cell["accession"], cell["form"], cell["value"]), ("exhibit", "10-Q/A", "10"))
        self.assertTrue(cell["period_evidence"].startswith(AMENDMENT))
        self.assertIn("Company Facts 10-Q", cell["period_evidence"])
        self.assertEqual(self.pick("H1")["value"], "20")
        verify_sources(1, rows, self.facts, self.filings, "2026-03-01")
        self.assertEqual(self.facts, pristine)
        for field, value in (("form", "10-Q"), ("period_evidence", "sin respaldo"), ("accession", "two")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify_sources(1, [cell | {field: value}], self.facts, self.filings, "2026-03-01")
        self.amount(self.q2 | {"accn": "two", "filed": "2024-08-01"}, "Assets", 856)
        self.assertEqual(self.pick("Q2", "assets")["value"], "856")
        self.assertIsNone(self.pick()["value"])

    def test_disputed_secondary_year_cannot_relabel_an_independently_verified_annual_exhibit(self):
        self.legacy("FY")
        previous = self.amount(self.before, "Assets", 100)
        self.amount(self.annual, "Liabilities", 145)
        self.amount(self.annual, "StockholdersEquity", -41)
        sheet = Line("0000000001", "exhibit", "10-K/A", "2025-02-20", "20241231", "2023", "FY",
                     "2", "17", "LiabilitiesCurrent", "Total current liabilities", "0", None, "2025q1", "{}")
        items = [["0", "Assets", "104", "2", 1], ["0", "Liabilities", "145", "2", 2],
                 ["0", "StockholdersEquity", "-41", "2", 3], ["4", "NetIncomeLoss", "8", "4", 5]]
        face = sheet._replace(quarters="face", tag="", layout=json.dumps(items))
        index = {"exhibit": {"0": sheet, "face": face}}

        def run(lines):
            return extract_statements(1, self.facts, self.filings, [2024], BASIC, "2026-03-01", ("FY",),
                                      statement_index=lines)

        rows = run(index)
        selected = next(r for r in rows if r["account"] == "liabilities")
        self.assertEqual((selected["value"], selected["status"]), ("145", "observado"))
        self.assertIn("La tabla SEC indica 2023", selected["period_evidence"])
        self.assertFalse(selected["balance_layout"])
        verify_sources(1, rows, self.facts, self.filings, "2026-03-01", statement_index=index)
        for change in ({"0": sheet._replace(period="20241130")},
                       {"0": sheet._replace(cik="0000000002")},
                       {"face": face._replace(layout=json.dumps(items[:-1]))},
                       {"face": face._replace(layout=json.dumps(items + [items[1]]))},
                       {"face": face._replace(layout=json.dumps(items).replace('"-41"', '"41"'))}):
            damaged = {"exhibit": index["exhibit"] | change}
            with self.subTest(change=change):
                self.assertFalse(any(r["value"] is not None for r in run(damaged)))
        previous["fy"] = 2022
        self.assertFalse(any(r["value"] is not None for r in run(index)))

    def test_amended_annual_requires_distinct_published_operands_for_q4(self):
        self.legacy("FY")
        self.assertEqual(self.pick("FY")["value"], "40")
        self.assertEqual(self.pick("FY")["form"], "10-K/A")
        self.assertIsNone(self.pick("Q4")["value"])
        self.assertEqual(self.pick("Q4", "assets")["value"], "104")
        verify_sources(1, self.read(), self.facts, self.filings, "2026-03-01")
        # The amended annual filing is later than Q3, but the original
        # annual must also follow the original Q3 financial statements.
        self.filings = [(a, f, d, "2025-02-16" if a == "three" else t) for a, f, d, t in self.filings]
        self.q3["filed"] = "2025-02-16"
        self.tags.clear()
        self.add_year()
        self.assertIsNone(self.pick("FY")["value"])

    def test_same_day_exhibit_requires_original_and_both_acceptance_times(self):
        self.legacy("Q2", same_day=True)
        self.assertIsNone(self.pick()["value"])
        stamps = {"two": "2024-08-01T12:03:00Z", "exhibit": "2024-08-01T17:00:01Z"}
        rows = extract_statements(1, self.facts, self.filings, [2024], BASIC, "2026-03-01", PERIODS,
                                  accepted_at=stamps)
        row = next(r for r in rows if r["period"] == "Q2" and r["account"] == "revenue")
        self.assertEqual(row["value"], "10")
        verify_sources(1, rows, self.facts, self.filings, "2026-03-01", accepted_at=stamps)
        with self.assertRaises(ValueError):
            verify_sources(1, rows, self.facts, self.filings, "2026-03-01")

    def test_bad_amendment_identity_or_contradictory_intervals_remain_empty(self):
        self.legacy("Q2")
        original = deepcopy(self.tags)
        for reason in ("wrong_form", "different_day", "wrong_year", "bad_balance", "no_quarter", "second_version"):
            with self.subTest(reason=reason):
                self.tags = self.facts["facts"]["us-gaap"] = deepcopy(original)
                item = self.tags["Assets"]["units"]["USD"][3]
                if reason == "wrong_form":
                    item["form"] = "10-K"
                elif reason == "different_day":
                    item["filed"] = "2024-08-06"
                elif reason == "wrong_year":
                    item["fy"] = 2023
                elif reason == "bad_balance":
                    item["val"] = 2000
                elif reason == "no_quarter":
                    for tag in ("Revenues", "NetIncomeLoss"):
                        for entry in self.tags[tag]["units"]["USD"]:
                            if entry["start"] == "2024-04-01":
                                entry["start"] = "2024-03-31"
                else:
                    self.filing("extra", "10-Q/A", "2024-06-30", "2024-08-06", 2024, "Q2")
                self.assertIsNone(self.pick("Q2", "assets")["value"])

    def repeat_year(self):
        self.tags.clear()
        self.filings.clear()
        base = self.filing("base", "10-K", "2023-12-31", "2024-02-12", 2023, "FY")
        self.amount(base, "Assets", 100)
        close = "2023-12-31"
        for year in (2024, 2025, 2026):
            first = f"{year}-01-01"
            for i, (end, start, month) in enumerate([("03-31", "01-01", 5), ("06-30", "04-01", 8),
                                                    ("09-30", "07-01", 11), ("12-31", "10-01", 2)], 1):
                quarter = f"Q{i}" if i < 4 else "FY"
                r = self.filing(f"{year}{quarter}", "10-Q" if i < 4 else "10-K", f"{year}-{end}",
                                f"{year+(i == 4)}-{month:02}-08", year if i < 4 else 2024, quarter)
                for tag in ("Assets", "LiabilitiesAndStockholdersEquity"):
                    self.amount(r, tag, 100+4*(year-2024), end=close)
                    self.amount(r, tag, 100+4*(year-2024)+i)
                self.amount(r, "Revenues", i*10, first)
                if i in (2, 3):
                    self.amount(r, "Revenues", 10, f"{year}-{start}")
                if year == 2026:
                    return
                if i == 4:
                    close = r["end"]

    def test_repeated_year_recovered_atomically_using_next_original_quarter(self):
        self.repeat_year()
        for y in (2024, 2025):
            self.assertIsNone(self.pick("FY", years=(y,), cutoff="2026-05-07")["value"])
        rows = self.read(cutoff="2026-05-08", years=(2024, 2025))
        actual = [r for r in rows if r["period"] == "FY" and r["account"] == "revenue"]
        self.assertEqual([(r["reported_fy"], r["fiscal_year"], r["accession"], r["value"]) for r in actual],
                         [("2024", 2024, "2024FY", "40"), ("2024", 2025, "2025FY", "40")])
        self.assertTrue(all(r["period_evidence"].startswith(ANNUAL_PROOF) for r in actual))
        counts = verify_sources(1, rows, self.facts, self.filings, "2026-05-08")
        self.assertEqual(counts["verified_repeated_years"], 2)
        actual[-1]["fiscal_year"] = 2026
        with self.assertRaises(ValueError):
            verify_sources(1, rows, self.facts, self.filings, "2026-05-08")

    def test_incomplete_repeated_year_block_is_never_split(self):
        for kind in ("changed", "amended", "control", "missing", "duplicate", "currency"):
            with self.subTest(reason=kind):
                self.repeat_year()
                controls = []
                if kind == "amended":
                    self.filing("edit", "10-K/A", "2025-12-31", "2026-02-10", 2024, "FY")
                elif kind == "control":
                    controls.append(("2025-07-01", "2025-07-02", "change"))
                elif kind == "changed":
                    for tag in ("Assets", "LiabilitiesAndStockholdersEquity"):
                        self.tags[tag]["units"]["USD"][-2]["val"] = 999
                elif kind == "duplicate":
                    self.filing("extra", "10-Q", "2026-03-31", "2026-05-10", 2026, "Q1")
                else:
                    units = self.tags["Revenues"]["units"]
                    if kind == "missing":
                        units["USD"].pop()
                    else:
                        units["EUR"] = [units["USD"].pop(-3)]
                for y in (2024, 2025):
                    self.assertIsNone(self.pick("FY", years=(y,), cutoff="2026-07-01",
                                                controls=controls)["value"])

    def test_fy_on_second_quarter_requires_five_originals_and_both_accumulations(self):
        self.assertIsNone(self.pick(cutoff="2025-02-13")["value"])
        row = self.pick()
        self.assertEqual((row["value"], row["start"], row["end"]), ("10", "2024-04-01", "2024-06-30"))
        self.assertEqual((row["accession"], row["reported_fy"], row["reported_fp"]), ("two", "2024", "FY"))
        self.assertTrue(row["period_evidence"].startswith(PROOF))
        self.assertEqual(self.pick("H1")["value"], "20")
        counts = verify_sources(1, self.read(), self.facts, self.filings, "2026-03-01")
        self.assertEqual(counts["verified_quarter_sequences"], 1)
        self.assertEqual(self.pick(controls=[("2024-05-07", "2024-05-08", "c")])["value"], None)
        self.assertEqual(self.pick(controls=[("2024-05-07", "2026-05-08", "c")])["value"], "10")
        self.q2["fp"] = "Q1"
        self.tags.clear()
        self.add_year()
        self.assertEqual(self.pick("Q1")["value"], "10")
        self.assertEqual(self.pick()["reported_fp"], "Q1")
        self.assertEqual(self.pick()["value"], "10")

    def test_bad_balance_wrong_units_or_ambiguous_context_do_not_fill(self):
        original = deepcopy(self.tags)
        for kind in ("duplicate", "segment", "fx", "mismatch", "unbalanced", "missing_9m"):
            with self.subTest(kind=kind):
                self.tags.clear()
                self.tags.update(deepcopy(original))
                if kind == "duplicate":
                    self.amount(self.q2, "Assets", 299)
                elif kind in ("segment", "fx", "mismatch", "unbalanced"):
                    units = self.tags["LiabilitiesAndStockholdersEquity"]["units"]
                    item = units["USD"][2]
                    if kind == "segment":
                        item["segment"] = "one segment"
                    elif kind == "fx":
                        units["EUR"] = [units["USD"].pop(2)]
                    elif kind == "unbalanced":
                        item["val"] = 90
                    else:
                        item["val"] = self.tags["Assets"]["units"]["USD"][2]["val"] = 90
                else:
                    for tag in ("Revenues", "NetIncomeLoss"):
                        self.tags[tag]["units"]["USD"][3]["val"] = 1
                self.assertIsNone(self.pick()["value"])

    def test_transition_amendment_and_competing_reports_block_recovery(self):
        for form, end in [("10-Q/A", "2024-06-30"), ("10-QT", "2024-05-31"),
                          ("10-KT", "2024-05-31"), ("10-Q", "2024-06-30"),
                          ("10-K/A", "2023-12-31"), ("10-K/A", "2024-12-31")]:
            with self.subTest(form=form, end=end):
                self.filings.append(("extra", form, end, "2025-05-20"))
                self.assertIsNone(self.pick()["value"])
                self.filings.pop()

    def confirmation(self):
        self.filing("four", "10-Q", "2025-03-31", "2025-05-05", 2025, "Q1")
        later = self.filing("five", "10-Q", "2025-06-30", "2025-08-05", 2025, "Q2")
        self.amount(later, "Assets", 120)
        self.amount(later, "Revenues", 800, "2025-04-01")
        for tag, n in (("Revenues", 10), ("NetIncomeLoss", 2)):
            self.amount(later, tag, n, "2024-04-01", self.q2["end"])
            self.amount(later, tag, n * 2, self.first, self.q2["end"])
        return later

    def test_comparative_can_confirm_dates_only_after_publication(self):
        # Determining dates remains possible, even across a change of control.
        controls = [("2024-04-15", "2024-04-22", "event")]
        later = self.confirmation()
        self.assertIsNone(self.pick(cutoff="2025-08-04", controls=controls)["value"])
        row = self.pick(cutoff="2025-08-05", controls=controls)
        self.assertEqual((row["value"], row["accession"]), ("10", "two"))
        self.assertIn("Comparativo del 10-Q five", row["period_evidence"])
        self.amount(later, "NetIncomeLoss", 3, "2024-04-01", self.q2["end"])
        self.assertIsNone(self.pick(controls=controls)["value"])

    def test_verifier_detects_fabricated_location_and_balances(self):
        row = self.pick()
        for field, change in (("period", "Q3"), ("period_evidence", "sin secuencia"),
                              ("fiscal_year", 2023), ("start", "2024-01-01"),
                              ("period_evidence", row["period_evidence"].replace("(three)", "(bad)"))):
            with self.assertRaises(ValueError):
                verify_sources(1, [row | {field: change}], self.facts, self.filings, "2026-03-01")
        self.amount(self.q2, "Assets", 1243)
        with self.assertRaises(ValueError):
            verify_sources(1, [row], self.facts, self.filings, "2026-03-01")

    def adjacent_year(self):
        self.q2["fy"] = 2023
        self.tags.clear()
        self.add_year()
        for tag in ("Assets", "LiabilitiesAndStockholdersEquity"):
            self.amount(self.before, tag, 100)

    def test_stray_prior_year_needs_two_annual_labels_and_exact_quarter_sums(self):
        self.adjacent_year()
        self.assertIsNone(self.pick(cutoff="2025-02-13")["value"])
        row = self.pick()
        self.assertEqual((row["reported_fy"], row["reported_fp"], row["value"]), ("2023", "FY", "10"))
        self.assertIn(ADJACENT, row["period_evidence"])
        self.assertEqual(verify_sources(1, [row], self.facts, self.filings, "2026-03-01")["verified_adjacent_periods"], 1)
        with self.assertRaises(ValueError):
            missing = row | {"period_evidence": row["period_evidence"].split(ADJACENT)[0]}
            verify_sources(1, [missing], self.facts, self.filings, "2026-03-01")
        self.amount(self.q3, "Revenues", 11, "2024-07-01")
        self.amount(self.q3, "NetIncomeLoss", 3, "2024-07-01")
        self.assertIsNone(self.pick()["value"])
        with self.assertRaises(ValueError):
            verify_sources(1, [row], self.facts, self.filings, "2026-03-01")

    def test_disputed_opening_or_a_change_of_control_blocks_an_adjacent_year(self):
        self.adjacent_year()
        self.assertIsNone(self.pick(controls=[("2024-03-20", "2024-04-10", "change")])["value"])
        row = self.pick()
        self.amount(self.before, "Assets", 200)
        self.assertIsNone(self.pick()["value"])
        with self.assertRaises(ValueError):
            verify_sources(1, [row], self.facts, self.filings, "2026-03-01")

    def test_original_fiscal_labels_change_only_with_annual_repetition(self):
        self.before["fy"] = 2022
        self.amount(self.before, "Assets", 100)
        for tag in self.tags.values():
            for item in tag["units"]["USD"]:
                if item["form"] == "10-Q":
                    item.update(fy=2023, fp={"one": "Q1", "two": "Q2", "three": "Q3"}[item["accn"]])
        after = self.filing("after", "10-K", "2025-12-31", "2026-02-13", 2025, "FY")
        self.amount(after, "Assets", 120)
        self.assertFalse((self.pick()["period_evidence"] or "").startswith(PROOF))
        self.amount(after, "Revenues", 40, self.first, self.annual["end"])
        self.assertIsNone(self.pick(cutoff="2026-02-12")["value"])
        self.assertEqual(self.pick()["value"], "10")
        self.assertIn("Cambio de numeración", self.pick()["period_evidence"])
        rows = self.read(years=(2023, 2024))
        self.assertEqual([(r["fiscal_year"], r["period"]) for r in rows
                          if r["accession"] == "two" and r["account"] == "assets"
                          and r["period"] != "H1"], [(2024, "Q2")])
        self.assertEqual(self.pick()["reported_fy"], "2023")

    def test_structured_submissions_include_archives_but_exclude_unstructured_and_future_filings(self):
        recent = dict(form=["10-Q", "10-Q/A", "10-Q", "10-K", "10-QT"], reportDate=[
            "2024-06-30", "2024-06-30", "2024-09-30", "2024-12-31", "2024-08-31"],
            filingDate=["2024-08-01", "2024-08-02", "2024-11-01", "2025-02-14", "2024-10-01"],
            accessionNumber=list("abcde"), isXBRL=[1, "1", "0", 1, 1])
        archive = dict(form=["10-Q"], reportDate=["2024-03-31"], filingDate=["2024-05-01"],
                       accessionNumber=["one"], isXBRL=[1])
        collected = set()
        history(dict(recent=recent, files=[{"name": "CIK0000000001-submissions-004.json"}]),
                2024, lambda name: archive, structured=collected)
        asset = self.pick("Q1", "assets")
        self.assertEqual(unassigned_closes([asset], collected, 2024, 2024, "2024-12-31"),
                         [("10-Q", "2024-06-30")])
        self.assertEqual(unassigned_closes([asset | {"reported_fy": None}], collected, 2024, 2024, "2024-12-31"),
                         [("10-Q", "2024-03-31"), ("10-Q", "2024-06-30")])
