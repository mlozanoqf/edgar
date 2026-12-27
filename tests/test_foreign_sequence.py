"""Repeated annual labels need two independent comparative statements."""
from copy import deepcopy
import unittest

from annual_data import empty_row
from foreign_sequence import MARKER, WARNING
from ifrs_data import extract_ifrs, include_foreign_us_annual
from source_checks import verify_sources

CIK = "0000000001"
AS_OF = "2022-10-01"


def reports(tax="ifrs-full", form="20-F"):
    unit = "EUR" if tax == "ifrs-full" else "USD"
    total = "EquityAndLiabilities" if tax == "ifrs-full" else "LiabilitiesAndStockholdersEquity"
    income = "Revenue" if tax == "ifrs-full" else "Revenues"
    net = "ProfitLoss" if tax == "ifrs-full" else "NetIncomeLoss"
    tags = {}
    filings = []
    for y in range(2018, 2023):
        number = f"0000000001-{str(y)[2:]}-000001"
        filed = f"{y}-09-01"
        filings.append((number, form, f"{y}-06-30", filed))
        if y == 2018:
            continue
        for target in (y, y - 1):
            for tag, value in [("Assets", target), (total, target), (income, target - 100), (net, -target)]:
                row = dict(accn=number, form=form, fy=2020 if y == 2021 else y, fp="FY",
                           filed=filed, end=f"{target}-06-30", val=value)
                if tag in (income, net):
                    row["start"] = f"{target - 1}-07-01"
                tags.setdefault(tag, {"units": {unit: []}})["units"][unit].append(row)
    return {"cik": int(CIK), "facts": {tax: tags}}, filings


def extract(facts, filings, cutoff=AS_OF):
    return {r["account"]: r for r in extract_ifrs(CIK, facts, filings, [2021], cutoff)}


class ForeignSequenceTests(unittest.TestCase):
    def test_foreign_year_across_standards_and_forms(self):
        for form in ("20-F", "40-F"):
            for tax, account, unit in [("ifrs-full", "Revenue", "EUR"), ("us-gaap", "revenue", "USD")]:
                with self.subTest(form=form, tax=tax):
                    facts, filings = reports(tax, form)
                    if tax == "ifrs-full":
                        rows = [x for x in extract(facts, filings).values() if x["value"] is not None]
                    else:
                        rows = [empty_row(CIK, 2021, key, AS_OF, "sin_10k_identificado")
                                for key in ("assets", "revenue")]
                        include_foreign_us_annual(CIK, facts, filings, AS_OF, rows)
                    counts = verify_sources(CIK, rows, facts, filings, AS_OF)
                    self.assertEqual(counts["verified_foreign_sequences"], 1)
                    self.assertEqual(counts["verified_foreign_sequence_amounts"], len(rows))
                    sale, = [r for r in rows if r["account"] == account]
                    self.assertEqual((sale["value"], sale["start"], sale["unit"]), ("1921", "2020-07-01", unit))
                    for row in rows:
                        self.assertEqual((row["accession"], row["reported_fy"], row["fiscal_year"]),
                                         (filings[-2][0], "2020", 2021))
                        self.assertIn(WARNING, row["quality_flag"])
                        self.assertTrue(row["period_evidence"].startswith(MARKER))
                        for accession, *_ in filings[-3:]:
                            self.assertIn(accession, row["period_evidence"])

    def test_a_comparative_cannot_replace_a_missing_or_changed_source(self):
        for index in (-2, -1, -3, -4):  # Current, comparative, and both entries of the disputed report.
            facts, filings = reports()
            tag = facts["facts"]["ifrs-full"]["Revenue"]["units"]["EUR"]
            tag[index]["val"] += 1
            row = extract(facts, filings)["Revenue"]
            if index == -2:
                self.assertEqual(row["value"], "1921")
            else:
                self.assertIsNone(row["value"])
        changes = (dict(val=0), dict(start="2020-07-02"), dict(segment="West"),
                   dict(scenario="Test"), dict(fy=2021), dict(filed="2022-09-04"))
        for change in changes:
            facts, filings = reports()
            facts["facts"]["ifrs-full"]["Revenue"]["units"]["EUR"][-1].update(change)
            self.assertIsNone(extract(facts, filings)["Assets"]["value"], change)
        facts, filings = reports()
        tags = facts["facts"]["ifrs-full"]
        tags["Assets"]["units"]["USD"] = deepcopy(tags["Assets"]["units"]["EUR"])
        self.assertIsNone(extract(facts, filings)["Assets"]["value"])

    def test_conflicting_totals_dates_and_amendments_block_the_assignment(self):
        facts, filings = reports()
        self.assertIsNone(extract(facts, filings, "2022-08-31")["Assets"]["value"])
        for extra in (("later", "20-F/A", "2021-06-30", "2021-11-12"),
                      ("short", "20-F", "2021-01-31", "2021-03-12"),
                      ("domestic", "10-K", "2021-06-30", "2021-09-05")):
            self.assertIsNone(extract(facts, filings + [extra])["Assets"]["value"])
        for j in range(-6, 0):
            facts, filings = reports()
            facts["facts"]["ifrs-full"]["EquityAndLiabilities"]["units"]["EUR"][j]["val"] += 1
            row = extract(facts, filings)["Assets"]
            if j != -5:  # Only the oldest comparative falls outside the matching pairs.
                self.assertIsNone(row["value"], j)

    def test_both_results_and_full_balance_are_required_in_both_pairs(self):
        for tag in ("Revenue", "ProfitLoss", "Assets", "EquityAndLiabilities"):
            for j in (-6, -4, -3, -1):
                with self.subTest(tag=tag, index=j):
                    facts, filings = reports()
                    del facts["facts"]["ifrs-full"][tag]["units"]["EUR"][j]
                    self.assertIsNone(extract(facts, filings)["Assets"]["value"])
        facts, filings = reports()
        revenue = facts["facts"]["ifrs-full"]["Revenue"]["units"]["EUR"]
        revenue.append(revenue[-1] | {"val": revenue[-1]["val"] + 1})
        self.assertIsNone(extract(facts, filings)["Assets"]["value"])

    def test_proof_is_rechecked_before_publication(self):
        facts, filings = reports()
        row = extract(facts, filings)["Assets"]
        for change in (dict(fiscal_year=2023), dict(reported_fy="2021"), dict(period_evidence=None),
                       dict(period_evidence=row["period_evidence"] + " "), dict(value="2020")):
            with self.assertRaises(ValueError):
                verify_sources(CIK, [row | change], facts, filings, AS_OF)
        facts["facts"]["ifrs-full"]["ProfitLoss"]["units"]["EUR"][-1]["val"] += 1
        with self.assertRaises(ValueError):
            verify_sources(CIK, [row], facts, filings, AS_OF)
