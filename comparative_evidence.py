"""Separate later disclosures from the as-filed panel, even in the absence of an original."""
from collections import defaultdict
from decimal import Decimal
import re

from annual_data import ACCOUNTS, BASIC, POSTERIOR_FIELDS, filing_url
from statement_evidence import PRESENTED_TOTALS

REPORTS = {"10-Q", "10-K", "20-F", "40-F"}
TAGS = {tag: account for account in BASIC for tag in ACCOUNTS[account][2] if tag not in PRESENTED_TOTALS}
BANK = {"InterestIncomeExpenseNet", "NoninterestIncome"}


def later_disclosures(code, rows, facts, reports, controls, cutoff):
    """Require one tag and amount across all later filings for the exact same interval.

    A comparison is a different observation. It has its own unit, accession
    and date. It never changes a status, enters a residual or counts as coverage.
    """
    wanted = defaultdict(list)
    for row in rows:
        if (row["status"] != "cuenta_ausente" or row["account"] not in BASIC or row["value"] is not None
                or not row["end"] or row["cik"] != code or row.get("submissions_end")
                or row["form"].split("/")[0] not in REPORTS
                or reports.get((row["accession"], row["form"], row["filed"])) != row["end"]
                or (row["start"] is None) != (ACCOUNTS[row["account"]][1] == "instant")):
            continue
        wanted[row["account"], row["start"], row["end"]].append(row)
    if not wanted or not facts.get("cik") or int(facts["cik"]) != int(code):
        return {}
    matches, veto = defaultdict(set), set()
    changes = {end for end, filed, _ in controls if filed <= cutoff}
    for tag, data in facts.get("facts", {}).get("us-gaap", {}).items():
        if tag not in TAGS and tag not in BANK and tag not in PRESENTED_TOTALS:
            continue
        account = TAGS.get(tag, "revenue")
        for unit, items in data.get("units", {}).items():
            for item in items:
                key = account, item.get("start"), item.get("end")
                if (key not in wanted or item.get("val") is None or item.get("segment") or item.get("scenario")):
                    continue
                acc, form, day = item.get("accn"), item.get("form"), item.get("filed")
                if not day or day > cutoff or not form or form.split("/")[0] not in REPORTS:
                    continue
                close = reports.get((acc, form, day))
                valid_focus = (("FY",) if not form.startswith("10-Q") else ("Q1", "Q2", "Q3"))
                if (tag not in TAGS or unit != "USD" or not close or not key[2] < close <= day
                        or item.get("fp") not in valid_focus or not re.fullmatch(r"\d{4}", str(item.get("fy")))):
                    veto.add(key)
                    continue
                matches[key].add((tag, Decimal(str(item["val"])), day, acc, form))
    result = {}
    for key, candidates in matches.items():
        if key in veto or len({r[:2] for r in candidates}) != 1:
            continue
        # An amendment or a same-day ambiguity alone cannot establish the first disclosure.
        originals = sorted(r for r in candidates if r[4] in REPORTS)
        if not originals:
            continue
        tag, amount, day, acc, form = originals[0]
        if (not amount.is_finite() or sum(r[2] == day for r in candidates) != 1
                or any((key[1] or key[2]) <= event <= day for event in changes)):
            continue
        for row in wanted[key]:
            if (row["filed"] >= day or row["accession"] == acc or
                    (key[1] is not None and row["form"].split("/")[0] != form)):
                continue
            result[row["fiscal_year"], row["period"], row["account"]] = dict(
                posterior_value=str(amount), posterior_unit="USD", posterior_tag=tag, posterior_form=form,
                posterior_accession=acc, posterior_filed=day, posterior_url=filing_url(code, acc),
                posterior_reports=str(len({r[3] for r in candidates})))
    return result


def attach_later(rows, disclosures, counts):
    for row in rows:
        expected = disclosures.get((row["fiscal_year"], row["period"], row["account"]))
        if any(row.get(k) is not None for k in POSTERIOR_FIELDS):
            if not expected or any(row.get(k) != expected[k] for k in POSTERIOR_FIELDS):
                raise ValueError("Comparativo posterior sin respaldo inequívoco.")
        if expected:
            row.update(expected)
            counts["posterior_facts"] += 1
