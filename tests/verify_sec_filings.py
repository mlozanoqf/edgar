"""Optional live validation against the original inline XBRL. Requires a SEC contact."""
import os
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from decimal import Decimal

import requests

from annual_data import ACCOUNTS, extract_statements, statement_filings
from annual_sources import COMPANYFACTS, SUBMISSIONS, get_json, valid_contact, wait_for_sec

CASES = {
    320193: ("FY", "Q1", "Q2", "Q3"),
    789019: ("FY", "Q1", "Q2", "Q3"),
    1652044: ("FY", "Q1", "Q2", "Q3"),
    100493: ("FY", "Q1", "Q2", "Q3"),
    802481: ("FY", "Q1", "Q2", "Q3"),
    104169: ("FY", "Q2"),
    19617: ("FY", "Q2"),
    72971: ("FY", "Q2"),
    35527: ("FY", "Q2"),
    4962: ("FY", "Q2"),
    5272: ("FY", "Q2"),
    1063761: ("FY", "Q2"),
    1423902: ("FY", "Q2"),
    1326160: ("FY", "Q2"),
    1874178: ("FY", "Q2"),
    1045810: ("FY", "Q2"),
    1067983: ("FY", "Q2"),
    1713445: ("FY", "Q2"),
}
CUTOFF = "2026-12-10"


def annual_exhibit(document):
    """A split inline report can put all contexts in the attached annual report."""
    root = ET.fromstring(document)
    if root.find(".//{*}context") is not None:
        return None
    candidates = set()
    for link in root.findall(".//{*}a"):
        label = " ".join("".join(link.itertext()).lower().split())
        name = link.get("href", "").split("#", 1)[0]
        # Only an unambiguous, local HTML attachment in this exact accession.
        if ("annual report" in label
                and re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*\.html?", name, re.I)):
            candidates.add(name)
    return next(iter(candidates)) if len(candidates) == 1 else None


def statement_evidence(document):
    root = ET.fromstring(document)
    dates = {}
    for ctx in root.findall(".//{*}context"):
        if ctx.find(".//{*}segment") is None and ctx.find(".//{*}scenario") is None:
            dates[ctx.get("id")] = (ctx.findtext(".//{*}startDate"),
                                    ctx.findtext(".//{*}endDate") or ctx.findtext(".//{*}instant"))
    usd = {u.get("id") for u in root.findall(".//{*}unit") if u.findtext("{*}measure") == "iso4217:USD"}
    return dates, usd, root.findall(".//{*}nonFraction")


def verify_document(document, rows):
    dates, usd, elements = statement_evidence(document)
    evidence = defaultdict(list)
    for el in elements:
        context = dates.get(el.get("contextRef"))
        if not context or el.get("unitRef") not in usd:
            continue
        evidence[el.get("name"), *context].append(el)
    counts = Counter()
    seen = set()
    for row in rows:
        if row["status"] != "observado":
            continue
        key = "us-gaap:" + row["tag"], row["start"], row["end"]
        if key in seen:
            continue
        seen.add(key)
        values = []
        for el in evidence[key]:
            raw = "".join(el.itertext()).strip().replace(",", "").replace("$", "")
            if not raw:
                continue
            number = Decimal(0) if raw in ("—", "–", "-") else Decimal(raw)
            sign = -1 if el.get("sign") == "-" else 1
            value = sign * number.scaleb(int(el.get("scale", 0)))
            decimals = el.get("decimals", "INF")
            tolerance = Decimal(0) if decimals == "INF" else Decimal("0.5").scaleb(-int(decimals))
            values.append((value, tolerance))
        actual = Decimal(row["value"])
        assert any(value == actual for value, _ in values), (row["cik"], key, values, actual)
        assert all(abs(value - actual) <= tolerance for value, tolerance in values), (key, values, actual)
        counts["verified"] += 1
        if len({v for v, _ in values}) > 1:
            counts["also_rounded"] += 1
    assert counts["verified"], "No se validó ninguna cifra del documento"
    return counts


def verify(cik, periods, contact, year=2025):
    name = f"CIK{cik:010}.json"
    filings = get_json(SUBMISSIONS + name, contact)["filings"]
    facts = get_json(COMPANYFACTS + name, contact)
    blocks = [filings["recent"]]
    for page in filings["files"]:
        if page["filingTo"] >= f"{year-2}-01-01":
            blocks.append(get_json(SUBMISSIONS + page["name"], contact))
    reports = [report for block in blocks for report in statement_filings(block)]
    documents = {acc: doc for b in blocks for acc, doc in zip(b["accessionNumber"], b["primaryDocument"])}
    rows = extract_statements(cik, facts, reports, [year], ACCOUNTS, CUTOFF)
    counts = Counter()
    for period in periods:
        accession = next(r["accession"] for r in rows if r["period"] == period)
        if year == 2020:
            assert accession == "0000100493-21-000009"
        base = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}/"

        def download(name):
            wait_for_sec()
            response = requests.get(base + name, headers={"User-Agent": contact}, timeout=45)
            response.raise_for_status()
            return response.content

        content = download(documents[accession])
        if period == "FY" and (exhibit := annual_exhibit(content)):
            content = download(exhibit)
            counts["exhibits"] += 1
        counts.update(verify_document(content, [r for r in rows if r["accession"] == accession]))
        counts["documents"] += 1
    return counts


if __name__ == "__main__":
    agent = os.getenv("SEC_USER_AGENT") or os.getenv("SEC_CONTACT_EMAIL")
    if not valid_contact(agent):
        raise SystemExit("Configura SEC_USER_AGENT o SEC_CONTACT_EMAIL.")
    if " " not in agent:
        agent = f"EDGAR Explorer ({agent})"
    totals = Counter()
    for company, periods in CASES.items():
        totals.update(verify(company, periods, agent))
        print(company, totals, flush=True)
    totals.update(verify(100493, ["FY"], agent, year=2020))
    print(totals)
