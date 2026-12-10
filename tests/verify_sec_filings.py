"""Run from the repository: python -m tests.verify_sec_filings (requires a real SEC contact)."""
import os
import xml.etree.ElementTree as ET
from decimal import Decimal

import requests

from annual_data import ACCOUNTS
from annual_sources import SUBMISSIONS, get_json, live_rows, valid_contact, wait_for_sec

# Five FY 2025 statements and a financial amendment for FY 2020.
CASES = [
    (320193, 2025, "0000320193-25-000079", 7),
    (789019, 2025, "0000950170-25-100235", 7),
    (1652044, 2025, "0001652044-26-000018", 7),
    (100493, 2025, None, 6), (802481, 2025, None, 7),
    (100493, 2020, "0000100493-21-000009", 6),
]
CUTOFF = "2026-12-10"


def statement_evidence(document):
    root = ET.fromstring(document)
    dates = {}
    for ctx in root.findall(".//{*}context"):
        if ctx.find(".//{*}segment") is None and ctx.find(".//{*}scenario") is None:
            dates[ctx.get("id")] = (ctx.findtext(".//{*}startDate"),
                                    ctx.findtext(".//{*}endDate") or ctx.findtext(".//{*}instant"))
    usd = {u.get("id") for u in root.findall(".//{*}unit") if u.findtext("{*}measure") == "iso4217:USD"}
    return dates, usd, root.findall(".//{*}nonFraction")


def verify(cik, year, expected_accession, expected_count, contact):
    cik = str(cik).zfill(10)
    rows = live_rows(cik, [year], ACCOUNTS, CUTOFF, contact)
    observed = [r for r in rows if r["status"] == "observado"]
    assert len(observed) == expected_count, [(r["account"], r["status"]) for r in rows]
    accession = observed[0]["accession"]
    assert expected_accession is None or accession == expected_accession
    filings = get_json(f"{SUBMISSIONS}CIK{cik}.json", contact)["filings"]
    block = filings["recent"]
    for page in filings["files"]:
        if accession in block["accessionNumber"]:
            break
        block = get_json(SUBMISSIONS + page["name"], contact)
    pos = block["accessionNumber"].index(accession)
    url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/{block['primaryDocument'][pos]}"
    wait_for_sec()
    response = requests.get(url, headers={"User-Agent": contact}, timeout=45)
    response.raise_for_status()
    dates, usd, elements = statement_evidence(response.content)
    for row in observed:
        assert row["accession"] == accession
        values = set()
        for el in elements:
            if el.get("name") != "us-gaap:" + row["tag"] or el.get("unitRef") not in usd:
                continue
            if dates.get(el.get("contextRef")) != (row["start"], row["end"]):
                continue
            raw = "".join(el.itertext()).strip().replace(",", "")
            value = Decimal(0) if raw in ("—", "–", "-") else Decimal(raw)
            sign = -1 if el.get("sign") == "-" else 1
            values.add(sign * value.scaleb(int(el.get("scale", 0))))
        assert values == {Decimal(row["value"])}, (cik, year, row["account"], values, row["value"])
    print(f"CIK {cik} · {year} · {accession} · {len(observed)} cifras verificadas")


if __name__ == "__main__":
    agent = os.getenv("SEC_USER_AGENT") or os.getenv("SEC_CONTACT_EMAIL")
    if not valid_contact(agent):
        raise SystemExit("Configura SEC_USER_AGENT o SEC_CONTACT_EMAIL.")
    for case in CASES:
        verify(*case, contact=agent)
