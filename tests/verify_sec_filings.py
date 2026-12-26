"""Optional live validation against the original XBRL. Requires a SEC contact."""
import os
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from decimal import Decimal
from io import BytesIO, StringIO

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
INSTANCE = "{http://www.xbrl.org/2003/instance}xbrl"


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
        if (("annual report" in label or "audited consolidated financial statements" in label)
                and re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*\.html?", name, re.I)):
            candidates.add(name)
    return next(iter(candidates)) if len(candidates) == 1 else None


def parsed_xml(document):
    """Retain namespace bindings used only in QName text or attributes."""
    stream = StringIO(document) if isinstance(document, str) else BytesIO(document)
    reader = ET.iterparse(stream, events=("start-ns",))
    namespaces = defaultdict(set)
    for _, (prefix, uri) in reader:
        namespaces[prefix].add(uri)
    return reader.root, namespaces


def taxonomy_name(uri):
    if (uri == "http://xbrl.us/us-gaap/2009-01-31"
            or re.fullmatch(r"https?://fasb\.org/us-gaap/\d{4}(?:-\d\d-\d\d)?", uri)):
        return "us-gaap"
    if re.fullmatch(r"https?://xbrl\.ifrs\.org/taxonomy/\d{4}-\d\d-\d\d/ifrs-full", uri):
        return "ifrs-full"
    return None


def statement_evidence(document, cik=None, currency="USD"):
    root, namespaces = parsed_xml(document)
    dates = {}

    def text(element, path):
        # Legacy instances can indent the contents of date, identifier
        # and measure elements. Preserve absent fields and internal text.
        value = element.findtext(path)
        return value.strip() if value is not None else None

    for ctx in root.findall(".//{*}context"):
        identifier = text(ctx, ".//{*}identifier") or ""
        if cik is not None and (not identifier.isdigit() or int(identifier) != int(cik)):
            continue
        if ctx.find(".//{*}scenario") is not None:
            continue
        segment = ctx.find(".//{*}segment")
        stock_class = None
        if segment is not None:
            member = segment.find("{*}explicitMember")
            if (len(segment) != 1 or member is None or
                    member.get("dimension") != "us-gaap:StatementClassOfStockAxis"):
                continue
            label = (member.text or "").strip().split(":")[-1]
            if not label.endswith("Member"):
                continue
            stock_class = "ClassOfStock=" + label.removesuffix("Member") + ";"
        dates[ctx.get("id")] = (text(ctx, ".//{*}startDate"),
                                text(ctx, ".//{*}endDate") or text(ctx, ".//{*}instant"), stock_class)
    aliases = {p for p, uris in namespaces.items() if uris == {"http://www.xbrl.org/2003/iso4217"}}
    if "iso4217" not in namespaces and root.tag != INSTANCE and root.find(".//unit/measure") is not None:
        # Only a namespace-free fragment can use the literal unit prefix.
        aliases.add("iso4217")
    measures = {prefix + ":" + currency for prefix in aliases}
    units = {u.get("id") for u in root.findall(".//{*}unit")
             if len(u) == 1 and text(u, "{*}measure") in measures}
    numbers = []
    if root.tag != INSTANCE:
        # A prefix in an inline name is arbitrary. Resolve it to a single
        # official taxonomy, never an extension with the same local name.
        for el in root.findall(".//{*}nonFraction"):
            prefix, _, local = el.get("name", "").partition(":")
            bindings = namespaces.get(prefix, set())
            if not bindings and el.tag == "nonFraction":
                numbers.append(el)
            elif len(bindings) == 1 and (taxonomy := taxonomy_name(next(iter(bindings)))):
                el.set("name", f"{taxonomy}:{local}")
                numbers.append(el)
        return dates, units, numbers
    # Standalone XBRL is already in unscaled units. Accept only facts in
    # the official namespaces, never a similarly named issuer extension.
    for el in root:
        uri, _, local = el.tag.lstrip("{").partition("}")
        taxonomy = taxonomy_name(uri)
        if not taxonomy:
            continue
        if any(k in el.attrib for k in ("scale", "sign", "format")):
            continue
        el.set("name", f"{taxonomy}:{local}")
        numbers.append(el)
    return dates, units, numbers


def transformed_number(raw, transform):
    """Parse inline punctuation before applying the separate sign and scale."""
    rule = transform.lower().split(":")[-1]
    if rule in ("numunitdecimalin", "numunitdecimal", "num-unit-decimal"):
        # XBRL Transformation Registry 3, sections 4.31–4.32. The fractional
        # group is in hundredths even for a single digit. In the Indian form
        # the separator itself may be a comma, so do not strip commas first.
        if rule == "numunitdecimalin":
            pattern = (r"([0-9]+|[0-9]{1,2}[, \xa0](?:[0-9]{2}[, \xa0])*[0-9]{3})"
                       r"[^0-9]+([0-9]{1,2})[^0-9]*")
        else:
            raw = raw.translate(str.maketrans("０１２３４５６７８９，", "0123456789,"))
            pattern = r"([0-9]+|[0-9]{1,3}(?:[.,][0-9]{3})+)[^0-9,.．]+([0-9]{1,2})[^0-9,.．]*"
        parts = re.fullmatch(pattern, raw)
        if not parts:
            raise ValueError(f"Importe incompatible con {rule}")
        whole = re.sub(r"[,.\s]", "", parts[1])
        return Decimal(f"{whole}.{parts[2].zfill(2)}")
    if rule in ("numcommadecimal", "num-comma-decimal", "numdotcomma", "numspacecomma"):
        return Decimal(re.sub(r"[.\s]", "", raw).replace(",", "."))
    if rule in ("numdotdecimal", "numdotdecimalin", "num-dot-decimal", "numcommadot", "numspacedot"):
        return Decimal(re.sub(r"[,\s]", "", raw))
    if rule:
        raise ValueError(f"Transformación numérica sin comprobar: {transform}")
    return Decimal(raw)


def verify_document(document, rows):
    codes = {int(row["cik"]) for row in rows}
    assert len(codes) == 1, "El documento debe corresponder a un solo emisor"
    units = {row.get("unit", "USD") for row in rows if row["status"] in ("observado", "observado_ifrs")}
    assert len(units) == 1, "Moneda del documento ambigua"
    dates, accepted, elements = statement_evidence(document, codes.pop(), units.pop())
    evidence = defaultdict(list)
    for el in elements:
        context = dates.get(el.get("contextRef"))
        if (not context or el.get("unitRef") not in accepted
                or el.get("{http://www.w3.org/2001/XMLSchema-instance}nil") in ("true", "1")):
            continue
        evidence[el.get("name"), *context].append(el)
    counts = Counter()
    seen = set()
    for row in rows:
        if row["status"] not in ("observado", "observado_ifrs"):
            continue
        key = row.get("taxonomy", "us-gaap") + ":" + row["tag"], row["start"], row["end"], row.get("stock_class")
        actual = Decimal(row["value"])
        precision = row.get("decimales_xbrl")
        if (key, actual, precision) in seen:
            continue
        seen.add((key, actual, precision))
        values = []
        exact_decimals = set()
        for el in evidence[key]:
            raw = "".join(el.itertext()).strip()
            if not raw:
                continue
            # The SEC inline transformation represents an explicit textual
            # zero. Neither a nil element nor an empty cell establishes zero.
            words = (el.get("format", "").endswith(":numwordsen")
                     and raw.lower() in ("no", "none", "zero"))
            transform = el.get("format", "").lower()
            dash = raw in ("—", "–", "-", "−", "‐", "‑", "‒")
            zero = transform.endswith(":fixed-zero") or (dash and transform.endswith((":zerodash", ":numdash")))
            if dash and not zero:
                continue
            number = Decimal(0) if words or zero else transformed_number(raw, transform)
            sign = -1 if el.get("sign") == "-" else 1
            value = sign * number.scaleb(int(el.get("scale", 0)))
            decimals = el.get("decimals", "INF")
            tolerance = Decimal(0) if decimals == "INF" else Decimal("0.5").scaleb(-int(decimals))
            values.append((value, tolerance))
            if value == actual:
                exact_decimals.add(el.get("decimals"))
        assert any(value == actual for value, _ in values), (row["cik"], key, values, actual)
        assert all(abs(value - actual) <= tolerance for value, tolerance in values), (key, values, actual)
        if precision is not None:
            assert exact_decimals == {precision}, (key, exact_decimals, precision)
            counts["verified_decimals"] += 1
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
