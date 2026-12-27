"""Handle statements of assets and liabilities whose three totals use fair-value tags.

The same names are common in the notes of operating companies. A generic
mapping, even a set of three amounts which happens to balance, is unsafe.
The SEC presentation, signed network, cover, Company Facts and the actual
undimensioned XML values must all identify the same three totals.
"""
from decimal import Decimal
import json
import re

from calculation_links import NET, NET_WEIGHTS, validate_link

BASIS = "fund_balance"
EVIDENCE = "Totales del balance a valor razonable verificados en el estado, la fórmula, Company Facts y el XBRL."
TAGS = {"assets": "AssetsFairValueDisclosure", "liabilities": "LiabilitiesFairValueDisclosure",
        "net_assets": NET}
TITLES = dict(zip(TAGS.values(), ("total assets", "total liabilities", "net assets")))
COMPETING = frozenset(("Assets", "Liabilities", "AssetsNet", "LiabilitiesAndStockholdersEquity",
                       "StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"))
CHECKS = frozenset(TITLES) | COMPETING


def presentation(rows, relation, filed):
    """Use only a unique full balance, not the note describing a subset of instruments."""
    if not validate_link(relation, NET, NET_WEIGHTS, filed):
        return None
    matches = {}
    for line, tag, version, text in rows:
        caption = " ".join(text.lower().split()).rstrip(" :.")
        if tag in COMPETING:
            return None
        if tag not in TITLES:
            if caption in TITLES.values():
                return None
            continue
        if (tag in matches or version != relation["taxonomy"] or caption != TITLES[tag]
                or not re.fullmatch("[1-9][0-9]*", line)):
            return None
        matches[tag] = (line, tag, version, text)
    if matches.keys() != TITLES.keys():
        return None
    selected = [matches[tag] for tag in TITLES]
    positions = [int(item[0]) for item in selected]
    if not positions[0] < positions[1] < positions[2]:
        return None
    return selected


def statement(line_type, info, report, rows, relation, archive):
    """Store a pointer. No monetary value or date is obtained from PRE."""
    if (info[2] not in ("10-Q", "10-K") or not report.isdigit()
            or not (selected := presentation(rows, relation, info[3]))):
        return None
    line, tag, _, label = selected[-1]
    layout = json.dumps(dict(calculation=relation, rows=selected), separators=(",", ":"), sort_keys=True)
    return line_type(*info, report, line, tag, label, BASIS, None, archive, layout)


def matches(row, line):
    from statement_evidence import Line, quarter_id, rounded_end

    if (not line or line.quarters != BASIS or not line.layout or not row["end"]
            or row["start"] is not None or row.get("submissions_end")
            or row["account"] not in TAGS or line.tag != NET
            or line.archive != quarter_id(row["filed"]) or row["end"] > row["filed"]
            or (row["reported_fy"] != str(row["fiscal_year"])
                and (row["form"] != "10-Q" or not row.get("period_evidence")))):
        return False
    period = row["period"]
    focus = "FY" if period in ("FY", "Q4") else period
    if (focus not in ("Q1", "Q2", "Q3", "FY") or row["reported_fp"] != focus
            or row["form"] != ("10-K" if focus == "FY" else "10-Q")):
        return False
    data = json.loads(line.layout)
    info = (row["cik"], row["accession"], row["form"], row["filed"], rounded_end(row["end"]),
            row["reported_fy"], row["reported_fp"])
    return line == statement(Line, info, line.report, data["rows"], data["calculation"], line.archive)


def balanced(values):
    if values.keys() != TITLES.keys() or not all(n.is_finite() for n in values.values()):
        return False
    gross, debt, net = (values[tag] for tag in TITLES)
    return gross > 0 and debt >= 0 and net == gross - debt


def api_values(row, facts):
    if not facts or str(facts.get("cik", "")).zfill(10) != row["cik"]:
        return None
    found = {}
    series = facts.get("facts", {}).get("us-gaap", {})
    for tag in CHECKS:
        for unit, records in series.get(tag, {}).get("units", {}).items():
            for f in records:
                if (f.get("accn") != row["accession"] or f.get("end") != row["end"]
                        or f.get("start") or f.get("segment") or f.get("scenario")):
                    continue
                if (unit != "USD" or tag in COMPETING or f.get("val") is None or tag in found
                        or (f.get("form"), f.get("filed"), str(f.get("fy")), f.get("fp")) !=
                           (row["form"], row["filed"], row["reported_fy"], row["reported_fp"])):
                    return None
                found[tag] = Decimal(str(f["val"]))
    if not balanced(found):
        return None
    return {tag: str(found[tag]) for tag in TITLES}


def supported(proof, amounts):
    return bool(proof["tag"] in TITLES and proof["start"] is None and proof["unit"] == "USD"
                and proof["taxonomy"] == "us-gaap" and proof["form"] in ("10-K", "10-Q")
                and proof["identity"]["DocumentFiscalPeriodFocus"] == proof["fp"]
                and balanced(amounts)
                and amounts == {k: Decimal(v) for k, v in proof["api_values"].items()})
