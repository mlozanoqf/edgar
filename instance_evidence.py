"""Strict checks for gaps in the SEC's aggregation of standalone XBRL.

An empty monetary context or a date discrepancy is a reason to *look* at the
instance. Only a reported fact at the requested dates can supply a value.
There is no nearest-date selection, residual, extension or imputation here.
"""
from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal
import hashlib
import json
import re
from xml.etree import ElementTree as ET

from annual_data import ACCOUNTS, REPORT_PERIOD
from registrant_facts import DEI
from balance_evidence import EQUITY, PARENT, TOTAL
from face_review import ORIGINAL, STOCK, compact
from filing_document import INSTANCE, parsed_xml, taxonomy_name
import fund_totals
from period_evidence import allowed_lengths
from statement_evidence import Line, quarter_id, rounded_end

BALANCE = "xml_balance"
PARTIAL = "xml_partial_balance"
DURATION = "xml_duration"
SALE = "xml_sales_focus"
LIABILITY_FOCUS = "xml_liability_focus"
EVIDENCE = {
    fund_totals.BASIS: fund_totals.EVIDENCE,
    BALANCE: "Balance del XBRL original verificado con el total y con la composición del capital.",
    PARTIAL: "Balance del XBRL original conciliado con el capital, el total y cifras del mismo cierre en Company Facts.",
    DURATION: "El XBRL original confirma el inicio y los importes. Company Facts indica otro inicio."
}
RESULTS = ("OperatingIncomeLoss", "NetIncomeLoss")
BALANCE_CHECKS = ("Assets", "Liabilities", TOTAL, PARENT, EQUITY, "MinorityInterest")
INSTANTS = {tags[0] for _, kind, tags in ACCOUNTS.values() if kind == "instant" and len(tags) == 1}
FOCUS = {"DocumentFiscalPeriodFocus", "DocumentFiscalYearFocus"}
IDENTITY = {"DocumentType", "AmendmentFlag", "DocumentFiscalPeriodFocus", "DocumentFiscalYearFocus",
            "DocumentPeriodEndDate", "EntityCentralIndexKey"}


def identity(body, dates, *, partial=False, inline=False):
    root = ET.fromstring(body)
    if inline and root.tag != INSTANCE:
        from inline_instance import standalone
        root, _ = standalone(body, cover_only=True)
    if root.tag != INSTANCE:
        return {}
    values, refs = defaultdict(set), set()
    for item in root:
        uri, _, name = item.tag.lstrip("{").partition("}")
        if name not in IDENTITY or not DEI.fullmatch(uri):
            continue
        context = dates.get(item.get("contextRef"))
        if context and context[2] is None:
            values[name].add((item.text or "").strip())
            refs.add(item.get("contextRef"))
        elif partial:
            return {}
    if any(len(v) != 1 for v in values.values()):
        return {}
    doc = {name: next(iter(v)) for name, v in values.items()}
    if doc.keys() == IDENTITY:
        return doc
    # Early instances may lack BOTH focus labels. Preserve that omission.
    # The API must identify the fiscal slot, and all four XML assertions
    # must share a single dated cover context for the exact same issuer.
    if partial and doc.keys() == IDENTITY - FOCUS and len(refs) == 1:
        ref, = refs
        start, end, _ = dates[ref]
        if start and end == doc["DocumentPeriodEndDate"]:
            return dict(doc, cover_start=start, cover_context=ref)
    return {}


def identified(proof):
    doc = proof["identity"]
    fp, form, end = proof["fp"], proof["form"], proof["end"]
    if (proof["basis"] == PARTIAL and doc.keys() == (IDENTITY - FOCUS) | {"cover_start", "cover_context"}):
        days = (date.fromisoformat(end) - date.fromisoformat(doc["cover_start"])).days + 1
        span = {"Q2": "H1", "Q3": "9M"}.get(fp, fp)
        fiscal = (bool(doc["cover_context"]) and fp in ("FY", "Q1", "Q2", "Q3")
                  and form.removesuffix("/A") == ("10-K" if fp == "FY" else "10-Q")
                  and days in allowed_lengths(span))
    elif doc.keys() == IDENTITY:
        fiscal = (doc["DocumentFiscalYearFocus"] == proof["fy"]
                  and (doc["DocumentFiscalPeriodFocus"] == fp or (
                      doc["DocumentFiscalPeriodFocus"] == "CY" and fp == "FY" and end == proof["fy"] + "-12-31"
                      and proof["start"] == proof["fy"] + "-01-01")))
    else:
        return False
    return (fiscal and doc["EntityCentralIndexKey"] == proof["cik"] and doc["DocumentPeriodEndDate"] == end
            and doc["DocumentType"] in (form, form.removesuffix("/A"))
            and doc["AmendmentFlag"].lower() == ("true" if form.endswith("/A") else "false"))


def anchor(row):
    return Line(row["cik"], row["accession"], row["form"], row["filed"], rounded_end(row["end"]),
                row["reported_fy"], row["reported_fp"], "", "", "", "", ORIGINAL, None, quarter_id(row["filed"]))


def request(row, basis):
    tag = (fund_totals.TAGS.get(row["account"]) if basis == fund_totals.BASIS
           else ACCOUNTS[row["account"]][2][0])
    return dict(cik=row["cik"], accession=row["accession"], form=row["form"], filed=row["filed"],
                fy=row["reported_fy"], fp=row["reported_fp"], start=row["start"], end=row["end"],
                basis=basis, tag=tag, unit="USD", taxonomy="us-gaap")


def facts_at_close(facts, row):
    for taxonomy, concepts in facts["facts"].items():
        for tag, concept in concepts.items():
            for unit, items in concept.get("units", {}).items():
                for item in items:
                    if (item.get("accn") == row["accession"] and item.get("end") == row["end"]
                            and item.get("val") is not None and not item.get("segment") and not item.get("scenario")):
                        yield taxonomy, tag, unit, item


def independent_controls(values):
    """At least two nonzero facts, including one outside the balance identity."""
    if not values.keys() <= INSTANTS | {TOTAL} or values.keys() & STOCK.keys():
        return False
    anchors = {k for k, v in values.items() if Decimal(v).is_finite() and Decimal(v) != 0}
    return len(anchors) >= 2 and bool(anchors - set(BALANCE_CHECKS))


def authorization(facts, row, basis):
    """Return the independent API evidence needed before consulting an instance."""
    matched, stamps = defaultdict(set), set()
    focus = row["form"], row["filed"], row["reported_fy"], row["reported_fp"]
    if basis == DURATION:
        first = date.fromisoformat(row["start"])
        if row["period"] != "FY" or (date.fromisoformat(row["end"]) - first).days not in (363, 364, 365, 370):
            return None
        prior = (first - timedelta(days=1)).isoformat()
        us = facts["facts"].get("us-gaap", {})
        if not all(any(item.get("accn") == row["accession"] and item.get("start") == prior
                       and item.get("end") == row["end"] for item in us.get(k, {}).get("units", {}).get("USD", ()))
                   for k in RESULTS):
            return None
    for taxonomy, tag, unit, item in facts_at_close(facts, row):
        label = (item.get("form"), item.get("filed"), str(item.get("fy")), item.get("fp"))
        if basis == BALANCE:
            if taxonomy != "dei" or label != focus:
                return None
            stamps.add(tag)
        elif basis == PARTIAL:
            if taxonomy != "us-gaap" or (tag not in INSTANTS and tag != TOTAL):
                continue
            if tag in STOCK or unit != "USD" or label != focus or item.get("start"):
                return None
            amount = Decimal(str(item["val"]))
            if not amount.is_finite():
                return None
            matched[tag].add(amount)
        elif taxonomy == "us-gaap" and item.get("start"):
            if tag not in RESULTS and tag not in SINGLE_FLOWS:
                continue
            start = item["start"]
            if start in (row["start"], prior):
                if unit != "USD" or label != focus or start == row["start"]:
                    matched[tag].add(None)
                else:
                    matched[tag].add(Decimal(str(item["val"])))
    if basis == BALANCE:
        return {} if stamps else None
    amounts = {k: str(next(iter(v))) for k, v in matched.items() if len(v) == 1 and None not in v}
    if basis == PARTIAL:
        return amounts if len(amounts) == len(matched) and independent_controls(amounts) else None
    return amounts if all(tag in amounts for tag in RESULTS) else None


SINGLE_FLOWS = {tags[0] for _, kind, tags in ACCOUNTS.values() if kind == "duration" and len(tags) == 1}


def independently_placed(row, facts, filings):
    """A corrected quarter must survive removal of all presentation evidence.

    Use the same fiscal calendar as the other accounts. Require both annual
    closes, the actual intervening 10-Q and its unchanged duration witness.
    """
    from annual_data import fiscal_reports

    year, period = row["fiscal_year"], row["period"]
    if period not in ("Q1", "Q2", "Q3") or not row.get("period_evidence"):
        return False
    calendar, _, _ = fiscal_reports(facts, sorted(filings), row["as_of"])
    previous, current = (calendar.get((y, "FY")) for y in (year - 1, year))
    quarter = calendar.get((year, period))
    return bool(previous and current and quarter and previous.form == current.form == "10-K"
                and previous.end < quarter.end < current.end and quarter.end == row["end"]
                and quarter.form == "10-Q" and quarter.accession == row["accession"]
                and quarter.filed == row["filed"] and quarter.period_evidence == row["period_evidence"]
                and previous.accession in quarter.period_evidence and current.accession in quarter.period_evidence)


def targets(rows, facts, eligible, index):
    """Only request documents for whole missing balances or concordant displaced income facts."""
    groups = defaultdict(list)
    for row in rows:
        if (row["status"] != "cuenta_ausente" or row["value"] is not None or not row["accession"]
                or row["reported_units"] or row.get("submissions_end") or row["account"] not in ACCOUNTS
                or row["reported_fp"] != REPORT_PERIOD[row["period"]]
                or (row["accession"], row["form"], row["end"], row["filed"]) not in eligible):
            continue
        _, kind, tags = ACCOUNTS[row["account"]]
        if len(tags) != 1:
            continue
        same_year = row["reported_fy"] == str(row["fiscal_year"])
        if kind == "instant" and row["start"] is None:
            sheet = index.get(row["accession"], {}).get(fund_totals.BASIS)
            if sheet and fund_totals.matches(row, sheet):
                evidence = fund_totals.api_values(row, facts)
                if evidence and (same_year or independently_placed(row, facts, eligible)):
                    item = request(row, fund_totals.BASIS)
                    if not same_year:
                        item.update(assigned_year=row["fiscal_year"], period_evidence=row["period_evidence"])
                    item["api_values"] = evidence
                    yield row, item
                    continue
            if same_year:
                groups[row["accession"], BALANCE].append(row)
        elif same_year and kind == "duration" and row["start"] and row["period"] == "FY":
            groups[row["accession"], DURATION].append(row)
    for (acc, basis), group in groups.items():
        trigger = set(STOCK.values()) if basis == BALANCE else {"operating_income", "net_income"}
        if not trigger.issubset(r["account"] for r in group) and ORIGINAL not in index.get(acc, {}):
            continue
        evidence = authorization(facts, group[0], basis)
        if evidence is None and basis == BALANCE:
            basis = PARTIAL
            evidence = authorization(facts, group[0], basis)
        if evidence is None:
            continue
        # Retain the existing issuer / form / period identity even if the table
        # index is missing. No fiscal slot is created in this step.
        for row in group:
            item = request(row, basis)
            if basis == PARTIAL:
                if item["tag"] in evidence:
                    continue
                item["api_values"] = evidence
            if basis == DURATION:
                if item["tag"] not in evidence or item["tag"] == "Revenues":
                    continue
                item["api_values"] = {k: evidence[k] for k in {*RESULTS, item["tag"]}}
                item["api_start"] = (date.fromisoformat(row["start"]) - timedelta(days=1)).isoformat()
            yield row, item


def identifiers(item):
    if item["basis"] == LIABILITY_FOCUS:
        from balance_focus import GUARDS
        return set(item["api_values"]) | GUARDS
    if item["basis"] == fund_totals.BASIS:
        return fund_totals.CHECKS
    if item["basis"] == PARTIAL:
        return (*BALANCE_CHECKS, *item["api_values"])
    return BALANCE_CHECKS if item["basis"] == BALANCE else tuple(item["api_values"])


def arithmetic(proof):
    details = proof["instance_inputs"]
    if (not identified(proof) or any(item["context"] != proof["context"] for item in details.values())
            or not all(Decimal(item["value"]).is_finite() for item in details.values())):
        return False
    data = {k: Decimal(v["value"]) for k, v in details.items()}
    if proof["tag"] not in data or data[proof["tag"]] != Decimal(proof["value"]):
        return False
    if proof["basis"] == fund_totals.BASIS:
        return fund_totals.supported(proof, data)
    if proof["basis"] in (SALE, LIABILITY_FOCUS):
        # The SEC's presentation index can carry a different fiscal label.
        # Confirm the entire reconciliation in ONE context of the instance.
        doc = proof["identity"]
        return (len(data) >= 3 and doc["DocumentFiscalPeriodFocus"] == proof["fp"]
                and doc["DocumentType"] == proof["form"] and proof["form"] in ("10-K", "10-Q")
                and data == {k: Decimal(v) for k, v in proof["api_values"].items()})
    if proof["basis"] in (BALANCE, PARTIAL):
        if (not {"Assets", "Liabilities", PARENT, TOTAL} <= data.keys()
                or set(data) - {proof["tag"], *identifiers(proof)}):
            return False
        if proof["basis"] == PARTIAL:
            controls = proof["api_values"]
            if (not independent_controls(controls) or proof["tag"] in controls or proof["tag"] not in INSTANTS
                    or any(data.get(k) != Decimal(v) for k, v in controls.items())):
                return False
        owners = data[PARENT] + data.get("MinorityInterest", 0)
        return (data.get(EQUITY, owners) == owners and data["Liabilities"] >= 0
                and data["Assets"] == data[TOTAL] == data["Liabilities"] + owners > 0)
    if proof["basis"] != DURATION or proof["fp"] != "FY" or proof["tag"] not in SINGLE_FLOWS:
        return False
    return (date.fromisoformat(proof["api_start"]) + timedelta(days=1) == date.fromisoformat(proof["start"])
            and {*RESULTS, proof["tag"]} == data.keys()
            and {k: Decimal(v) for k, v in proof["api_values"].items()} == data)


def issuer_namespace(uri):
    """A supporting extension cannot be a renamed SEC or standard concept."""
    return bool(re.fullmatch(r"https?://[^/\s]+/[^\s]+", uri) and not taxonomy_name(uri)
                and not re.search(r"(?i)://(?:[^/]*\.)?(?:sec\.gov|fasb\.org|xbrl\.(?:org|us)|ifrs\.org)/", uri))


def expense_evidence(body, req, dates, accepted, context, amount_of):
    """Read only issuer-specific children of an already reported cost subtotal.

    The standardized revenue, cost, profit and result must already agree in a
    single XML context. Custom facts here can only veto that classification.
    """
    root, ns = parsed_xml(body)
    expected = req["extension_values"]
    found = {}
    for el in root.iter():
        ref = el.get("contextRef")
        if not ref or dates.get(ref) != (req["start"], req["end"], None):
            continue
        if root.tag == INSTANCE:
            uri, _, tag = el.tag.lstrip("{").partition("}")
        elif el.tag in ("{http://www.xbrl.org/2013/inlineXBRL}nonFraction",
                        "{http://www.xbrl.org/2008/inlineXBRL}nonFraction"):
            prefix, _, tag = el.get("name", "").partition(":")
            if tag not in expected:
                continue
            if len(ns.get(prefix, ())) != 1:
                return None
            uri, = ns[prefix]
        else:
            continue
        if tag not in expected:
            continue
        if (ref != context or el.get("unitRef") not in accepted or not issuer_namespace(uri)
                or tag in found or el.get("continuedAt")):
            return None
        number = amount_of(el)
        if number is None or number != Decimal(expected[tag]):
            return None
        found[tag] = dict(namespace=uri, value=str(number), context=ref, decimals=el.get("decimals"))
    if found.keys() != expected.keys() or len({x["namespace"] for x in found.values()}) != 1:
        return None
    return found


def read_instances(body, requests, sources, dates, elements, accepted, amount_of):
    identities = {partial: identity(body, dates, partial=partial)
                  for partial in {item["basis"] == PARTIAL for item in requests}}
    if any(r["basis"] in (SALE, LIABILITY_FOCUS, fund_totals.BASIS) for r in requests) and not identities[False]:
        identities["sale"] = identity(body, dates, inline=True)
    if not any(identities.values()):
        return []
    needed = {(k, r["start"], r["end"]) for r in requests for k in (*identifiers(r), r["tag"])}
    # Reject duplicate contexts and ambiguous units, including two identical
    # numbers assigned to different unsegmented contexts.
    values, invalid = defaultdict(set), set()
    for el in elements:
        tax, _, tag = el.get("name", "").partition(":")
        ref = el.get("contextRef")
        if tax != "us-gaap" or ref not in dates or dates[ref][2] is not None:
            continue
        key = tag, *dates[ref][:2]
        if key not in needed:
            continue
        number = amount_of(el)
        if number is None or el.get("unitRef") not in accepted:
            invalid.add(key)
        else:
            values[key].add((number, ref, el.get("decimals")))
    result = []
    sha = hashlib.sha256(body).hexdigest()
    for req in requests:
        meta = (identities.get("sale", identities[False]) if req["basis"] in (SALE, LIABILITY_FOCUS, fund_totals.BASIS)
                else identities[req["basis"] == PARTIAL])
        if not meta:
            continue
        evidence = {}
        for tag in (*identifiers(req), req["tag"]):
            key = tag, req["start"], req["end"]
            if key in invalid or len(values[key]) > 1:
                break
            if values[key]:
                v, context, places = next(iter(values[key]))
                evidence[tag] = dict(value=str(v), context=context, decimals=places)
        else:
            if req["tag"] not in evidence:
                continue
            rec = {**req, **evidence[req["tag"]], "sha256": sha, "files": sources,
                   "identity": meta, "instance_inputs": evidence}
            if arithmetic(rec):
                if "extension_values" in req:
                    extra = expense_evidence(body, req, dates, accepted, rec["context"], amount_of)
                    if not extra:
                        continue
                    rec["extension_inputs"] = extra
                result.append(rec)
    return result


def validate(row, proof, table, facts=None):
    item = request(row, proof["basis"])
    source = table.get(ORIGINAL)
    if (not source or proof["basis"] not in EVIDENCE or row["status"] != "observado"
            or source != anchor(row)._replace(layout=source.layout)
            or row["value_evidence"] != EVIDENCE[proof["basis"]]
            or (proof["basis"] in (BALANCE, PARTIAL, fund_totals.BASIS)) != (row["start"] is None)
            or len(ACCOUNTS[row["account"]][2]) != 1
            or any(proof.get(k) != v for k, v in item.items())
            or (row["value"], row["context_ref"], row["tag"], row["unit"], row["taxonomy"]) !=
               (proof["value"], proof["context"], item["tag"], "USD", "us-gaap")
            or not proof["files"] or not re.fullmatch(r"[a-f0-9]{64}", proof["sha256"])
            or not all(re.fullmatch(r"[a-f0-9]{64}", s) for s in proof["files"].values())
            or not arithmetic(proof)):
        return False
    if proof["basis"] == fund_totals.BASIS:
        if not fund_totals.matches(row, table.get(fund_totals.BASIS)):
            return False
        if facts is not None and fund_totals.api_values(row, facts) != proof["api_values"]:
            return False
        if row["reported_fy"] != str(row["fiscal_year"]):
            item.update(assigned_year=row["fiscal_year"], period_evidence=row["period_evidence"])
        item["api_values"] = proof["api_values"]
        return json.loads(source.layout).get(compact(item)) == proof
    if proof["basis"] == DURATION:
        item.update(api_start=proof["api_start"], api_values=proof["api_values"])
    elif proof["basis"] == PARTIAL:
        item["api_values"] = proof["api_values"]
    if facts is not None:
        reference = authorization(facts, row, proof["basis"])
        if proof["basis"] == PARTIAL and reference != item["api_values"]:
            return False
        if reference is None or any(reference.get(k) != v for k, v in item.get("api_values", {}).items()):
            return False
    return json.loads(source.layout).get(compact(item)) == proof
