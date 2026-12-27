"""Recover exact missing facts only from corroborated original SEC statements.

The monthly job opens a filing only for a specific, verifiable gap.
The public app reuses the checked extracts and never scans EDGAR on page load.
"""
from collections import defaultdict
from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal, DecimalException
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from zipfile import BadZipFile

import requests

from face_review import DIRECT, LEADS, ORIGINAL, STOCK, compact
import instance_evidence as instance
from filing_document import document, statement_evidence, transformed_number
from statement_evidence import BASE_URL, INTERVALS, quarter_id, rounded_end

CONFIRMED = "Cifra del XBRL original cotejada con el estado principal de la SEC."


def amount_of(el):
    """Skip nil, unknown transformations and empty cells. Keep explicit zeros."""
    if el.get("{http://www.w3.org/2001/XMLSchema-instance}nil") in ("1", "true"):
        return None
    raw = "".join(el.itertext()).strip()
    if not raw:
        return None
    transform = el.get("format", "").lower()
    if transform.endswith(":fixed-zero") or (raw in ("—", "–", "-", "−", "‐", "‑", "‒")
                                               and transform.endswith((":zerodash", ":numdash"))):
        return Decimal(0)
    if transform.endswith(":numwordsen") and raw.lower() in ("no", "none", "zero"):
        return Decimal(0)
    if el.get("sign", "") not in ("", "-") or not re.fullmatch(r"[+-]?\d{1,2}", el.get("scale", "0")):
        raise ValueError("Signo o escala no reconocidos.")
    value = transformed_number(raw, transform).scaleb(int(el.get("scale", "0")))
    if not value.is_finite():
        raise ValueError("Importe no finito.")
    return -value if el.get("sign") == "-" else value


def read_original(cik, accession, requests_, *, cache, contact, submissions, download):
    sources = {}
    needed = list(requests_)
    for r in requests_:
        for tag in r.get("total_checks", {}):
            needed.append(dict(r, tag=tag))
    body = document(cik, accession, contact, cache, submissions, inputs=needed, sources=sources,
                    download_file=download)
    dates, accepted, elements = statement_evidence(body, cik)
    instances = [r for r in requests_ if r.get("basis")]
    targets = {(r["tag"], r["start"], r["end"]) for r in needed if not r.get("basis")}
    findings, blocked = defaultdict(dict), set()
    for element in elements:
        taxonomy, _, tag = element.get("name", "").partition(":")
        ref = element.get("contextRef")
        period = dates.get(ref)
        if (taxonomy != "us-gaap" or not ref or not period or period[2]
                or element.get("unitRef") not in accepted):
            continue
        key = tag, *period[:2]
        if key not in targets:
            continue
        try:
            value = amount_of(element)
        except (ValueError, DecimalException):
            blocked.add(key)
            continue
        if value is not None:
            findings[key].setdefault(value, (ref, element.get("decimals")))
    result = (instance.read_instances(body, instances, sources, dates, elements, accepted, amount_of)
              if instances else [])
    for r in requests_:
        if r.get("basis"):
            continue
        key = r["tag"], r["start"], r["end"]
        values = findings[key]
        if key in blocked or len(values) != 1 or Decimal(r["amount"]) not in values:
            continue
        value, (ref, decimals) = next(iter(values.items()))
        record = {**r, "value": str(value), "context": ref, "decimals": decimals,
                  "sha256": hashlib.sha256(body).hexdigest(), "files": sources}
        if "total_checks" in r:
            controls = {}
            for tag in r["total_checks"]:
                control = tag, r["start"], r["end"]
                if control in blocked or len(findings[control]) != 1:
                    break
                number, (context, places) = next(iter(findings[control].items()))
                if context != ref:
                    break
                controls[tag] = dict(value=str(number), context=context, decimals=places)
            record["total_inputs"] = controls
            if not reconciled_total(record):
                continue
        result.append(record)
    return result


def candidate(row, face, offers):
    """FSDS cannot supply an exact date, choose a filing, or override any known fact."""
    if (not face or not row.get("end") or face.quarters != LEADS
            or (face.cik, face.accession, face.form, face.filed, face.period, face.fy, face.fp) != (
                row["cik"], row["accession"], row["form"], row["filed"], rounded_end(row["end"]),
                row["reported_fy"], row["reported_fp"])
            or face.archive != quarter_id(row["filed"]) or row.get("submissions_end")):
        return None
    hits = []
    for quarters, tag, amount, report, line in offers:
        if (DIRECT.get(tag) != row["account"] or not str(report).isdigit() or not str(line).isdigit()
                or quarters != ("0" if tag in STOCK else INTERVALS[row["period"]])
                or (tag in STOCK) != (row["start"] is None)):
            continue
        hits.append(dict(tag=tag, amount=amount, report=report, line=line, quarters=quarters,
                         taxonomy="us-gaap", unit="USD", start=row["start"], end=row["end"],
                         archive=BASE_URL + face.archive + ".zip", accession=face.accession))
    if len(hits) == 1:
        return hits[0]
    # A sales line preceding an explicit Revenues total can have a
    # narrower scope. Do not infer the missing total from the components.
    if (row["account"] != "revenue" or len(hits) < 2 or len({r["tag"] for r in hits}) != len(hits)
            or len({r["report"] for r in hits}) != 1 or len({int(r["line"]) for r in hits}) != len(hits)):
        return None
    ordered = sorted(hits, key=lambda r: int(r["line"]))
    total = ordered[-1]
    operating = [(amount, line) for count, tag, amount, report, line in offers
                 if tag == "OperatingIncomeLoss" and count == total["quarters"] and report == total["report"]]
    if (total["tag"] != "Revenues" or len(operating) != 1 or not str(operating[0][1]).isdigit()
            or int(operating[0][1]) <= int(total["line"])):
        return None
    checks = {r["tag"]: [r["amount"], r["line"]] for r in ordered[:-1]}
    checks["OperatingIncomeLoss"] = list(operating[0])
    checks["CostsAndExpenses"] = None
    return dict(total, total_checks=checks)


def reconciled_total(proof):
    """All lines in one raw entity context. Total is itself a declared fact."""
    checks = proof.get("total_checks", {})
    sources = proof.get("total_inputs", {})
    if not checks:
        return not sources
    if (proof.get("tag") != "Revenues" or set(checks) != set(sources) or len(checks) < 3
            or not {"OperatingIncomeLoss", "CostsAndExpenses"} <= sources.keys()):
        return False
    numbers = {}
    for key, source in sources.items():
        number = Decimal(source["value"])
        if (not number.is_finite() or source["context"] != proof["context"]
                or (checks[key] and Decimal(checks[key][0]) != number)):
            return False
        numbers[key] = number
    return (numbers["CostsAndExpenses"] >= 0 and
            Decimal(proof["value"]) - numbers["CostsAndExpenses"] == numbers["OperatingIncomeLoss"])


def corroborates(proof, item):
    if item and item.get("basis"):
        return (all(proof.get(k) == v for k, v in item.items()) and instance.arithmetic(proof)
                and proof["files"] and re.fullmatch(r"[a-f0-9]{64}", proof["sha256"]))
    return (bool(item) and all(proof.get(k) == v for k, v in item.items())
            and proof.get("total_checks") == item.get("total_checks") and reconciled_total(proof)
            and isinstance(proof.get("context"), str) and bool(proof["context"])
            and Decimal(proof["value"]).is_finite() and Decimal(proof["value"]) == Decimal(item["amount"])
            and re.fullmatch(r"[a-f0-9]{64}", proof.get("sha256", "")) and proof.get("files")
            and all(re.fullmatch(r"[a-f0-9]{64}", digest) for digest in proof["files"].values()))


def recover_originals(cik, rows, facts, filings, as_of, index, *, read=None, counts=None,
                      accepted_at=None, controls=()):
    """Use only existing, unambiguous filing slots and never replace a value."""
    if index is None or (not read and not index) or not facts.get("cik") or int(facts["cik"]) != int(cik):
        return set()
    filings = tuple(filings)
    eligible = {(a, form, end, filed) for a, form, end, filed in filings if end <= filed <= as_of}
    wanted, offers = defaultdict(dict), {}
    concepts = facts.get("facts", {}).get("us-gaap", {})
    for row in rows:
        if row["status"] != "cuenta_ausente" or row["value"] is not None or row["account"] not in DIRECT.values():
            continue
        a = row["accession"]
        face = index.get(a, {}).get(LEADS)
        if (not face or (a, row["form"], row["end"], row["filed"]) not in eligible
                or row["reported_units"] or row["cik"] != str(cik).zfill(10)):
            continue
        if a not in offers:
            offers[a] = json.loads(face.layout)
        item = candidate(row, face, offers[a])
        if not item:
            continue
        # Even an incorrectly focused or differently denominated fact for
        # this interval needs review. Do not silently overrule Company Facts.
        if any(f.get("accn") == a and f.get("start") == row["start"] and f.get("end") == row["end"]
               and not f.get("segment") and not f.get("scenario") and f.get("val") is not None
               for tag, key in DIRECT.items() if key == row["account"]
               for values in concepts.get(tag, {}).get("units", {}).values() for f in values):
            continue
        if row["account"] == "revenue" and any(
                any(f.get("accn") == a and f.get("start") == row["start"] and f.get("end") == row["end"]
                    for f in concepts.get(t, {}).get("units", {}).get("USD", ()))
                for t in ("InterestIncomeExpenseNet", "NoninterestIncome")):
            continue
        wanted[a].setdefault(compact(item), []).append(row)

    # A missing face is not proof that the original issuer instance is
    # empty. Keep the two evidence paths separate in the index and CSV.
    requested = {id(row) for group in wanted.values() for items in group.values() for row in items}
    for row, item in instance.targets(rows, facts, eligible, index):
        if id(row) in requested or row["cik"] != str(cik).zfill(10):
            continue
        a = row["accession"]
        face = index.get(a, {}).get(LEADS)
        if face:
            expected = instance.anchor(row)
            if item["basis"] == instance.PARTIAL and face.fy == face.fp == "":
                # A blank SUB pair is not a conflicting pair. Never use it
                # for fiscal inference or write labels back into the SEC face.
                expected = expected._replace(fy="", fp="")
            if face._replace(quarters=ORIGINAL, layout=None) != expected:
                continue
        wanted[a].setdefault(compact(item), []).append(row)
    changed = set()
    for acc, targets in wanted.items():
        table = index.get(acc, {})
        prior = json.loads(table[ORIGINAL].layout) if ORIGINAL in table else {}
        pending = [json.loads(s) for s in targets if s not in prior]
        if read and pending:
            try:
                results = read(str(cik).zfill(10), acc, pending)
            except requests.HTTPError as err:
                if err.response is None or err.response.status_code not in (404, 410):
                    raise
                results = []
            except (KeyError, ValueError, BadZipFile, ET.ParseError, UnicodeError, DecimalException):
                results = []
            if counts is not None:
                counts["filings_read"] += 1
            for item in pending:
                matches = [v for v in results if corroborates(v, item)]
                if len(matches) == 1:
                    prior[compact(item)] = matches[0]
                    changed.add(acc)
            if acc in changed:
                first = next(iter(targets.values()))[0]
                anchor = table.get(LEADS)
                if not anchor or (not anchor.fy and not anchor.fp):
                    anchor = instance.anchor(first)
                table[ORIGINAL] = anchor._replace(quarters=ORIGINAL, layout=compact(prior))
                index[acc] = table
        for key, candidates in targets.items():
            proof = prior.get(key)
            if not proof or not corroborates(proof, json.loads(key)):
                if counts is not None:
                    counts["unverified_leads"] += len(candidates)
                continue
            for row in candidates:
                note = instance.EVIDENCE.get(proof.get("basis"), CONFIRMED)
                if proof.get("basis") == instance.DURATION:
                    row["quality_flag"] = note
                row.update(status="observado", tag=proof["tag"], value=proof["value"], unit="USD",
                           taxonomy="us-gaap", reported_units="USD", context_ref=proof["context"],
                           original_proof=compact(proof), value_evidence=note)
    if wanted:
        reconcile_durations(rows, facts, filings, as_of, index, accepted_at, controls)
    return changed


def validate_original(row, index, facts=None):
    """Rejoin to both the main face and the exact XBRL context in the signed-off index."""
    table = (index or {}).get(row["accession"], {})
    proof = json.loads(row["original_proof"])
    if proof.get("basis"):
        return instance.validate(row, proof, table, facts)
    face, source = table.get(LEADS), table.get(ORIGINAL)
    if not face or not source or source != face._replace(quarters=ORIGINAL, layout=source.layout):
        return False
    item = candidate(row, face, json.loads(face.layout))
    return bool(corroborates(proof, item) and json.loads(source.layout).get(compact(item)) == proof
                and row["status"] == "observado" and row["value_evidence"] == CONFIRMED
                and (row["unit"], row["tag"], row["value"], row["context_ref"], row["taxonomy"]) ==
                ("USD", proof["tag"], proof["value"], proof["context"], "us-gaap"))


XML_INPUT = "Acumulado del XBRL original"


def xml_reference(item):
    return f"{XML_INPUT} {item['period']} · {item['accession']} · {item['tag']} · {item['context_ref']}."


def reconcile_durations(rows, facts, filings, as_of, index, accepted_at=None, controls=()):
    """Revisit empty quarters after proving a missing cumulative fact.

    The original calendar, reported observations and Company Facts stay immutable.
    Feed the proven inputs to the same amendment, sign, continuity and scale
    checks as any other pair of observations. Never use a derived input.
    """
    from annual_data import (CUMULATIVE, QUARTERS, REPORT_PERIOD, check_quarter_scales,
                             derive_quarter, fiscal_reports, period_start, select_value)

    affected = {(r["fiscal_year"], r["account"]) for r in rows
                if r.get("original_proof") and r["start"] and r["period"] in CUMULATIVE}
    if not affected:
        return
    entries = {(r["fiscal_year"], r["account"], r["period"]): r for r in rows
               if (r["fiscal_year"], r["account"]) in affected}
    calendar = None
    for (year, key, period), row in entries.items():
        if (period not in QUARTERS[1:] or row["value"] is not None or not row["start"]
                or row.get("reported_units") or row["status"] not in (
                    "cuenta_ausente", "periodo_incompatible", "sin_base_q4_compatible",
                    "sin_acumulados_compatibles", "acumulado_enmendado_sin_confirmar")):
            continue
        position = QUARTERS.index(period)
        upper, lower = (entries.get((year, key, CUMULATIVE[i])) for i in (position, position - 1))
        if (not upper or not lower or not (upper.get("original_proof") or lower.get("original_proof"))
                or any(s["status"] != "observado" or s["cik"] != row["cik"] or s["unit"] != "USD"
                       or s["taxonomy"] != "us-gaap" or s.get("quality_flag") for s in (upper, lower))
                or not upper["start"] or upper["start"] != lower["start"] or upper["tag"] != lower["tag"]
                or upper["accession"] != row["accession"] or upper["end"] != row["end"]
                or date.fromisoformat(lower["end"]) + timedelta(days=1) != date.fromisoformat(row["start"])
                or row.get("control_report_date") and row["control_report_date"] > lower["end"]):
            continue
        if calendar is None:
            calendar, _, _ = fiscal_reports(facts, filings, as_of, index, accepted_at=accepted_at, controls=controls)
        first = upper["start"]
        pair, evidence = [], []
        for s in (upper, lower):
            report = calendar.get((year, REPORT_PERIOD[s["period"]]))
            if (not report or report.accession != s["accession"] or report.end != s["end"]
                    or period_start(calendar, year, s["period"], report.end) != first):
                break
            if s.get("original_proof"):
                if (not validate_original(s, index, facts)
                        or select_value(report, key, first)["status"] not in ("cuenta_ausente", "periodo_incompatible")):
                    break
                item = (s["tag"], s["unit"], first, s["value"])
                local = [*report.entries.get(key, ()), item]
                report = replace(report, entries={**report.entries, key: local})
                evidence.append(xml_reference(s))
            pair.append(report)
        if len(pair) != 2 or select_value(pair[0], key, row["start"])["status"] != "periodo_incompatible":
            continue
        candidate_row = row.copy()
        derive_quarter(candidate_row, *pair, first, calendar=calendar, facts=facts, filings=filings)
        if (candidate_row["status"] not in ("calculado_q4", "calculado_acumulados")
                or candidate_row["tag"] != upper["tag"] or candidate_row.get("original_ytd_value") is not None
                or Decimal(candidate_row["cumulative_value"]) != Decimal(upper["value"])
                or Decimal(candidate_row["ytd_value"]) != Decimal(lower["value"])):
            continue
        check_quarter_scales([candidate_row], facts, filings, calendar, as_of)
        if candidate_row["value"] is not None:
            candidate_row["value_evidence"] = " ".join(filter(None, (candidate_row.get("value_evidence"), *evidence)))
            row.update(candidate_row)
