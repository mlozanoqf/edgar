"""Confirm an inconsistent balance sheet label without assigning a fiscal period.

SUB supplies a layout. It cannot overrule the issuer's XBRL cover or provide
an amount. Run the usual liability calculation both before and after checking
its inputs, preserving the unmodified SUB fiscal year and period in the index.
"""
from collections import defaultdict
from decimal import Decimal, DecimalException
import json
import re
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

import requests

from annual_data import REPORT_PERIOD, Report, face_liabilities
from balance_evidence import CAPITALIZATION, CAPITAL_TAGS, CURRENT, SEPARATE_EQUITY, SOURCE_TAGS, TOTAL, supported_layout
from face_review import compact
from instance_evidence import LIABILITY_FOCUS, arithmetic
from statement_evidence import quarter_id, rounded_end

GUARDS = CAPITAL_TAGS | SEPARATE_EQUITY | {"MinorityInterest", "Liabilities"}
EXPLANATION = "Periodo del balance confirmado con la portada XBRL y todos los importes del desglose."


def inputs(line, end, values):
    """Require the ordinary extractor to reconcile a single predeclared section."""
    plan = json.loads(line.layout)
    plan.pop("filing_focus", None)
    if ("stock_classes" in plan or "Liabilities" in values or not plan["rows"].keys() <= values.keys()
            or not values.keys() <= SOURCE_TAGS):
        return None
    entries = {k: {Decimal(v)} for k, v in values.items()}
    report = Report(line.accession, line.form, end, line.filed, {}, face_values=entries,
                    balance_line=line._replace(layout=compact(plan)))
    result = dict(value=None, status="cuenta_ausente")
    face_liabilities(result, report)
    return result if result["value"] is not None else None


def request(row, line, facts):
    if (not line or not line.layout or '"filing_focus"' in line.layout
            or line.tag != CURRENT or line.quarters != "0" or row["submissions_end"]
            or line.form not in ("10-K", "10-Q") or not row["end"] or row["end"] > row["filed"]
            or row["start"] is not None or not row["reported_fy"] or not row["reported_fp"]
            or (row["reported_fy"], row["reported_fp"]) != (str(row["fiscal_year"]), REPORT_PERIOD[row["period"]])
            or line.focus == (row["reported_fy"], row["reported_fp"])
            or (line.cik, line.accession, line.form, line.filed, line.period, line.archive) !=
               (row["cik"], row["accession"], row["form"], row["filed"], rounded_end(row["end"]), quarter_id(row["filed"]))
            or str(facts.get("cik", "")).zfill(10) != line.cik):
        return None
    plan = json.loads(line.layout)
    if "stock_classes" in plan:
        return None
    approved = set(plan["rows"]) | GUARDS
    concepts = facts.get("facts", {}).get("us-gaap", {})
    values = {}
    for tag in sorted(approved):
        for unit, series in concepts.get(tag, {}).get("units", {}).items():
            for f in series:
                if (f.get("accn") != line.accession or f.get("end") != row["end"] or f.get("start")
                        or f.get("segment") or f.get("scenario")):
                    continue
                if (unit != "USD" or tag in values or tag == "Liabilities" or f.get("val") is None
                        or (f.get("form"), f.get("filed"), str(f.get("fy")), f.get("fp")) !=
                           (line.form, line.filed, row["reported_fy"], row["reported_fp"])):
                    return None
                values[tag] = str(f["val"])
    if not inputs(line, row["end"], values):
        return None
    return dict(cik=line.cik, accession=line.accession, form=line.form, filed=line.filed,
                start=None, end=row["end"], fy=row["reported_fy"], fp=row["reported_fp"],
                fsds=[line.fy, line.fp], tag=CURRENT, taxonomy="us-gaap", unit="USD",
                basis=LIABILITY_FOCUS, api_values=values)


def supported(line, row, entries=None):
    """Recheck the complete balance against the unchanged period and exported amount."""
    proof = json.loads(line.layout)["filing_focus"]
    end = row["end"]
    if (proof["basis"] != LIABILITY_FOCUS or proof["fsds"] != [line.fy, line.fp]
            or line.focus == (line.fy, line.fp) or line.quarters != "0" or line.tag != CURRENT
            or line.focus != (str(row["fiscal_year"]), REPORT_PERIOD[row["period"]])
            or line.focus != (row["reported_fy"], row["reported_fp"]) or row.get("submissions_end")
            or proof["fp"] not in ("FY", "Q1", "Q2", "Q3")
            or line.form != ("10-K" if proof["fp"] == "FY" else "10-Q")
            or (proof["tag"], proof["unit"], proof["taxonomy"]) != (CURRENT, "USD", "us-gaap")
            or (proof["start"], proof["end"]) != (None, end) or end > line.filed
            or line.period != rounded_end(end) or line.archive != quarter_id(line.filed)
            or any(proof[k] != getattr(line, k) or row[k] != proof[k] for k in ("cik", "accession", "form", "filed"))
            or not proof["files"] or not re.fullmatch("[0-9a-f]{64}", proof["sha256"])
            or any(not re.fullmatch("[0-9a-f]{64}", h) for h in proof["files"].values())
            or not proof["context"] or not arithmetic(proof)):
        return False
    values = proof["api_values"]
    if entries is not None and (GUARDS.intersection(entries) != GUARDS.intersection(values)
                                or any(entries.get(k) != {Decimal(v)} for k, v in values.items())):
        return False
    if (row["account"] != "liabilities" or row["status"] != "calculado_balance" or row["unit"] != "USD"
            or row["taxonomy"] != "us-gaap" or row["start"] is not None or row["balance_layout"] != line.layout
            or row["value"] is None or not row["balance_inputs"] or "Liabilities" in values):
        return False
    plan = json.loads(line.layout)
    parts = json.loads(row["balance_inputs"])
    equity = row["balance_check_equity"]
    separate = row["balance_check_redeemable"]
    controls = row.get("balance_corroboration")
    if ("stock_classes" in plan or not supported_layout(plan, parts, row["balance_check_tag"], equity, separate, controls)
            or any(Decimal(v) < 0 for v in parts.values()) or Decimal(separate or 0) < 0
            or sum(map(Decimal, parts.values())) != Decimal(row["value"])
            or Decimal(row["value"]) + Decimal(equity) + Decimal(separate or 0) != Decimal(row["balance_check_assets"])):
        return False
    expected = {**parts, **json.loads(controls or "{}"), "Assets": row["balance_check_assets"],
                TOTAL: row["balance_check_assets"], row["balance_check_tag"]: equity}
    if plan["capital"]:
        expected[CAPITALIZATION] = row["balance_capitalization"]
    if plan["redeemable"]:
        expected[plan["redeemable"]] = separate
    return (set(plan["rows"]) <= expected.keys() <= values.keys() and set(values) - expected.keys() <= GUARDS
            and all(Decimal(values[k]) == Decimal(v) for k, v in expected.items()))


def reconcile(rows, facts, filings, index, reader, replay, counts, excluded=()):
    if not index or not reader:
        return rows, set()
    eligible = defaultdict(list)
    for r in rows:
        if r["account"] == "liabilities" and r["accession"] in index and r["accession"] not in excluded:
            eligible[r["accession"]].append(r)
    updated = {}
    for acc, group in eligible.items():
        line = index[acc].get("0")
        if not line or any(r["status"] != "cuenta_ausente" or r["value"] is not None for r in group):
            continue
        item = request(group[0], line, facts)
        if not item:
            continue
        counts["balance_filings_read"] += 1
        try:
            hits = [p for p in reader(line.cik, acc, [item]) if all(p.get(k) == v for k, v in item.items())]
        except requests.HTTPError as err:
            if err.response is None or err.response.status_code not in (404, 410):
                raise
            continue
        except (KeyError, ValueError, BadZipFile, ParseError, UnicodeError, DecimalException):
            continue
        if len(hits) == 1:
            layout = {**json.loads(line.layout), "filing_focus": hits[0]}
            updated[acc] = {**index[acc], "0": line._replace(layout=compact(layout))}
    if not updated:
        return rows, set()
    current = {a: updated.get(a, index[a]) for a, *_ in filings if a in index}
    checked = replay(current)
    gained = set()
    for old, new in zip(rows, checked, strict=True):
        if old == new:
            continue
        acc = old["accession"]
        if (acc not in updated or old["account"] != "liabilities" or old["value"] is not None
                or any(old[k] != new[k] for k in ("cik", "account", "period", "fiscal_year", "start", "end",
                                                   "form", "filed", "accession", "reported_fy", "reported_fp"))
                or not supported(updated[acc]["0"], new)):
            counts["balance_replay_conflict"] += 1
            return rows, set()
        gained.add(acc)
    for acc in gained:
        index[acc] = updated[acc]
    counts["balance_focus_filings"] += len(gained)
    return checked, gained
