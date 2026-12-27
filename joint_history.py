"""Identify older SEC registrants by an actual joint filing, never by name.

A joint report is evidence of two filers, not proof of corporate succession.
Amounts from a second CIK may only be inspected in a separate query.
"""
from collections import defaultdict
import json
import re

import pyarrow as pa
import pyarrow.parquet as pq

from annual_data import ACCOUNTS, PERIODS, filing_url
from annual_sources import history, live_rows

JOINT_FILE = "cofilers/annual.parquet"
REGULAR = {"10-K", "10-Q"}


def joint_filings(active, older):
    """Match complete SEC filing identities shared by two different CIKs."""
    by_filing = defaultdict(set)
    for code, reports in active.items():
        first = min((end for _, _, end, _ in reports), default=None)
        for key in reports:
            by_filing[key].add((code, first))
    for other, filings in older:
        if other in active or not filings:
            continue
        first_other = min(end for _, _, end, _ in filings)
        shared = {}
        for key in sorted(filings, key=lambda row: (row[2], row[3], row[0])):
            for code, first in by_filing.get(key, ()):
                if first_other < first and code not in shared:
                    shared[code] = (first, key)
        if shared:
            yield other, shared


def submission(submissions, code):
    key = f"CIK{code}.json"
    if key not in submissions.NameToInfo:
        return {}
    doc = json.loads(submissions.read(key))
    if int(doc["cik"]) != int(code):
        raise ValueError("El CIK del informe conjunto difiere del índice de la SEC.")
    return doc


def joint_candidates(facts, submissions, ciks, years, as_of):
    """Find older registrants before checking the scope of their own earlier reports."""
    active = {str(code).zfill(10) for code in ciks}

    def reports(code):
        sub = submission(submissions, code)
        if not sub:
            return []
        found = history(sub["filings"], min(years), lambda file: json.loads(submissions.read(file)), REGULAR)
        return [(a, form, end, day) for a, form, end, day in found
                if end <= day <= as_of and re.fullmatch(r"\d{10}-\d{2}-\d{6}", a)]

    listed = {code: reports(code) for code in sorted(active)}
    others = sorted(n[3:13] for n in facts.NameToInfo if re.fullmatch(r"CIK\d{10}\.json", n)
                    and n[3:13] not in active and n in submissions.NameToInfo)
    candidates = ((code, reports(code)) for code in others)
    yield from joint_filings(listed, candidates)


def build_joint_history(stage, facts, submissions, ciks, years, as_of, index, schema, *, registry=None):
    """Use the very same raw archives, source checks, fiscal rules and cutoff."""
    target = stage / JOINT_FILE
    target.parent.mkdir(exist_ok=True)
    links = defaultdict(list)
    count = amounts = 0

    def load(url, _contact):
        archive = facts if "/companyfacts/" in url else submissions
        return json.loads(archive.read(url.rsplit("/", 1)[-1]), parse_float=str)

    with pq.ParquetWriter(target, schema, compression="zstd") as writer:
        for code, matches in joint_candidates(facts, submissions, ciks, years, as_of):
            rows = live_rows(code, years, ACCOUNTS, as_of, None, load=load, periods=PERIODS,
                             statement_index=index, registrants=(registry or {}).get(code))
            if any(r["status"] in ("respuesta_sec_invalida", "cik_incompatible", "cik_no_verificable")
                   for r in rows):
                raise ValueError(f"No se pudo validar el historial del declarante {code}.")
            values = [r for r in rows if r["value"] is not None]
            if not values:
                continue
            sub = submission(submissions, code)
            used = False
            for listed_code, (first, (acc, form, day, filed)) in sorted(matches.items()):
                earlier = sorted({(r["fiscal_year"], r["period"]) for r in values
                                  if r["period"] not in ("H1", "9M") and r["end"] < first})
                if not earlier:
                    continue
                used = True
                links[listed_code].append({
                    "cik": code, "company": sub["name"], "sic": sub.get("sic") or None,
                    "sicDescription": sub.get("sicDescription"), "first_sec_filing": values[0]["first_sec_filing"],
                    "joint_accession": acc, "joint_form": form, "joint_report_date": day,
                    "joint_filed": filed, "joint_filing_url": filing_url(code, acc),
                    "joint_cik": listed_code, "earlier": earlier,
                })
            if used:
                count += 1
                amounts += len(values)
                writer.write_table(pa.Table.from_pylist(rows, schema=schema))
    return {"issuers": count, "amounts": amounts, "links": dict(links)} if count else None


def related_issuers(info, code, years, periods):
    """Suggest a separate CIK only if it adds earlier data to this exact selection."""
    options = info.get("cofilers") or {}
    return [item for item in options.get("links", {}).get(code, ())
            if any(y in years and p in periods for y, p in item["earlier"])]
