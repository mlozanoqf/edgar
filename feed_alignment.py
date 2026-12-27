"""Reconcile missing accessions between SEC bulk feeds during an online build.

An accession present on just one side can prompt a lookup. It cannot supply a
report date, an amount or a fiscal label on behalf of the other side.
"""
from collections import defaultdict
from dataclasses import dataclass, field
import re

import requests

from annual_data import FORMS
from annual_sources import COMPANYFACTS, SUBMISSIONS, history
from ifrs_data import IFRS_FORMS

STATEMENTS = FORMS | IFRS_FORMS


@dataclass
class Index:
    issuer: dict
    reports: list = field(default_factory=list)
    controls: list = field(default_factory=list)
    accepted: dict = field(default_factory=dict)
    structured: set = field(default_factory=set)
    documents: dict = field(default_factory=dict)

    @classmethod
    def read(cls, issuer, first, page):
        index = cls(issuer)
        if issuer:
            index.reports = history(issuer["filings"], first, page, STATEMENTS, controls=index.controls,
                                    accepted_at=index.accepted, structured=index.structured, documents=index.documents)
        return index


def disclosures(facts, known, start, cutoff):
    """Find whole missing filings. A partly populated filing is never patched."""
    seen, candidates = set(), defaultdict(set)
    for ns, concepts in (facts or {}).get("facts", {}).items():
        for concept in concepts.values():
            for unit, items in concept.get("units", {}).items():
                currency = ns in ("us-gaap", "ifrs-full") and re.fullmatch("[A-Z]{3}", unit)
                for item in items:
                    acc = item.get("accn")
                    if not acc:
                        continue
                    seen.add(acc)
                    if acc in known or not currency or item.get("form") not in STATEMENTS:
                        continue
                    end, filed = item.get("end"), item.get("filed")
                    if (end and filed and start <= end <= filed <= cutoff and item.get("val") is not None
                            and not item.get("segment") and not item.get("scenario")):
                        candidates[acc].add((acc, item["form"], end, filed))
    return seen, candidates


def confirmed_filing(report, candidates):
    acc, form, _, filed = report
    rows = candidates.get(acc, ())
    return report in rows and all((f, d) == (form, filed) for _, f, _, d in rows)


def additional_reports(before, after, candidates, start, cutoff):
    """Require the intact prior timeline, including amendments and control notices."""
    def active(rows):
        return {row for row in rows if start <= row[2] <= row[3] <= cutoff}

    old, new = active(before.reports), active(after.reports)
    added = new - old
    if not added or not old <= new or not added <= after.structured:
        return set()
    if not active(before.structured) <= after.structured:
        return set()
    if any(d <= filed <= cutoff and (d, filed, a) not in after.controls
           for d, filed, a in before.controls):
        return set()
    if any(a in before.accepted and before.accepted[a] != after.accepted.get(a) for a, *_ in old):
        return set()
    if any(not confirmed_filing(r, candidates) for r in added):
        return set()
    if len({r[0] for r in new}) != len(new):
        return set()
    return {r[0] for r in added}


def additional_facts(before, after, missing, start, cutoff):
    """Accept a complete API response only if all existing statement facts survive unchanged."""
    _, candidates = disclosures(after, set(), start, cutoff)
    added = {r[0] for r in missing if confirmed_filing(r, candidates)}
    if not added:
        return set()

    def retained(data):
        return {(ns, tag, unit): rows
                for ns, concepts in (data or {}).get("facts", {}).items()
                for tag, concept in concepts.items()
                for unit, items in concept.get("units", {}).items()
                if (rows := [r for r in items if r.get("accn") not in added and r.get("form") in STATEMENTS
                             and r.get("filed", "") <= cutoff])}

    return added if retained(before) == retained(after) else set()


def align(cik, index, facts, first, cutoff, load, audit):
    """Fetch only the missing side, never individual missing accounts.

    A failed lookup leaves the verified archive as it was. The manifest
    records which accessions triggered a check and which were corroborated.
    """
    code = f"{int(cik):010}"
    if facts is not None and str(facts.get("cik", "")).zfill(10) != code:
        return index, facts
    start = f"{min(first, 2009) - 2:04d}-01-01"
    known = {r[0] for r in index.reports}
    seen, candidates = disclosures(facts, known, start, cutoff)
    missing = {r for r in index.structured if r[0] not in seen and start <= r[2] <= r[3] <= cutoff}
    if not candidates and not missing:
        return index, facts

    def page(name):
        if not name.startswith(f"CIK{code}-submissions-"):
            raise ValueError("Página histórica de otro emisor.")
        return load(SUBMISSIONS + name)

    for service, wanted in (("submissions", set(candidates)), ("companyfacts", {r[0] for r in missing})):
        if not wanted:
            continue
        record = {"requested": sorted(wanted), "confirmed": []}
        audit.setdefault(code, {})[service] = record
        try:
            base = SUBMISSIONS if service == "submissions" else COMPANYFACTS
            response = load(f"{base}CIK{code}.json")
            if not isinstance(response, dict) or str(response.get("cik", "")).zfill(10) != code:
                raise ValueError("CIK incompatible.")
            if service == "submissions":
                latest = Index.read(response, first, page)
                confirmed = additional_reports(index, latest, candidates, start, cutoff)
                if confirmed:
                    index = latest
            else:
                confirmed = additional_facts(facts, response, missing, start, cutoff)
                if confirmed:
                    facts = response
            record["confirmed"] = sorted(confirmed)
        except requests.HTTPError as exc:
            record["error"] = f"HTTP {exc.response.status_code}" if exc.response is not None else "HTTPError"
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            record["error"] = type(exc).__name__
    return index, facts
