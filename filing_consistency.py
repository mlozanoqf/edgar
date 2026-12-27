"""Check disputed SEC observations using the issuer's own consolidated XBRL.

The Notes tables only determine which contexts to inspect. These checks
neither generate new amounts nor move a fiscal boundary.
"""
from collections import defaultdict
from decimal import Decimal
import json
import re

import duckdb

from source_facts import document_inputs
from statement_evidence import rounded_end


def fiscal_closes(path):
    """Find a unique end supported by distinct income tags in the same filing."""
    result = defaultdict(dict)
    with duckdb.connect(config={"threads": 1, "memory_limit": "550MB"}) as db:
        db.execute("SET enable_progress_bar=false")
        q = db.execute("""
            SELECT cik, accession, form, filed, min("end")
            FROM read_parquet(?) GROUP BY cik, accession, form, filed
            HAVING min("end") = max("end") AND count(DISTINCT tag) >= 2
        """, [str(path)])
        while block := q.fetchmany(2048):
            for cik, acc, form, filed, end in block:
                result[cik][acc, form, filed] = end
    return result


def inputs(row):
    """Never compare a subsidiary's member to a dimensionless NUM observation."""
    evidence = json.loads(row.get("entity_evidence") or "{}")
    for (acc, currency), facts in document_inputs([row]).items():
        if currency != "USD" or evidence.get(acc, {}).get("member"):
            continue
        for fact in facts:
            if fact["taxonomy"] == "us-gaap" and not fact.get("stock_class"):
                yield acc, fact["tag"], fact["start"], fact["end"], Decimal(fact["value"])


def candidate(key, disputes):
    acc, tag, start, end, value = key
    item = disputes.get(acc, {}).get((tag, start, end))
    return item[1] if item and value in item[0] else None


def requests_for(cik, rows, disputes, closes):
    """Check both stock dates. A matching amount alone cannot choose one."""
    requests = defaultdict(dict)
    for row in rows:
        if row["value"] is None or row["unit"] != "USD" or row["taxonomy"] != "us-gaap" or row["cik"] != cik:
            continue
        end = row["end"]
        other = None
        if not row["start"]:
            other = closes.get((row["accession"], row["form"], row["filed"]))
            if not other or end == other or rounded_end(end) != rounded_end(other):
                other = None
        if not other and not disputes:
            continue
        for key in inputs(row):
            acc, tag, start, closed, amount = key
            alternate = other if not start and closed == end and acc == row["accession"] else None
            if alternate or candidate(key, disputes):
                for day in ((closed, alternate) if alternate else (closed,)):
                    target = dict(cik=cik, accession=acc, taxonomy="us-gaap", tag=tag, unit="USD",
                                  start=start, end=day, amount=str(amount))
                    requests[acc][tag, start, day, amount] = (target, closed)
    return requests


def original_checks(cik, rows, disputes, closes, reader):
    """Retain only unambiguous, exact values returned by read_original."""
    if not reader:
        return None
    evidence = []
    for acc, requests in requests_for(cik, rows, disputes, closes).items():
        targets = [item for item, _ in requests.values()]
        for hit in reader(cik, acc, targets):
            key = hit["tag"], hit["start"], hit["end"], Decimal(hit["value"])
            if key not in requests or any(hit[k] != v for k, v in requests[key][0].items()):
                raise ValueError("El comprobante XML identifica otra observación.")
            evidence.append(dict(hit, requested_end=requests[key][1]))
    if not evidence:
        return None
    encoded = json.dumps(evidence, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    accepted(cik, encoded)
    return encoded


def accepted(cik, encoded):
    """Index an issuer's verified snapshot evidence. Prefer exact reported dates."""
    result = {}
    for item in json.loads(encoded) if encoded else ():
        original, disclosed = item["requested_end"], item["end"]
        if (item["cik"] != cik or item["taxonomy"] != "us-gaap" or item["unit"] != "USD"
                or not item["context"] or not re.fullmatch(r"\d{10}-\d{2}-\d{6}", item["accession"])
                or not re.fullmatch(r"[0-9a-f]{64}", item["sha256"])
                or not item["files"] or not all(re.fullmatch(r"[0-9a-f]{64}", digest)
                                               for digest in item["files"].values())
                or Decimal(item["value"]) != Decimal(item["amount"])
                or (original != disclosed and (item["start"] or rounded_end(original) != rounded_end(disclosed)))):
            raise ValueError("Evidencia de observación incompatible con el emisor o el periodo.")
        key = item["accession"], item["tag"], item["start"], original, Decimal(item["amount"])
        if key not in result or original == disclosed:
            result[key] = item
    return result
