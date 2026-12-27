"""Rebuild only misdirected or absent data in filings with multiple registrants."""
from collections import Counter, defaultdict
from datetime import date, timedelta
from decimal import Decimal, localcontext
import json
import re

from registrant_facts import compact
from registrant_index import instance_url, validate_record
from source_facts import document_inputs

# Exact identity of the input reported to Submissions.
DETAILS = ("accession", "filers", "form", "end", "filed", "document")
REFERENCES = ("accession", "ytd_accession", "original_ytd_accession", "confirmation_accession",
              "confirmation_ytd_accession", "comparative_accession", "posterior_accession")


def applicable(cik, reports, filings, cutoff):
    code = str(cik).zfill(10)
    known = {(a, form, e, filed) for a, form, e, filed in filings if e <= filed <= cutoff}
    entries = {}
    for acc, raw in reports.items():
        record = json.loads(raw)
        if record["filed"] > cutoff:
            continue
        validate_record(record, {k: record[k] for k in DETAILS})
        if acc != record["accession"] or code not in record["filers"]:
            raise ValueError(f"El documento conjunto {acc} no identifica al CIK {code}.")
        if (acc, record["form"], record["end"], record["filed"]) in known:
            entries[acc] = record
        elif any(r[0] == acc for r in known):
            raise ValueError(f"La identidad de la presentación {acc} cambió para el CIK {code}.")
    # An issuer may have a second filing or amendment at either of the
    # proposed closes. Never override the calendar in that case.
    occupied = Counter((form[:4], e) for _, form, e, _ in known)
    for r in entries.values():
        if "verified_end" in r:
            occupied[r["form"], r["verified_end"]] += 1
    # Keep the instance for independent checks of comparative amounts
    # even when its proposed calendar placement is blocked.
    for r in entries.values():
        if "verified_end" in r and not (
                occupied[r["form"], r["end"]] == occupied[r["form"], r["verified_end"]] == 1):
            r["keep_calendar"] = True
    return entries


def protect_periods(facts, filings, records, as_of):
    """A different closing date must respect the issuer's other fiscal periods."""
    from annual_data import FLOW_TAGS
    from period_evidence import allowed_lengths
    proposed = {a: r for a, r in records.items() if "verified_end" in r}
    if not proposed:
        return
    positions = {"Q1": 1, "Q2": 2, "Q3": 3, "FY": 4}
    labels = defaultdict(set)
    for a, r in proposed.items():
        h = r["identity"]
        labels[a].add((int(h["DocumentFiscalYearFocus"]), positions[h["DocumentFiscalPeriodFocus"]]))
    reports = {a: (form, proposed.get(a, {}).get("verified_end", end), day)
               for a, form, end, day in filings if form in ("10-K", "10-Q") and day <= as_of}
    starts = defaultdict(set)
    for tag, concept in facts.get("facts", {}).get("us-gaap", {}).items():
        if tag != "Assets" and tag not in FLOW_TAGS:
            continue
        for f in concept.get("units", {}).get("USD", ()):
            a, fp, year = f.get("accn"), f.get("fp"), str(f.get("fy"))
            if (a not in reports or f.get("val") is None or f.get("segment") or f.get("scenario")
                    or (f.get("form"), f.get("end"), f.get("filed")) != reports[a]
                    or fp not in positions or not re.fullmatch("[0-9]{4}", year)):
                continue
            labels[a].add((int(year), positions[fp]))
            if f.get("start") and fp in ("Q1", "Q2", "Q3"):
                days = (date.fromisoformat(f["end"]) - date.fromisoformat(f["start"])).days + 1
                if days in allowed_lengths(fp):
                    starts[a].add(f["start"])
    for a, r in proposed.items():
        if len(labels[a]) != 1:
            r["keep_calendar"] = True
            continue
        key, = labels[a]
        end = r["verified_end"]
        following = (date.fromisoformat(end) + timedelta(days=1)).isoformat()
        next_key = (key[0] + 1, 1) if key[1] == 4 else (key[0], key[1] + 1)
        for other, keys in labels.items():
            if other == a or len(keys) != 1:
                continue
            k, = keys
            close = reports[other][1]
            if (k == key or (close < end) != (k < key) or close == end
                    or (k == next_key and starts[other] and starts[other] != {following})):
                r["keep_calendar"] = True
                break


def selected_end(r, end):
    return end if r.get("keep_calendar") else r.get("verified_end", end)


def material(facts, records):
    """Detect actual statements, not just a cover with DEI facts."""
    from instance_inventory import missing_financials
    closes = {a: selected_end(r, r["end"]) for a, r in records.items()}
    return closes.keys() - missing_financials(facts, closes)


def eligible_filings(filings, records, code):
    """A duplicate DEI-only cover is not a second set of financial statements.

    Both original documents must agree on the fiscal identity. Do not break
    ties between statements, discard amendments or prefer a name or ticker.
    """
    if not records:
        return filings
    groups = defaultdict(list)
    for a, r in records.items():
        if r["confirmed"] and r["form"] in ("10-K", "10-Q"):
            groups[r["form"], r["end"], r["identity"]["DocumentFiscalYearFocus"],
                   r["identity"]["DocumentFiscalPeriodFocus"]].append(a)
    excluded = set()
    for group in groups.values():
        covers = {a for a in group if records[a]["dei_only"]}
        others = set(group) - covers
        if not covers or len(others) != 1:
            continue
        main, = others
        role = records[main]["roles"].get(code)
        if role:
            tags = {tag for tax, tag, unit, start, end, *_ in role["facts"]
                    if (tax, unit, start, end) == ("us-gaap", "USD", None, records[main]["end"])}
            if {"Assets", "LiabilitiesAndStockholdersEquity"} <= tags:
                excluded.update(covers)
    return [(a, form, selected_end(records.get(a, {}), end), filed)
            for a, form, end, filed in filings if a not in excluded]


def consistent_precision(items):
    """Select an actual XML value only if the others are strict roundings of it."""
    if len({value for value, _, _ in items}) < 2 or len({ref for _, ref, _ in items}) != 1:
        return None
    if any(not re.fullmatch(r"-?\d{1,2}", places or "") for _, _, places in items):
        return None
    # No ties, mixed signs around zero, undisclosed precision or overlapping
    # intervals without a reproducible rounded amount. Never change scale.
    levels = {}
    with localcontext() as ctx:
        ctx.prec = 110
        for value, _, places in items:
            digits = int(places)
            if (abs(digits) > 24 or len(value.as_tuple().digits) > 62 or abs(value.adjusted()) > 62
                    or value != value.quantize(Decimal(1).scaleb(-digits))
                    or levels.setdefault(digits, value) != value):
                return None
        amount = levels[max(levels)]
        if any(amount * n < 0 or abs(amount - n) * 2 >= Decimal(1).scaleb(-d) for d, n in levels.items()):
            return None
        return amount


def canonical_facts(role):
    grouped = defaultdict(list)
    for raw in role["facts"]:
        grouped[tuple(raw[:5])].append(raw)
    for rows in grouped.values():
        amount = None
        if len(rows) > 1:
            amount = consistent_precision([(Decimal(r[5]), r[6], r[7]) for r in rows])
        for row in rows:
            if amount is None or Decimal(row[5]) == amount:
                yield row


def resolve(cik, original, filings, as_of, reports):
    """Never copy an unsegmented amount to a subsidiary, even when the API does.

    If a different CIK owns the default context, remove the entire filing from
    the API response, including its comparatives. Only facts for the legal
    member identified by that CIK can enter this series. Leave the input
    untouched so neither Streamlit's cache nor other queries can be affected.
    """
    if not reports:
        return original, {}
    code = str(cik).zfill(10)
    if original and original.get("cik") and str(original["cik"]).zfill(10) != code:
        raise ValueError("El CIK del registro conjunto difiere de la respuesta de Company Facts.")
    records = applicable(code, reports, filings, as_of)
    if not records:
        return original, {}
    # Never borrow the identifier of an XML document for unidentified
    # Company Facts data. Discard the entire response in that situation.
    base = original if original and original.get("cik") else {"cik": int(cik), "facts": {}}
    protect_periods(base, filings, records, as_of)
    available = material(base, records)
    if any(records[a]["dei_only"] for a in available):
        raise ValueError("Company Facts identifica importes en una instancia que solo contiene la portada.")
    rewrite = set()
    for acc, item in records.items():
        if code != item["primary"] or (acc not in available and item["confirmed"] and not item.get("keep_calendar")):
            rewrite.add(acc)
    if not rewrite:
        return original, records
    output = {}
    for tax, concepts in base["facts"].items():
        target = output.setdefault(tax, {})
        for tag, info in concepts.items():
            units = {u: [v for v in rows if v.get("accn") not in rewrite]
                     for u, rows in info.get("units", {}).items()}
            if any(units.values()):
                target[tag] = dict(info, units={u: values for u, values in units.items() if values})
    for a in sorted(rewrite):
        entry = records[a]
        role = entry["roles"].get(code)
        if not role or not entry["confirmed"]:
            continue
        header = entry["identity"]
        for tax, tag, unit, b, e, val, context, _ in canonical_facts(role):
            item = dict(accn=a, form=entry["form"], filed=entry["filed"], fy=int(header["DocumentFiscalYearFocus"]),
                        fp=header["DocumentFiscalPeriodFocus"], end=e, val=val, registrant_context=context)
            if b is not None:
                item["start"] = b
            fact = output.setdefault(tax, {}).setdefault(tag, {"units": {}})
            fact["units"].setdefault(unit, []).append(item)
    return dict(base, facts=output), records


def index_for(index, records, code, filings):
    """The primary statement layout cannot validate lines of a different member."""
    if not records or not index:
        return index
    return {a: lines for a, *_ in filings if (lines := index.get(a))
            if a not in records or (records[a]["primary"] == code
                                    and all(line.cik == code for line in lines.values()))}


def lookup(records, code):
    inputs = defaultdict(lambda: defaultdict(list))
    for a, entry in records.items():
        role = entry["roles"].get(code)
        if role:
            for tax, tag, unit, b, e, val, context, places in role["facts"]:
                inputs[a][tax, tag, unit, b, e].append((Decimal(val), context, places))
    return inputs


def contexts_for(record, code, items, values):
    role = record["roles"].get(code)
    if not role:
        raise ValueError(f"El declarante {code} no tiene un contexto propio en {record['accession']}.")
    refs, precision = set(), set()
    for r in items:
        key = (r["taxonomy"], r["tag"], r["unit"], r["start"], r["end"])
        amount = Decimal(r["value"])
        source = values.get(key, ())
        found = {(ctx, places) for n, ctx, places in source if n == amount}
        if not found or r.get("stock_class"):
            raise ValueError(f"Valor sin contexto de entidad en {code} {record['accession']} {key} {amount}.")
        refs.update(ctx for ctx, _ in found)
        if len(source) > 1 and consistent_precision(source) == amount:
            precision.update((key[1], ref, str(n), places) for n, ref, places in source)
    if not refs:
        raise ValueError("Comprobación de entidad sin importes.")
    result = dict(cik=code, primary=record["primary"], member=role["member"], identity=role["context"],
                  name=role["name"], contexts=sorted(refs), sha256=record["sha256"], xml=instance_url(record))
    if record.get("unaudited"):
        result["unaudited"] = sorted((refs | {role["context"]}).intersection(record["unaudited"]))
    if "verified_end" in record:
        result.update(submissions_end=record["end"], verified_end=record["verified_end"])
    if record["file"].endswith("-xbrl.zip"):
        result["inline_document"] = record["document"]
    if precision:
        result["reported_precision"] = sorted(precision)
    return result


def provenance(row, records, index):
    if row["value"] is None and row.get("posterior_value") is None:
        return None
    if not any(row.get(key) in records for key in REFERENCES) and not row.get("quarter_sale"):
        return None
    requests = defaultdict(list)
    if row["value"] is not None:
        for (a, _), items in document_inputs([row]).items():
            if a in records:
                requests[a].extend(items)
    for prefix in ("posterior", "comparative"):
        a = row.get(prefix + "_accession")
        if a in records and row.get(prefix + "_value") is not None:
            is_liability = row["account"] in ("Liabilities", "liabilities")
            tag = row.get(prefix + "_tag") or row.get("tag") or ("Liabilities" if is_liability else None)
            requests[a].append(dict(taxonomy=row.get("taxonomy") or "us-gaap", tag=tag,
                                    unit=row.get("unit") or row.get("posterior_unit"),
                                    start=row["start"], end=row["end"], value=row[prefix + "_value"]))
    if not requests:
        return None
    proof = {a: contexts_for(records[a], row["cik"], items, index[a]) for a, items in requests.items()}
    acc = row["accession"]
    if (acc in proof and row["status"] == "observado" and row["start"]
            and row["unit"] == "USD" and row["taxonomy"] == "us-gaap"):
        key = tuple(row[k] for k in ("taxonomy", "tag", "unit", "start", "end"))
        source = index[acc].get(key, ())
        amount = Decimal(row["value"])
        same = {(context, places) for n, context, places in source if n == amount}
        if len(same) == 1 and (all(n == amount for n, *_ in source) or consistent_precision(source) == amount):
            context, digits = same.pop()
            if re.fullmatch(r"INF|0|-(?:[1-9]|1[0-2])", digits or ""):
                proof[acc]["precision"] = dict(context=context, decimals=digits, tag=row["tag"], unit=row["unit"],
                                               start=row["start"], end=row["end"], amount=row["value"],
                                               form=row["form"], filed=row["filed"])
    return compact(proof)


def annotate(code, rows, records, *, recheck=False):
    """Revalidate all inputs of each published observation, including earlier filings."""
    count = Counter()
    if not records:
        return count
    inputs = lookup(records, code)
    for row in rows:
        data = provenance(row, records, inputs)
        for prefix in ("", "ytd_"):
            acc = row.get(prefix + "accession")
            doc = records.get(acc, {})
            if ("verified_end" not in doc or row.get(prefix + "end") is None
                    or (row[prefix + "end"] == doc["end"] and row.get("value") is None)):
                continue
            key = prefix + "submissions_end"
            note = (f"Cierre XBRL {doc['verified_end']} en {acc}. El índice SEC indica {doc['end']}. "
                    "Confirmado por portada, balance y resultados.")
            if row[prefix + "end"] != doc["verified_end"] or row.get(key) not in (None, doc["end"]):
                raise ValueError(f"Fechas incompatibles con el XBRL de {acc}.")
            if recheck:
                if row[key] != doc["end"] or note not in (row.get("period_evidence") or ""):
                    raise ValueError(f"Falta la fecha original del índice SEC en {acc}.")
            else:
                row[key] = doc["end"]
                row["period_evidence"] = " ".join(filter(None, [row.get("period_evidence"), note]))
            if row.get("value") is not None:
                count["verified_xml_dates"] += 1
        if recheck and data != row.get("entity_evidence"):
            raise ValueError(f"La verificación de la entidad cambió para {code} {row['accession']}.")
        row["entity_evidence"] = data
        if not data:
            continue
        count["scoped_rows"] += 1
        if row["value"] is not None and row["accession"] in records:
            count["scoped_values"] += 1
            if records[row["accession"]]["primary"] != code:
                count["member_values"] += 1
    return count
