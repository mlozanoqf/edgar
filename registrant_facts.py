"""Bind each XBRL fact in a shared filing to exactly one SEC registrant.

A company directory, accession prefix, ticker, display name or numerical
coincidence cannot identify the issuer of a fact. Use the entity identifier
and the document's explicit DEI legal-entity mapping. Any other dimension,
conflicting ownership or ambiguity rules out use of that context.
"""
from collections import defaultdict
from datetime import date
from decimal import Decimal, InvalidOperation
import hashlib
import json
import re

from filing_document import INSTANCE, parsed_xml, taxonomy_name

NS = "{http://www.xbrl.org/2003/instance}"
DIM = "{http://xbrl.org/2006/xbrldi}"
ISO = "http://www.xbrl.org/2003/iso4217"
NIL = "{http://www.w3.org/2001/XMLSchema-instance}nil"
DEI = re.compile(r"https?://(?:xbrl\.us|xbrl\.sec\.gov|fasb\.org)/dei/\d{4}(?:-\d\d-\d\d|q[1-4])?")
CIK = re.compile(r"\d{10}")
FISCAL = ("DocumentType", "DocumentPeriodEndDate", "DocumentFiscalYearFocus",
          "DocumentFiscalPeriodFocus", "AmendmentFlag")
NAME = "EntityRegistrantName"
CODE = "EntityCentralIndexKey"
POLICY = 2


def compact(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def currency(unit, bindings):
    if len(unit) != 1 or unit[0].tag != NS + "measure":
        return None
    prefix, _, measure = (unit[0].text or "").strip().partition(":")
    if bindings.get(prefix) == {ISO} and re.fullmatch("[A-Z]{3}", measure):
        return measure
    return None


def period(node):
    start = (node.findtext(NS + "startDate") or "").strip() or None
    end = (node.findtext(NS + "endDate") or "").strip()
    instant = (node.findtext(NS + "instant") or "").strip()
    if not ((start and end and not instant and len(node) == 2)
            or (instant and not start and not end and len(node) == 1)):
        return None
    end = end or instant
    try:
        if date.fromisoformat(end).isoformat() != end:
            return None
        if start and (date.fromisoformat(start).isoformat() != start or start > end):
            return None
    except ValueError:
        return None
    return start, end


def scope(context, bindings):
    # The one permitted dimension is the official legal-entity axis.
    # Every other segment, nested axis, scenario or typed member is excluded.
    entity = context.find(NS + "entity")
    dates = context.find(NS + "period")
    if entity is None or dates is None or len(context) != 2 or not (span := period(dates)):
        return None
    identifier = entity.find(NS + "identifier")
    if (identifier is None or not CIK.fullmatch(code := (identifier.text or "").strip())
            or identifier.get("scheme", "").rstrip("/") not in ("http://www.sec.gov/CIK", "https://www.sec.gov/CIK")):
        return None
    if len(entity) == 1:
        return (code, ""), span
    segment = entity.find(NS + "segment")
    if len(entity) != 2 or segment is None or len(segment) != 1:
        return None
    member = segment[0]
    if member.tag != DIM + "explicitMember" or len(member):
        return None
    prefix, _, axis = member.get("dimension", "").partition(":")
    member_prefix, _, local = (member.text or "").strip().partition(":")
    definitions = bindings.get(prefix, set())
    namespaces = bindings.get(member_prefix, set())
    if (axis != "LegalEntityAxis" or len(definitions) != 1 or not DEI.fullmatch(next(iter(definitions)))
            or not member_prefix or not local or len(namespaces) != 1):
        return None
    return (code, "{" + next(iter(namespaces)) + "}" + local), span


def declarations(root, contexts):
    declarations = defaultdict(lambda: defaultdict(set))
    for item in root:
        uri, _, tag = item.tag.lstrip("{").partition("}")
        if tag not in (*FISCAL, CODE, NAME) or not DEI.fullmatch(uri):
            continue
        ref = item.get("contextRef")
        if ref not in contexts:
            continue
        key, span = contexts[ref]
        value = (item.text or "").strip()
        if item.get(NIL) in ("true", "1") or not value or len(item):
            value = None
        declarations[key][tag].add((value, ref, *span))
    return declarations


def unaudited_contexts(root, bindings, filing, contexts):
    """Corroborate a quarterly cover that uses the legacy audit-status marker.

    A non-dimensional, literal Unaudited label on the same context as the
    SEC cover can identify the primary filer. It cannot supply new amounts,
    a fiscal calendar or any secondary filer's data. No other scenario,
    attribute or nested content qualifies.
    """
    if len(filing["filers"]) < 2 or filing["form"] != "10-Q":
        return {}
    extra = {}
    markers = set()
    for node in root:
        if node.tag != NS + "context" or len(node) != 3 or node[2].tag != NS + "scenario":
            continue
        scenario = node[2]
        if (scenario.attrib or len(scenario) != 1 or scenario[0].attrib or len(scenario[0])
                or not re.fullmatch(r"\{[^{}]+\}scenarioName", scenario[0].tag)
                or (scenario[0].text or "").strip() != "Unaudited"
                or (scenario.text or "").strip() or (scenario[0].tail or "").strip()):
            continue
        from copy import copy
        plain = copy(node)
        del plain[2]
        match = scope(plain, bindings)
        if not match or match[0][1]:
            continue
        extra[node.get("id")] = match
        markers.add(scenario[0].tag)
    if not extra or len(markers) != 1:
        return {}
    combined = declarations(root, contexts | extra)
    if len(combined) != 1:
        return {}
    (code, member), entries = next(iter(combined.items()))
    if code not in filing["filers"] or member or len(entries.get(CODE, ())) != 1:
        return {}
    (cik, ref, start, end), = entries[CODE]
    if cik != code or ref not in extra or not start or end != filing["end"]:
        return {}
    for key, value in (("DocumentType", filing["form"]), ("DocumentPeriodEndDate", end),
                       ("AmendmentFlag", "false")):
        if entries.get(key) != {(value, ref, start, end)}:
            return {}
    return extra


def identify(root, contexts, filing):
    roles = declarations(root, contexts)
    identifiers = {c for (c, member), _ in contexts.values() if not member}
    if len(identifiers) != 1:
        raise ValueError("El documento conjunto no tiene un único identificador principal.")
    primary, = identifiers
    header = roles.get((primary, ""), {})

    def read(entries, tag):
        values = entries.get(tag)
        if tag == CODE and values and len(values) > 1 and len({v[0] for v in values}) == 1:
            # The same CIK can also appear on a multi-year disclosure. Only
            # accept its unique match to the entire fiscal cover. Conflicting
            # identifiers or two possible cover contexts remain ambiguous.
            cover = set.intersection(*({r[1:] for r in entries.get(k, ())} for k in FISCAL))
            values = {v for v in values if v[1:] in cover}
        return next(iter(values)) if values and len(values) == 1 else (None, None, None, None)

    code, ref, start, end = read(header, CODE)
    if primary not in filing["filers"] or primary != code:
        raise ValueError("El identificador principal no coincide con los declarantes de la SEC.")
    identity = {tag: read(header, tag)[0] for tag in FISCAL}
    form, close, year, focus, amended = identity.values()
    valid = bool(form in (filing["form"], filing["form"].removesuffix("/A"))
                 and close == end == filing["end"] and start and start < end
                 and year and re.fullmatch("[0-9]{4}", year)
                 and focus in (("Q1", "Q2", "Q3") if form.startswith("10-Q") else ("FY",))
                 and amended and amended.lower() == ("true" if filing["form"].endswith("/A") else "false"))
    roles_by_cik = defaultdict(set)
    for key, entries in roles.items():
        for value, *_ in entries.get(CODE, ()):
            if value:
                roles_by_cik[value].add(key)
    owners = {}
    for (issuer, member), entries in roles.items():
        target, ctx, b, e = read(entries, CODE)
        if issuer != primary or not target or target not in filing["filers"]:
            continue
        if member:
            if (target == primary or len(roles_by_cik[target]) != 1 or not valid or (b, e) != (start, end)
                    or any(tag in entries and read(entries, tag)[0] != identity[tag] for tag in FISCAL)):
                continue
        elif target != primary:
            continue
        owners[issuer, member] = dict(cik=target, member=member, context=ctx, name=read(entries, NAME)[0])
    return dict(primary=primary, context=ref, start=start, identity=identity, confirmed=valid), owners


def verified_close(record):
    """Check a single-filer XBRL close against the actual statements.

    The dates in the SEC list can be the filing date or a rounded month
    boundary. Never select a date by distance, even by one day.
    """
    from annual_data import FLOW_TAGS
    from period_evidence import allowed_lengths

    h, form = record["identity"], record["form"]
    code, start, end = record["primary"], record["start"], h["DocumentPeriodEndDate"]
    window = {"FY": "FY", "Q1": "Q1", "Q2": "H1", "Q3": "9M"}.get(h["DocumentFiscalPeriodFocus"])
    if (form not in ("10-K", "10-Q") or form != h["DocumentType"] or not window
            or record["filers"] != [code] or not start or not end or end == record["end"]
            or not "2008-01-01" <= end <= record["filed"]
            or abs(int(end[:4]) - int(h["DocumentFiscalYearFocus"])) > 1
            or (date.fromisoformat(end) - date.fromisoformat(start)).days + 1 not in allowed_lengths(window)):
        return None
    amounts = defaultdict(set)
    for tax, tag, unit, b, e, value, *_ in record["roles"][code]["facts"]:
        if (tax, unit) != ("us-gaap", "USD"):
            continue
        if e == record["end"]:
            return None
        if e == end:
            amounts[tag, b].add(Decimal(value))
    assets = amounts["Assets", None]
    flows = {tag for (tag, b), values in amounts.items() if b == start and len(values) == 1 and tag in FLOW_TAGS}
    if (len(assets) == 1 and assets == amounts["LiabilitiesAndStockholdersEquity", None]
            and len(flows) >= 2):
        return end
    return None


def extract(body, filing, *, archive=False):
    """Parse the SEC XML instance, using unscaled monetary amounts only."""
    if archive:
        from inline_instance import read_inline
        root, bindings = read_inline(body, filing["document"])
    else:
        root, bindings = parsed_xml(body)
    if root.tag != INSTANCE:
        raise ValueError("No es una instancia XBRL de la SEC.")
    contexts, units = {}, {}
    seen = set()
    for node in root:
        if node.tag not in (NS + "context", NS + "unit"):
            continue
        ref = node.get("id")
        if not ref or ref in seen:
            raise ValueError("Unidad o contexto XBRL repetido.")
        seen.add(ref)
        if node.tag == NS + "context":
            if data := scope(node, bindings):
                contexts[ref] = data
        elif unit := currency(node, bindings):
            units[ref] = unit
    try:
        header, owners = identify(root, contexts, filing)
    except ValueError:
        extra = unaudited_contexts(root, bindings, filing, contexts)
        if not extra:
            raise
        contexts.update(extra)
        header, owners = identify(root, contexts, filing)
        header.update(confirmed=False, unaudited=sorted(extra))
    # Some bond issuers file a joint cover for the same year as a utility's
    # consolidated 10-K. Check every namespace, including custom tags.
    header["dei_only"] = all(DEI.fullmatch(item.tag.lstrip("{").partition("}")[0])
                             for item in root.iter() if item.get("contextRef"))
    records = {owner["cik"]: dict(owner, facts=[]) for owner in owners.values()}
    for el in root:
        context, unit = el.get("contextRef"), el.get("unitRef")
        if context not in contexts or unit not in units or el.get(NIL) in ("true", "1"):
            continue
        role, (b, e) = contexts[context]
        if role not in owners or e > filing["filed"]:
            continue
        uri, _, tag = el.tag.lstrip("{").partition("}")
        tax = taxonomy_name(uri)
        # A calculation link can cite any monetary line on the statement.
        # Preserve all standard monetary evidence. The account catalog only
        # determines which results the application offers to download.
        if tax not in ("us-gaap", "ifrs-full"):
            continue
        raw = (el.text or "").strip()
        if not raw:
            continue
        if len(el) or any(k in el.attrib for k in ("scale", "format", "sign")):
            raise ValueError("Hecho con transformación dentro de una instancia independiente.")
        try:
            amount = Decimal(raw)
        except InvalidOperation as exc:
            raise ValueError("Importe XBRL no numérico.") from exc
        if not amount.is_finite() or not re.fullmatch(r"[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", raw):
            raise ValueError("Importe XBRL inválido.")
        entry = [tax, tag, units[unit], b, e, str(amount), context, el.get("decimals")]
        records[owners[role]["cik"]]["facts"].append(entry)
    result = dict(header, roles=records, sha256=hashlib.sha256(body).hexdigest())
    if not header["confirmed"] and len(filing["filers"]) == 1 and filing["form"] in ("10-K", "10-Q"):
        close = header["identity"]["DocumentPeriodEndDate"]
        if close and close != filing["end"]:
            candidate, _ = identify(root, contexts, dict(filing, end=close))
            if candidate["confirmed"] and verified_close(dict(result, **filing)) == close:
                # The DEI facts, not only the monetary facts, must have
                # the same fiscal context as the CIK.
                cover = declarations(root, contexts)[header["primary"], ""]
                if all({v[1] for v in cover[tag]} == {header["context"]} for tag in FISCAL):
                    result.update(confirmed=True, verified_end=close)
    return result
