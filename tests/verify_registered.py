"""Second reading of joint SEC instances, without the extraction or mapping code.

Use ordinary, unscaled XML facts. Reverse the link from the evidence to the
specific XML node, its unit, its period, and a second node identifying the CIK.
"""
from collections import Counter, defaultdict
from decimal import Decimal
from datetime import datetime
import hashlib
import io
import json
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from registrant_index import FILE, instance_url, rows

X = "{http://www.xbrl.org/2003/instance}"
D = "{http://xbrl.org/2006/xbrldi}"
NIL = "{http://www.w3.org/2001/XMLSchema-instance}nil"
DEI = r"https?://(xbrl\.sec\.gov|xbrl\.us|fasb\.org)/dei/[0-9q-]+"
TAX = {"us-gaap": r"https?://(?:fasb\.org|xbrl\.us)/us-gaap/[\d-]+",
       "ifrs-full": r"https?://xbrl\.ifrs\.org/taxonomy/[\d-]+/ifrs-full"}


def reports(folder):
    path = folder / FILE
    return {a: raw for a, _, raw in rows(path)} if path.is_file() else {}


def match_registry(record, data):
    assert __debug__ and hashlib.sha256(data).hexdigest() == record["sha256"]
    inline = record["file"].endswith("-xbrl.zip")
    if inline:
        assert record["file"] == record["accession"] + "-xbrl.zip"
        with ZipFile(io.BytesIO(data)) as archive:
            assert archive.namelist().count(record["document"]) == 1
            data = archive.read(record["document"])
    stream = ET.iterparse(io.BytesIO(data), events=("start-ns",))
    prefixes = defaultdict(set)
    for _, (key, value) in stream:
        prefixes[key].add(value)
    root = stream.root
    assert root.tag == ("{http://www.w3.org/1999/xhtml}html" if inline else X + "xbrl")

    def expanded(text):
        prefix, local = text.strip().split(":")
        uri, = prefixes[prefix]
        return uri, local

    elements = defaultdict(list)
    context = {}
    currency = {}
    for el in root.iter() if inline else root:
        if el.tag == X + "context":
            key = el.attrib["id"]
            assert key not in context
            context[key] = el
        elif el.tag == X + "unit":
            if len(el) == 1 and el[0].tag == X + "measure" and ":" in (el[0].text or ""):
                if len(prefixes[el[0].text.strip().split(":")[0]]) == 1:
                    ns, name = expanded(el[0].text)
                    if ns == "http://www.xbrl.org/2003/iso4217":
                        currency[el.attrib["id"]] = name
        elif inline:
            if (el.tag in ("{http://www.xbrl.org/2013/inlineXBRL}nonFraction",
                           "{http://www.xbrl.org/2013/inlineXBRL}nonNumeric")
                    and el.get("contextRef") and el.get(NIL) not in ("1", "true")):
                uri, name = expanded(el.get("name"))
                elements[el.get("contextRef"), name].append((uri, el))
        elif el.get("contextRef") and el.get(NIL) not in ("1", "true") and el.text and el.text.strip():
            uri, name = el.tag[1:].split("}", 1)
            elements[el.attrib["contextRef"], name].append((uri, el))

    def exact(ref, member, begin=None, end=None):
        ctx = context[ref]
        if ref in record.get("unaudited", ()):
            assert not member and not record["confirmed"] and record["form"] == "10-Q"
            assert len(ctx) == 3 and ctx[2].tag == X + "scenario" and len(ctx[2]) == 1
            marker = ctx[2][0]
            assert not marker.attrib and not ctx[2].attrib and not len(marker)
            assert re.fullmatch(r"\{[^{}]+\}scenarioName", marker.tag) and marker.text.strip() == "Unaudited"
            assert not (ctx[2].text or "").strip() and not (marker.tail or "").strip()
        else:
            assert len(ctx) == 2
        assert ctx[0].tag == X + "entity" and ctx[1].tag == X + "period"
        issuer, dates = ctx[0], ctx[1]
        ident = issuer[0]
        assert ident.tag == X + "identifier" and ident.text.strip() == record["primary"]
        assert re.fullmatch(r"https?://www.sec.gov/CIK/?", ident.get("scheme", ""))
        if member:
            assert len(issuer) == 2 and issuer[1].tag == X + "segment" and len(issuer[1]) == 1
            dimension = issuer[1][0]
            assert dimension.tag == D + "explicitMember" and not len(dimension)
            authority, label = expanded(dimension.attrib["dimension"])
            assert re.fullmatch(DEI, authority) and label == "LegalEntityAxis"
            ns, label = expanded(dimension.text)
            assert "{" + ns + "}" + label == member
        else:
            assert len(issuer) == 1
        if end is not None:
            actual = [(d.tag, d.text.strip()) for d in dates]
            if begin is None:
                assert actual == [(X + "instant", end)]
            else:
                assert actual == [(X + "startDate", begin), (X + "endDate", end)]

    def header_value(el):
        text = " ".join("".join(el.itertext()).split())
        if inline and el.get("format"):
            ns, name = expanded(el.get("format"))
            assert ns.startswith("http://www.xbrl.org/inlineXBRL/transformation/")
            if name.startswith("date"):
                return datetime.strptime(text.replace(",", ""), "%B %d %Y").date().isoformat()
            if name.endswith(("false", "true")):
                return str(name.endswith("true")).lower()
        return text

    def number(el):
        if not inline:
            assert not len(el) and not set(el.attrib) & {"scale", "format", "sign"}
            return Decimal(el.text.strip())
        content = "".join(el.itertext()).strip()
        if el.get("format"):
            ns, name = expanded(el.get("format"))
            assert ns.startswith("http://www.xbrl.org/inlineXBRL/transformation/")
            if name in ("fixed-zero", "zerodash"):
                return Decimal(0)
            assert name in ("num-dot-decimal", "numdotdecimal")
        amount = Decimal(content.replace(",", "")).scaleb(int(el.get("scale", 0)))
        return -amount if el.get("sign") == "-" else amount

    evidence = defaultdict(set)
    assert record["primary"] in record["filers"]
    for cik, item in record["roles"].items():
        assert cik in record["filers"] and item["cik"] == cik
        member, ref = item["member"], item["context"]
        assert bool(member) == (cik != record["primary"])
        if record["confirmed"]:
            exact(ref, member, record["start"], record.get("verified_end", record["end"]))
            if "verified_end" in record or inline:
                assert record.get("verified_end") != record["end"]
                for key, expected in record["identity"].items():
                    actual = {header_value(el) for ns, el in elements[ref, key] if re.fullmatch(DEI, ns)}
                    assert actual == {expected}, (ref, key, actual, expected)
        else:
            assert not member
            if record.get("unaudited"):
                exact(ref, member, record["start"], record["end"])
                for key, value in (("DocumentType", "10-Q"), ("DocumentPeriodEndDate", record["end"]),
                                   ("AmendmentFlag", "false")):
                    assert {header_value(el) for ns, el in elements[ref, key] if re.fullmatch(DEI, ns)} == {value}
            else:
                exact(ref, member)
        identity = {header_value(el) for ns, el in elements[ref, "EntityCentralIndexKey"]
                    if re.fullmatch(DEI, ns)}
        assert identity == {cik}, (ref, cik, identity)
        for taxonomy, tag, unit, start, end, amount, ctx, decimals in item["facts"]:
            exact(ctx, member, start, end)
            matches = [el for ns, el in elements[ctx, tag]
                       if re.fullmatch(TAX[taxonomy], ns) and currency.get(el.get("unitRef")) == unit
                       and el.get("decimals") == decimals and number(el) == Decimal(amount)]
            assert matches, (cik, ctx, tag, unit, start, end, amount)
            evidence[cik].add((taxonomy, tag, unit, start, end, Decimal(amount)))
    return evidence


def verify_registered(record, body, inputs):
    evidence = match_registry(record, body)
    keys = set()
    for item in inputs:
        code = str(item["cik"]).zfill(10)
        fact = (item["taxonomy"], item["tag"], item["unit"], item.get("start"), item["end"],
                Decimal(item["value"]))
        assert not item.get("stock_class") and fact in evidence[code], (code, fact)
        if item.get("decimales_xbrl") is not None:
            specific = {(ctx, digits) for tax, tag, unit, start, end, amount, ctx, digits
                        in record["roles"][code]["facts"] if (tax, tag, unit, start, end, Decimal(amount)) == fact}
            assert len(specific) == 1 and specific.pop()[1] == item["decimales_xbrl"]
        keys.add((code, fact))
    return Counter(verified=len(keys), registrant_inputs=len(keys))


def verify_link(raw, code, contact, cache, download, inputs):
    record = json.loads(raw)
    assert code in record["roles"]
    target = cache / ("joint-" + record["accession"] + ".xml")
    if not target.is_file():
        download(instance_url(record), contact, target)
    return verify_registered(record, target.read_bytes(), inputs)

