"""Read a single original Inline XBRL report from the SEC's XBRL ZIP.

Used only when the extracted XML cannot be parsed. No repairing XML and
no joining amounts across documents. Reject ambiguous names, unknown
transformations and non-monetary units before admitting a number.
"""
from datetime import date
from decimal import Decimal
from io import BytesIO
import re
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile

from filing_document import INSTANCE, parsed_xml, taxonomy_name

IX = "{http://www.xbrl.org/2013/inlineXBRL}"
NS = "{http://www.xbrl.org/2003/instance}"
XHTML = "{http://www.w3.org/1999/xhtml}"
REGISTRY = "http://www.xbrl.org/inlineXBRL/transformation/"
RULES = {
    "2015-02-26": {"numdotdecimal", "zerodash", "booleantrue", "booleanfalse", "datemonthdayyearen"},
    "2020-02-12": {"num-dot-decimal", "fixed-zero", "fixed-true", "fixed-false", "date-monthname-day-year-en"},
}
MONTHS = "January February March April May June July August September October November December".split()
PRIMARY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.html?", re.I)


def read_primary(data, name):
    if not PRIMARY.fullmatch(name):
        raise ValueError("Documento principal sin identificar.")
    try:
        with ZipFile(BytesIO(data)) as archive:
            entries = [f for f in archive.infolist() if f.filename == name]
            if len(entries) != 1 or not 0 < entries[0].file_size <= 80 * 1024**2:
                raise ValueError("El ZIP de la SEC no identifica un informe principal único.")
            return archive.read(entries[0])
    except BadZipFile as exc:
        raise ValueError("Archivo XBRL de la SEC ilegible.") from exc


def expanded(name, bindings):
    prefix, sep, key = name.partition(":")
    if not sep or not key or len(bindings.get(prefix, ())) != 1:
        raise ValueError("Nombre o espacio de nombres iXBRL ambiguo.")
    return next(iter(bindings[prefix])), key


def transform(el, bindings):
    if "format" not in el.attrib:
        return None
    uri, rule = expanded(el.get("format"), bindings)
    if not uri.startswith(REGISTRY) or rule not in RULES.get(uri[len(REGISTRY):], ()):
        raise ValueError("Transformación iXBRL sin comprobar.")
    return rule


def cover(raw, tag, rule):
    if not rule:
        return raw
    if tag == "AmendmentFlag" and rule in ("booleanfalse", "booleantrue", "fixed-true", "fixed-false"):
        return "true" if rule.endswith("true") else "false"
    if tag == "DocumentPeriodEndDate" and rule in ("datemonthdayyearen", "date-monthname-day-year-en"):
        match = re.fullmatch(r"([a-zA-Z]+)\s+(\d{1,2}),?\s+(\d{4})", raw)
        if match and match[1].capitalize() in MONTHS:
            return date(int(match[3]), MONTHS.index(match[1].capitalize()) + 1, int(match[2])).isoformat()
    raise ValueError("Fecha o identidad iXBRL sin comprobar.")


def monetary(el, raw, rule):
    # A scaled display value must be converted exactly once. Keep the
    # original decimal precision, which applies to the unscaled amount.
    scale = el.get("scale", "0")
    if el.get("sign", "") not in ("", "-") or not re.fullmatch(r"-?(?:[0-9]|1[0-2])", scale):
        raise ValueError("Signo o escala iXBRL inválidos.")
    if rule == "fixed-zero" or (rule == "zerodash" and raw in "-‐‑‒–—―−" and len(raw) == 1):
        return "0"
    if rule in ("num-dot-decimal", "numdotdecimal"):
        if not re.fullmatch(r"(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?", raw):
            raise ValueError("Agrupación decimal iXBRL inválida.")
        raw = raw.replace(",", "")
    elif rule or not re.fullmatch(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", raw):
        raise ValueError("Importe iXBRL sin comprobar.")
    # Decimal.scaleb uses the ambient context. Shifting the exponent in
    # the input string also works for values longer than 28 significant digits.
    return format(Decimal(el.get("sign", "") + raw + "E" + scale), "f")


def read_inline(data, name):
    """Expose checked facts to the same context and entity tests as XML."""
    return standalone(read_primary(data, name))


def standalone(data, *, cover_only=False):
    """Use the same namespace and transformation rules for an original HTML filing."""
    from registrant_facts import CODE, DEI, FISCAL, NAME, NIL, currency, scope
    doc, bindings = parsed_xml(data)
    if doc.tag != XHTML + "html" or len(doc.findall(".//" + IX + "resources")) != 1:
        raise ValueError("Se requiere un informe iXBRL autónomo.")
    view = ET.Element(INSTANCE)
    contexts, units = set(), set()
    resources = doc.find(".//" + IX + "resources")
    for child in resources:
        if child.tag == NS + "context":
            view.append(child)
            if scope(child, bindings):
                contexts.add(child.get("id"))
        elif child.tag == NS + "unit":
            view.append(child)
            if currency(child, bindings):
                units.add(child.get("id"))
    for el in doc.iter():
        if el.tag not in (IX + "nonNumeric", IX + "nonFraction") or el.get("contextRef") not in contexts:
            continue
        uri, local = expanded(el.get("name", ""), bindings)
        numeric = el.tag == IX + "nonFraction"
        if numeric:
            if cover_only or taxonomy_name(uri) not in ("us-gaap", "ifrs-full") or el.get("unitRef") not in units:
                continue
        elif not DEI.fullmatch(uri) or local not in (*FISCAL, CODE, NAME):
            continue
        if el.get(NIL) in ("true", "1"):
            continue
        # The month/day within a full closing date can itself be a
        # nonNumeric fact for the same context. It does not exclude text.
        if any(c.get("target") or c.get("continuedAt") or (
                c is not el and not c.tag.startswith(XHTML) and
                (numeric or c.tag != IX + "nonNumeric" or c.get("contextRef") != el.get("contextRef")))
               for c in el.iter()):
            raise ValueError("El importe o encabezado iXBRL usa referencias adicionales.")
        raw = " ".join("".join(el.itertext()).split())
        rule = transform(el, bindings)
        value = monetary(el, raw, rule) if numeric else cover(raw, local, rule)
        node = ET.SubElement(view, "{" + uri + "}" + local,
                             {k: el.attrib[k] for k in ("unitRef", "contextRef", "decimals") if k in el.attrib})
        node.text = value
    return view, bindings

