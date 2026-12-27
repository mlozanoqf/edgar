"""Read the original XBRL or inline document inside one SEC accession."""
from collections import defaultdict
from decimal import Decimal
import hashlib
from html.parser import HTMLParser
from io import BytesIO, StringIO
import json
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import requests

INSTANCE = "{http://www.xbrl.org/2003/instance}xbrl"
# Legacy standalone instances can have an underscore before the date or
# an explicit instance suffix. Never admit schema and linkbase filenames.
DATED_INSTANCE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*[-_]\d{8}(?:_ins)?\.xml", re.I | re.ASCII)
INSTANCE_FILE = re.compile(rf"(?:{DATED_INSTANCE.pattern}|[A-Za-z0-9][A-Za-z0-9_.-]*_html?\.xml)", re.I | re.ASCII)


def annual_exhibit(document):
    """A split inline report can put all contexts in the attached annual report."""
    root = ET.fromstring(document)
    if root.find(".//{*}context") is not None:
        return None
    candidates = set()
    for link in root.findall(".//{*}a"):
        label = " ".join("".join(link.itertext()).lower().split())
        name = link.get("href", "").split("#", 1)[0]
        # Only an unambiguous, local HTML attachment in this exact accession.
        if (("annual report" in label or "audited consolidated financial statements" in label)
                and re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*\.html?", name, re.I)):
            candidates.add(name)
    return next(iter(candidates)) if len(candidates) == 1 else None


def parsed_xml(document):
    """Retain namespace bindings used only in QName text or attributes."""
    stream = StringIO(document) if isinstance(document, str) else BytesIO(document)
    reader = ET.iterparse(stream, events=("start-ns",))
    namespaces = defaultdict(set)
    for _, (prefix, uri) in reader:
        namespaces[prefix].add(uri)
    return reader.root, namespaces


def taxonomy_name(uri):
    if (uri in ("http://xbrl.us/us-gaap/2008-03-31", "http://xbrl.us/us-gaap/2009-01-31")
            or re.fullmatch(r"https?://fasb\.org/us-gaap/\d{4}(?:-\d\d-\d\d)?", uri)):
        return "us-gaap"
    if re.fullmatch(r"https?://xbrl\.ifrs\.org/taxonomy/\d{4}-\d\d-\d\d/ifrs-full", uri):
        return "ifrs-full"
    return None


def statement_evidence(document, cik=None, currency="USD"):
    root, namespaces = parsed_xml(document)
    dates = {}

    def text(element, path):
        # Legacy instances can indent the contents of date, identifier
        # and measure elements. Preserve absent fields and internal text.
        value = element.findtext(path)
        return value.strip() if value is not None else None

    for ctx in root.findall(".//{*}context"):
        identifier = text(ctx, ".//{*}identifier") or ""
        if cik is not None and (not identifier.isdigit() or int(identifier) != int(cik)):
            continue
        if ctx.find(".//{*}scenario") is not None:
            continue
        segment = ctx.find(".//{*}segment")
        stock_class = None
        if segment is not None:
            member = segment.find("{*}explicitMember")
            if (len(segment) != 1 or member is None or
                    member.get("dimension") != "us-gaap:StatementClassOfStockAxis"):
                continue
            label = (member.text or "").strip().split(":")[-1]
            if not label.endswith("Member"):
                continue
            stock_class = "ClassOfStock=" + label.removesuffix("Member") + ";"
        dates[ctx.get("id")] = (text(ctx, ".//{*}startDate"),
                                text(ctx, ".//{*}endDate") or text(ctx, ".//{*}instant"), stock_class)
    aliases = {p for p, uris in namespaces.items() if uris == {"http://www.xbrl.org/2003/iso4217"}}
    if "iso4217" not in namespaces and root.tag != INSTANCE and root.find(".//unit/measure") is not None:
        # Only a namespace-free fragment can use the literal unit prefix.
        aliases.add("iso4217")
    measures = {prefix + ":" + currency for prefix in aliases}
    units = {u.get("id") for u in root.findall(".//{*}unit")
             if len(u) == 1 and text(u, "{*}measure") in measures}
    numbers = []
    if root.tag != INSTANCE:
        # A prefix in an inline name is arbitrary. Resolve it to a single
        # official taxonomy, never an extension with the same local name.
        for el in root.findall(".//{*}nonFraction"):
            prefix, _, local = el.get("name", "").partition(":")
            bindings = namespaces.get(prefix, set())
            if not bindings and el.tag == "nonFraction":
                numbers.append(el)
            elif len(bindings) == 1 and (taxonomy := taxonomy_name(next(iter(bindings)))):
                el.set("name", f"{taxonomy}:{local}")
                numbers.append(el)
        return dates, units, numbers
    # Standalone XBRL is already in unscaled units. Accept only facts in
    # the official namespaces, never a similarly named issuer extension.
    for el in root:
        uri, _, local = el.tag.lstrip("{").partition("}")
        taxonomy = taxonomy_name(uri)
        if not taxonomy:
            continue
        if any(k in el.attrib for k in ("scale", "sign", "format")):
            continue
        el.set("name", f"{taxonomy}:{local}")
        numbers.append(el)
    return dates, units, numbers


def transformed_number(raw, transform):
    """Parse inline punctuation before applying the separate sign and scale."""
    rule = transform.lower().split(":")[-1]
    if rule in ("numunitdecimalin", "numunitdecimal", "num-unit-decimal"):
        # XBRL Transformation Registry 3, sections 4.31–4.32. The fractional
        # group is in hundredths even for a single digit. In the Indian form
        # the separator itself may be a comma, so do not strip commas first.
        if rule == "numunitdecimalin":
            pattern = (r"([0-9]+|[0-9]{1,2}[, \xa0](?:[0-9]{2}[, \xa0])*[0-9]{3})"
                       r"[^0-9]+([0-9]{1,2})[^0-9]*")
        else:
            raw = raw.translate(str.maketrans("０１２３４５６７８９，", "0123456789,"))
            pattern = r"([0-9]+|[0-9]{1,3}(?:[.,][0-9]{3})+)[^0-9,.．]+([0-9]{1,2})[^0-9,.．]*"
        parts = re.fullmatch(pattern, raw)
        if not parts:
            raise ValueError(f"Importe incompatible con {rule}")
        whole = re.sub(r"[,.\s]", "", parts[1])
        return Decimal(f"{whole}.{parts[2].zfill(2)}")
    if rule in ("numcommadecimal", "num-comma-decimal", "numdotcomma", "numspacecomma"):
        return Decimal(re.sub(r"[.\s]", "", raw).replace(",", "."))
    if rule in ("numdotdecimal", "numdotdecimalin", "num-dot-decimal", "numcommadot", "numspacedot"):
        return Decimal(re.sub(r"[,\s]", "", raw))
    if rule:
        raise ValueError(f"Transformación numérica sin comprobar: {transform}")
    return Decimal(raw)


def inline_set(body, fetch, *, required=(), companion=None):
    """Join contexts and amounts only within the same accession's local exhibits."""
    if exhibit := annual_exhibit(body):
        return fetch(exhibit)
    root, namespaces = parsed_xml(body)
    present = {el.get("name") for el in root.findall(".//{*}nonFraction")
               if el.get("name", "").startswith(("us-gaap:", "ifrs-full:"))}
    # A cover document may include the contexts and only a few note facts.
    # Find an exhibit only when we still need facts from this same filing.
    contexts = root.find(".//{*}context") is not None
    units = root.find(".//{*}unit") is not None
    if present and present.issuperset(required) and (not required or (contexts and units)):
        return body
    names = set()
    for tr in root.findall(".//{*}tr"):
        label = " ".join("".join(tr.itertext()).lower().split())
        if "annual report" in label or "consolidated financial statements" in label:
            for link in tr.findall(".//{*}a"):
                name = link.get("href", "").split("#")[0]
                if re.fullmatch(r"[\w-][\w.-]*\.html?", name, re.I):
                    names.add(name)
    if len(names) != 1 and required and companion:
        # A split report may have some facts on the cover (e.g. the
        # number of shares) and all contexts in the other indexed part.
        # Require an explicit, unique second input of the very same form.
        forms = {"".join(el.itertext()).strip() for el in root.findall(".//{*}nonNumeric")
                 if el.get("name") == "dei:DocumentType"}
        if len(forms) == 1 and (name := companion(forms.pop())):
            names = {name}
    if len(names) == 1:
        attached = fetch(names.pop())
        extra, other_bindings = parsed_xml(attached)
        if not extra.findall(".//{*}nonFraction"):
            return body
        if not present and not contexts and not units:
            return attached

        def signature(node):
            return (node.tag, sorted(node.attrib.items()), (node.text or "").strip(),
                    tuple(signature(child) for child in node))

        # A reused XML id must not redirect a fact to another entity, period,
        # dimension or currency when contexts come from a companion file.
        for kind in ("context", "unit"):
            definitions = {}
            for part in (root, extra):
                for node in part.findall(f".//{{*}}{kind}"):
                    key = node.get("id")
                    definition = signature(node)
                    if not key or definitions.setdefault(key, definition) != definition:
                        raise ValueError("Identificador de contexto o unidad incompatible entre documentos.")
        # ElementTree drops prefixes used only in text and attributes.
        # Keep the exact unit and taxonomy bindings of both source files.
        for prefix, uris in other_bindings.items():
            namespaces[prefix].update(uris)
        for prefix, uris in namespaces.items():
            if prefix and (prefix in ("iso4217", "us-gaap", "ifrs-full")
                           or any(taxonomy_name(u) or u == "http://www.xbrl.org/2003/iso4217" for u in uris)):
                if len(uris) != 1 or re.fullmatch(r"ns\d+", prefix):
                    raise ValueError("Prefijo de moneda o taxonomía incompatible entre documentos.")
                root.set("xmlns:" + prefix, next(iter(uris)))
        root.append(extra)
        return ET.tostring(root)
    return body


class FilingLinks(HTMLParser):
    """Read names in the SEC's HTML filing index without following any links."""
    def __init__(self, path, *, inline=False):
        super().__init__()
        self.path = path
        self.inline = inline
        self.names = set()

    def handle_starttag(self, tag, attrs):
        href = dict(attrs).get("href") or ""
        if self.inline:
            href = href.removeprefix("/ix?doc=")
        if tag == "a" and href.startswith(self.path):
            name = href[len(self.path):]
            if re.fullmatch(r"[\w-][\w.-]*", name):
                self.names.add(name)


def original_facts(body, fetch, cik, accession, *, required=(), primary=None):
    """Resolve financial inputs only inside the same SEC filing directory."""
    def listing():
        directory = json.loads(fetch("index.json"))["directory"]
        path = f"/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}"
        if directory["name"] != path:
            raise ValueError("Directorio SEC ajeno al emisor o al informe.")
        return {item["name"] for item in directory["item"]}

    def companion(form):
        # Require the SEC to list the primary and exactly one other
        # financial input of the same form. Never infer it from a suffix.
        files = listing()
        if primary not in files or "FilingSummary.xml" not in files:
            return None
        summary = ET.fromstring(fetch("FilingSummary.xml"))
        inputs = [node for node in summary.findall("./InputFiles/File") if node.get("doctype") == form]
        # Earlier SEC summaries identify the inline set by doctype and
        # original only. Never treat an explicit negative marker as absent.
        marked = any(node.get("isDefinitelyFs") is not None for node in inputs)
        names = set()
        for node in inputs:
            if marked and node.get("isDefinitelyFs") != "true":
                continue
            name = node.get("original", "")
            if (name != (node.text or "").strip() or name not in files
                    or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*\.html?", name, re.I)):
                return None
            names.add(name)
        if len(names) == 2 and primary in names:
            return (names - {primary}).pop()
        return None

    try:
        data = inline_set(body, fetch, required=required, companion=companion if primary else None)
    except ET.ParseError:
        if b"nonfraction" in body.lower():
            # Some very long HTML responses contain line breaks inside
            # XML names. Verify the original member of the SEC's XBRL
            # archive instead of editing tag names or numeric text.
            archive_name = f"{accession}-xbrl.zip"
            if not primary:
                raise
            files = listing()
            if not {primary, archive_name}.issubset(files):
                raise
            with ZipFile(BytesIO(fetch(archive_name))) as archive:
                members = [item for item in archive.infolist() if item.filename == primary]
                if len(members) != 1 or members[0].file_size > 2 * len(body):
                    raise ValueError("El ZIP de la SEC no identifica una copia única del informe.")
                original = archive.read(members[0])
            try:
                return inline_set(original, fetch, required=required, companion=companion)
            except ET.ParseError:
                # Some filed HTML has crossed formatting tags even in the
                # original ZIP. Do not repair XML. The SEC's extracted instance
                # can be checked only for a single, named financial document.
                stem, _, ext = primary.rpartition(".")
                extracted = f"{stem}_{ext}.xml"
                if (not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*\.html?", primary, re.I)
                        or not {extracted, "FilingSummary.xml"}.issubset(files)):
                    raise
                summary = ET.fromstring(fetch("FilingSummary.xml"))
                # The "Book" is the SEC's table of contents for all reports.
                names = {r.get("instance") for r in summary.findall("./MyReports/Report")
                         if r.get("instance") or r.findtext("ReportType") != "Book"}
                forms = [node.get("doctype") for node in summary.findall("./InputFiles/File")
                         if node.get("original") == primary and (node.text or "").strip() == primary]
                if names != {primary} or len(forms) != 1 or not forms[0]:
                    raise ValueError("La SEC no vincula la instancia a un informe único.")
                data = fetch(extracted)
                instance = ET.fromstring(data)
                if instance.tag != INSTANCE:
                    raise ValueError("La copia extraída no es una instancia XBRL.")
                identities = defaultdict(set)
                for node in instance:
                    match = re.fullmatch(r"\{https?://xbrl\.sec\.gov/dei/\d{4}(?:-\d\d-\d\d|q[1-4])?\}(.+)", node.tag)
                    if match:
                        identities[match[1]].add((node.text or "").strip())
                if (identities["DocumentType"] != set(forms) or
                        identities["EntityCentralIndexKey"] != {str(cik).zfill(10)}):
                    raise ValueError("La instancia extraída tiene otro formulario o CIK.")
                return data
    else:
        if b"nonfraction" in data.lower():
            return data
    try:
        files = listing()
    except requests.HTTPError as exc:
        # Some old filing directories consistently time out on index.json.
        # For standalone instances only, check the alternate SEC index for
        # this exact accession, its submission text and its primary document.
        if not primary or exc.response is None or exc.response.status_code not in (502, 503, 504):
            raise
        parser = FilingLinks(f"/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/")
        parser.feed(fetch(f"{accession}-index.htm").decode("utf-8"))
        parser.close()
        files = parser.names
        if not {primary, f"{accession}.txt"}.issubset(files):
            raise ValueError("El índice SEC no confirma el informe y el documento principal.") from exc
    names = [name for name in files if DATED_INSTANCE.fullmatch(name)]
    if len(names) != 1:
        raise ValueError("No se identificó una sola instancia XBRL en el informe.")
    data = fetch(names[0])
    if ET.fromstring(data).tag != INSTANCE:
        raise ValueError("El XML adjunto no es una instancia XBRL.")
    return data


def document(cik, accession, contact, cache, submissions, *, inputs=(), download_file, sources=None):
    from annual_sources import SUBMISSIONS, get_json

    def load(name):
        if not re.fullmatch(r"CIK\d{10}(?:-submissions-\d+)?\.json", name):
            raise ValueError("Nombre de índice SEC incorrecto")
        return (json.loads(submissions.read(name)) if submissions
                else get_json(SUBMISSIONS + name, contact))

    sub = load(f"CIK{cik}.json")
    if int(sub["cik"]) != int(cik):
        raise ValueError("El índice SEC corresponde a otro CIK.")
    filings = sub["filings"]

    def primary(block):
        return [name for a, name in zip(block["accessionNumber"], block["primaryDocument"], strict=True)
                if a == accession]

    names = primary(filings["recent"])
    for page in filings["files"]:
        if names:
            break
        names = primary(load(page["name"]))
    name, = names

    def fetch(filename):
        allowed = INSTANCE_FILE.fullmatch(filename) or re.fullmatch(
            r"(?:[\w-][\w.-]*\.(?:html?|txt)|index\.json|FilingSummary\.xml|[\w-][\w.-]*_html?\.xml)", filename, re.I)
        if (not re.fullmatch(r"\d{10}-\d{2}-\d{6}", accession)
                or not (allowed or filename == f"{accession}-xbrl.zip")):
            raise ValueError("Ruta de informe incorrecta")
        dest = cache / accession / filename
        if not dest.is_file():
            dest.parent.mkdir(exist_ok=True)
            base = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/"
            pending = dest.with_suffix(".part")
            download_file(base + filename, contact, pending)
            pending.replace(dest)
        body = dest.read_bytes()
        if sources is not None:
            sources[filename] = hashlib.sha256(body).hexdigest()
        return body

    required = {row["taxonomy"] + ":" + row["tag"] for row in inputs}
    return original_facts(fetch(name), fetch, cik, accession, required=required, primary=name)
