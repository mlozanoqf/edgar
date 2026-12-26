"""Independently compare a deterministic sample of a release with SEC XBRL.

One accession for every SIC with financial facts in the chosen fiscal year.
Requires a real SEC contact. Run with PYTHONPATH=. and a verified snapshot.
"""
import argparse
from collections import Counter, defaultdict
from html.parser import HTMLParser
from io import BytesIO
import json
import os
from pathlib import Path
import re
import tempfile
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import duckdb
import pandas as pd
import requests

from annual_sources import SUBMISSIONS, current_snapshot, get_json, valid_contact
from build_annual_snapshot import download_file
from precision_index import DECIMALS, FILE as PRECISION_FILE, attach_precision
from snapshot_release import digest, validate
from verify_sec_filings import INSTANCE, annual_exhibit, parsed_xml, taxonomy_name, verify_document


def sample(folder, year):
    """Choose without reference to account, amount, quality flag, or provider."""
    with duckdb.connect(config={"threads": 2, "memory_limit": "768MB"}) as db:
        db.read_parquet(str(folder / "issuers.parquet")).create_view("issuers")
        db.read_parquet([str(folder / file) for file in ("annual.parquet", "ifrs.parquet")],
                        union_by_name=True).create_view("reported")
        db.execute("""
            CREATE TEMP TABLE selection AS
            WITH cases AS (
                SELECT DISTINCT i.sic, r.cik, r.accession, r.form
                FROM reported r JOIN issuers i USING(cik)
                WHERE r.fiscal_year = ? AND r.value IS NOT NULL AND r.period IN ('FY','Q1','Q2','Q3')
                  AND i.sic <> '0'
            )
            SELECT * FROM cases QUALIFY row_number() OVER (
                PARTITION BY sic ORDER BY md5(cik || accession), cik, accession) = 1
        """, [year])
        selected = db.execute("SELECT * FROM selection ORDER BY sic").fetchall()
        results = defaultdict(list)
        cursor = db.execute("""
            SELECT r.* FROM reported r JOIN selection s USING(cik, accession, form)
            WHERE r.fiscal_year = ? AND r.value IS NOT NULL
        """, [year])
        keys = [d[0] for d in cursor.description]
        records = [dict(zip(keys, record)) for record in cursor.fetchall()]
        if records and (folder / PRECISION_FILE).is_file():
            precision = attach_precision(pd.DataFrame(records), folder)
            for row, digits in zip(records, precision[DECIMALS], strict=True):
                if pd.notna(digits):
                    row[DECIMALS] = digits
        for row in records:
            results[row["cik"], row["accession"]].append(row)
    for sic, cik, accession, form in selected:
        yield sic, cik, accession, form, results[cik, accession]


def primary_inputs(rows):
    """Transform derived rows to the source facts actually in this document."""
    inputs = []
    for row in rows:
        def add(tag, amount, start=row["start"], end=row["end"], stock_class=None):
            if tag and amount is not None:
                inputs.append(dict(cik=row["cik"], tag=tag, taxonomy=row["taxonomy"], unit=row["unit"],
                                   start=start, end=end, status="observado", value=amount, stock_class=stock_class))

        def components(text, start, end):
            for tag, amount in json.loads(text).items():
                add(tag, amount, start, end)

        if row["status"] in ("observado", "observado_ifrs"):
            add(row["tag"], row["value"])
            if row.get(DECIMALS) is not None:
                inputs[-1][DECIMALS] = row[DECIMALS]
        if row["status"] in ("calculado_q4", "calculado_acumulados"):
            add(row["tag"], row["cumulative_value"], row["ytd_start"])
            add(row.get("reported_tag"), row.get("reported_value"))
            if row["ytd_accession"] == row["accession"]:
                add(row["tag"], row["ytd_value"], row["ytd_start"], row["ytd_end"])
                if row["ytd_component_inputs"]:
                    components(row["ytd_component_inputs"], row["ytd_start"], row["ytd_end"])
        if row["component_inputs"]:
            components(row["component_inputs"], row["ytd_start"] or row["start"], row["end"])
        for key in ("cash_check", "asset_check"):
            add(row[key + "_tag"], row[key + "_value"])
        if row["balance_inputs"]:
            components(row["balance_inputs"], None, row["end"])
            add(row["balance_check_assets_tag"] or "Assets", row["balance_check_assets"])
            add("EquityAndLiabilities" if row["taxonomy"] == "ifrs-full" else "LiabilitiesAndStockholdersEquity",
                row["balance_check_assets"])
            add(row["balance_check_tag"], row["balance_check_equity"])
            layout = json.loads(row.get("balance_layout") or "{}")
            if "stock_classes" in layout:
                for member, amount in layout["stock_classes"].items():
                    add(layout["redeemable"], amount, stock_class=member)
            else:
                add(layout.get("redeemable") or "RedeemableNoncontrollingInterestEquityCarryingAmount",
                    row["balance_check_redeemable"])
            add("CapitalizationLongtermDebtAndEquity", row.get("balance_capitalization"))
    return inputs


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
    def __init__(self, path):
        super().__init__()
        self.path = path
        self.names = set()

    def handle_starttag(self, tag, attrs):
        href = dict(attrs).get("href") or ""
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
                    match = re.fullmatch(r"\{https?://xbrl\.sec\.gov/dei/\d{4}(?:-\d\d-\d\d)?\}(.+)", node.tag)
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
    names = [name for name in files if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*-\d{8}\.xml", name)]
    if len(names) != 1:
        raise ValueError("No se identificó una sola instancia XBRL en el informe.")
    data = fetch(names[0])
    if ET.fromstring(data).tag != INSTANCE:
        raise ValueError("El XML adjunto no es una instancia XBRL.")
    return data


def document(cik, accession, contact, cache, submissions, *, inputs=()):
    def load(name):
        if not re.fullmatch(r"CIK\d{10}(?:-submissions-\d+)?\.json", name):
            raise ValueError("Nombre de índice SEC incorrecto")
        return (json.loads(submissions.read(name)) if submissions
                else get_json(SUBMISSIONS + name, contact))

    sub = load(f"CIK{cik}.json")
    assert int(sub["cik"]) == int(cik)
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
        allowed = re.fullmatch(r"(?:[\w-][\w.-]*\.(?:html?|txt)|index\.json|FilingSummary\.xml|[\w-][\w.-]*(?:-\d{8}|_html?)\.xml)",
                               filename, re.I)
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
        return dest.read_bytes()

    required = {row["taxonomy"] + ":" + row["tag"] for row in inputs}
    return original_facts(fetch(name), fetch, cik, accession, required=required, primary=name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--year", type=int)
    parser.add_argument("--submissions", type=Path)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    contact = os.getenv("SEC_USER_AGENT") or os.getenv("SEC_CONTACT_EMAIL")
    if not valid_contact(contact):
        parser.error("Configura un contacto SEC.")
    if not __debug__:
        parser.error("La prueba requiere las comprobaciones de Python.")
    folder, info = current_snapshot(args.root)
    validate(folder, info)
    if args.submissions and digest(args.submissions) != info["sources_sha256"]["submissions"]:
        parser.error("El archivo de presentaciones no es el de la versión solicitada.")
    year = args.year or int(info["as_of"][:4]) - 1
    totals = Counter()
    with tempfile.TemporaryDirectory() as tmp:
        cache = args.cache or Path(tmp)
        cache.mkdir(exist_ok=True)
        archive = ZipFile(args.submissions) if args.submissions else None
        try:
            for sic, code, acc, form, rows in sample(folder, year):
                try:
                    data = primary_inputs(rows)
                    report = document(code, acc, contact, cache, archive, inputs=data)
                    counts = verify_document(report, data)
                    totals.update(counts)
                    totals[form] += 1
                    print(sic, code, acc, form, counts["verified"], flush=True)
                except Exception as exc:
                    totals["failed"] += 1
                    print("Sin verificar", sic, code, acc, form, type(exc).__name__, str(exc)[:180], flush=True)
        finally:
            if archive:
                archive.close()
    print(year, totals)
    if not totals["verified"] or totals["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
