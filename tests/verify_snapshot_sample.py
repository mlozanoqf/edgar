"""Independently compare a deterministic sample of a release with SEC XBRL.

One accession for every SIC with financial facts in the chosen fiscal year.
Requires a real SEC contact. Run with PYTHONPATH=. and a verified snapshot.
"""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re
import tempfile
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import duckdb

from annual_sources import SUBMISSIONS, current_snapshot, get_json, valid_contact
from build_annual_snapshot import download_file
from snapshot_release import digest, validate
from verify_sec_filings import INSTANCE, annual_exhibit, verify_document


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
        for record in cursor.fetchall():
            row = dict(zip(keys, record))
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


def inline_set(body, fetch, *, required=()):
    """Join contexts and amounts only within the same accession's local exhibits."""
    if exhibit := annual_exhibit(body):
        return fetch(exhibit)
    root = ET.fromstring(body)
    present = {el.get("name") for el in root.findall(".//{*}nonFraction")
               if el.get("name", "").startswith(("us-gaap:", "ifrs-full:"))}
    # A cover document may include the contexts and only a few note facts.
    # Find an exhibit only when we still need facts from this same filing.
    if present and present.issuperset(required):
        return body
    names = set()
    for tr in root.findall(".//{*}tr"):
        label = " ".join("".join(tr.itertext()).lower().split())
        if "annual report" in label or "consolidated financial statements" in label:
            for link in tr.findall(".//{*}a"):
                name = link.get("href", "").split("#")[0]
                if re.fullmatch(r"[\w-][\w.-]*\.html?", name, re.I):
                    names.add(name)
    if len(names) == 1:
        extra = ET.fromstring(fetch(names.pop()))
        if not extra.findall(".//{*}nonFraction"):
            return body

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
        root.append(extra)
        return ET.tostring(root)
    return body


def original_facts(body, fetch, cik, accession, *, required=()):
    """Resolve a standalone instance only inside the same SEC filing directory."""
    try:
        data = inline_set(body, fetch, required=required)
    except ET.ParseError:
        if b"nonfraction" in body.lower():
            raise
    else:
        if b"nonfraction" in data.lower():
            return data
    directory = json.loads(fetch("index.json"))["directory"]
    path = f"/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}"
    if directory["name"] != path:
        raise ValueError("Directorio SEC ajeno al emisor o al informe.")
    names = [item["name"] for item in directory["item"]
             if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*-\d{8}\.xml", item["name"])]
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
        if not (re.fullmatch(r"(?:[\w-][\w.-]*\.html?|index\.json|[\w-][\w.-]*-\d{8}\.xml)", filename, re.I)
                and re.fullmatch(r"\d{10}-\d{2}-\d{6}", accession)):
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
    return original_facts(fetch(name), fetch, cik, accession, required=required)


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
