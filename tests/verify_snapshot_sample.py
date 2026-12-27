"""Independently compare a deterministic sample of a release with SEC XBRL.

One lead accession for every SIC with financial facts in the chosen fiscal
year, plus all earlier inputs and required confirmations of derived quarters.
Requires a real SEC contact. Run with PYTHONPATH=. and a verified snapshot.
"""
import argparse
from collections import Counter, defaultdict
import os
from pathlib import Path
import tempfile
from zipfile import ZipFile

import duckdb
import pandas as pd

from annual_sources import current_snapshot, valid_contact
from build_annual_snapshot import download_file
from precision_index import DECIMALS, FILE as PRECISION_FILE, attach_precision
from snapshot_release import digest, validate
from source_facts import document_inputs, primary_inputs, linked_inputs
from filing_document import document as read_document, inline_set, original_facts
from verify_sec_filings import verify_document
import verify_registered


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


def document(cik, accession, contact, cache, submissions, *, inputs=()):
    return read_document(cik, accession, contact, cache, submissions, inputs=inputs, download_file=download_file)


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
    registry = verify_registered.reports(folder)
    with tempfile.TemporaryDirectory() as tmp:
        cache = args.cache or Path(tmp)
        cache.mkdir(exist_ok=True)
        archive = ZipFile(args.submissions) if args.submissions else None
        try:
            for sic, code, acc, form, rows in sample(folder, year):
                try:
                    counts = Counter()
                    for (source, _unit), data in document_inputs(rows).items():
                        if source in registry:
                            counts.update(verify_registered.verify_link(
                                registry[source], code, contact, cache, download_file, data))
                        else:
                            report = document(code, source, contact, cache, archive, inputs=data)
                            counts.update(verify_document(report, data))
                        counts["sources"] += 1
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
