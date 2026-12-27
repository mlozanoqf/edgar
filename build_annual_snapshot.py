"""Build and atomically activate an immutable Parquet version from official SEC archives."""
import argparse
import hashlib
import json
import os
import shutil
import tempfile
import time
import uuid
import zipfile
from collections import Counter
from datetime import date, datetime, timezone
from functools import partial
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from sector_data import SECTOR_ACCOUNTS
from ifrs_data import extract_ifrs, include_foreign_us_annual
from annual_data import ACCOUNTS, BASIC, CATALOG_VERSION, FIELDS, PERIODS, extract_statements, missing_rows
from annual_sources import (add_issuer_history, current_snapshot, DEFAULT_ROOT, TICKERS, foreign_history,
                            get_json, has_statement_filing, issuer_catalog, issuer_history,
                            issuer_source_hash, valid_contact, wait_for_sec)
from feed_alignment import Index, align
from source_checks import VERIFICATION_POLICY, flag_num_conflicts, verify_sources
import num_review
import filing_consistency
from period_evidence import FISCAL_POLICY
from statement_evidence import INDEX_FILE, INDEX_POLICY, prepare_index, read_index, save_originals
from filing_recovery import read_original, recover_originals
import sales_focus
import balance_focus
from precision_index import FILE as PRECISION_FILE, prepare_precision
from filing_identity import AMENDMENT
from joint_history import JOINT_FILE, build_joint_history, joint_candidates
from instance_inventory import Inventory
import registrant_index
import registrant_live
import registrant_scope

BULK = "https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip"
SUBS = "https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip"
SCHEMA = pa.schema([(k, pa.int32() if k == "fiscal_year" else pa.string()) for k in FIELDS])


class StatementWriter:
    """Bound Python object memory but keep the Parquet footer small for Streamlit."""
    def __init__(self, writer):
        self.writer = writer
        self.pending = []
        self.blocks = []
        self.size = 0

    def extend(self, rows):
        self.pending.extend(rows)
        if len(self.pending) >= 8192:
            self.flush()

    def flush(self, final=False):
        if self.pending:
            self.blocks.append(pa.Table.from_pylist(self.pending, schema=SCHEMA))
            self.size += len(self.pending)
            self.pending.clear()
        if self.size and (final or self.size >= 80_000):
            self.writer.write_table(pa.concat_tables(self.blocks))
            self.blocks.clear()
            self.size = 0


def download_file(url, contact, target):
    if not valid_contact(contact):
        raise ValueError("Se requiere un contacto SEC.")
    agent = contact if " " in contact else f"EDGAR Explorer ({contact})"
    for attempt in range(3):
        wait_for_sec()
        try:
            with requests.get(url, headers={"User-Agent": agent}, timeout=(15, 120), stream=True) as response:
                response.raise_for_status()
                with open(target, "wb") as output:
                    for chunk in response.iter_content(1024 * 1024):
                        output.write(chunk)
                return
        except requests.RequestException as exc:
            if attempt == 2 or (exc.response is not None and exc.response.status_code not in (429, 502, 503, 504)):
                raise
            retry = exc.response.headers.get("Retry-After") if exc.response is not None else None
            if retry and (not retry.isdigit() or int(retry) > 120):
                raise
            time.sleep(int(retry) if retry else 2 ** (attempt + 1))


def content_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def coverage_gap(rows, extra, filings, as_of):
    """Diagnose a wholly empty issuer over the entire release, never just the selected years."""
    for batch in (rows, extra):
        if any(r["value"] is not None and r["period"] not in ("H1", "9M") for r in batch):
            return None
    if rows[0]["status"] in {"sin_companyfacts", "sin_submissions", "cik_no_verificable", "cik_incompatible"}:
        return rows[0]["status"]
    if not has_statement_filing(filings, as_of):
        return "sin_formulario_compatible"
    if any(r["status"] == "moneda_ifrs_incompatible" for r in extra):
        return "moneda_ifrs_incompatible"
    if any(r["status"] == "cronologia_incompatible" for r in rows):
        return "cronologia_incompatible"
    if any(r["status"] == "unidad_incompatible" for r in rows):
        return "unidad_incompatible"
    return "sin_importes_verificados"


def check_direct_gaps(rows, facts, counts=None):
    """Look up gaps for every individual US GAAP tag in unprocessed Company Facts."""
    from decimal import Decimal

    direct = {k: tags[0] for k, (_, _, tags) in ACCOUNTS.items() if len(tags) == 1}
    direct["revenue"] = "Revenues"
    checks = {}
    fourth_labels = set()
    for row in rows:
        if (row["account"] not in direct or row["value"] is not None or not row["accession"]
                or row["status"] not in ("cuenta_ausente", "periodo_incompatible", "valor_ambiguo",
                                         "unidad_incompatible", "sin_base_q4_compatible")):
            continue
        if ACCOUNTS[row["account"]][1] == "duration" and not row["start"]:
            continue
        form = row["form"]
        if (row.get("period_evidence") or "").startswith(f"{AMENDMENT} para {row['accession']}."):
            form = form.removesuffix("/A")
        if row.get("reported_fp") == "Q4":
            fourth_labels.add(row["accession"])
        key = (row["accession"], form, row["filed"], row["start"], row["end"])
        checks.setdefault(direct[row["account"]], {})[key] = set()
    for tag, expected in checks.items():
        raw = facts.get("facts", {}).get("us-gaap", {}).get(tag, {}).get("units", {}).get("USD", [])
        for fact in raw:
            key = tuple(fact.get(k) for k in ("accn", "form", "filed", "start", "end"))
            if (key in expected and not fact.get("scenario") and not fact.get("segment")
                    and fact.get("fy") is not None and (fact.get("fp") in ("FY", "Q1", "Q2", "Q3")
                        or (fact.get("fp") == "Q4" and fact.get("accn") in fourth_labels))
                    and fact.get("val") is not None):
                expected[key].add(Decimal(str(fact["val"])))
        for key, values in expected.items():
            if len(values) == 1:
                raise ValueError(f"Falta un dato disponible en Company Facts · {tag}, informe {key[0]}, cierre {key[-1]}.")
    if counts is not None:
        counts["additional"] += sum(len(checks.get(direct[k], ())) for k in SECTOR_ACCOUNTS if k in direct)
        counts["basic"] += sum(len(checks.get(direct[k], ())) for k in BASIC)
    return sum(map(len, checks.values()))


def unassigned_closes(rows, filings, first, last, as_of):
    """Compare SEC Submissions to *assigned filings*, even when every amount is missing.

    An original and amendments for the same close count once. Report dates
    here are calendar dates. Unknown fiscal labels never create extra rows.
    """
    pending = {(form[:4], end) for _, form, end, filed in filings
               if form in ("10-K", "10-K/A", "10-Q", "10-Q/A")
               and filed <= as_of and f"{first}-01-01" <= end <= f"{last}-12-31"}
    if pending:
        for row in rows:
            # A rejected filing retains its accession for diagnosis, but has
            # no assigned year. Do not silently count it as resolved.
            if (row["accession"] and row.get("reported_fy") and row["account"] == "assets"
                    and row["period"] in ("Q1", "Q2", "Q3", "Q4")):
                family = row["form"][:4]
                pending.discard((family, row["end"]))
                pending.discard((family, row.get("submissions_end")))
    return sorted(pending)


def build(root, facts_path, subs_path, ticker_path, first, last, as_of, *,
          statement_index_path=None, presentation_archives=None, include_joint=False, precision=None,
          load_api=None, original_reader=None, calculations=None, registrants=None, check_report=None):
    if first > last or last > int(as_of[:4]) + 1:
        raise ValueError("Intervalo fiscal incompatible")
    root.mkdir(parents=True, exist_ok=True)
    version = uuid.uuid4().hex
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / version
        stage.mkdir()
        statement_index, presentation = None, None
        if statement_index_path:
            path = stage / INDEX_FILE
            shutil.copyfile(statement_index_path, path)
            statement_index = read_index(path)
            presentation = {"policy": INDEX_POLICY, "archives": presentation_archives or {},
                            "calculations": calculations or {},
                            "sha256": content_hash(path), "rows": pq.read_metadata(path).num_rows}
        precision_metadata = None
        if precision:
            source, precision_metadata = precision
            shutil.copyfile(source, stage / PRECISION_FILE)
            if content_hash(stage / PRECISION_FILE) != precision_metadata["sha256"]:
                raise ValueError("Cambió el índice de precisión de la SEC.")
        disputes = num_review.reviews(stage / PRECISION_FILE) if precision else {}
        closes = filing_consistency.fiscal_closes(stage / PRECISION_FILE) if precision and original_reader else {}
        verified = Counter()
        changed = set()
        recovery_counts = Counter()
        cofilers = None
        registry, membership = {}, None
        if registrants:
            source, membership = registrants
            copied = stage / registrant_index.FILE
            shutil.copyfile(source, copied)
            if content_hash(copied) != membership["sha256"] or membership["policy"] != registrant_index.POLICY:
                raise ValueError("Cambió la verificación de declarantes conjuntos.")
            registry = registrant_index.read(copied)
        tickers = json.loads(ticker_path.read_bytes())
        ciks = sorted({int(item["cik_str"]) for item in tickers.values()})
        years = range(first, last + 1)
        metadata = []
        issuer_hashes = {}
        unassigned = {}
        alignment = {}
        ifrs_count = 0
        gaps_checked = 0
        gap_counts = Counter()
        statuses = Counter()
        with (zipfile.ZipFile(facts_path) as facts_zip, zipfile.ZipFile(subs_path) as subs_zip,
              pq.ParquetWriter(stage / "ifrs.parquet", SCHEMA, compression="zstd") as foreign_writer,
              pq.ParquetWriter(stage / "annual.parquet", SCHEMA, compression="zstd") as writer):
            batch = StatementWriter(writer)
            international = StatementWriter(foreign_writer)
            for i, cik in enumerate(ciks, start=1):
                name = f"CIK{cik:010}.json"
                if name in subs_zip.NameToInfo:
                    sub = json.loads(subs_zip.read(name))
                    if int(sub["cik"]) != cik:
                        raise ValueError(f"Submissions incompatible para CIK {cik}")
                else:
                    sub = {}
                index = Index.read(sub, first, lambda page: json.loads(subs_zip.read(page)))
                facts = (json.loads(facts_zip.read(name), parse_float=str)
                         if name in facts_zip.NameToInfo and (load_api or has_statement_filing(index.reports, as_of))
                         else None)
                code = str(cik).zfill(10)
                if load_api:
                    original = index
                    index, facts = align(cik, index, facts, first, as_of, load_api, alignment)
                    if registrants and index is not original:
                        # A submission just added via the API was not in the
                        # full archive scan. Never assume it is a solo report.
                        item = alignment[code]["submissions"]
                        additions = {k: v for k, v in index.documents.items() if k[0] in item["confirmed"]}
                        try:
                            if (not check_report or len(additions) != len(item["confirmed"])
                                    or any(check_report(code, key, doc) is not None
                                           for key, doc in additions.items())):
                                raise ValueError("Sin comprobación individual del declarante.")
                        except (requests.RequestException, ValueError, OSError, KeyError):
                            index = original
                            item.update(confirmed=[], error="declarante_no_verificado")
                sub, filings, controls, accepted = index.issuer, index.reports, index.controls, index.accepted
                facts, roles = registrant_scope.resolve(code, facts, filings, as_of, registry.get(code))
                filings = registrant_scope.eligible_filings(filings, roles, code)
                relevant = registrant_scope.index_for(statement_index, roles, code, filings)
                metadata.append({"cik_str": cik, "sic": sub.get("sic"), "sicDescription": sub.get("sicDescription"),
                                 **issuer_history(sub, as_of)})
                if registrants:
                    metadata[-1]["scope_sha256"] = registrant_live.fingerprint(index.documents, as_of)
                extra = []
                if sub:
                    metadata[-1]["foreign_forms"] = foreign_history(filings, as_of)
                if not sub:
                    rows = missing_rows(cik, years, ACCOUNTS, as_of, "sin_submissions", PERIODS)
                elif not has_statement_filing(filings, as_of):
                    rows = missing_rows(cik, years, ACCOUNTS, as_of, "sin_formulario_compatible", PERIODS)
                elif facts is None:
                    rows = missing_rows(cik, years, ACCOUNTS, as_of, "sin_companyfacts", PERIODS)
                else:
                    extract = partial(extract_statements, cik, facts, filings, years, ACCOUNTS, as_of,
                                      accepted_at=accepted, controls=controls)
                    reader = partial(original_reader, submissions=subs_zip) if original_reader else None
                    rows, aligned = sales_focus.reconcile(extract(statement_index=relevant), facts, filings, relevant,
                                                          reader, lambda idx: extract(statement_index=idx),
                                                          recovery_counts, excluded=roles)
                    rows, sheets = balance_focus.reconcile(rows, facts, filings, relevant, reader,
                                                           lambda idx: extract(statement_index=idx),
                                                           recovery_counts, excluded=roles)
                    aligned.update(sheets)
                    if metadata[-1]["foreign_forms"]:
                        include_foreign_us_annual(cik, facts, filings, as_of, rows, relevant,
                                                  accepted_at=accepted)
                        extra = extract_ifrs(cik, facts, filings, years, as_of, accepted_at=accepted)
                        add_issuer_history(extra, sub, controls, as_of)
                    add_issuer_history(rows, sub, controls, as_of)
                    recovered = aligned | recover_originals(
                        cik, rows, facts, filings, as_of, relevant, counts=recovery_counts,
                        accepted_at=accepted, controls=controls,
                        read=reader)
                    if relevant is not statement_index:
                        for acc in recovered:
                            if acc in roles and roles[acc]["primary"] != code:
                                raise ValueError("No se puede aplicar el estado principal a un codeclarante.")
                            statement_index[acc] = relevant[acc]
                    changed.update(recovered)
                    issuer_hashes[f"{cik:010}"] = issuer_source_hash(
                        facts, filings, controls, sub, relevant, accepted, as_of, registrants=roles)
                    verified.update(verify_sources(cik, rows + extra, facts, filings, as_of,
                                                   statement_index=relevant, accepted_at=accepted,
                                                   controls=controls))
                    verified.update(registrant_scope.annotate(code, rows + extra, roles))
                    if code in disputes or code in closes:
                        check = filing_consistency.original_checks(
                            code, rows, disputes.get(code, {}), closes.get(code, {}), reader)
                        if check:
                            metadata[-1]["num_evidence"] = check
                        if check or code in disputes:
                            verified["num_conflict_alerts"] += flag_num_conflicts(
                                rows, disputes, confirmed=filing_consistency.accepted(code, check), counts=verified)
                    if extra:
                        international.extend(extra)
                        ifrs_count += len(extra)
                    if facts.get("cik") and int(facts["cik"]) == cik:
                        gaps_checked += check_direct_gaps(rows, facts, gap_counts)
                pending = unassigned_closes(rows, index.structured, first, last, as_of)
                if pending:
                    unassigned[f"{cik:010}"] = pending
                metadata[-1]["coverage_gap"] = coverage_gap(rows, extra, filings, as_of)
                statuses.update(row["status"] for row in rows)
                if i % 250 == 0 or i == len(ciks):
                    print(f"{i:,} / {len(ciks):,} emisores procesados", flush=True)
                batch.extend(rows)
            international.flush(final=True)
            batch.flush(final=True)
            if include_joint:
                cofilers = build_joint_history(stage, facts_zip, subs_zip, ciks, years, as_of, statement_index, SCHEMA,
                                              registry=registry)
                if cofilers:
                    cofilers["sha256"] = content_hash(stage / JOINT_FILE)
        if changed:
            save_originals(stage / INDEX_FILE, statement_index, changed)
            presentation.update(sha256=content_hash(stage / INDEX_FILE),
                                rows=pq.read_metadata(stage / INDEX_FILE).num_rows)
        if not statuses["observado"]:
            raise ValueError("Carga sin valores observados. Se conserva la versión anterior.")
        catalog = issuer_catalog(tickers, pd.DataFrame(metadata))
        catalog["source_sha256"] = catalog.cik.map(issuer_hashes)
        catalog.to_parquet(stage / "issuers.parquet", index=False)
        manifest = {
            "version": version, "catalog_version": CATALOG_VERSION, "as_of": as_of,
            "sector_policy": 2, "fiscal_policy": FISCAL_POLICY, "balance_policy": 2, "history_policy": 1,
            "verification_policy": VERIFICATION_POLICY, "verified": dict(verified), "presentation": presentation,
            "filing_recovery": dict(recovery_counts),
            "issuer_hash_policy": 1, "issuer_hash_count": len(issuer_hashes),
            "unassigned_xbrl": unassigned,
            "feed_alignment": alignment if load_api else None,
            "precision": precision_metadata,
            "cofilers": cofilers,
            "registrants": membership,
            "file_hashes": {name: content_hash(stage / name) for name in
                            ("annual.parquet", "ifrs.parquet", "issuers.parquet")},
            "checked_basic_gaps": gap_counts["basic"], "checked_direct_gaps": gaps_checked,
            "checked_sector_gaps": gap_counts["additional"], "built_at": datetime.now(timezone.utc).isoformat(), "first_year": first, "last_year": last,
            "periods": PERIODS, "issuers": len(ciks), "observed": statuses["observado"], "statuses": dict(statuses),
            "ifrs_rows": ifrs_count, "expected": len(ciks) * len(years) * len(ACCOUNTS) * len(PERIODS),
            "sources_sha256": {k: content_hash(p) for k, p in
                               [("companyfacts", facts_path), ("submissions", subs_path), ("tickers", ticker_path)]},
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2))
        stage.rename(root / version)
        pointer = Path(tmp) / "current.json"
        pointer.write_text(json.dumps({"version": version}))
        os.replace(pointer, root / "current.json")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--archives", type=Path, help="Carpeta con companyfacts.zip, submissions.zip y tickers.json")
    parser.add_argument("--statement-index", type=Path, help="Índice local de presentación de estados financieros SEC")
    parser.add_argument("--first-year", type=int, default=2009)
    parser.add_argument("--last-year", type=int)
    parser.add_argument("--as-of", type=date.fromisoformat, default=date.today())
    args = parser.parse_args()
    # Q1 can already be filed for the following fiscal year. Only filings through as_of qualify.
    last = args.last_year or (args.as_of.year + 1)
    with tempfile.TemporaryDirectory() as tmp:
        folder = args.archives or Path(tmp)
        path, archives, precision = args.statement_index, None, None
        load_api = original_reader = registrants = previous = check_report = None
        calculations = {}
        if not args.archives:
            contact = os.getenv("SEC_USER_AGENT") or os.getenv("SEC_CONTACT_EMAIL")
            if not valid_contact(contact):
                parser.error("Configure SEC_USER_AGENT o SEC_CONTACT_EMAIL.")
            load_api = partial(get_json, contact=contact)
            check_report = partial(registrant_live.check_report, contact=contact)
            original_reader = partial(read_original, cache=folder, contact=contact, download=download_file)
            for url, filename in [(BULK, "companyfacts.zip"), (SUBS, "submissions.zip")]:
                download_file(url, contact, str(folder / filename))
            (folder / "tickers.json").write_text(json.dumps(get_json(TICKERS, contact)))
            if not path:
                from snapshot_release import refresh, validate
                previous = None
                try:
                    previous = current_snapshot(args.root)
                    if not previous:
                        refresh(folder / "prior")
                        previous = current_snapshot(folder / "prior")
                    if previous:
                        validate(*previous)
                except (KeyError, ValueError, OSError, zipfile.BadZipFile):
                    previous = None
                    print("Sin índice previo utilizable. Se consultarán los archivos de la SEC.", flush=True)
                notes = folder / PRECISION_FILE
                proof = prepare_precision(notes, args.as_of, contact, previous)
                if proof:
                    precision = notes, proof
                path = folder / INDEX_FILE
                archives = prepare_index(path, args.as_of, lambda url, out: download_file(url, contact, out),
                                         previous=previous, notes=(proof or {}).get("archives", ()),
                                         contact=contact, calculations=calculations)
            listed = {item["cik_str"] for item in json.loads((folder / "tickers.json").read_bytes()).values()}
            joint = folder / registrant_index.FILE
            with (zipfile.ZipFile(folder / "submissions.zip") as archive,
                  zipfile.ZipFile(folder / "companyfacts.zip") as facts):
                related = dict(joint_candidates(facts, archive, listed, [args.first_year], args.as_of.isoformat()))
                tables = precision[1]["archives"] if precision else {}
                registrants = joint, registrant_index.prepare(
                    joint, archive, listed, args.as_of.isoformat(), contact, download_file, previous,
                    related=related, inventory=Inventory(facts, tables, contact, folder))
        result = build(args.root, folder / "companyfacts.zip", folder / "submissions.zip",
                       folder / "tickers.json", args.first_year, last, args.as_of.isoformat(),
                       statement_index_path=path, presentation_archives=archives, include_joint=True,
                       precision=precision, load_api=load_api, original_reader=original_reader,
                       calculations=calculations, registrants=registrants, check_report=check_report)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
