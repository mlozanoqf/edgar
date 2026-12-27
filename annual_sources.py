"""Adapters for the SEC API and immutable financial Parquet snapshots."""
from contextlib import contextmanager
import hashlib
import json
import re
import tempfile
import threading
import time
from pathlib import Path

import duckdb
import pandas as pd
import requests

from ifrs_data import IFRS_FORMS, extract_ifrs, include_foreign_us_annual
from annual_data import CATALOG_VERSION, CONFIRMATION_FIELDS, FORMS, extract_statements, missing_rows, statement_filings, filing_url
from source_checks import flag_num_conflicts, verify_sources
from filing_recovery import recover_originals
import registrant_scope
import registrant_live
import filing_consistency
from sector_data import BANK_DIFFERENCE

TICKERS = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS = "https://data.sec.gov/submissions/"
COMPANYFACTS = "https://data.sec.gov/api/xbrl/companyfacts/"
DEFAULT_ROOT = Path(__file__).resolve().parent / ".annual_data"
SEC_REQUEST_LOCK = threading.Lock()
_last_request = 0.0


@contextmanager
def snapshot_database(memory_limit="192MB", *, threads=2):
    """Give concurrent downloads and audits independent DuckDB spill files."""
    with tempfile.TemporaryDirectory(prefix="edgar-") as directory:
        options = {"threads": threads, "temp_directory": directory}
        if memory_limit:
            options["memory_limit"] = memory_limit
        with duckdb.connect(config=options) as db:
            # Publishing scripts reserve stdout for a single version identifier.
            db.execute("SET enable_progress_bar=false")
            yield db


def wait_for_sec():
    global _last_request
    with SEC_REQUEST_LOCK:
        time.sleep(max(0, .20 - (time.monotonic() - _last_request)))
        _last_request = time.monotonic()


def valid_contact(contact):
    return bool(re.search(r"[^\s()<>@]+@[^\s()<>@]+\.[^\s()<>@]+", contact or ""))


def get_json(url, contact):
    if not valid_contact(contact):
        raise ValueError("Se requiere un contacto SEC.")
    agent = contact if " " in contact else f"EDGAR Explorer ({contact})"
    for attempt in range(3):
        wait_for_sec()
        response = requests.get(url, headers={"User-Agent": agent}, timeout=(8, 40))
        if response.status_code in {429, 502, 503, 504} and attempt < 2:
            retry = response.headers.get("Retry-After", "")
            if retry and (not retry.isdigit() or int(retry) > 30):
                response.raise_for_status()
            time.sleep(int(retry) if retry else 2 ** attempt)
            continue
        response.raise_for_status()
        # Preserve decimal tokens as published. Passing a monetary fact
        # through a binary float can lose digits before it is verified.
        return response.json(parse_float=str)


def issuer_catalog(tickers, sic):
    companies = pd.DataFrame(tickers.values()).sort_values(["cik_str", "ticker"])
    issuers = companies.groupby("cik_str", as_index=False).agg(
        ticker=("ticker", " / ".join), company=("title", "first"))
    issuers = issuers.merge(sic, on="cik_str", how="left", validate="one_to_one")
    issuers["cik"] = issuers.pop("cik_str").astype(str).str.zfill(10)
    issuers["sic"] = pd.to_numeric(issuers["sic"], errors="coerce").astype("Int64").astype("string")
    return issuers.sort_values("ticker").reset_index(drop=True)


def live_catalog(contact, folder=None):
    # A locally installed dataset supplies the classification for whole-sector queries.
    tickers = get_json(TICKERS, contact)
    if folder:
        sic = pd.read_parquet(folder / "issuers.parquet", columns=["cik", "sic", "sicDescription"])
        sic["cik_str"] = sic.pop("cik").astype(int)
    else:
        sic = pd.DataFrame(columns=["cik_str", "sic", "sicDescription"])
    return issuer_catalog(tickers, sic)


def issuer_history(sub, as_of):
    """Bounds of the SEC index, never a proxy for legal incorporation or an IPO."""
    info = sub.get("filings", {})
    recent = info.get("recent", {})
    dates = list(recent.get("filingDate", []))
    dates.extend(page.get("filingFrom") for page in info.get("files", []))
    first = min((d for d in dates if d and d <= as_of), default=None)
    foreign = {form for form, filed in zip(recent.get("form", []), recent.get("filingDate", []))
               if form in ("20-F", "40-F") and filed <= as_of}
    return {"first_sec_filing": first, "foreign_forms": ", ".join(sorted(foreign)) or None}


def history(filing_data, first_year, load_page, forms=FORMS, *, controls=None, accepted_at=None, structured=None,
            documents=None):
    # Use the same historical window for a one-year panel and a full series.
    # An old 8-K control change or 10-K year label can still affect a later row.
    history_start = min(first_year, 2009) - 2
    def collect(block):
        if documents is not None and "isXBRL" in block and "primaryDocument" in block:
            for key in zip(*(block[k] for k in ("accessionNumber", "form", "reportDate", "filingDate",
                                                "isXBRL", "primaryDocument")), strict=True):
                acc, form, end, filed, xml, name = key
                if (form in registrant_live.FORMS and xml in (1, "1") and acc and end and filed
                        and "2008-01-01" <= end <= filed and documents.setdefault(key[:4], name) != name):
                    raise ValueError(f"Documento principal incompatible en {acc}.")
        if structured is not None and "isXBRL" in block:
            for form, end, filed, acc, xbrl in zip(*(block[k] for k in
                    ("form", "reportDate", "filingDate", "accessionNumber", "isXBRL")), strict=True):
                if (form in forms and end and filed and acc
                        and end <= filed and xbrl in (1, "1")):
                    structured.add((acc, form, end, filed))
        if accepted_at is not None and "acceptanceDateTime" in block:
            for acc, form, stamp in zip(block["accessionNumber"], block["form"],
                                        block["acceptanceDateTime"], strict=True):
                if acc and form in forms:
                    # Duplicated pages must agree before an acceptance time can break a tie.
                    if accepted_at.setdefault(acc, stamp) != stamp:
                        accepted_at[acc] = None
        if controls is not None and "items" in block:
            for acc, form, end, filed, items in zip(*(block[k] for k in
                    ("accessionNumber", "form", "reportDate", "filingDate", "items")), strict=True):
                if (form in ("8-K", "8-K/A") and "5.01" in (items or "").replace(" ", "").split(",")
                        and acc and end and filed and end <= filed):
                    controls.append((end, filed, acc))
        return list(statement_filings(block, forms))

    filings = collect(filing_data["recent"])
    for page in filing_data["files"]:
        if page.get("filingTo", "9999") < f"{history_start:04d}-01-01":
            continue
        name = page["name"]
        if not re.fullmatch(r"CIK\d{10}-submissions-\d+\.json", name):
            raise ValueError("Nombre de archivo histórico SEC inesperado")
        filings.extend(collect(load_page(name)))
    return filings


def has_statement_filing(filings, as_of):
    """Only a dated statement filing can provide a period. Index pages must be read first."""
    return any(form.removesuffix("/A") in ("10-K", "10-Q", "20-F", "40-F")
               and end <= filed <= as_of for _, form, end, filed in filings)


def add_issuer_history(rows, sub, controls, as_of):
    """Attribute observations to the name at close, and separate 8-K Item 5.01 intervals.

    A rename does not establish a control change. Conversely a filing announcing
    a change of control is a comparability warning, not a new incorporation date.
    """
    events = sorted({(end, acc) for end, filed, acc in controls if filed <= as_of})
    names = [(n["from"][:10], n["to"][:10], n["name"]) for n in sub.get("formerNames", [])
             if n.get("from") and n.get("to") and n.get("name")]
    if not names and not events:
        return
    last_former = max((end for _, end, _ in names), default="")
    current_name = sub.get("name")
    at_close = {}
    for row in rows:
        end = row["end"]
        if not end:
            continue
        if end not in at_close:
            candidates = {name for start, stop, name in names if start <= end <= stop}
            name = (next(iter(candidates)) if len(candidates) == 1
                    else current_name if end > last_former else None)
            date, acc = max((event for event in events if event[0] <= end), default=(None, None))
            at_close[end] = dict(name_at_close=name, control_report_date=date, control_accession=acc,
                                 control_filing_url=filing_url(row["cik"], acc) if acc else None)
        row.update(at_close[end])
        if row.get("confirmation_tag") and any(row["ytd_start"] <= event <= row["confirmation_filed"]
                                               for event, _ in events):
            row.update(dict.fromkeys(CONFIRMATION_FIELDS))
            row.update(status="cambio_control_confirmacion", value=None, tag=None, unit=None,
                       value_evidence=None, quality_flag=None)
            continue
        if (row["status"] in ("calculado_q4", "calculado_acumulados") and row["control_report_date"]
                and row["ytd_end"] < row["control_report_date"] <= end):
            row.update(status="cambio_control_t4" if row["period"] == "Q4" else "cambio_control_trimestre",
                       value=None, tag=None, unit=None, sales_proof=None, prior_sales_proof=None)


def issuer_source_hash(facts, filings, controls, sub, statement_index, accepted, as_of, *, registrants=None):
    """Same inputs for the SEC API and monthly files, independent of other issuers.

    Company Facts identifies the source response. The effective filing list,
    acceptance times, control notices and presentation evidence additionally
    identify the subset of reports available on the requested date.
    """
    eligible = sorted(r for r in filings if r[2] <= r[3] <= as_of)
    accessions = {r[0] for r in eligible}
    presentation = {a: statement_index[a] for a in accessions if statement_index and a in statement_index}
    times = {a: accepted[a] for a in accessions if a in accepted}
    events = sorted(r for r in controls if r[1] <= as_of)
    evidence = [facts, eligible, events, sub.get("name"), sub.get("formerNames", []), presentation, times]
    if registrants:
        evidence.append(registrants)
    return hashlib.sha256(json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def live_rows(cik, years, accounts, as_of, contact, load=get_json, periods=("FY",), *,
              include_ifrs=False, statement_index=None, registrants=None, certificate=None, check_report=None,
              num_reviews=None, num_evidence=None):
    try:
        try:
            sub = load(f"{SUBMISSIONS}CIK{cik}.json", contact)
        except requests.HTTPError as exc:
            if exc.response.status_code == 404:
                return missing_rows(cik, years, accounts, as_of, "sin_submissions", periods)
            raise
        if int(sub["cik"]) != int(cik):
            raise ValueError("CIK inconsistente en Submissions")
        metadata = issuer_history(sub, as_of)
        # Match issuer_catalog's numeric SIC key ("0100" and "100" are one industry).
        sic = str(sub.get("sic")).strip()
        metadata.update(sic=str(int(sic)) if re.fullmatch(r"[0-9]{1,4}", sic) else None,
                        sicDescription=sub.get("sicDescription"))
        controls, accepted, documents = [], {}, {}
        filings = history(sub["filings"], min(years), lambda name: load(SUBMISSIONS + name, contact),
                          FORMS | IFRS_FORMS if include_ifrs else FORMS, controls=controls, accepted_at=accepted,
                          documents=documents)
        if include_ifrs:
            metadata["foreign_forms"] = foreign_history(filings, as_of)
            # An entity with only fund notices or registration fees can have
            # a bulk facts file even when the Company Facts endpoint says 404.
            if not has_statement_filing(filings, as_of):
                return [row | metadata for row in
                        missing_rows(cik, years, accounts, as_of, "sin_formulario_compatible", periods)]
        try:
            facts = load(f"{COMPANYFACTS}CIK{cik}.json", contact)
        except requests.HTTPError as exc:
            if exc.response.status_code == 404:
                facts = None
            else:
                raise
        if check_report or load is get_json:
            from instance_inventory import missing_financials
            identified = facts if facts and facts.get("cik") else {}
            missing = missing_financials(identified, {a: end for a, _, end, day in documents if day <= as_of})
            registrants = registrant_live.complete(str(cik).zfill(10), documents, as_of, contact, registrants,
                                                   certificate, check_report or registrant_live.check_report,
                                                   missing=missing)
        facts, roles = registrant_scope.resolve(cik, facts, filings, as_of, registrants)
        filings = registrant_scope.eligible_filings(filings, roles, str(cik).zfill(10))
        if facts is None:
            return [row | metadata for row in missing_rows(cik, years, accounts, as_of, "sin_companyfacts", periods)]
        statement_index = registrant_scope.index_for(statement_index, roles, str(cik).zfill(10), filings)
        rows = extract_statements(cik, facts, filings, years, accounts, as_of, periods,
                                  statement_index=statement_index, accepted_at=accepted, controls=controls)
        if include_ifrs and metadata["foreign_forms"]:
            include_foreign_us_annual(cik, facts, filings, as_of, rows, statement_index, accepted_at=accepted)
            rows.extend(extract_ifrs(cik, facts, filings, years, as_of, accepted_at=accepted))
        add_issuer_history(rows, sub, controls, as_of)
        recover_originals(cik, rows, facts, filings, as_of, statement_index,
                          accepted_at=accepted, controls=controls)
        verify_sources(cik, rows, facts, filings, as_of, statement_index=statement_index, accepted_at=accepted,
                       controls=controls)
        registrant_scope.annotate(str(cik).zfill(10), rows, roles)
        code = str(cik).zfill(10)
        if num_evidence or (num_reviews and code in num_reviews):
            flag_num_conflicts(rows, num_reviews, confirmed=filing_consistency.accepted(code, num_evidence))
        digest = issuer_source_hash(facts, filings, controls, sub, statement_index, accepted, as_of,
                                    registrants=roles)
        for row in rows:
            row.update(metadata)
            row["source_sha256"] = digest
        return rows
    except requests.HTTPError as exc:
        reason = f"error_consulta_http_{exc.response.status_code}"
    except requests.RequestException:
        reason = "error_consulta_red"
    except (ValueError, TypeError, KeyError, ArithmeticError):
        reason = "respuesta_sec_invalida"
    return missing_rows(cik, years, accounts, as_of, reason, periods)


def foreign_history(filings, cutoff):
    forms = {form.split("/")[0] for _, form, end, filed in filings
             if form in IFRS_FORMS and end <= filed <= cutoff}
    return ", ".join(sorted(forms)) or None


def current_snapshot(root):
    pointer = root / "current.json"
    if not pointer.is_file():
        return None
    version = json.loads(pointer.read_text())["version"]
    if not re.fullmatch(r"[a-f0-9]{32}", version):
        raise ValueError("Identificador de versión incompatible")
    folder = root / version
    info = json.loads((folder / "manifest.json").read_text())
    if info["version"] != version or any(not (folder / name).is_file()
                                         for name in ("issuers.parquet", "annual.parquet", "ifrs.parquet")):
        raise ValueError("La versión local está incompleta.")
    if info["catalog_version"] != CATALOG_VERSION:
        raise ValueError("La versión del catálogo requiere una carga nueva.")
    return folder, info


def snapshot_ifrs(folder, ciks, years):
    # A global SQL sort of every wide XBRL row exceeds the bounded DuckDB
    # working set for long panels. Read once and sort the Arrow-backed frame.
    with snapshot_database(threads=1) as db:
        frame = db.execute("""
            SELECT * FROM read_parquet(?)
            WHERE cik IN (SELECT unnest(?)) AND fiscal_year IN (SELECT unnest(?))
        """, [str(folder / "ifrs.parquet"), list(ciks), list(years)]).to_arrow_table().to_pandas(types_mapper=pd.ArrowDtype)
    return frame.sort_values(["cik", "fiscal_year", "account"], ignore_index=True)


def selection_sql(**selection):
    """Use bound constants so Parquet can skip unrelated groups even for an industry."""
    clauses, params = [], []
    for field, values in selection.items():
        if field not in {"cik", "fiscal_year", "account", "period"}:
            raise ValueError("Filtro de estados financieros desconocido.")
        if not len(values):
            return "FALSE", []
        clauses.append(f"{field} = ?" if len(values) == 1
                       else f"{field} IN ({', '.join('?' for _ in values)})")
        params.extend(values)
    return " AND ".join(clauses), params


def snapshot_batches(folder, ciks, years, accounts, periods=("FY",), *, batch_rows=None):
    from precision_index import attach_precision
    # Read the filtered columns in bounded batches, even for all years of an industry.
    # The builder writes a complete grid per CIK. A single scan thread keeps
    # adjacent company rows together for paged downloads without a global sort.
    with snapshot_database(threads=1 if batch_rows else 2) as db:
        where, params = selection_sql(cik=ciks, fiscal_year=years, account=accounts, period=periods)
        rel = db.execute(f"SELECT * FROM read_parquet(?) WHERE {where}",
                         [str(folder / "annual.parquet"), *params])
        for batch in rel.to_arrow_reader(batch_rows or 16384):
            yield attach_precision(batch.to_pandas(types_mapper=pd.ArrowDtype), folder)


def snapshot_rows(folder, ciks, years, accounts, periods=("FY",)):
    batches = snapshot_batches(folder, ciks, years, accounts, periods)
    return pd.concat(batches, ignore_index=True).sort_values(["cik", "fiscal_year", "period", "account"])


def snapshot_pages(folder, ciks, years, accounts, periods, page_size):
    """Stream complete issuer grids for a ZIP without rereading the file for each page."""
    cells = len(years) * len(periods) * len(accounts)
    keys = ["cik", "fiscal_year", "period", "account"]
    remaining = set(ciks)
    if not cells or page_size < 1 or len(ciks) != len(remaining):
        raise ValueError("Selección de empresas, periodos o cuentas incompatible.")
    batches = snapshot_batches(folder, ciks, years, accounts, periods, batch_rows=page_size * cells)
    try:
        for frame in batches:
            codes = set(frame.cik.unique())
            if not codes <= remaining or frame.duplicated(keys).any():
                raise ValueError("El archivo contiene datos repetidos para la misma empresa, periodo y cuenta.")
            if len(frame) != len(codes) * cells:
                break  # An older or interleaved file may split an issuer across batches.
            remaining.difference_update(codes)
            yield frame
    finally:
        batches.close()
    pending = [cik for cik in ciks if cik in remaining]
    for offset in range(0, len(pending), page_size):
        group = pending[offset:offset + page_size]
        frame = snapshot_rows(folder, group, years, accounts, periods)
        if len(frame) != len(group) * cells or frame.duplicated(keys).any():
            raise ValueError("La consulta no contiene exactamente una fila por empresa, periodo y cuenta.")
        yield frame


def snapshot_coverage(folder, ciks, years, periods, allow_calculated=True):
    with snapshot_database() as db:
        where, params = selection_sql(cik=ciks, fiscal_year=years, period=periods)
        path = str(folder / "annual.parquet")
        # Keep the previous release readable during deployment.
        has_checks = "quality_flag" in db.read_parquet(path).columns
        bank = "bool_or(contains(quality_flag::VARCHAR, ?))" if has_checks else "FALSE"
        return db.execute(f"""
            SELECT account, count(*) AS available, count(DISTINCT cik) AS issuers,
                   string_agg(DISTINCT cik, ',' ORDER BY cik) AS issuer_ids,
                   count(*) FILTER (WHERE status IN ('calculado_q4', 'calculado_balance', 'calculado_componentes', 'calculado_acumulados')) AS calculated,
                   CASE WHEN count(tag) = count(*) AND min(tag) = max(tag) THEN min(tag) END AS single_tag,
                   coalesce({bank}, false) AS bank_difference
            FROM read_parquet(?)
            WHERE {where}
              AND (status = 'observado' OR (? AND status IN ('calculado_q4', 'calculado_balance', 'calculado_componentes', 'calculado_acumulados')))
            GROUP BY account
        """, [*([BANK_DIFFERENCE] if has_checks else []), path, *params, allow_calculated]).df()
