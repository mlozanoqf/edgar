"""Adapters for the SEC API and immutable financial Parquet snapshots."""
import hashlib
import json
import re
import threading
import time
from pathlib import Path

import duckdb
import pandas as pd
import requests

from ifrs_data import IFRS_FORMS, extract_ifrs, include_foreign_us_annual
from annual_data import CATALOG_VERSION, FORMS, extract_statements, missing_rows, statement_filings

TICKERS = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS = "https://data.sec.gov/submissions/"
COMPANYFACTS = "https://data.sec.gov/api/xbrl/companyfacts/"
DEFAULT_ROOT = Path(__file__).resolve().parent / ".annual_data"
SEC_REQUEST_LOCK = threading.Lock()
_last_request = 0.0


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
        return response.json()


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


def history(filing_data, first_year, load_page, forms=FORMS):
    # Include the previous fiscal closing date, including January year ends.
    filings = list(statement_filings(filing_data["recent"], forms))
    for page in filing_data["files"]:
        if page.get("filingTo", "9999") < f"{first_year-2:04d}-01-01":
            continue
        name = page["name"]
        if not re.fullmatch(r"CIK\d{10}-submissions-\d+\.json", name):
            raise ValueError("Nombre de archivo histórico SEC inesperado")
        filings.extend(statement_filings(load_page(name), forms))
    return filings


def live_rows(cik, years, accounts, as_of, contact, load=get_json, periods=("FY",), *, include_ifrs=False):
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
        metadata.update(sic=str(sub["sic"]) if sub.get("sic") else None, sicDescription=sub.get("sicDescription"))
        filings = history(sub["filings"], min(years), lambda name: load(SUBMISSIONS + name, contact),
                          FORMS | IFRS_FORMS if include_ifrs else FORMS)
        if include_ifrs:
            metadata["foreign_forms"] = foreign_history(filings, as_of)
        try:
            facts = load(f"{COMPANYFACTS}CIK{cik}.json", contact)
        except requests.HTTPError as exc:
            if exc.response.status_code == 404:
                return [row | metadata for row in missing_rows(cik, years, accounts, as_of, "sin_companyfacts", periods)]
            raise
        rows = extract_statements(cik, facts, filings, years, accounts, as_of, periods)
        if include_ifrs and metadata["foreign_forms"]:
            include_foreign_us_annual(cik, facts, filings, as_of, rows)
            rows.extend(extract_ifrs(cik, facts, filings, years, as_of))
        # Fingerprint the exact facts and filing index used by this live query.
        digest = hashlib.sha256(json.dumps([facts, sorted(filings)], sort_keys=True,
                                           separators=(",", ":")).encode()).hexdigest()
        for row in rows:
            row.update(metadata)
            row["source_sha256"] = digest
        return rows
    except requests.HTTPError as exc:
        reason = f"error_consulta_http_{exc.response.status_code}"
    except requests.RequestException:
        reason = "error_consulta_red"
    except (ValueError, TypeError, KeyError):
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
    with duckdb.connect(config={"threads": 2, "memory_limit": "192MB"}) as db:
        return db.execute("""
            SELECT * FROM read_parquet(?)
            WHERE cik IN (SELECT unnest(?)) AND fiscal_year IN (SELECT unnest(?))
            ORDER BY cik, fiscal_year, account
        """, [str(folder / "ifrs.parquet"), list(ciks), list(years)]).to_arrow_table().to_pandas(types_mapper=pd.ArrowDtype)


def snapshot_batches(folder, ciks, years, accounts, periods=("FY",), *, batch_rows=None):
    # Read the filtered columns in bounded batches, even for all years of an industry.
    # The builder writes a complete grid per CIK. A single scan thread keeps
    # adjacent company rows together for paged downloads without a global sort.
    with duckdb.connect(config={"threads": 1 if batch_rows else 2, "memory_limit": "192MB"}) as db:
        # Use bound IN lists for short filters. Four subquery joins can reorder
        # the grid by period, requiring extra reads to reconstruct issuer groups.
        if not len(years) or not len(accounts) or not len(periods):
            return
        where = " AND ".join(
            f"{field} IN ({', '.join('?' for _ in values)})"
            for field, values in (("fiscal_year", years), ("account", accounts), ("period", periods))
        )
        rel = db.execute(f"SELECT * FROM read_parquet(?) WHERE cik IN (SELECT unnest(?)) AND {where}",
                         [str(folder / "annual.parquet"), list(ciks), *years, *accounts, *periods])
        for batch in rel.to_arrow_reader(batch_rows or 16384):
            yield batch.to_pandas(types_mapper=pd.ArrowDtype)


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
    with duckdb.connect(config={"threads": 2, "memory_limit": "192MB"}) as db:
        return db.execute("""
            SELECT account, count(*) AS available, count(DISTINCT cik) AS issuers,
                   count(*) FILTER (WHERE status IN ('calculado_q4', 'calculado_balance')) AS calculated,
                   CASE WHEN count(tag) = count(*) AND min(tag) = max(tag) THEN min(tag) END AS single_tag
            FROM read_parquet(?)
            WHERE cik IN (SELECT unnest(?)) AND fiscal_year IN (SELECT unnest(?))
              AND period IN (SELECT unnest(?))
              AND (status = 'observado' OR (? AND status IN ('calculado_q4', 'calculado_balance')))
            GROUP BY account
        """, [str(folder / "annual.parquet"), list(ciks), list(years), list(periods), allow_calculated]).df()
