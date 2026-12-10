"""Adapters for the SEC API and immutable annual Parquet snapshots."""
import hashlib
import json
import re
import threading
import time
from pathlib import Path

import duckdb
import pandas as pd
import requests

from annual_data import CATALOG_VERSION, annual_filings, extract_annual, missing_rows

TICKERS = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS = "https://data.sec.gov/submissions/"
COMPANYFACTS = "https://data.sec.gov/api/xbrl/companyfacts/"
DEFAULT_ROOT = Path(__file__).resolve().parent / ".annual_data"
SIC_PATH = Path(__file__).with_name("sec_sic_lookup.csv")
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


def live_catalog(contact):
    sic = pd.read_csv(SIC_PATH, usecols=["cik_str", "sic", "sicDescription"])
    return issuer_catalog(get_json(TICKERS, contact), sic)


def history(filing_data, first_year, load_page):
    # Include the previous fiscal closing date, including January year ends.
    filings = list(annual_filings(filing_data["recent"]))
    for page in filing_data["files"]:
        if page.get("filingTo", "9999") < f"{first_year-2:04d}-01-01":
            continue
        name = page["name"]
        if not re.fullmatch(r"CIK\d{10}-submissions-\d+\.json", name):
            raise ValueError("Nombre de archivo histórico SEC inesperado")
        filings.extend(annual_filings(load_page(name)))
    return filings


def live_rows(cik, years, accounts, as_of, contact, load=get_json):
    try:
        try:
            sub = load(f"{SUBMISSIONS}CIK{cik}.json", contact)
        except requests.HTTPError as exc:
            if exc.response.status_code == 404:
                return missing_rows(cik, years, accounts, as_of, "sin_submissions")
            raise
        if int(sub["cik"]) != int(cik):
            raise ValueError("CIK inconsistente en Submissions")
        filings = history(sub["filings"], min(years), lambda name: load(SUBMISSIONS + name, contact))
        try:
            facts = load(f"{COMPANYFACTS}CIK{cik}.json", contact)
        except requests.HTTPError as exc:
            if exc.response.status_code == 404:
                return missing_rows(cik, years, accounts, as_of, "sin_companyfacts")
            raise
        rows = extract_annual(cik, facts, filings, years, accounts, as_of)
        # Fingerprint the exact facts and filing index used by this live query.
        digest = hashlib.sha256(json.dumps([facts, sorted(filings)], sort_keys=True,
                                           separators=(",", ":")).encode()).hexdigest()
        for row in rows:
            row["source_sha256"] = digest
        return rows
    except requests.HTTPError as exc:
        reason = f"error_consulta_http_{exc.response.status_code}"
    except requests.RequestException:
        reason = "error_consulta_red"
    except (ValueError, TypeError, KeyError):
        reason = "respuesta_sec_invalida"
    return missing_rows(cik, years, accounts, as_of, reason)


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
                                         for name in ("issuers.parquet", "annual.parquet")):
        raise ValueError("La versión local está incompleta.")
    if info["catalog_version"] != CATALOG_VERSION:
        raise ValueError("La versión del catálogo requiere una carga nueva.")
    return folder, info


def snapshot_rows(folder, ciks, years, accounts):
    with duckdb.connect() as db:
        return db.execute("""
            SELECT * FROM read_parquet(?)
            WHERE cik IN (SELECT unnest(?)) AND fiscal_year IN (SELECT unnest(?))
              AND account IN (SELECT unnest(?))
            ORDER BY cik, fiscal_year, account
        """, [str(folder / "annual.parquet"), list(ciks), list(years), list(accounts)]).df()
