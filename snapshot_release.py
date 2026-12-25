"""Publish and install a complete SEC snapshot without committing data to Git."""
import hashlib
import json
import os
import re
from pathlib import Path
import tempfile
import zipfile

import duckdb
import pyarrow.parquet as pq
import requests

from annual_data import ORIGINAL_ACCOUNTS, PRE_SECTOR_FIELDS, ACCOUNTS, BALANCE_FIELDS, BALANCE_FIELDS_V1, BASE_FIELDS, CATALOG_VERSION, FIELDS, PERIODS
from annual_sources import current_snapshot
from ifrs_data import IFRS_ACCOUNTS

BASE = "https://github.com/mlozanoqf/edgar/releases"
FILES = ("issuers.parquet", "annual.parquet", "ifrs.parquet", "manifest.json")
BUNDLE = CATALOG_VERSION + ".zip"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate(folder, info):
    accounts = ACCOUNTS if info.get("sector_policy") else ORIGINAL_ACCOUNTS
    expected = info["issuers"] * (info["last_year"] - info["first_year"] + 1) * len(PERIODS) * len(accounts)
    if (not info["observed"] or expected != info["expected"] or
            sum(info["statuses"].values()) != expected or tuple(info["periods"]) != PERIODS):
        raise ValueError("El manifiesto no corresponde a la cobertura del catálogo.")
    columns_needed = {0: BASE_FIELDS, 1: BASE_FIELDS + BALANCE_FIELDS_V1, 2: BASE_FIELDS + BALANCE_FIELDS}.get(info.get("balance_policy", 0))
    if not columns_needed:
        raise ValueError("Versión de controles de balance desconocida.")
    if info.get("history_policy"):
        columns_needed = FIELDS if info.get("sector_policy") else PRE_SECTOR_FIELDS
    for file, rows, columns in [
        ("issuers.parquet", info["issuers"], ("cik", "company", "ticker", "sic", "sicDescription",
                                             "first_sec_filing", "foreign_forms")),
        ("annual.parquet", expected, columns_needed),
        ("ifrs.parquet", info["ifrs_rows"], columns_needed),
    ]:
        with pq.ParquetFile(folder / file) as parquet:
            if parquet.metadata.num_rows != rows or set(columns) - set(parquet.schema.names):
                raise ValueError(f"Versión incompleta en {file}.")


def audit_statements(folder):
    """Check every issuer before publication, without adding work to app startup."""
    with duckdb.connect(config={"threads": 2}) as db:
        db.read_parquet(str(folder / "annual.parquet")).create_view("statements")
        errors = db.execute("""
            SELECT count(*) FROM statements WHERE
                (value IS NOT NULL) <> (status IN ('observado', 'calculado_q4', 'calculado_balance', 'calculado_componentes', 'calculado_acumulados'))
                OR (value IS NOT NULL AND
                    (unit IS DISTINCT FROM 'USD' OR (tag IS NULL AND status <> 'calculado_balance' AND account <> 'bank_income') OR accession IS NULL OR "end" IS NULL
                     OR filed IS NULL OR filed > as_of OR "end" > filed))
                OR (form IN ('20-F','40-F','20-F/A','40-F/A') AND period <> 'FY')
                OR (form LIKE '10-Q%' AND reported_fp = 'FY' AND
                    (period_evidence IS NULL OR (form = '10-Q' AND period <> 'Q1')
                     OR period NOT IN ('Q1', 'Q2', 'Q3', 'H1', '9M')))
                OR (status = 'calculado_q4' AND (
                    period <> 'Q4' OR annual_value IS NULL OR ytd_value IS NULL
                    OR ytd_accession IS NULL OR ytd_accession = accession
                    OR CAST(ytd_end AS DATE) + 1 IS DISTINCT FROM CAST("start" AS DATE)
                    OR CAST(annual_value AS DECIMAL(38, 8)) - CAST(ytd_value AS DECIMAL(38, 8))
                       IS DISTINCT FROM CAST(value AS DECIMAL(38, 8))))
        """).fetchone()[0]
        if errors:
            raise ValueError(f"Se encontraron {errors} importes incompatibles con su fuente o periodo.")
        return db.execute("""
            SELECT coalesce(tag, 'Sin importe'), status, count(DISTINCT cik), count(*)
            FROM statements WHERE account = 'revenue' AND period IN ('Q1','Q2','Q3','Q4')
            GROUP BY 1, 2 ORDER BY 1, 2
        """).fetchall()


def audit_ifrs(folder):
    with duckdb.connect(config={"threads": 2}) as db:
        db.read_parquet(str(folder / "ifrs.parquet")).create_view("international")
        bad = db.execute("""
            SELECT count(*) FROM (
                SELECT cik, fiscal_year FROM international GROUP BY cik, fiscal_year
                HAVING count(*) <> ? OR count(DISTINCT account) <> ?
                    OR count(DISTINCT unit) > 1 OR count(DISTINCT accession) > 1
                    OR bool_or(period <> 'FY' OR taxonomy IS DISTINCT FROM 'ifrs-full'
                        OR (value IS NOT NULL) <> (status IN ('observado_ifrs','calculado_balance'))
                        OR (value IS NOT NULL AND (
                            accession IS NULL OR "end" IS NULL OR filed IS NULL OR filed > as_of
                            OR form IS NULL OR form NOT IN ('20-F','40-F','20-F/A','40-F/A')
                            OR (tag IS DISTINCT FROM account AND status <> 'calculado_balance') OR unit IS NULL OR NOT regexp_full_match(unit, '[A-Z]{3}')
                            OR (account IN (SELECT unnest(?))) <> ("start" IS NOT NULL))))
            )
        """, [len(IFRS_ACCOUNTS), len(IFRS_ACCOUNTS),
              [tag for tag, (_, kind) in IFRS_ACCOUNTS.items() if kind == "duration"]]).fetchone()[0]
        if bad:
            raise ValueError(f"Hay {bad} ejercicios IFRS con fuentes, unidades o periodos incompatibles.")
        return db.execute("""
            SELECT count(DISTINCT cik), count(value), count(DISTINCT unit)
            FROM international WHERE value IS NOT NULL
        """).fetchone()


def package(root, destination):
    folder, info = current_snapshot(root)
    validate(folder, info)
    coverage = audit_statements(folder)
    companies, values, currencies = audit_ifrs(folder)
    summary = os.getenv("GITHUB_STEP_SUMMARY")
    if summary:
        with Path(summary).open("a", encoding="utf-8") as output:
            output.write(f"IFRS anual · {companies:,} emisores · {values:,} importes · {currencies} monedas\n\n")
            output.write("### Ingresos trimestrales por etiqueta SEC\n\n")
            output.write("| Etiqueta | Estado | Emisores | Filas |\n|---|---|---:|---:|\n")
            for tag, status, issuers, rows in coverage:
                output.write(f"| {tag} | {status} | {issuers:,} | {rows:,} |\n")
    bundle = destination / BUNDLE
    with zipfile.ZipFile(bundle, "w") as archive:
        for name in FILES:
            archive.write(folder / name, name)
        if (folder / "revision.csv").is_file():
            archive.write(folder / "revision.csv", "revision.csv", compress_type=zipfile.ZIP_DEFLATED)
    pointer = {"version": info["version"], "catalog_version": CATALOG_VERSION,
               "sha256": digest(bundle), "as_of": info["as_of"]}
    (destination / "current.json").write_text(json.dumps(pointer))
    return info["version"]


def install(root, bundle, pointer):
    if not re.fullmatch("[a-f0-9]{32}", pointer["version"]):
        raise ValueError("Versión no válida.")
    if digest(bundle) != pointer["sha256"]:
        raise ValueError("El archivo de datos no pasó la verificación de integridad.")
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        stage = Path(temp)
        marker = stage / "current.json"
        marker.write_text(json.dumps(pointer))
        incoming = stage / pointer["version"]
        with zipfile.ZipFile(bundle) as archive:
            for name in FILES:
                archive.extract(name, incoming)
        folder, info = current_snapshot(stage)
        if any(info[key] != pointer[key] for key in ("as_of", "catalog_version")):
            raise ValueError("La versión recibida difiere del manifiesto.")
        validate(folder, info)
        target = root / info["version"]
        if target.exists():
            # A download for an already installed version means its local copy failed validation.
            # Keep the previous copy until the replacement is in place.
            backup = stage / "previous"
            target.rename(backup)
            try:
                folder.rename(target)
            except OSError:
                backup.rename(target)
                raise
        else:
            folder.rename(target)
        os.replace(marker, root / "current.json")


def refresh(root):
    response = requests.get(f"{BASE}/latest/download/current.json", params={"catalog": CATALOG_VERSION},
                            headers={"Cache-Control": "no-cache"}, timeout=(5, 15))
    response.raise_for_status()
    pointer = response.json()
    version = pointer["version"]
    if pointer["catalog_version"] != CATALOG_VERSION or not re.fullmatch("[a-f0-9]{32}", version):
        raise ValueError("Versión remota incompatible.")
    try:
        local = current_snapshot(root)
        if local and local[1]["version"] == version:
            validate(*local)
            return
    except (OSError, KeyError, ValueError):
        pass  # An obsolete or damaged cache must never prevent a verified install.
    with tempfile.TemporaryDirectory() as temp:
        bundle = Path(temp) / BUNDLE
        url = f"{BASE}/download/sec-{version}/{BUNDLE}"
        with requests.get(url, stream=True, timeout=(8, 90)) as response:
            response.raise_for_status()
            with bundle.open("wb") as output:
                for chunk in response.iter_content(1024 * 1024):
                    output.write(chunk)
        install(root, bundle, pointer)


if __name__ == "__main__":
    import sys
    print(package(Path(sys.argv[1]), Path.cwd()))
