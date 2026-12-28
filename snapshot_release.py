"""Publish and install a complete SEC snapshot without committing data to Git."""
import hashlib
import json
import os
import re
from pathlib import Path
import tempfile
import zipfile

import pyarrow.parquet as pq
import requests

from annual_data import (ORIGINAL_ACCOUNTS, PRE_SECTOR_FIELDS, PRE_CHECK_FIELDS, ACCOUNTS, ACCOUNTS_V1, BALANCE_FIELDS,
                         BALANCE_FIELDS_V1, BASE_FIELDS, CATALOG_VERSION, FIELDS, FIELDS_V1, FIELDS_V3, PERIODS, filing_url)
from annual_sources import current_snapshot, snapshot_database
from ifrs_data import IFRS_ACCOUNTS
from statement_evidence import INDEX_FILE, INDEX_POLICY, SCHEMA
from precision_index import FILE as PRECISION_FILE, POLICY as PRECISION_POLICY, SCHEMA as PRECISION_SCHEMA
from sec_notes import MEMBERS, NAME as NOTES_NAME
from source_checks import DERIVED, DIRECT, VERIFICATION_POLICY
from quarter_evidence import PROOF
from filing_identity import ANNUAL_CLOSE, FOURTH
from joint_history import JOINT_FILE
import registrant_index
import panel_index
from coverage_audit import SEARCH_FILE, coverage_index
from financial_query import validate_revenue_confirmations

BASE = "https://github.com/mlozanoqf/edgar/releases"
FILES = ("issuers.parquet", "annual.parquet", "ifrs.parquet", "manifest.json")
BUNDLE = CATALOG_VERSION + ".zip"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def file_stamp(folder, info):
    """Detect local changes during the remote refresh TTL, without rehashing on each click."""
    names = list(FILES)
    for key, name in (("presentation", INDEX_FILE), ("search_sha256", SEARCH_FILE), ("cofilers", JOINT_FILE),
                      ("precision", PRECISION_FILE), ("registrants", registrant_index.FILE),
                      ("series_sha256", panel_index.FILE)):
        if info.get(key):
            names.append(name)
    stats = [(folder / name).stat() for name in names]
    return info["version"], tuple((s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns) for s in stats)


def validate(folder, info):
    accounts = {0: ORIGINAL_ACCOUNTS, 1: ACCOUNTS_V1, 2: ACCOUNTS}.get(info.get("sector_policy", 0))
    if not accounts:
        raise ValueError("Versión del catálogo sectorial desconocida.")
    expected = info["issuers"] * (info["last_year"] - info["first_year"] + 1) * len(PERIODS) * len(accounts)
    if (not info["observed"] or expected != info["expected"] or
            sum(info["statuses"].values()) != expected or tuple(info["periods"]) != PERIODS):
        raise ValueError("El manifiesto no corresponde a la cobertura del catálogo.")
    columns_needed = {0: BASE_FIELDS, 1: BASE_FIELDS + BALANCE_FIELDS_V1, 2: BASE_FIELDS + BALANCE_FIELDS}.get(info.get("balance_policy", 0))
    if not columns_needed:
        raise ValueError("Versión de controles de balance desconocida.")
    if info.get("history_policy"):
        columns_needed = PRE_CHECK_FIELDS if info.get("sector_policy") else PRE_SECTOR_FIELDS
    if info.get("verification_policy"):
        if info["verification_policy"] not in (1, 2, 3, VERIFICATION_POLICY):
            raise ValueError("La versión no tiene controles contables compatibles.")
        if not info.get("file_hashes"):
            raise ValueError("Faltan las huellas de los archivos verificados.")
        verified = info["verified"]
        if (verified["amounts"] != verified["direct"] + verified.get("calculated", 0)
                or verified["inputs"] < verified["amounts"] or verified["direct"] < info["observed"]):
            raise ValueError("El conteo de importes cotejados con SEC está incompleto.")
        columns_needed = {1: FIELDS_V1, 2: FIELDS_V3, 3: FIELDS_V3}.get(info["verification_policy"], FIELDS)
    if info.get("registrants"):
        entry = info["registrants"]
        path = folder / registrant_index.FILE
        with pq.ParquetFile(path) as file:
            if (entry["policy"] != registrant_index.POLICY or file.schema_arrow != registrant_index.SCHEMA
                    or file.metadata.num_rows != entry["rows"] or digest(path) != entry["sha256"]
                    or entry["roles"] - entry["secondary"] != entry["rows"]
                    or entry["participants"] != sorted(set(entry["participants"]))):
                raise ValueError("El índice de declarantes conjuntos difiere del manifiesto.")
    elif (folder / registrant_index.FILE).exists():
        raise ValueError("Falta la información de declarantes conjuntos en el manifiesto.")
    if info.get("presentation"):
        evidence = info["presentation"]
        with pq.ParquetFile(folder / INDEX_FILE) as parquet:
            if (evidence["policy"] not in ((INDEX_POLICY,) if info.get("verification_policy", 0) >= 4
                                            else (6, INDEX_POLICY)) or parquet.metadata.num_rows != evidence["rows"]
                    or parquet.schema_arrow != SCHEMA or digest(folder / INDEX_FILE) != evidence["sha256"]):
                raise ValueError("Índice de estados financieros incompatible.")
    if info.get("precision"):
        precision = info["precision"]
        sources = precision["archives"]
        with pq.ParquetFile(folder / PRECISION_FILE) as parquet:
            if (precision["policy"] not in (1, PRECISION_POLICY) or parquet.schema_arrow != PRECISION_SCHEMA
                    or not sources or parquet.metadata.num_rows != precision["rows"]
                    or precision["rows"] != sum(item["rows"] for item in sources.values())
                    or any(not NOTES_NAME.fullmatch(name) or item["rows"] < 0 or
                           not all(re.fullmatch("[a-f0-9]{64}", item[m]) for m in MEMBERS)
                           for name, item in sources.items())
                    or digest(folder / PRECISION_FILE) != precision["sha256"]):
                raise ValueError("Índice de precisión incompatible.")
    elif (folder / PRECISION_FILE).exists():
        raise ValueError("El índice de precisión no está en el manifiesto.")
    if "series_sha256" in info:
        series = folder / panel_index.FILE
        if digest(series) != info["series_sha256"]:
            raise ValueError("Cambió el índice de series completas.")
        panel_index.check_index(series, info)
    if info.get("search_sha256") and digest(folder / SEARCH_FILE) != info["search_sha256"]:
        raise ValueError("El índice de búsqueda no coincide con la versión verificada.")
    if info.get("cofilers"):
        other = info["cofilers"]
        with pq.ParquetFile(folder / JOINT_FILE) as parquet:
            if (digest(folder / JOINT_FILE) != other["sha256"]
                    or parquet.metadata.num_rows != expected // info["issuers"] * other["issuers"]
                    or set(columns_needed) - set(parquet.schema.names)):
                raise ValueError("El historial separado de declarantes está incompleto.")
    for file, rows, columns in [
        ("issuers.parquet", info["issuers"], ("cik", "company", "ticker", "sic", "sicDescription",
                                             "first_sec_filing", "foreign_forms")),
        ("annual.parquet", expected, columns_needed),
        ("ifrs.parquet", info["ifrs_rows"], columns_needed),
    ]:
        with pq.ParquetFile(folder / file) as parquet:
            if parquet.metadata.num_rows != rows or set(columns) - set(parquet.schema.names):
                raise ValueError(f"Versión incompleta en {file}.")
        if info.get("file_hashes") and digest(folder / file) != info["file_hashes"][file]:
            raise ValueError(f"Cambió el contenido verificado de {file}.")
    if info.get("issuer_hash_policy"):
        catalog = folder / "issuers.parquet"
        if info["issuer_hash_policy"] != 1 or "source_sha256" not in pq.read_schema(catalog).names:
            raise ValueError("Faltan huellas compatibles de las fuentes por emisor.")
        hashes = pq.read_table(catalog, columns=["source_sha256"])["source_sha256"].drop_null().to_pylist()
        if len(hashes) != info.get("issuer_hash_count") or any(
                not isinstance(h, str) or not re.fullmatch("[a-f0-9]{64}", h) for h in hashes):
            raise ValueError("Las huellas de las fuentes por emisor están incompletas.")


def audit_verified(folder, info):
    """Release gate on serialized data. Counts include H1 and 9M and both taxonomies."""
    if not info.get("verification_policy"):
        return
    actual = [0] * 11
    with snapshot_database("512MB") as db:
        if info["verification_policy"] >= 2:
            proof = db.execute("""
                SELECT * FROM read_parquet(?)
                WHERE coalesce(confirmation_tag, ytd_tag, confirmation_accession, confirmation_filed,
                               confirmation_ytd_accession, confirmation_ytd_filed) IS NOT NULL
            """, [str(folder / "annual.parquet")]).df()
            validate_revenue_confirmations(proof)
            if len(proof) != info["verified"].get("confirmed_revenue_quarters", 0):
                raise ValueError("El número de confirmaciones de ingresos no coincide con la verificación.")
        for name in ("annual", "ifrs"):
            values = db.execute("""
                SELECT count(value), count(*) FILTER (WHERE source_check=?),
                       count(*) FILTER (WHERE source_check=?), count(comparative_value),
                       count(reported_value) FILTER (WHERE value IS NOT NULL),
                       count(statement_file) FILTER (WHERE value IS NOT NULL) +
                       count(prior_statement_file) FILTER (WHERE value IS NOT NULL),
                       count(balance_layout) FILTER (WHERE value IS NOT NULL),
                       count(original_ytd_value) FILTER (WHERE value IS NOT NULL),
                       count(*) FILTER (WHERE value IS NOT NULL AND contains(balance_layout, '"stock_classes"')),
                       count(*) FILTER (WHERE status IN ('calculado_q4','calculado_acumulados')
                           AND value_evidence LIKE 'Acumulados sin cambios entre original y enmienda.%'),
                       count(*) FILTER (WHERE status='escala_acumulados_incompatible'),
                       count(*) FILTER (WHERE
                         (status='escala_acumulados_incompatible' AND (
                           value IS NOT NULL OR period NOT IN ('Q2','Q3','Q4') OR
                           cumulative_value IS NULL OR ytd_value IS NULL OR ytd_accession IS NULL OR
                           value_evidence IS NULL OR NOT starts_with(value_evidence, 'Cálculo descartado.'))) OR
                         (value IS NULL) <> (source_check IS NULL) OR
                         (value IS NOT NULL AND (
                           source_check IS DISTINCT FROM CASE WHEN status IN ('observado','observado_ifrs')
                               THEN ? ELSE ? END
                           OR (form LIKE '%/A' AND status IN ('calculado_q4','calculado_acumulados')
                               AND (value_evidence IS NULL OR NOT contains(value_evidence, accession)))
                           OR (comparative_value IS NOT NULL AND (comparative_filed IS NULL OR
                               comparative_filed <= filed OR comparative_filed > as_of OR comparative_url IS NULL
                               OR comparative_accession IS NULL OR comparative_accession=accession
                               OR value::DECIMAL(38,8)=comparative_value::DECIMAL(38,8)))
                           OR (original_ytd_value IS NOT NULL AND (
                               status NOT IN ('calculado_acumulados','calculado_q4')
                               OR ytd_accession IS DISTINCT FROM accession OR ytd_filed IS DISTINCT FROM filed
                               OR ytd_filing_url IS DISTINCT FROM filing_url OR value_evidence IS NULL
                               OR ytd_value IS NULL OR original_ytd_accession IS NULL OR original_ytd_accession=accession
                               OR original_ytd_filed IS NULL OR original_ytd_filing_url IS NULL
                               OR original_ytd_filed NOT BETWEEN ytd_end AND filed
                               OR original_ytd_value::DECIMAL(38,8)=ytd_value::DECIMAL(38,8)))
                           OR (reported_value IS NOT NULL AND (status<>'calculado_q4' OR period<>'Q4'
                               OR reported_tag IS NULL OR value_evidence IS NULL OR ytd_value::DECIMAL(38,8)=0
                               OR reported_value::DECIMAL(38,8) IS DISTINCT FROM annual_value::DECIMAL(38,8))))))
                FROM read_parquet(?)
            """, [DIRECT, DERIVED, DIRECT, DERIVED, str(folder / f"{name}.parquet")]).fetchone()
            if values[-1]:
                raise ValueError(f"Faltan controles de origen o de importes en {name}.")
            actual = [a+b for a, b in zip(actual, values)]
    keys = ("amounts", "direct", "calculated", "later_differences", "repeated_annual",
            "presentation_inputs", "balance_presentations", "revised_inputs", "stock_class_controls", "amended_residuals",
            "withheld_scale")
    if actual != [info["verified"].get(key, 0) for key in keys]:
        raise ValueError("El archivo no conserva todos los importes cotejados.")
    if info["verification_policy"] >= 4:
        from recovery_audit import audit_recoveries
        from registrant_audit import audit_registrants
        audit_recoveries(folder, info)
        audit_registrants(folder, info)


def audit_statements(folder):
    """Check every issuer before publication, without adding work to app startup."""
    with snapshot_database(None) as db:
        db.read_parquet(str(folder / "annual.parquet")).create_view("statements")
        columns = {r[0] for r in db.execute("DESCRIBE statements").fetchall()}
        recast = "original_ytd_value IS NOT NULL" if "original_ytd_value" in columns else "false"
        errors = db.execute(f"""
            SELECT count(*) FROM statements WHERE
                (value IS NOT NULL) <> (status IN ('observado', 'calculado_q4', 'calculado_balance', 'calculado_componentes', 'calculado_acumulados'))
                OR (value IS NOT NULL AND
                    (unit IS DISTINCT FROM 'USD' OR (tag IS NULL AND status <> 'calculado_balance' AND account <> 'bank_income') OR accession IS NULL OR "end" IS NULL
                     OR filed IS NULL OR filed > as_of OR "end" > filed))
                OR (form IN ('20-F','40-F','20-F/A','40-F/A') AND period <> 'FY')
                OR (form LIKE '10-K%' AND submissions_end IS NOT NULL AND
                    (form <> '10-K' OR reported_fp IS DISTINCT FROM 'FY' OR period NOT IN ('FY','Q4')
                     OR submissions_end = "end" OR period_evidence IS NULL
                     OR NOT (starts_with(period_evidence, '{ANNUAL_CLOSE} para ' || accession || '.')
                             OR (contains(period_evidence, 'Cierre XBRL ' || "end" || ' en ' || accession || '.')
                                 AND (value IS NULL OR entity_evidence IS NOT NULL)))))
                OR (form LIKE '10-K%' AND reported_fp = 'Q4' AND
                    (form <> '10-K' OR period NOT IN ('FY', 'Q4') OR period_evidence IS NULL OR
                     NOT starts_with(period_evidence, '{FOURTH} para ' || accession || '.')))
                OR (form LIKE '10-Q%' AND value IS NOT NULL AND
                    (reported_fp IS NULL OR
                        (reported_fp <> CASE period WHEN 'H1' THEN 'Q2' WHEN '9M' THEN 'Q3' ELSE period END
                         AND period_evidence IS NULL)))
                OR (form LIKE '10-Q%' AND reported_fp = 'FY' AND
                    (period_evidence IS NULL OR (form = '10-Q' AND period <> 'Q1'
                       AND NOT starts_with(period_evidence, '{PROOF} para ' || accession || '.'))
                     OR period NOT IN ('Q1', 'Q2', 'Q3', 'H1', '9M')))
                OR (status = 'calculado_q4' AND (
                    period <> 'Q4' OR annual_value IS NULL OR ytd_value IS NULL
                    OR ytd_accession IS NULL OR (ytd_accession = accession) <> ({recast})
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
    with snapshot_database(None) as db:
        db.read_parquet(str(folder / "ifrs.parquet")).create_view("international")
        bad = db.execute("""
            SELECT count(*) FROM (
                SELECT cik, fiscal_year FROM international GROUP BY cik, fiscal_year
                HAVING count(*) <> ? OR count(DISTINCT account) <> ?
                    OR count(DISTINCT unit) > 1 OR count(DISTINCT accession) > 1
                    OR count(DISTINCT "end") > 1 OR count(DISTINCT "start") > 1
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


def audit_cofilers(folder, info):
    """Never let a related registrant become part of the active sector grid."""
    meta = info["cofilers"]
    listed = set(pq.read_table(folder / "issuers.parquet", columns=["cik"]).column(0).to_pylist())
    with snapshot_database(threads=1) as db:
        db.read_parquet(str(folder / JOINT_FILE)).create_view("extra")
        groups = db.execute("""
            SELECT cik, count(*), count(DISTINCT (fiscal_year, account, period)),
                   count(value), count(source_check)
              FROM extra GROUP BY cik
        """).fetchall()
        valid = set(db.execute("""
            SELECT DISTINCT cik, fiscal_year, period FROM extra WHERE value IS NOT NULL
        """).fetchall())
    expected = (info["last_year"] - info["first_year"] + 1) * len(ACCOUNTS) * len(PERIODS)
    codes = {row[0] for row in groups}
    if (codes & listed or len(groups) != meta["issuers"] or sum(r[3] for r in groups) != meta["amounts"]
            or any(n != expected or unique != n or values != checked for _, n, unique, values, checked in groups)):
        raise ValueError("El historial separado contiene datos incompletos o duplicados.")
    linked = set()
    for primary, items in meta["links"].items():
        for item in items:
            code = item["cik"]
            if (primary not in listed or primary != item["joint_cik"] or code not in codes
                    or not re.fullmatch(r"\d{10}-\d{2}-\d{6}", item["joint_accession"])
                    or item["joint_filing_url"] != filing_url(code, item["joint_accession"])
                    or not item["joint_report_date"] <= item["joint_filed"] <= info["as_of"]
                    or item["joint_form"] not in ("10-K", "10-Q") or not item["earlier"]
                    or any((code, y, p) not in valid for y, p in item["earlier"])):
                raise ValueError("El vínculo entre declarantes no corresponde a los periodos disponibles.")
            linked.add(code)
    if linked != codes:
        raise ValueError("Falta el vínculo al informe conjunto de un declarante.")


def package(root, destination):
    folder, info = current_snapshot(root)
    validate(folder, info)
    audit_verified(folder, info)
    coverage = audit_statements(folder)
    companies, values, currencies = audit_ifrs(folder)
    if info.get("cofilers"):
        audit_statements((folder / JOINT_FILE).parent)
        audit_cofilers(folder, info)
    summary = os.getenv("GITHUB_STEP_SUMMARY")
    if summary:
        with Path(summary).open("a", encoding="utf-8") as output:
            output.write(f"IFRS anual · {companies:,} emisores · {values:,} importes · {currencies} monedas\n\n")
            output.write("### Ingresos trimestrales por etiqueta SEC\n\n")
            output.write("| Etiqueta | Estado | Emisores | Filas |\n|---|---|---:|---:|\n")
            for tag, status, issuers, rows in coverage:
                output.write(f"| {tag} | {status} | {issuers:,} | {rows:,} |\n")
    bundle = destination / BUNDLE
    with zipfile.ZipFile(bundle, "w") as archive, tempfile.TemporaryDirectory(dir=destination) as tmp:
        index = Path(tmp) / SEARCH_FILE
        coverage_index(folder).to_parquet(index, compression="zstd", index=False)
        archive.write(index, SEARCH_FILE)
        manifest = {**info, "search_sha256": digest(index)}
        if info.get("verification_policy", 0) >= 4 and info.get("sector_policy") == 2:
            series = Path(tmp) / panel_index.FILE
            panel_index.build_index(folder, info, series)
            manifest["series_sha256"] = digest(series)
            archive.write(series, panel_index.FILE)
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))
        for name in FILES:
            if name != "manifest.json":
                archive.write(folder / name, name)
        if info.get("cofilers"):
            archive.write(folder / JOINT_FILE, JOINT_FILE)
        if info.get("presentation"):
            archive.write(folder / INDEX_FILE, INDEX_FILE)
        if info.get("precision"):
            archive.write(folder / PRECISION_FILE, PRECISION_FILE)
        if info.get("registrants"):
            archive.write(folder / registrant_index.FILE, registrant_index.FILE)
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
            for name in (INDEX_FILE, SEARCH_FILE, JOINT_FILE, PRECISION_FILE, registrant_index.FILE, panel_index.FILE):
                if name in archive.namelist():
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


def series_file(folder, *, remote):
    """Use the bundled index or a verified asset for a release published before bundling.

    Never fetch a different cutoff, nor attempt a catalog-wide computation in Streamlit.
    A private local snapshot makes no network requests.
    """
    info = json.loads((folder / "manifest.json").read_text())
    version = info["version"]
    target = folder / panel_index.FILE
    if "series_sha256" in info:
        expected = info["series_sha256"]
        if digest(target) != expected:
            raise ValueError("El índice de series no coincide con el manifiesto.")
        panel_index.check_index(target, info)
        return target, expected
    if not remote or not re.fullmatch(r"[a-f0-9]{32}", version):
        raise ValueError("La carga local no incluye un índice de series verificable.")
    tag = "sec-" + version
    response = requests.get(f"https://api.github.com/repos/mlozanoqf/edgar/releases/tags/{tag}", timeout=(6, 15))
    response.raise_for_status()
    release = response.json()
    assets = [a for a in release["assets"] if a["name"] == panel_index.FILE]
    if release["tag_name"] != tag or len(assets) != 1:
        raise ValueError("No se ha publicado un índice para esta carga.")
    entry = assets[0]
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", entry.get("digest") or "") or not 0 < entry["size"] <= 32 * 1024**2:
        raise ValueError("Índice remoto sin huella verificable.")
    expected = entry["digest"].split(":")[1]
    if not target.is_file() or digest(target) != expected:
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            path = Path(tmp) / panel_index.FILE
            url = f"{BASE}/download/{tag}/{panel_index.FILE}"
            with requests.get(url, stream=True, timeout=(8, 30)) as download:
                download.raise_for_status()
                with path.open("wb") as out:
                    for chunk in download.iter_content(512 * 1024):
                        out.write(chunk)
                        if out.tell() > entry["size"]:
                            raise ValueError("El índice supera el tamaño publicado.")
            if path.stat().st_size != entry["size"] or digest(path) != expected:
                raise ValueError("El índice descargado no pasó la verificación.")
            panel_index.check_index(path, info)
            path.replace(target)
    panel_index.check_index(target, info)
    return target, expected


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
