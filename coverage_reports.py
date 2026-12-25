"""Compare the seven quarterly US GAAP accounts between two published SEC snapshots."""
import json
from pathlib import Path
import re
import subprocess
import tempfile

import duckdb

from annual_data import ACCOUNTS, BASIC
from annual_sources import current_snapshot
from financial_query import status_label
from snapshot_release import BUNDLE, install

LABELS = {
    "assets": "activos", "liabilities": "pasivos", "equity": "capital_controladora",
    "cash": "efectivo", "revenue": "ingresos", "operating_income": "utilidad_operativa",
    "net_income": "utilidad_neta_controladora",
}


def sector_report(db, years):
    """Measure all SIC codes, including industries with no eligible reports."""
    groups = db.execute("""
        WITH counts AS (
            SELECT coalesce(c.sic, 'Sin SIC') AS sic, c.sicDescription AS industria,
                   account, period='FY' AS annual, count(DISTINCT u.cik) AS emisores,
                   count(DISTINCT u.cik) FILTER (u.value IS NOT NULL) AS con_datos,
                   count(*) FILTER (u.accession IS NOT NULL) AS periodos_con_informe,
                   count(u.value) AS disponibles, count(*) FILTER (u.status='observado') AS reportados
            FROM after_full u JOIN cat c USING(cik)
            WHERE fiscal_year BETWEEN ? AND ? AND period IN ('FY','Q1','Q2','Q3','Q4')
              AND account IN (SELECT unnest(?))
            GROUP BY ALL
        )
        SELECT sic, industria, IF(annual,'Anual','Trimestral') AS frecuencia, account AS cuenta,
               emisores, con_datos, periodos_con_informe, disponibles, reportados,
               disponibles-reportados AS calculados, periodos_con_informe-disponibles AS sin_dato_en_informe
        FROM counts ORDER BY sic, frecuencia, cuenta
    """, [*years, list(ACCOUNTS)]).df()
    groups.cuenta = groups.cuenta.map(lambda k: ACCOUNTS[k][0])
    if (groups.sin_dato_en_informe < 0).any() or (groups.calculados < 0).any():
        raise ValueError("Cobertura sectorial inconsistente.")
    for field in ("sic", "industria"):
        groups[field] = groups[field].astype("string").str.replace(r"^(?=\s*[=+@-])", "'", regex=True)
    return groups


def reports(previous, current, destination):
    old, prior = previous
    folder, info = current
    last = int(info["as_of"][:4]) - 1
    first = last - 5
    if prior["as_of"] > info["as_of"] or any(
            m["first_year"] > first or m["last_year"] < last for m in (prior, info)):
        raise ValueError("Las fechas de las versiones impiden comparar seis ejercicios completos.")
    with duckdb.connect(config={"threads": 2, "memory_limit": "1500MB"}) as db:
        db.read_parquet(str(folder / "issuers.parquet")).create_view("cat")
        for name, path in (("before_data", old), ("after_data", folder)):
            db.read_parquet(str(path / "annual.parquet")).create_view("source_data", replace=True)
            db.execute(f"""
                CREATE TEMP TABLE {name} AS
                SELECT cik, account, fiscal_year, period, accession, "start", "end", tag, value,
                       status, filing_url, ytd_filing_url
                FROM source_data WHERE fiscal_year BETWEEN ? AND ?
                AND period IN ('Q1','Q2','Q3','Q4') AND account IN (SELECT unnest(?))
            """, [first, last, list(BASIC)])
        # Keep a new CIK in the coverage list without claiming its entire history was recovered.
        db.execute("""
            CREATE TEMP VIEW delta AS
            SELECT n.*, o.cik IS NOT NULL AS comparable, o.value AS old_value, o.tag AS old_tag,
                   o.status AS old_status, o.accession AS old_accession, o.filing_url AS old_url,
                   o."start" AS old_start, o."end" AS old_end,
                   CASE WHEN o.cik IS NULL OR o.value IS NOT DISTINCT FROM n.value THEN NULL
                        WHEN o.value IS NULL THEN 'Recuperado'
                        WHEN n.value IS NULL THEN 'Retirado' ELSE 'Modificado' END AS change
            FROM after_data n LEFT JOIN before_data o USING (cik, account, fiscal_year, period)
        """)
        counts = ", ".join(f"count(value) FILTER (account='{k}') AS {LABELS[k]}_de_24" for k in BASIC)
        cuts = [prior["as_of"], info["as_of"]]
        coverage = db.execute(f"""
            SELECT ticker, cik, ? AS corte_anterior, ? AS corte_actual,
                   CASE WHEN bool_and(comparable) THEN count(old_value) END AS disponibles_antes_de_168,
                   count(value) AS disponibles_ahora_de_168, 168-count(value) AS faltantes_de_168,
                   CASE WHEN bool_and(comparable) THEN count(*) FILTER (change='Recuperado') END
                       AS antes_faltantes_ahora_disponibles,
                   CASE WHEN bool_and(comparable) THEN count(*) FILTER (change='Retirado') END
                       AS antes_disponibles_ahora_en_blanco,
                   CASE WHEN bool_and(comparable) THEN count(*) FILTER (change='Modificado') END
                       AS importes_modificados,
                   {counts},
                   count(DISTINCT (fiscal_year,period)) FILTER (accession IS NOT NULL)
                       AS trimestres_con_informe_asignado_de_24
            FROM delta JOIN cat USING (cik) GROUP BY ticker,cik
            HAVING count(*)=168 AND count(DISTINCT (account,fiscal_year,period))=168
                 AND count(*) FILTER (comparable) IN (0,168)
            ORDER BY ticker
        """, cuts).df()
        db.read_parquet(str(folder / "annual.parquet")).create_view("after_full")
        if info.get("sector_policy"):
            sectors = sector_report(db, (first, last))
        changes = db.execute("""
            SELECT ticker, d.cik, d.fiscal_year AS ejercicio, d.period AS trimestre,
                   d.account AS cuenta, change AS cambio, ? AS corte_anterior, ? AS corte_actual,
                   old_value AS anterior_usd, d.value AS actual_usd, old_status AS estado_previo,
                   d.status AS estado_actual, old_tag AS etiqueta_previa, d.tag AS etiqueta_actual,
                   old_accession AS informe_previo, d.accession AS informe_actual,
                   old_start AS inicio_previo, old_end AS cierre_previo,
                   d."start" AS inicio_actual, d."end" AS cierre_actual, old_url AS fuente_previa,
                   d.filing_url AS fuente_actual, d.ytd_filing_url AS fuente_acumulado,
                   n.control_filing_url AS aviso_de_control, n.asset_check_tag AS control_activos,
                   n.cash_check_tag AS control_efectivo, n.balance_formula AS formula_pasivos
            FROM delta d JOIN cat USING (cik)
            JOIN after_full n USING (cik,account,fiscal_year,period)
            WHERE change IS NOT NULL ORDER BY ticker, ejercicio, trimestre, cuenta
        """, cuts).df()
    if coverage.cik.nunique() != info["issuers"] or len(coverage) != info["issuers"]:
        raise ValueError("Cobertura incompleta o claves repetidas en la comparación.")
    for change, column in (("Recuperado", "antes_faltantes_ahora_disponibles"),
                           ("Retirado", "antes_disponibles_ahora_en_blanco"),
                           ("Modificado", "importes_modificados")):
        actual = changes[changes.cambio == change].groupby("cik").size()
        if not coverage.cik.map(actual).fillna(0).eq(coverage[column].fillna(0)).all():
            raise ValueError("El resumen y los cambios individuales no coinciden.")
    changes.cuenta = changes.cuenta.map(lambda k: ACCOUNTS[k][0])
    for column in ("estado_previo", "estado_actual"):
        changes[column] = changes[column].map(status_label)
    destination.mkdir(exist_ok=True, parents=True)
    if info.get("sector_policy"):
        sectors.to_csv(destination / f"sectores-US-GAAP-{first}-{last}.csv", index=False, encoding="utf-8-sig")
    for name, table in (("cobertura-trimestral", coverage), ("cambios-trimestrales", changes)):
        # Tickers come from the public SEC directory and may be opened in spreadsheets.
        table["ticker"] = table.ticker.str.replace(r"^(?=\s*[=+@-])", "'", regex=True)
        table.to_csv(destination / f"{name}-US-GAAP-{first}-{last}.csv", index=False, encoding="utf-8-sig")


def download(tag, base):
    if not re.fullmatch(r"sec-[0-9a-f]{32}", tag):
        raise ValueError("Versión no válida.")
    directory = base / tag
    subprocess.run(["gh", "release", "download", tag, "-p", "current.json", "-p", BUNDLE,
                    "--dir", str(directory)], check=True)
    pointer = json.loads((directory / "current.json").read_text())
    if tag != "sec-" + pointer["version"]:
        raise ValueError("El manifiesto no corresponde a la versión solicitada.")
    root = directory / "installed"
    install(root, directory / BUNDLE, pointer)
    return current_snapshot(root)


if __name__ == "__main__":
    releases = json.loads(subprocess.check_output([
        "gh", "release", "list", "--limit", "30", "--exclude-drafts", "--exclude-pre-releases",
        "--json", "tagName,isLatest",
    ]))
    versions = [r["tagName"] for r in releases if r["tagName"].startswith("sec-")]
    if len(versions) < 2 or not any(r["isLatest"] and r["tagName"] == versions[0] for r in releases):
        raise ValueError("Se necesitan dos versiones consecutivas de la SEC.")
    with tempfile.TemporaryDirectory() as tmp:
        before = download(versions[1], Path(tmp))
        after = download(versions[0], Path(tmp))
        reports(before, after, Path("reports"))
    print(versions[0])
