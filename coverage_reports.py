"""Compare SEC snapshots and publish coverage and review counts from the download path."""
import json
from pathlib import Path
import re
import subprocess
import tempfile

import pandas as pd

from annual_data import ACCOUNTS, BASIC, PERIODS, QUARTERS
from annual_sources import current_snapshot, snapshot_database, snapshot_pages
from financial_query import apply_policy, export_periods, reconciliations, status_label, validate_grid
from historical_coverage import (LABELS, PER_ACCOUNT, STATES, continuous_benchmark, historical_changes,
                                 historical_table, history_page)
from snapshot_release import BUNDLE, install


def basic_quality(folder, info, years, *, history=None):
    """Count the four mutually exclusive CSV states for each issuer, including empty panels."""
    issuers = pd.read_parquet(folder / "issuers.parquet", columns=[
        "ticker", "cik", "company", "sic", "first_sec_filing"])
    if issuers.empty or not issuers.cik.is_unique or issuers.cik.isna().any() or len(issuers) != info["issuers"]:
        raise ValueError("Catálogo incompleto en el control de calidad.")
    scan = years if history is None else range(info["first_year"], info["last_year"] + 1)
    summaries = []
    # The snapshot is grouped by CIK. Keep neighboring issuers together even
    # when the reader needs a second pass to complete a split issuer.
    for page in snapshot_pages(folder, sorted(issuers.cik), scan, BASIC, PERIODS, 64 if history is not None else 128):
        frame = apply_policy(page.merge(issuers, on="cik", validate="many_to_one"))
        checks = reconciliations(frame)
        codes = page.cik.unique()
        benchmark = page.loc[page.fiscal_year.isin(years)]
        for frequency, periods in (("Anual", ("FY",)), ("Trimestral", QUARTERS)):
            data = export_periods(frame, periods, checks)
            if history is not None:
                validate_grid(data, codes, scan, periods, BASIC)
                history.extend(history_page(data, frequency, info))
                data = data.loc[data.fiscal_year.isin(years)]
            validate_grid(data, codes, years, periods, BASIC)
            cells = len(periods) * len(years)
            totals = data.groupby(["cik", "estado_dato"]).size().unstack(fill_value=0)
            totals = totals.reindex(columns=list(STATES), fill_value=0).rename(columns=STATES)
            observed = benchmark.loc[benchmark.period.isin(periods)].groupby("cik").value.count()
            clean = data.value.notna() & data.revision.isna()
            totals["redondeo_compatible"] = (clean & data.get("redondeo_compatible", False)).groupby(data.cik).sum()
            per_account = clean.groupby([data.cik, data.account]).sum().unstack()[list(BASIC)]
            totals["frecuencia"] = frequency
            totals["periodos_por_cuenta"] = cells
            totals["esperados"] = len(BASIC) * cells
            totals["sin_alertas"] = totals.reportados + totals.calculados
            totals["disponibles"] = totals.sin_alertas + totals.revisar
            totals["serie_continua_sin_alertas"] = continuous_benchmark(data, frequency, info, totals, cells)
            if (not (totals.disponibles + totals.faltantes).eq(totals.esperados).all()
                    or not totals.disponibles.eq(observed).all()
                    or not totals.sin_alertas.eq(per_account.sum(axis=1)).all()):
                raise ValueError("El resumen de calidad difiere de las cifras o de las alertas del CSV.")
            per_account.columns = PER_ACCOUNT
            summaries.append(totals.join(per_account))
    counts = pd.concat(summaries).reset_index()
    if len(counts) != 2 * len(issuers) or counts.duplicated(["cik", "frecuencia"]).any():
        raise ValueError("Falta una frecuencia o un emisor en el resumen.")
    table = issuers.drop(columns="first_sec_filing").merge(counts, on="cik", validate="one_to_many")
    table["desde"], table["hasta"], table["corte"] = years[0], years[-1], info["as_of"]
    for field in ("ticker", "company", "sic"):
        table[field] = table[field].astype("string").str.replace(r"^(?=\s*[=+@-])", "'", regex=True)
    columns = ["ticker", "cik", "company", "sic", "frecuencia", "desde", "hasta", "corte",
               "periodos_por_cuenta", "esperados", "disponibles", "sin_alertas",
               *STATES.values(), "redondeo_compatible", *PER_ACCOUNT, "serie_continua_sin_alertas"]
    return table[columns].sort_values(["ticker", "frecuencia"], ignore_index=True)


def sector_report(db, years):
    """Measure all SICs over the full release, counting actual filing periods separately."""
    groups = db.execute("""
        WITH counts AS (
            SELECT CASE WHEN coalesce(c.sic, '') IN ('', '0', '0000') THEN 'Sin SIC' ELSE c.sic END AS sic,
                   CASE WHEN coalesce(c.sic, '') NOT IN ('', '0', '0000') THEN c.sicDescription END AS industria,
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
    with snapshot_database("1500MB") as db:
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
            sectors = sector_report(db, (info["first_year"], info["last_year"]))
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
    if info.get("verification_policy"):
        history = []
        quality = basic_quality(folder, info, range(first, last + 1), history=history)
        quarters = quality.loc[quality.frecuencia.eq("Trimestral")].set_index("cik")
        if not coverage.cik.map(quarters.disponibles).eq(coverage.disponibles_ahora_de_168).all():
            raise ValueError("La disponibilidad trimestral no coincide con el resumen de calidad.")
        quality.to_csv(destination / f"calidad-basicas-US-GAAP-{first}-{last}.csv",
                       index=False, encoding="utf-8-sig")
        full = f'{info["first_year"]}-{info["last_year"]}'
        historical_table(history, quality, info).to_csv(
            destination / f"historial-US-GAAP-{full}.csv", index=False, encoding="utf-8-sig")
        if info.get("verification_policy", 0) >= 4:
            from missing_evidence import write_missing
            from profile_audit import profile_table
            from coverage_audit import search_index
            from coverage_overview import company_guide, overview
            profiles = profile_table(folder, history, info)
            profiles.to_csv(destination / f"perfiles-US-GAAP-{full}.csv", index=False, encoding="utf-8-sig")
            overview(profiles, info["as_of"]).to_csv(
                destination / f"resumen-US-GAAP-{full}.csv", index=False, encoding="utf-8-sig")
            issuers = pd.read_parquet(folder / "issuers.parquet", columns=["cik", "coverage_gap"])
            company_guide(profiles, search_index(folder), issuers, info["as_of"]).to_csv(
                destination / f"catalogo-empresas-{full}.csv", index=False, encoding="utf-8-sig")
            write_missing(folder, history, destination / f"faltantes-US-GAAP-{full}.csv")
        overlap = f'{max(info["first_year"], prior["first_year"])}-{min(info["last_year"], prior["last_year"])}'
        historical_changes(previous, current).to_csv(
            destination / f"cambios-historicos-US-GAAP-{overlap}.csv", index=False, encoding="utf-8-sig")
    if info.get("sector_policy"):
        extent = f'{info["first_year"]}-{info["last_year"]}'
        sectors.to_csv(destination / f"sectores-US-GAAP-{extent}.csv", index=False, encoding="utf-8-sig")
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
