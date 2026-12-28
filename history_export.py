"""Write uneven histories or open fixed intervals while keeping exact USD tokens."""
from contextlib import ExitStack
from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd
import pyarrow.csv as pcsv

from annual_data import ACCOUNTS
from annual_sources import snapshot_database
from history_index import check_history
from panel_export import safe_text


def write_csv(archive, name, streams):
    """Convert record batches straight to a ZIP member. Never assemble an uncompressed CSV."""
    written = 0
    with archive.open(name, "w", force_zip64=True) as member:
        member.write(b"\xef\xbb\xbf")
        with ExitStack() as stack:
            writer = None
            for stream in streams:
                if writer is None:
                    options = pcsv.WriteOptions(quoting_style="needed")
                    writer = stack.enter_context(pcsv.CSVWriter(member, stream.schema, write_options=options))
                for batch in stream:
                    writer.write_batch(batch)
                    written += len(batch)
    return written


def panel_rows(db, query, firms):
    # Avoid a cross join of every account and slot. Only the wide CSV needs empty cells.
    values = ", ".join(f"""max(value) FILTER (account = '{key}') AS "{ACCOUNTS[key][0].replace('"', '""')}" """
                       for key in query.accounts)
    # An inconsistent close, repeated key or broken download must abort the ZIP.
    sql = f"""
        WITH wide AS (
            SELECT cik, slot, max("start") AS "start", max("end") AS "end", {values},
                   count(*) AS n, countif(estado_dato='Revisar') AS reviews,
                   count(DISTINCT account) AS distinct_accounts,
                   count(DISTINCT accession) AS filings, count(DISTINCT "end") AS closes,
                   count(DISTINCT "start") AS starts
            FROM amounts WHERE cik BETWEEN ? AND ?
            GROUP BY cik, slot
        )
        SELECT f.ticker, f.cik, f.company, f.sic, s.fiscal_year, s.period, w."start", w."end",
            CASE WHEN w.n != w.distinct_accounts OR w.filings != 1 OR w.closes != 1 OR w.starts > 1
                   OR sum(coalesce(w.n,0)) OVER (PARTITION BY f.cik) != f.observed
                   OR sum(coalesce(w.reviews,0)) OVER (PARTITION BY f.cik) != f.alerts
                 THEN error('El historial no corresponde a la selección.') ELSE 'USD' END AS unit,
            w.* EXCLUDE (cik, slot, "start", "end", n, reviews, distinct_accounts, filings, closes, starts)
        FROM firms f JOIN slots s ON s.slot BETWEEN f.lo AND f.hi
        LEFT JOIN wide w ON f.cik=w.cik AND s.slot=w.slot
        WHERE f.cik BETWEEN ? AND ?
        ORDER BY f.cik, s.slot
    """
    # Keep a wide history bounded in memory. Each CIK appears in exactly one batch.
    ordered = firms.sort_values("cik")
    batches = (ordered.rows.cumsum() * len(query.accounts)) // 1_200_000
    for _, group in ordered.groupby(batches, sort=False):
        bounds = [group.cik.iloc[0], group.cik.iloc[-1]]
        yield db.execute(sql, bounds * 2).to_arrow_reader(8192)


def history_zip(path, info, query, companies):
    query.validate(info)
    check_history(path, info)
    if (companies.empty or companies.cik.duplicated().any() or companies.lo.lt(0).any()
            or companies.hi.ge(len(query.periods)).any() or companies.lo.gt(companies.hi).any()
            or companies.rows.ne(companies.hi - companies.lo + 1).any()
            or companies.observed.ne(companies.rows * len(query.accounts) - companies.missing).any()
            or (query.complete and (companies.missing + companies.alerts).any())):
        raise ValueError("Selección incompatible con el historial.")
    firms = companies.copy()
    for column in ("company", "ticker"):
        firms[column] = firms[column].fillna("").map(safe_text)
    labels = pd.DataFrame([(k, ACCOUNTS[k][0]) for k in query.accounts], columns=["account", "cuenta"])
    out = BytesIO()
    with (snapshot_database("144MB", threads=1) as db,
          ZipFile(out, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive):
        db.register("slots", query.slots())
        db.register("firms", firms)
        db.register("labels", labels)
        db.read_parquet(str(path)).create_view("history")
        db.execute("""
            CREATE TEMP VIEW amounts AS
                SELECT h.*, s.slot, c.cuenta, f.ticker FROM history h
                JOIN slots s USING (fiscal_year,period) JOIN labels c USING (account)
                JOIN firms f USING (cik)
                WHERE s.slot BETWEEN f.lo AND f.hi
        """)
        rows = write_csv(archive, "panel.csv", panel_rows(db, query, firms))
        if rows != firms.rows.sum():
            raise ValueError("El panel no incluye todas las filas.")
        db.execute("""
            CREATE TEMP MACRO sec_url(code, adsh) AS
            ('https://www.sec.gov/Archives/edgar/data/' || CAST(code AS BIGINT) || '/' ||
             replace(adsh, '-', '') || '/' || adsh || '-index.htm')
        """)
        proof = db.execute("""
            SELECT ticker, cuenta, cik, fiscal_year, period, account, value, unit,
                CASE WHEN value IS NULL OR NOT isfinite(try_cast(value AS DOUBLE))
                        OR try_cast(value AS DOUBLE) IS NULL OR unit IS DISTINCT FROM 'USD'
                        OR taxonomy IS DISTINCT FROM 'us-gaap' OR accession IS NULL
                        OR "end" IS NULL OR filed IS NULL OR filed < "end" OR filed > ?
                        OR estado_dato NOT IN ('Reportado','Calculado','Revisar')
                        OR (estado_dato = 'Revisar') != (revision IS NOT NULL)
                     THEN error('Importe o fuente incompatible') ELSE estado_dato END AS estado_dato,
                revision, sec_url(cik, accession) AS filing_url, sec_url(cik, ytd_accession) AS ytd_filing_url,
                ? AS as_of, ? AS source_version,
                * EXCLUDE (slot, ticker, cuenta, cik, fiscal_year, period, account, value, unit, estado_dato, revision)
            FROM amounts
        """, [info["as_of"], info["as_of"], info["version"]]).to_arrow_reader(8192)
        actual = write_csv(archive, "fuentes.csv", [proof])
        if actual != firms.observed.sum():
            raise ValueError("Faltan importes en el archivo de fuentes.")
    return out.getvalue()
