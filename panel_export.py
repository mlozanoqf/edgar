"""One complete, balanced CSV and its observation-level evidence, in the same ZIP."""
from contextlib import contextmanager
import csv
from decimal import Decimal, InvalidOperation
from io import BytesIO, TextIOWrapper
from zipfile import ZIP_DEFLATED, ZipFile

from annual_data import ACCOUNTS, CALCULATED, CASH_FIELDS, COMPONENT_FIELDS, filing_url
from annual_sources import snapshot_database
from financial_query import status_label
from panel_selection import check_request
from source_checks import DERIVED, DIRECT


# Only the original financial file supplies numbers. Keep every operand used in a
# calculation and all filing identifiers, including the preceding accumulation.
IDENTITY = ("cik", "fiscal_year", "period", "account", "value", "unit", "accession", "start", "end",
            "status", "source_check", "taxonomy", "form", "filed", "tag", "context_ref")
LINKS = ("reported_fy", "reported_fp", "period_evidence", "value_evidence", "original_proof", "entity_evidence")
BALANCE = ("balance_formula", "balance_inputs", "balance_control", "current_value", "noncurrent_value",
           "balance_file", "balance_report", "balance_layout", "balance_check_tag", "balance_check_assets",
           "balance_check_equity", "balance_check_redeemable", "balance_check_assets_tag", "balance_corroboration",
           "balance_capitalization")
QUARTER = ("cumulative_value", "annual_value", "ytd_value", "ytd_accession", "ytd_start", "ytd_end",
           "ytd_filed", "ytd_filing_url", "ytd_tag")
SALES = ("statement_caption", "statement_tag", "statement_file", "statement_row", "sales_proof", "prior_sales_proof",
         "sales_basis_start", "sales_basis_value", "prior_statement_file", "prior_statement_row", "prior_statement_tag",
         "quarter_sale")
FLAGS = ("quality_flag", "comparative_value", "reported_value", "original_ytd_value")


@contextmanager
def csv_in(archive, name):
    with archive.open(name, "w", force_zip64=True) as stream:
        with TextIOWrapper(stream, encoding="utf-8-sig", newline="") as text:
            yield csv.writer(text, lineterminator="\n")


def safe_text(text):
    """Protect issuer-supplied labels in spreadsheets. Never rewrite a monetary token."""
    return "'" + text if text.lstrip().startswith(("=", "+", "-", "@")) else text


def source_rows(folder, selection, codes, fields):
    # Both incoming CIKs and temporal boundaries are bound parameters.
    accounts, periods = selection.accounts, selection.periods
    columns = ", ".join(f'"{field}"' for field in fields)
    q = f"""
        SELECT {columns} FROM read_parquet(?)
        WHERE value IS NOT NULL
          AND fiscal_year BETWEEN ? AND ?
          AND (period = 'FY' OR period IN ('Q1','Q2','Q3','Q4')) AND (period <> 'FY') = ?
          AND (fiscal_year > ? OR period >= ?) AND (fiscal_year < ? OR period <= ?)
          AND account IN ({','.join('?' for _ in accounts)})
          AND cik IN ({','.join('?' for _ in codes)})
    """
    with snapshot_database("128MB", threads=1) as db:
        cursor = db.execute(q, [str(folder / "annual.parquet"), periods[0][0], periods[-1][0],
                                selection.quarterly, *periods[0], *periods[-1], *accounts, *codes])
        while page := cursor.fetchmany(2048):
            yield from page


def panel_zip(folder, info, selection, companies):
    """Reject on any discrepancy. Never return a truncated company list or a partial ZIP."""
    accounts, periods = selection.accounts, selection.periods
    check_request(info, accounts, periods)
    if (info["version"] != selection.version or companies.empty
            or companies.cik.duplicated().any() or not set(companies.cik) <= selection.sources.keys()):
        raise ValueError("La selección de empresas cambió desde la consulta.")
    names = {r.cik: (safe_text(r.ticker), safe_text(r.company), r.sic)
             for r in companies[["cik", "ticker", "company", "sic"]].fillna("").itertuples()}
    positions = {a: i for i, a in enumerate(accounts)}
    slot = {p: i for i, p in enumerate(periods)}
    panel = {}
    fields = IDENTITY + LINKS
    if "assets" in accounts:
        fields += ("asset_check_tag", "asset_check_value")
    if "cash" in accounts:
        fields += CASH_FIELDS
    if "revenue" in accounts:
        fields += SALES
    if "liabilities" in accounts:
        fields += BALANCE
    if "bank_income" in accounts:
        fields += COMPONENT_FIELDS
    if selection.quarterly and any(ACCOUNTS[a][1] == "duration" for a in accounts):
        fields += QUARTER
    flags = FLAGS + (("balance_control",) if "liabilities" not in accounts else ())
    columns = fields + flags
    balance_control = columns.index("balance_control")
    ytd = fields.index("ytd_accession") if "ytd_accession" in fields else None
    ytd_tag = fields.index("ytd_tag") if ytd is not None else None
    file = BytesIO()
    with ZipFile(file, "w", compression=ZIP_DEFLATED, compresslevel=2) as archive:
        with csv_in(archive, "fuentes.csv") as evidence:
            evidence.writerow(["ticker", "cuenta", "estado_dato", "motivo", "revision", "filing_url",
                               "as_of", "source_version", *fields])
            for row in source_rows(folder, selection, names, columns):
                (cik, year, period, a, value, unit, accession, start, end,
                 status, check, taxonomy, form, filed, tag, _) = row[:len(IDENTITY)]
                if cik not in names or a not in positions or (year, period) not in slot:
                    raise ValueError("Una observación no pertenece a la selección.")
                key = (cik, year, period)
                src, begin, close = selection.sources[cik][slot[year, period]]
                calculated = status in CALCULATED
                if (unit != "USD" or taxonomy != "us-gaap" or not accession or not form or not filed
                        or not end or not end <= filed <= info["as_of"]
                        or (accession, end) != (src, close)
                        or start != (begin if ACCOUNTS[a][1] == "duration" else None)
                        or status != "observado" and not calculated
                        or check != (DERIVED if calculated else DIRECT)
                        or not calculated and not tag
                        or any(x is not None for x in row[len(fields):len(fields) + len(FLAGS)])
                        or row[balance_control] == "Diferencia con el desglose"):
                    raise ValueError("La cifra o el informe difiere del índice de series.")
                try:
                    valid = value and Decimal(value).is_finite()
                except InvalidOperation:
                    valid = False
                if not valid:
                    raise ValueError("Importe no válido.")
                if key not in panel:
                    panel[key] = [None] * len(accounts)
                if panel[key][positions[a]] is not None:
                    raise ValueError("Observación repetida en la descarga.")
                panel[key][positions[a]] = value
                detail = list(row[:len(fields)])
                if ytd is not None and detail[ytd] and not detail[ytd_tag]:
                    # Same convention as the issuer CSV for a subtraction of like tags.
                    detail[ytd_tag] = tag
                evidence.writerow([names[cik][0], ACCOUNTS[a][0], "Calculado" if calculated else "Reportado",
                                   status_label(status), "", filing_url(cik, accession), info["as_of"],
                                   selection.version, *detail])
        with csv_in(archive, "panel.csv") as output:
            output.writerow(["ticker", "cik", "company", "sic", "fiscal_year", "period", "start", "end", "unit",
                             *[ACCOUNTS[a][0] for a in accounts]])
            for cik, (ticker, company, sic) in names.items():
                for i, (year, period) in enumerate(periods):
                    values = panel.get((cik, year, period))
                    if not values or None in values:
                        raise ValueError("El panel no contiene todos los importes solicitados.")
                    _, begin, end = selection.sources[cik][i]
                    output.writerow([ticker, cik, company, sic, year, period, begin, end, "USD", *values])
    return file.getvalue()
