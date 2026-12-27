"""Describe every unfilled basic slot inside an issuer's own history.

An observed alternative is just evidence of another scope. This report never
copies an amount, modifies an accounting definition or labels a filing absent
because a particular tag could not be found.
"""
import pandas as pd

from annual_data import ACCOUNTS, BASIC
from annual_sources import snapshot_database
from financial_query import status_label
from sector_profiles import industry

# Stable keys for independent downloads. Each is intentionally a different
# concept from the requested basic series and retains its own caption.
RELATED = {
    "assets": ("net_assets",),
    "cash": ("bank_cash", "cash_only", "cash_equivalents", "cash_investments",
             "cash_with_restrictions", "cash_federal_funds"),
    "equity": ("total_equity", "partners_capital", "partners_consolidated", "members_equity", "net_assets"),
    "liabilities": ("current_liabilities", "noncurrent_liabilities"),
    "revenue": ("net_interest", "noninterest_income", "bank_total", "bank_income", "premiums",
                "investment_income", "fund_income", "interest_revenue", "interest_dividends", "brokerage",
                "lease_income", "operating_leases", "real_estate_revenue", "utility_revenue",
                "regulated_revenue", "goods_sales", "service_sales"),
    "operating_income": ("pretax", "pretax_before_investments", "continuing_income"),
    "net_income": ("profit_loss", "income_common", "limited_partner_income"),
}
IFRS = {"assets": "Assets", "liabilities": "Liabilities", "equity": "EquityAttributableToOwnersOfParent",
        "cash": "CashAndCashEquivalents", "revenue": "Revenue", "operating_income": "ProfitLossFromOperatingActivities",
        "net_income": "ProfitLossAttributableToOwnersOfParent"}
COLUMNS = ["cik", "ticker", "sic", "sector", "frecuencia", "ejercicio", "periodo", "cuenta", "clave",
           "estado", "observacion", "otras_series", "cuenta_ifrs", "moneda_ifrs",
           "comparativo_posterior", "anual_mismo_informe",
           "nueve_meses_contiguos", "inicio", "cierre", "informe", "publicado", "acceso", "fuente"]


def missing_cells(folder, history):
    """Bound memory by issuer batches. Preserve the unabridged annual and quarterly denominators."""
    expected = {(r["cik"], r["frecuencia"]): r["faltantes"] for r in history}
    codes = sorted({cik for cik, _ in expected})
    if len(expected) != 2 * len(codes) or len(expected) != len(history):
        raise ValueError("El resumen de faltantes no cubre las dos frecuencias de cada empresa.")
    pairs = [(k, other, ACCOUNTS[other][0]) for k, values in RELATED.items() for other in values]
    relations = pd.DataFrame(pairs, columns=["basic_key", "other_key", "other_name"])
    with snapshot_database("850MB", threads=1) as db:
        db.register("relations", relations)
        db.register("ifrs_map", pd.DataFrame(IFRS.items(), columns=["basic_key", "ifrs_key"]))
        db.read_parquet(str(folder / "ifrs.parquet")).create_view("native")
        db.read_parquet(str(folder / "annual.parquet")).create_view("panel")
        db.read_parquet(str(folder / "issuers.parquet")).create_view("catalog")
        for pos in range(0, len(codes), 384):
            batch = codes[pos:pos + 384]
            # As in history_page, include every intervening period, even if
            # the whole report is missing. Year-to-date inputs are not slots.
            cells = db.execute("""
                WITH base AS (
                    SELECT cik, fiscal_year, period, account, status, value, accession, reported_fy,
                           "start", "end", form, filed, filing_url, posterior_value,
                           (period='FY') AS annual, fiscal_year*4 +
                               CASE WHEN period='FY' THEN 0 ELSE right(period, 1)::INTEGER END AS seq,
                           accession IS NOT NULL AND reported_fy IS NOT NULL AS assigned
                    FROM panel WHERE cik BETWEEN ? AND ? AND account IN (SELECT unnest(?))
                          AND period IN ('FY','Q1','Q2','Q3','Q4')
                ), span AS (
                    SELECT * FROM base
                    QUALIFY seq BETWEEN min(seq) FILTER (assigned) OVER (PARTITION BY cik, annual)
                                    AND max(seq) FILTER (assigned) OVER (PARTITION BY cik, annual)
                ), gaps AS MATERIALIZED (
                    SELECT * FROM span WHERE value IS NULL
                ), other AS (
                    SELECT b.cik, b.fiscal_year, b.period, r.basic_key, b.accession, b."start", b."end",
                           string_agg(r.other_name, ' | ' ORDER BY r.other_key) AS names
                    FROM panel b JOIN relations r ON b.account=r.other_key
                    WHERE b.cik BETWEEN ? AND ? AND b.unit='USD' AND b.value IS NOT NULL
                          AND b.period IN ('FY','Q1','Q2','Q3','Q4')
                    GROUP BY ALL
                ), annual AS (
                    SELECT cik, fiscal_year, account, accession, "start", "end" FROM base
                    WHERE annual AND value IS NOT NULL
                ), international AS (
                    SELECT i.cik, i.fiscal_year, i.accession, i."start", i."end", m.basic_key, i.account, i.unit
                    FROM native i JOIN ifrs_map m ON i.account=m.ifrs_key
                    WHERE i.period='FY' AND i.value IS NOT NULL AND i.unit IS NOT NULL
                ), nine AS (
                    SELECT cik, fiscal_year, account, "start", "end" FROM panel
                    WHERE cik BETWEEN ? AND ? AND period='9M' AND value IS NOT NULL AND unit='USD'
                          AND account IN ('revenue','operating_income','net_income')
                )
                SELECT g.cik, c.ticker, c.sic, if(g.annual, 'Anual', 'Trimestral') AS frecuencia,
                       g.fiscal_year AS ejercicio, g.period AS periodo, g.account AS clave,
                       g.status AS estado, o.names AS otras_series,
                       i.account AS cuenta_ifrs, i.unit AS moneda_ifrs,
                       g.posterior_value IS NOT NULL AS comparativo_posterior,
                       CASE WHEN g.period='Q4' AND g.account IN ('revenue','operating_income','net_income')
                            THEN y.accession IS NOT NULL END AS anual_mismo_informe,
                       CASE WHEN g.period='Q4' AND g.account IN ('revenue','operating_income','net_income')
                                  AND g."start" IS NOT NULL THEN n."end" IS NOT NULL END AS nueve_meses_contiguos,
                       g."start" AS inicio, g."end" AS cierre, g.form AS informe, g.filed AS publicado,
                       g.accession AS acceso, g.filing_url AS fuente
                FROM gaps g JOIN catalog c USING(cik)
                LEFT JOIN other o ON o.cik=g.cik AND o.fiscal_year=g.fiscal_year AND o.period=g.period
                     AND o.basic_key=g.account AND o.accession=g.accession AND o."end"=g."end"
                     AND o."start" IS NOT DISTINCT FROM g."start"
                LEFT JOIN international i ON g.annual AND i.cik=g.cik AND i.fiscal_year=g.fiscal_year
                     AND i.basic_key=g.account AND i.accession=g.accession AND i."end"=g."end"
                     AND i."start" IS NOT DISTINCT FROM g."start"
                LEFT JOIN annual y ON y.cik=g.cik AND y.fiscal_year=g.fiscal_year AND y.account=g.account
                     AND y.accession=g.accession AND y."end"=g."end"
                LEFT JOIN nine n ON n.cik=g.cik AND n.fiscal_year=g.fiscal_year AND n.account=g.account
                     AND n."end"::DATE+1=g."start"::DATE AND (y."start" IS NULL OR y."start"=n."start")
                ORDER BY g.cik, g.fiscal_year, g.period, g.account
            """, [batch[0], batch[-1], list(BASIC), batch[0], batch[-1], batch[0], batch[-1]]).df()
            totals = cells.groupby(["cik", "frecuencia"]).size().to_dict()
            if (cells.duplicated(["cik", "ejercicio", "periodo", "clave"]).any()
                    or any(totals.pop((c, f), 0) != expected[c, f]
                           for c in batch for f in ("Anual", "Trimestral")) or totals):
                raise ValueError("El detalle de faltantes no coincide con el historial por empresa.")
            cells["cuenta"] = cells.clave.map({a: ACCOUNTS[a][0] for a in BASIC})
            cells["sector"] = cells.sic.map(industry)
            cells["observacion"] = cells.estado.map(status_label)
            cells.loc[cells.estado.eq("cuenta_ausente"), "observacion"] = "Sin importe compatible en el informe asignado"
            for field in ("ticker", "sic"):
                cells[field] = cells[field].astype("string").str.replace(r"^(?=\s*[=+@-])", "'", regex=True)
            yield cells[COLUMNS]


def write_missing(folder, history, target):
    total = 0
    with target.open("w", encoding="utf-8-sig", newline="") as output:
        for i, page in enumerate(missing_cells(folder, history)):
            page.to_csv(output, index=False, header=i == 0)
            total += len(page)
    if total != sum(row["faltantes"] for row in history):
        raise ValueError("Faltan observaciones en el archivo de revisión.")
    return total

