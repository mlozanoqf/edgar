"""Issuer windows are defined by actual observations before any quality filter."""
from dataclasses import dataclass

import pandas as pd

from annual_data import ACCOUNTS
from annual_sources import snapshot_database
from financial_query import table_for
from history_index import check_history
from panel_eligibility import eligible_sources
from panel_selection import check_request, fiscal_grid, label, select_panel

FIRST_YEAR = 2009


@dataclass(frozen=True)
class Query:
    accounts: tuple
    periods: tuple
    history: bool
    complete: bool

    @property
    def quarterly(self):
        return self.periods[0][1] != "FY"

    def validate(self, info):
        check_request(info, self.accounts, self.periods)
        first = max(info["first_year"], FIRST_YEAR)
        if self.periods[0][0] < first:
            raise ValueError("Solo se admiten ejercicios desde 2009.")
        if self.history and self.periods != fiscal_grid(first, info["last_year"], self.quarterly):
            raise ValueError("La descarga histórica debe consultar todo el historial disponible.")

    def slots(self):
        return pd.DataFrame([(y, p, i) for i, (y, p) in enumerate(self.periods)],
                            columns=["fiscal_year", "period", "slot"])


def counts(path, info, query):
    """One row per reporting CIK. Include reviewed amounts when locating both ends."""
    check_history(path, info)
    with snapshot_database("96MB", threads=1) as db:
        db.register("slots", query.slots())
        return db.execute("""
            SELECT cik, min(slot) AS lo, max(slot) AS hi, count(*) AS observed,
                   countif(estado_dato = 'Revisar') AS alerts
            FROM read_parquet(?) JOIN slots USING (fiscal_year, period)
            WHERE account IN (SELECT unnest(?)) GROUP BY cik
        """, [str(path), list(query.accounts)]).df()


def select_companies(info, query, catalog, index=None, path=None):
    """Return the exact universes for browsing and export, including each firm's bounds."""
    query.validate(info)
    if catalog.cik.isna().any() or catalog.cik.duplicated().any():
        raise ValueError("Catálogo de empresas inválido.")
    companies = catalog[["cik", "ticker", "company", "sic"]].copy()
    plan = None
    if query.complete and not query.history:
        plan = select_panel(index, info, query.accounts, query.periods)
        companies = companies.loc[companies.cik.isin(plan.sources)].copy()
        companies["observed"] = len(query.accounts) * len(query.periods)
        companies["alerts"] = 0
    else:
        stats = counts(path, info, query)
        companies = companies.merge(stats, on="cik", how="inner" if query.history else "left", validate="one_to_one")
        if query.complete:
            # Missing cells or a single alert anywhere in [first, last] veto the whole series.
            # Use precisely the same calendar, entity and unassigned-filing controls as a fixed range.
            good = companies.alerts.eq(0) & companies.observed.eq((companies.hi - companies.lo + 1) * len(query.accounts))
            windows = {r.cik: (r.lo, r.hi) for r in companies[good].itertuples()}
            allowed = eligible_sources(index, info, query.accounts, query.periods, windows)
            companies = companies[companies.cik.isin(allowed)].copy()
    if not query.history:
        companies["lo"], companies["hi"] = 0, len(query.periods) - 1
    cols = ["lo", "hi", "observed", "alerts"]
    companies[cols] = companies[cols].fillna(0).astype("int64")
    companies["rows"] = companies.hi - companies.lo + 1
    companies["missing"] = companies.rows * len(query.accounts) - companies.observed
    if (companies.missing < 0).any() or (query.complete and (companies.missing + companies.alerts).any()):
        raise ValueError("La cobertura no coincide con las cuentas y los periodos.")
    return companies.reset_index(drop=True), plan


def names_table(companies, query):
    names = companies[["ticker", "company", "sic", "cik"]].rename(
        columns={"ticker": "Ticker", "company": "Empresa", "sic": "SIC", "cik": "CIK"})
    names["SIC"] = names["SIC"].astype("string").str.zfill(4)
    if query.history:
        labels = {i: label(p) for i, p in enumerate(query.periods)}
        names.insert(2, "Desde", companies.lo.map(labels))
        names.insert(3, "Hasta", companies.hi.map(labels))
    if not query.complete:
        names["Faltantes"] = companies.missing
        names["Alertas"] = companies.alerts
    return names


def display_rows(path, info, query, companies):
    """Expand only the visible page, leaving a missing value at every actual gap."""
    query.validate(info)
    check_history(path, info)
    with snapshot_database("112MB", threads=1) as db:
        db.register("slots", query.slots())
        db.register("firms", companies[["cik", "ticker", "company", "lo", "hi"]])
        db.register("accounts", pd.DataFrame({"account": query.accounts}))
        frame = db.execute("""
            WITH grid AS (
                SELECT cik, ticker, company, slot, fiscal_year, period, account
                FROM firms JOIN slots ON slot BETWEEN lo AND hi CROSS JOIN accounts
            ), amounts AS (
                SELECT cik, fiscal_year, period, account, value, "start", "end", status,
                    revision, estado_dato, accession, control_report_date, name_at_close
                FROM read_parquet(?) WHERE cik IN (SELECT cik FROM firms)
                AND account IN (SELECT account FROM accounts)
            )
            SELECT * FROM grid LEFT JOIN amounts USING(cik, fiscal_year, period, account)
            ORDER BY ticker, slot
        """, [str(path)]).df()
    if (len(frame) != companies.rows.sum() * len(query.accounts)
            or frame.value.notna().sum() != companies.observed.sum()
            or frame.revision.notna().sum() != companies.alerts.sum()
            or frame.duplicated(["cik", "slot", "account"]).any()):
        raise ValueError("La tabla no coincide con la selección verificada.")
    frame["estado_dato"] = frame.estado_dato.fillna("Faltante")
    return frame


def display_table(frame, accounts):
    return table_for(frame, accounts, "Millones de USD")
