"""Index availability for all issuers and check monthly coverage by filing family."""
from pathlib import Path
import os
import json
from decimal import Decimal
import tempfile
import zipfile

import duckdb
import pandas as pd

from annual_data import ACCOUNTS, BASIC, PERIODS
from annual_sources import current_snapshot
from financial_query import status_label
from sector_data import BANK_SUM, SECTOR_ACCOUNTS, verified_bank_sum

SERIES = {
    "us_years": "US GAAP · anual",
    "us_quarters": "US GAAP · trimestral",
    "ifrs_years": "IFRS · anual",
}


def coverage_index(folder):
    """One count per issuer and fiscal year, independent of ticker aliases."""
    with duckdb.connect(config={"threads": 2, "memory_limit": "192MB"}) as db:
        db.read_parquet(str(folder / "annual.parquet")).create_view("domestic")
        db.read_parquet(str(folder / "ifrs.parquet")).create_view("international")
        return db.execute("""
            WITH by_period AS (
                SELECT cik, fiscal_year, period,
                       bool_or(account = 'revenue') AS has_revenue
                FROM domestic
                WHERE status IN ('observado', 'calculado_q4', 'calculado_balance', 'calculado_componentes', 'calculado_acumulados') AND period IN ('FY','Q1','Q2','Q3','Q4')
                GROUP BY cik, fiscal_year, period
            ), us AS (
                SELECT cik, fiscal_year, count(*) FILTER (period = 'FY') AS us_years,
                       count(*) FILTER (period <> 'FY') AS us_quarters,
                       count(*) FILTER (period = 'FY' AND has_revenue) AS revenue_years,
                       count(*) FILTER (period <> 'FY' AND has_revenue) AS revenue_quarters
                FROM by_period GROUP BY cik, fiscal_year
            ), intl AS (
                SELECT cik, fiscal_year, 1 AS ifrs_years, min(unit) AS currency,
                       max((account = 'Revenue')::INTEGER) AS ifrs_revenue
                FROM international WHERE status IN ('observado_ifrs', 'calculado_balance') GROUP BY cik, fiscal_year
            )
            SELECT cik, fiscal_year, coalesce(us_years, 0) AS us_years,
                   coalesce(us_quarters, 0) AS us_quarters, coalesce(ifrs_years, 0) AS ifrs_years,
                   coalesce(revenue_years, 0) AS revenue_years, coalesce(revenue_quarters, 0) AS revenue_quarters,
                   coalesce(ifrs_revenue, 0) AS ifrs_revenue, currency
            FROM us FULL OUTER JOIN intl USING (cik, fiscal_year)
        """).df()


def by_issuer(index, ciks, years):
    selected = index[index.fiscal_year.isin(years)]
    columns = [*SERIES, "revenue_years", "revenue_quarters", "ifrs_revenue"]
    return selected.groupby("cik")[columns].sum().reindex(ciks, fill_value=0)


def has_coverage(totals, quarterly):
    """At least one measured account. A missing cell and a reported zero are distinct."""
    if quarterly:
        return totals.us_quarters.gt(0)
    return totals.us_years.gt(0) | totals.ifrs_years.gt(0)


def other_periods(index, years, quarterly):
    """Prefer the selected interval, then the same frequency and the nearest verified fiscal year."""
    chosen = index.fiscal_year.between(years[0], years[-1])
    quarters = index.us_quarters.gt(0)
    annual = has_coverage(index, False)
    requested = quarters if quarterly else annual
    rank = pd.DataFrame({
        "cik": index.cik, "year": index.fiscal_year, "outside": ~chosen, "different": ~requested,
        "distance": (index.fiscal_year - index.fiscal_year.clip(years[0], years[-1])).abs(),
        "quarterly": quarters & (~annual | quarterly),
    })
    rank = rank[quarters | annual].sort_values(["outside", "different", "distance", "year"],
                                              ascending=[True, True, True, False])
    best = rank.drop_duplicates("cik")
    return {r.cik: (int(r.year), bool(r.quarterly))
            for r in best[best.outside | best.different].itertuples()}


def live_index(data):
    """Availability for one issuer from the actual API response at the selected cutoff."""
    reported = data[data.value.notna()]
    periods = reported.period
    return reported.assign(
        us_quarters=periods.isin(["Q1", "Q2", "Q3", "Q4"]),
        us_years=periods.eq("FY") & reported.taxonomy.eq("us-gaap"),
        ifrs_years=periods.eq("FY") & reported.taxonomy.eq("ifrs-full"),
    ).groupby(["cik", "fiscal_year"], as_index=False)[list(SERIES)].max()


def availability_notes(totals, quarterly, alternatives=None):
    """Label unavailable choices without relabeling annual facts."""
    notes = pd.Series("", index=totals.index)
    if quarterly:
        missing = totals.us_quarters.eq(0)
        notes.loc[missing] = "Sin trimestres"
        notes.loc[missing & totals.us_years.gt(0)] = "Solo anual"
        notes.loc[missing & totals.us_years.eq(0) & totals.ifrs_years.gt(0)] = "Solo anual IFRS"
    else:
        notes.loc[totals.us_years.eq(0) & totals.ifrs_years.eq(0)] = "Sin datos anuales"
        notes.loc[totals.us_years.eq(0) & totals.ifrs_years.gt(0)] = "Anual IFRS"
    notes.loc[totals[list(SERIES)].sum(axis=1).eq(0)] = "Sin datos en el intervalo"
    labels = notes[notes.ne("")].to_dict()
    if alternatives is not None:
        for cik in notes.index[totals[list(SERIES)].sum(axis=1).eq(0)]:
            if cik in alternatives:
                year, has_quarters = alternatives[cik]
                labels[cik] = f"Trimestres en {year}" if has_quarters else f"Anual en {year}"
            else:
                labels[cik] = "Sin cifras compatibles"
    return labels


def verify_downloads(folder, index, ciks, years):
    """Compare the search index with actual values, independent of its status predicates."""
    with duckdb.connect(config={"threads": 2, "memory_limit": "1GB"}) as db:
        for table, name in (("us", "annual"), ("intl", "ifrs"), ("catalog", "issuers")):
            db.read_parquet(str(folder / f"{name}.parquet")).create_view(table)
        # A count alone cannot catch a duplicate account replacing a missing one.
        db.execute("""
            CREATE TEMP TABLE periods AS
            SELECT cik, fiscal_year, period, count(*) AS cells,
                   bit_or(1::BIGINT << (list_position(?, account) - 1)) AS accounts,
                   count(value) AS amounts, min("end") AS closing,
                   count(value) FILTER (account IN (SELECT unnest(?))) AS basics,
                   count(value) FILTER (account = 'revenue') AS revenue,
                   min(accession) IS DISTINCT FROM max(accession)
                     OR min("end") IS DISTINCT FROM max("end")
                     OR min("start") IS DISTINCT FROM max("start") AS mixed
            FROM us GROUP BY cik, fiscal_year, period
        """, [list(ACCOUNTS), list(BASIC)])
        n, invalid, supplementary = db.execute("""
            SELECT count(*), count(*) FILTER (WHERE catalog.cik IS NULL OR mixed
                OR fiscal_year IS NULL OR fiscal_year NOT BETWEEN ? AND ?
                OR period IS NULL OR period NOT IN (SELECT unnest(?))
                OR cells <> ? OR accounts IS DISTINCT FROM ?),
                count(*) FILTER (WHERE amounts > 0 AND basics = 0 AND period NOT IN ('9M','H1'))
            FROM periods LEFT JOIN catalog USING(cik)
        """, [years[0], years[-1], list(PERIODS), len(ACCOUNTS), (1 << len(ACCOUNTS)) - 1]).fetchone()
        if invalid or n != len(ciks) * len(years) * len(PERIODS):
            raise ValueError("Cuadrícula incompleta, duplicada o con informes incompatibles.")
        # One close per fiscal period. Q4 shares the 10-K and is checked separately below.
        inversions = db.execute("""
            WITH closes AS (
                SELECT cik, fiscal_year, period, closing, 'US GAAP' AS basis FROM periods
                WHERE amounts > 0 AND period IN ('Q1','Q2','Q3','FY')
                UNION ALL
                SELECT cik, fiscal_year, period, min("end"), 'IFRS' FROM intl
                WHERE value IS NOT NULL GROUP BY cik, fiscal_year, period
            ), ordered AS (
                SELECT *, lag(closing) OVER (PARTITION BY cik, basis ORDER BY fiscal_year,
                    CASE WHEN period = 'FY' THEN 'Q4' ELSE period END) AS prior_close
                FROM closes
            ) SELECT count(*) FROM ordered WHERE closing IS NULL OR closing <= prior_close
                OR abs(year(closing::DATE) - fiscal_year) > 1
        """).fetchone()[0]
        if inversions:
            raise ValueError(f"Hay {inversions} cierres incompatibles con el orden fiscal de los informes.")
        mismatches = db.execute("""
            SELECT count(*) FROM us a JOIN us q USING (cik, fiscal_year, account)
            WHERE a.period = 'FY' AND q.period = 'Q4' AND a.form LIKE '10-K%'
                AND a.account IN (SELECT unnest(?))
                AND (a.value IS DISTINCT FROM q.value OR a.accession IS DISTINCT FROM q.accession
                     OR a."end" IS DISTINCT FROM q."end" OR a.unit IS DISTINCT FROM q.unit)
        """, [[key for key, (_, kind, _) in ACCOUNTS.items() if kind == "instant"]]).fetchone()[0]
        if mismatches:
            raise ValueError(f"Hay {mismatches} saldos de cierre distintos entre T4 y el 10-K anual.")
        if db.execute("""
            SELECT count(*) FROM intl LEFT JOIN catalog USING(cik)
            WHERE catalog.foreign_forms IS NULL OR fiscal_year IS NULL OR fiscal_year NOT BETWEEN ? AND ?
        """, [years[0], years[-1]]).fetchone()[0]:
            raise ValueError("Hay ejercicios IFRS fuera del catálogo o de la cobertura publicada.")
        actual = db.execute("""
            SELECT cik, fiscal_year, sum(fy) AS us_years, sum(q) AS us_quarters,
                   sum(intl_fy) AS ifrs_years, sum(fy_rev) AS revenue_years,
                   sum(q_rev) AS revenue_quarters, sum(intl_rev) AS ifrs_revenue
            FROM (
                SELECT cik, fiscal_year, (period = 'FY')::INT AS fy, (period <> 'FY')::INT AS q,
                       0 AS intl_fy, IF(period = 'FY', revenue, 0) AS fy_rev,
                       IF(period <> 'FY', revenue, 0) AS q_rev, 0 AS intl_rev
                FROM periods WHERE amounts > 0 AND period NOT IN ('H1','9M')
                UNION ALL
                SELECT cik, fiscal_year, 0, 0, 1, 0, 0, count(value) FILTER (account = 'Revenue')
                FROM intl WHERE value IS NOT NULL GROUP BY cik, fiscal_year
            ) GROUP BY cik, fiscal_year
        """).df()
    keys = ["cik", "fiscal_year"]
    expected = actual.set_index(keys).sort_index().astype(int)
    indexed = index.set_index(keys)[expected.columns].sort_index().astype(int)
    if not indexed.equals(expected):
        raise ValueError("La cobertura del buscador difiere de los importes descargables.")
    return actual, supplementary


def verify_search(index, actual, ciks, years):
    """Check every contiguous interval, both frequencies and all proposed alternatives offline."""
    annual = actual.us_years.gt(0) | actual.ifrs_years.gt(0)
    available = {False: set(zip(actual.cik[annual], actual.fiscal_year[annual])),
                 True: set(zip(actual.cik[actual.us_quarters.gt(0)], actual.fiscal_year[actual.us_quarters.gt(0)]))}
    universe = set(actual.cik)
    tested = 0
    for start in years:
        wanted = {True: set(), False: set()}
        for end in range(start, years[-1] + 1):
            span = range(start, end + 1)
            totals = by_issuer(index, ciks, span)
            for quarterly in (False, True):
                wanted[quarterly].update(cik for cik in universe if (cik, end) in available[quarterly])
                found = set(totals.index[has_coverage(totals, quarterly)])
                if found != wanted[quarterly]:
                    raise ValueError(f"Filtro de empresas incompatible con las descargas de {start}–{end}.")
                links = other_periods(index, span, quarterly)
                if (links.keys() != universe - found or
                        any((cik, year) not in available[q] for cik, (year, q) in links.items())):
                    raise ValueError(f"Alternativa fiscal sin respaldo para {start}–{end}.")
                tested += len(ciks)
    return tested


def lost_observations(folder, old_folder):
    """A newly reported quarter must not disguise the disappearance of an older one."""
    with duckdb.connect(config={"threads": 2, "memory_limit": "1GB"}) as db:
        for label, root in (("new", folder), ("old", old_folder)):
            for name in ("annual", "ifrs", "issuers"):
                db.read_parquet(str(root / f"{name}.parquet")).create_view(f"{label}_{name}")
        for name, standard in (("annual", "US GAAP"), ("ifrs", "IFRS")):
            yield from db.execute(f"""
                WITH lost AS (
                    SELECT cik, fiscal_year, period, account FROM old_{name}
                    WHERE value IS NOT NULL AND period NOT IN ('H1','9M')
                    EXCEPT
                    SELECT cik, fiscal_year, period, account FROM new_{name} WHERE value IS NOT NULL
                )
                SELECT ?, account, count(DISTINCT cik), count(*)
                FROM lost JOIN new_issuers USING (cik)
                WHERE fiscal_year BETWEEN ? AND ? GROUP BY account ORDER BY account
            """, [standard, *db.execute("SELECT min(fiscal_year), max(fiscal_year) FROM new_annual").fetchone()]).fetchall()


def audit_liabilities(folder):
    """Verify calculated balances and measure the rule against directly filed totals."""
    from decimal import Decimal
    import json

    reports = []
    with duckdb.connect(config={"threads": 2, "memory_limit": "512MB"}) as db:
        for name, taxonomy, account, current_tag, long_tag in (
                ("annual", "us-gaap", "liabilities", "LiabilitiesCurrent", "LiabilitiesNoncurrent"),
                ("ifrs", "ifrs-full", "Liabilities", "CurrentLiabilities", "NoncurrentLiabilities")):
            db.read_parquet(str(folder / f"{name}.parquet")).create_view("balances", replace=True)
            columns = {r[0] for r in db.execute("DESCRIBE balances").fetchall()}
            if "balance_inputs" not in columns:
                if db.execute("SELECT count(*) FROM balances WHERE status='calculado_balance'").fetchone()[0]:
                    raise ValueError("Falta el desglose de pasivos calculados.")
                continue
            redeemable = "balance_check_redeemable" if "balance_check_redeemable" in columns else "NULL"
            rows = db.execute(f"""
                SELECT cik, accession, account, period, value, unit, status, taxonomy, tag,
                       balance_inputs, balance_formula, current_value, noncurrent_value, balance_check_assets,
                       balance_check_equity, balance_check_tag, balance_control, "start", "end", filed, as_of, {redeemable}
                FROM balances WHERE status = 'calculado_balance' OR balance_inputs IS NOT NULL
            """).fetchall()
            seen, covered = set(), set()
            exact = different = derived = 0
            for (cik, acc, key, period, val, unit, status, tax, tag, inputs, formula, current, long_term,
                 assets, equity, equity_tag, control, start, end, filed, cutoff, redeemable_value) in rows:
                source = (cik, acc)
                if (not all((acc, val, unit, inputs, current, long_term, assets, equity, end, filed, cutoff))
                        or key != account or tax != taxonomy or start is not None or not end <= filed <= cutoff):
                    raise ValueError(f"Falta la fuente del balance de {cik} en {acc}.")
                parts = json.loads(inputs)
                components = list(parts)
                valid = components == [current_tag, long_tag]
                if taxonomy == "us-gaap":
                    other = {"OtherLiabilitiesNoncurrent", "DeferredIncomeTaxesAndOtherLiabilitiesNoncurrent",
                             "DeferredTaxAndOtherLiabilitiesNoncurrent"}
                    valid |= (components[:2] == [current_tag, "LongTermDebtNoncurrent"] and len(parts) >= 3
                              and components[2] in other and set(components[3:]) <= {
                                  "OperatingLeaseLiabilityNoncurrent", "FinanceLeaseLiabilityNoncurrent"})
                    valid |= components == [current_tag] and Decimal(long_term) == 0
                    valid |= components == [current_tag, "LongTermDebtNoncurrent", "LiabilitiesOtherThanLongtermDebtNoncurrent"]
                    valid |= components == [current_tag, "LongTermDebtNoncurrent",
                                             "DeferredTaxAndOtherLiabilitiesNoncurrent", "OtherLiabilitiesNoncurrent"]
                    valid |= (components[:2] == [current_tag, "LongTermDebtAndCapitalLeaseObligations"]
                              and ((len(parts) == 3 and components[2] in other)
                                   or components[2:] == ["OtherLiabilitiesNoncurrent", "DeferredIncomeTaxLiabilitiesNet"]))
                    equity_tags = {"StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"}
                else:
                    valid &= redeemable_value is None
                    equity_tags = {"Equity"}
                separate = Decimal(redeemable_value) if redeemable_value is not None else Decimal(0)
                subtotal = sum(Decimal(v) for v in parts.values())
                calculated = status == "calculado_balance"
                matches = subtotal == Decimal(val)
                expected = "Calculado y conciliado" if calculated else ("Coincide" if matches else "Diferencia con el desglose")
                if (not valid or equity_tag not in equity_tags or formula != " + ".join(parts)
                        or any(Decimal(v) < 0 for v in parts.values()) or Decimal(parts[current_tag]) != Decimal(current)
                        or subtotal != Decimal(current) + Decimal(long_term)
                        or separate < 0 or subtotal + Decimal(equity) + separate != Decimal(assets)
                        or control != expected or (calculated and (not matches or tag is not None))
                        or (not calculated and tag != "Liabilities")):
                    raise ValueError(f"Desglose de pasivos incompatible en {cik}, informe {acc}.")
                # Count an accession once, even if FY and Q4 reference the same balance.
                if source in seen:
                    continue
                seen.add(source)
                if calculated:
                    derived += 1
                    covered.add(cik)
                elif matches:
                    exact += 1
                else:
                    different += 1
            reports.append((taxonomy, len(covered), derived, exact, different))
    return reports


def review_queue(folder):
    """Keep a per-filing review list outside the UI and the code repository."""
    with duckdb.connect(config={"threads": 2, "memory_limit": "512MB"}) as db:
        db.read_parquet(str(folder / "annual.parquet")).create_view("us")
        db.read_parquet(str(folder / "issuers.parquet")).create_view("cat")
        return db.execute("""
            WITH review AS (
                SELECT cik, fiscal_year, period, "end" AS closing, accession, filing_url,
                       name_at_close, control_accession, control_filing_url,
                       string_agg(account, '|' ORDER BY account) FILTER (WHERE value IS NULL) AS absent,
                       string_agg(account || '=' || status, '|' ORDER BY account)
                           FILTER (WHERE value IS NULL) AS reasons,
                       bool_or(balance_control='Diferencia con el desglose') AS mismatch,
                       count(value) AS present
                FROM us WHERE account IN (SELECT unnest(?)) AND period IN ('FY','Q1','Q2','Q3','Q4')
                AND accession IS NOT NULL GROUP BY ALL
            ), changes AS (
                SELECT *, lag(control_accession) OVER (PARTITION BY cik ORDER BY closing, period) AS prior_event,
                       lag(closing) OVER (PARTITION BY cik ORDER BY closing, period) last_close
                FROM review
            )
            SELECT c.cik, ticker, c.fiscal_year, c.period, closing, name_at_close, absent, reasons,
                   mismatch AS diferencia_pasivos, control_accession IS DISTINCT FROM prior_event AND last_close IS NOT NULL
                       AS cambio_control, accession, filing_url, control_filing_url
            FROM changes c JOIN cat USING(cik)
            WHERE absent IS NOT NULL OR mismatch OR (control_accession IS DISTINCT FROM prior_event AND last_close IS NOT NULL)
            ORDER BY c.cik, c.fiscal_year, c.period
        """, [list(BASIC)]).df()


def audit_headlines(folder):
    """Test omissions against a second account path, not only populated cells."""
    with duckdb.connect(config={"threads": 2, "memory_limit": "512MB"}) as db:
        db.read_parquet(str(folder / "annual.parquet")).create_view("us")
        total, mismatched = db.execute("""
            SELECT count(*), count(*) FILTER (WHERE h.status IS DISTINCT FROM 'observado'
                OR h.tag IS DISTINCT FROM 'Revenues' OR h.value IS DISTINCT FROM t.value
                OR h.accession IS DISTINCT FROM t.accession OR h.unit IS DISTINCT FROM t.unit
                OR h."start" IS DISTINCT FROM t."start" OR h."end" IS DISTINCT FROM t."end")
            FROM us t LEFT JOIN (SELECT * FROM us WHERE account='revenue') h
            USING (cik, fiscal_year, period)
            WHERE t.account='revenues_total' AND t.status='observado'
        """).fetchone()
        if mismatched:
            raise ValueError(f"Hay {mismatched} ingresos totales reportados que faltan o difieren en la cuenta básica.")
        errors, withheld, cash, controls, transitions = db.execute("""
            SELECT count(*) FILTER (WHERE
                (status IN ('calculado_q4','calculado_acumulados') AND (control_report_date > ytd_end OR
                    (account IN ('revenue','net_sales','contract_revenue','contract_revenue_incl_tax','revenues_total','bank_total','bank_income')
                     AND value::DECIMAL(38,8)<0)))
                OR (control_report_date IS NOT NULL AND
                    (control_report_date>"end" OR control_accession IS NULL OR control_filing_url IS NULL))
                OR (account='assets' AND tag='AssetsCurrent' AND
                    (asset_check_tag IS DISTINCT FROM 'LiabilitiesAndStockholdersEquity'
                     OR asset_check_value::DECIMAL(38,8) IS DISTINCT FROM value::DECIMAL(38,8)))
                OR (account='cash' AND tag='Cash' AND (cash_check_tag IS NULL OR cash_check_value IS NULL
                    OR CASE cash_check_tag
                        WHEN 'CashEquivalentsAtCarryingValue' THEN cash_check_value::DECIMAL(38,8)<>0
                        WHEN 'CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents'
                            THEN cash_check_value::DECIMAL(38,8)<>value::DECIMAL(38,8)
                        ELSE true END))),
                count(*) FILTER (WHERE account='revenue' AND status='ingreso_t4_no_verificado'),
                count(*) FILTER (WHERE account='cash' AND tag='Cash' AND period IN ('Q1','Q2','Q3','FY')),
                count(DISTINCT cik) FILTER (WHERE control_report_date IS NOT NULL),
                count(DISTINCT cik) FILTER (WHERE period_evidence LIKE '%10-KT %')
            FROM us
        """).fetchone()
        if errors:
            raise ValueError(f"Hay {errors} observaciones sin verificar en efectivo, control o T4.")
        return total, withheld, cash, controls, transitions


def audit_sectors(folder):
    """Validate each computed bank subtotal and each additional standalone quarter."""
    with duckdb.connect(config={"threads": 2, "memory_limit": "768MB"}) as db:
        db.read_parquet(str(folder / "annual.parquet")).create_view("us")
        bad, quarters = db.execute("""
            SELECT count(*) FILTER (WHERE period NOT IN ('Q2','Q3') OR form IS DISTINCT FROM '10-Q'
                   OR ytd_accession IS NULL OR ytd_accession=accession OR ytd_start IS NULL
                   OR ytd_end IS NULL OR ytd_start >= ytd_end OR ytd_filed IS NULL
                   OR ytd_filed NOT BETWEEN ytd_end AND filed OR ytd_filing_url IS NULL
                   OR ytd_end::DATE + 1 IS DISTINCT FROM "start"::DATE OR annual_value IS NOT NULL
                   OR cumulative_value IS NULL OR ytd_value IS NULL
                   OR cumulative_value::DECIMAL(38,8) - ytd_value::DECIMAL(38,8)
                        IS DISTINCT FROM value::DECIMAL(38,8)), count(*)
            FROM us WHERE status = 'calculado_acumulados'
        """).fetchone()
        if bad:
            raise ValueError(f"Hay {bad} trimestres con acumulados incompatibles.")
        bank = db.execute("""
            SELECT account, status, value, tag, component_formula, component_inputs, ytd_component_inputs,
                   cumulative_value, ytd_value
            FROM us WHERE value IS NOT NULL AND (account='bank_income' OR status='calculado_componentes')
        """).fetchall()
        for key, status, amount, tag, formula, inputs, prior, cumulative, earlier in bank:
            if (key != "bank_income" or formula != BANK_SUM or tag or not inputs
                    or status not in ("calculado_componentes", "calculado_q4", "calculado_acumulados")):
                raise ValueError("Faltan fuentes del desglose bancario.")
            current = verified_bank_sum(json.loads(inputs))
            if status == "calculado_componentes":
                if prior or current != Decimal(amount):
                    raise ValueError("El subtotal bancario no coincide con sus componentes.")
            elif (not prior or not cumulative or not earlier or current != Decimal(cumulative)
                    or verified_bank_sum(json.loads(prior)) != Decimal(earlier)
                    or current - Decimal(earlier) != Decimal(amount)):
                raise ValueError("Los acumulados bancarios no coinciden con sus componentes.")
        db.read_parquet(str(folder / "issuers.parquet")).create_view("catalog")
        companies, industries, direct = db.execute("""
            SELECT count(DISTINCT cik), count(DISTINCT sic), count(*) FILTER (WHERE status='observado')
            FROM us JOIN catalog USING(cik)
            WHERE account IN (SELECT unnest(?)) AND value IS NOT NULL
              AND period IN ('Q1','Q2','Q3','Q4','FY')
        """, [list(SECTOR_ACCOUNTS)]).fetchone()
        return companies, industries, direct, len(bank), quarters


def basic_coverage(folder):
    """Find systematic gaps even if another account made the issuer searchable."""
    with duckdb.connect(config={"threads": 2, "memory_limit": "384MB"}) as db:
        db.read_parquet(str(folder / "annual.parquet")).create_view("us")
        return db.execute("""
            WITH per_issuer AS (
                SELECT cik, account, count(value) AS n, count(*) FILTER (WHERE accession IS NOT NULL) AS filings
                FROM us WHERE account IN (SELECT unnest(?)) AND period IN ('FY','Q1','Q2','Q3')
                GROUP BY cik, account
            ), active AS (
                SELECT cik FROM per_issuer GROUP BY cik HAVING sum(n)>0
            )
            SELECT account, count(*) FILTER (WHERE n = 0), sum(n), sum(filings)
            FROM per_issuer JOIN active USING(cik) GROUP BY account ORDER BY account
        """, [list(BASIC)]).fetchall()


def summary(folder, info, previous=None):
    issuers = pd.read_parquet(folder / "issuers.parquet")
    ciks = issuers.cik
    symbols = issuers.set_index("cik").ticker.str.split(" / ").explode()
    if symbols.isna().any() or symbols.duplicated().any():
        raise ValueError("El buscador requiere que cada ticker identifique un único emisor.")
    years = range(info["first_year"], info["last_year"] + 1)
    current = coverage_index(folder)
    totals = by_issuer(current, ciks, years)
    if len(totals) != info["issuers"] or not totals.index.is_unique:
        raise ValueError("El catálogo no contiene exactamente una fila por CIK.")
    actual, supplementary = verify_downloads(folder, current, ciks, years)
    tested = verify_search(current, actual, ciks, years)
    missing = totals[list(SERIES)].sum(axis=1).eq(0)
    lines = [f"### Cobertura de {len(ciks):,} emisores · {years[0]}–{years[-1]}",
             f"Combinaciones de emisor, intervalo y frecuencia verificadas · {tested:,}",
             f"Periodos anuales o trimestrales con cifras solo en otras cuentas US GAAP · {supplementary:,}",
             f"Sin importes compatibles en todo el intervalo · {missing.sum():,}", "",
             "| Serie | Emisores con datos | Periodos con datos | Periodos con ingresos |",
             "|---|---:|---:|---:|"]
    for (key, title), revenue in zip(SERIES.items(), ("revenue_years", "revenue_quarters", "ifrs_revenue")):
        lines.append(f"| {title} | {totals[key].gt(0).sum():,} | {totals[key].sum():,} | {totals[revenue].sum():,} |")
    if info.get("balance_policy"):
        lines.extend(["", "### Cuentas básicas US GAAP por informe",
                      "| Cuenta | Emisores sin esta cuenta con otras básicas | Importes | Informes |",
                      "|---|---:|---:|---:|"])
        for account, empty, amounts, filings in basic_coverage(folder):
            lines.append(f"| {ACCOUNTS[account][0]} | {empty:,} | {amounts:,} | {filings:,} |")
        lines.extend(["", "### Verificación de pasivos por informe",
                      "| Norma | Emisores con cálculos | Calculados | Totales publicados que coinciden | Diferencias conservadas |",
                      "|---|---:|---:|---:|---:|"])
        for tax, n, derived, exact, different in audit_liabilities(folder):
            lines.append(f"| {tax} | {n:,} | {derived:,} | {exact:,} | {different:,} |")
    if info.get("history_policy"):
        total, withheld, cash, controls, transitions = audit_headlines(folder)
        lines.extend(["", "### Ingresos y continuidad de las series",
                      f"Faltantes contrastados con etiquetas directas en Company Facts · {info.get('checked_basic_gaps', 0):,}",
                      f"Totales declarados verificados en la cuenta básica · {total:,}",
                      f"Ingresos de T4 sin calcular por diferencias negativas · {withheld:,}",
                      f"Saldos de efectivo corroborados · {cash:,}",
                      f"Emisores con avisos de control · {controls:,}",
                      f"Emisores con cambio de cierre verificado por 10-KT · {transitions:,}"])
    if info.get("sector_policy"):
        companies, industries, direct, bank, quarters = audit_sectors(folder)
        lines.extend(["", "### Cuentas adicionales",
                      f"Emisores con datos · {companies:,} en {industries:,} códigos SIC identificados",
                      f"Faltantes adicionales contrastados con Company Facts · {info.get('checked_sector_gaps', 0):,}",
                      f"Importes adicionales directos en ejercicios y trimestres · {direct:,}",
                      f"Subtotales bancarios verificados, incluidos acumulados · {bank:,}",
                      f"Trimestres T2 y T3 verificados por diferencia de acumulados · {quarters:,}"])
    if "coverage_gap" in issuers:
        reasons = issuers.set_index("cik").coverage_gap
        if not reasons.notna().eq(missing).all():
            raise ValueError("Los diagnósticos de cobertura no coinciden con los datos US GAAP e IFRS.")
        lines.extend(["", "| Motivo sin cobertura en todo el catálogo | Emisores |", "|---|---:|"])
        for reason, n in reasons.value_counts().items():
            lines.append(f"| {status_label(reason)} | {n:,} |")
    if previous:
        old_folder, old_info = previous
        old_ciks = pd.read_parquet(old_folder / "issuers.parquet", columns=["cik"]).cik
        common = totals.index.intersection(old_ciks)
        overlap = sorted(set(years).intersection(range(old_info["first_year"], old_info["last_year"] + 1)))
        if not len(common) or not overlap:
            raise ValueError("La carga anterior y la nueva no tienen empresas y ejercicios en común.")
        before = by_issuer(coverage_index(old_folder), common, overlap)
        after = by_issuer(current, common, overlap)
        lines.extend(["", f"Comparación con {old_info['as_of']} · {len(common):,} emisores comunes",
                      "", "| Serie | Emisores con más periodos | Con menos | Perdieron toda la serie |",
                      "|---|---:|---:|---:|"])
        for key, title in {**SERIES, "revenue_years": "Ingresos US GAAP anuales",
                           "revenue_quarters": "Ingresos US GAAP trimestrales",
                           "ifrs_revenue": "Ingresos IFRS anuales"}.items():
            losses = (after[key] < before[key])
            empty = losses & after[key].eq(0)
            lines.append(f"| {title} | {(after[key] > before[key]).sum():,} | {losses.sum():,} | {empty.sum():,} |")
            if empty.any():
                print(f"::warning::{title} · {empty.sum()} emisores pasaron a cero periodos. Revisar las fuentes.")
            if before[key].gt(0).any() and not after[key].gt(0).any():
                raise ValueError(f"Se perdió la cobertura completa de {title}. Se conserva la carga anterior.")
        lost = list(lost_observations(folder, old_folder))
        if lost:
            lines.extend(["", "| Norma | Cuenta | Emisores que perdieron datos | Importes perdidos |",
                          "|---|---|---:|---:|"])
            for standard, account, n, cells in lost:
                lines.append(f"| {standard} | {account} | {n:,} | {cells:,} |")
            if (info.get("sources_sha256") and info["sources_sha256"] == old_info.get("sources_sha256")
                    and info.get("fiscal_policy") == old_info.get("fiscal_policy")
                    and info.get("sector_policy") == old_info.get("sector_policy")
                    and info["as_of"] == old_info["as_of"] and info["first_year"] == old_info["first_year"]):
                raise ValueError("Desaparecieron importes con las mismas fuentes SEC y fecha de corte.")
            print(f"::warning::Hay pérdidas de cobertura en {len(lost)} cuentas. Consultar el resumen.")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    import sys
    from snapshot_release import refresh
    with tempfile.TemporaryDirectory() as tmp:
        prior = Path(tmp)
        try:
            refresh(prior)
            previous = current_snapshot(prior)
        except (ValueError, OSError, KeyError, zipfile.BadZipFile):
            print("::warning::Sin versión anterior compatible. Se comprobará la cobertura actual.")
            previous = None
        folder, info = current_snapshot(Path(sys.argv[1]))
        report = summary(folder, info, previous)
        if info.get("history_policy"):
            queue = review_queue(folder)
            queue.to_csv(folder / "revision.csv", index=False, encoding="utf-8-sig")
            report += f"\nInformes y periodos para revisión · {len(queue):,} en `revision.csv` del ZIP.\n"
        print(report)
        if os.getenv("GITHUB_STEP_SUMMARY"):
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as output:
                output.write(report)
