"""Index availability for all issuers and check monthly coverage by filing family."""
from collections import Counter
from io import BytesIO
from pathlib import Path
import os
import json
from decimal import Decimal
import tempfile
import zipfile

import pandas as pd

from annual_data import ACCOUNTS, BASIC, CALCULATED, PERIODS, QUARTERS, RECOVERY_FIELDS
from annual_sources import current_snapshot, snapshot_database, snapshot_ifrs, snapshot_pages
from financial_query import (KEYS, apply_policy, csv_for, export_periods, ifrs_export, ifrs_panel,
                             reconciliations, status_label, suggested_accounts)
from sector_data import BANK_DIFFERENCE, BANK_SUM, SECTOR_ACCOUNTS, verified_bank_sum
from sector_profiles import industry, choose_series
from statement_evidence import INDEX_FILE, BASE_URL
from balance_evidence import CAPITAL_TAGS, supported_layout

SERIES = {
    "us_years": "US GAAP · anual",
    "us_quarters": "US GAAP · trimestral",
    "ifrs_years": "IFRS · anual",
}
SEARCH_FILE = "coverage.parquet"


def search_index(folder):
    """Read the small search index of a verified release, including older installations."""
    path = folder / SEARCH_FILE
    return pd.read_parquet(path) if path.is_file() else coverage_index(folder)


def coverage_index(folder):
    """One count per issuer and fiscal year, independent of ticker aliases."""
    with snapshot_database() as db:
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
    with snapshot_database("1GB") as db:
        for table, name in (("us", "annual"), ("intl", "ifrs"), ("catalog", "issuers")):
            db.read_parquet(str(folder / f"{name}.parquet")).create_view(table)
        # A count alone cannot catch a duplicate account replacing a missing one.
        db.execute("""
            CREATE TEMP TABLE periods AS
            SELECT cik, fiscal_year, period, count(*) AS cells,
                   bit_count(bitstring_agg(list_position(?, account), 1, ?)) AS accounts,
                   count(value) AS amounts, min("end") AS closing, min("start") AS opening,
                   min(accession) AS accession, bool_or(form LIKE '10-%') AS domestic,
                   count(value) FILTER (account IN (SELECT unnest(?))) AS basics,
                   count(value) FILTER (account = 'revenue') AS revenue,
                   min(accession) IS DISTINCT FROM max(accession)
                     OR min("end") IS DISTINCT FROM max("end")
                     OR min("start") IS DISTINCT FROM max("start") AS mixed
            FROM us GROUP BY cik, fiscal_year, period
        """, [list(ACCOUNTS), len(ACCOUNTS), list(BASIC)])
        n, invalid, supplementary = db.execute("""
            SELECT count(*), count(*) FILTER (WHERE catalog.cik IS NULL OR mixed
                OR fiscal_year IS NULL OR fiscal_year NOT BETWEEN ? AND ?
                OR period IS NULL OR period NOT IN (SELECT unnest(?))
                OR cells <> ? OR accounts IS DISTINCT FROM ?),
                count(*) FILTER (WHERE amounts > 0 AND basics = 0 AND period NOT IN ('9M','H1'))
            FROM periods LEFT JOIN catalog USING(cik)
        """, [years[0], years[-1], list(PERIODS), len(ACCOUNTS), len(ACCOUNTS)]).fetchone()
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
        # A mislabelled balance can pass the ordering check when a neighbor
        # is missing. Test the quarter against two actual annual boundaries.
        misplaced = db.execute("""
            WITH annual AS (
                SELECT cik, fiscal_year, closing::DATE AS d FROM periods
                WHERE domestic AND period = 'FY' AND closing IS NOT NULL AND amounts > 0
            ), gaps AS (
                SELECT q.period, q.closing::DATE - prev.d AS days FROM periods q
                JOIN annual current_year USING (cik, fiscal_year)
                JOIN annual prev ON q.cik = prev.cik AND q.fiscal_year = prev.fiscal_year + 1
                WHERE q.domestic AND q.period IN ('Q1','Q2','Q3') AND q.amounts > 0
                    AND current_year.d - prev.d IN (364,365,366,371)
            )
            SELECT count(*) FROM gaps WHERE (days BETWEEN 84 AND 119 AND period <> 'Q1')
                OR (days BETWEEN 168 AND 203 AND period <> 'Q2')
                OR (days BETWEEN 252 AND 287 AND period <> 'Q3')
        """).fetchone()[0]
        if misplaced:
            raise ValueError(f"Hay {misplaced} trimestres asignados a otro periodo entre dos cierres anuales.")
        conflicts = db.execute("""
            WITH checks AS (
                SELECT cik, fiscal_year,
                    count(DISTINCT opening) FILTER (period IN ('FY','Q1','H1','9M')) AS starts,
                    count(DISTINCT (accession, closing)) FILTER (period IN ('Q2','H1')) AS second_reports,
                    count(DISTINCT (accession, closing)) FILTER (period IN ('Q3','9M')) AS third_reports,
                    count(DISTINCT (accession, closing)) FILTER (period IN ('FY','Q4')) AS fourth_reports,
                    max(closing::DATE) - min(closing::DATE) AS span_days,
                    max(closing::DATE) FILTER (period='Q1') AS e1,
                    max(closing::DATE) FILTER (period='Q2') AS e2,
                    max(closing::DATE) FILTER (period='Q3') AS e3,
                    max(opening::DATE) FILTER (period='Q2') AS b2,
                    max(opening::DATE) FILTER (period='Q3') AS b3,
                    max(opening::DATE) FILTER (period='Q4') AS b4
                FROM periods WHERE domestic AND amounts > 0 GROUP BY cik, fiscal_year
            )
            SELECT count(*) FROM checks WHERE starts > 1 OR second_reports > 1 OR third_reports > 1
                  OR fourth_reports > 1 OR span_days >= 364 OR e1 + 1 <> b2 OR e2 + 1 <> b3 OR e3 + 1 <> b4
        """).fetchone()[0]
        if conflicts:
            raise ValueError(f"Hay {conflicts} ejercicios con fechas o informes de acumulados incompatibles.")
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
    """Distinguish a vacated grid slot from loss of the underlying observation."""
    with snapshot_database("1GB") as db:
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
                ), sources AS MATERIALIZED (
                    SELECT a.cik, a.account, a.fiscal_year, a.period, a.accession, a.form, a.tag,
                           a.unit, a."start", a."end", a.value
                    FROM old_{name} a JOIN lost USING (cik, fiscal_year, period, account)
                    SEMI JOIN new_issuers USING (cik)
                    WHERE a.fiscal_year BETWEEN ? AND ?
                ), moved AS (
                    SELECT DISTINCT a.cik, a.account, a.fiscal_year, a.period, true AS found
                    FROM new_{name} b JOIN sources a
                      ON a.cik=b.cik AND a.account=b.account AND a.accession=b.accession
                     AND a.form=b.form AND a.unit=b.unit AND a.value=b.value
                     AND a.tag IS NOT DISTINCT FROM b.tag
                     AND a."start" IS NOT DISTINCT FROM b."start" AND a."end"=b."end"
                     AND (a.period='FY')=(b.period='FY') AND b.period NOT IN ('H1','9M')
                )
                SELECT ?, account, count(DISTINCT cik), count(*), count(found)
                FROM sources LEFT JOIN moved USING (cik, fiscal_year, period, account)
                GROUP BY account ORDER BY account
            """, [*db.execute("SELECT min(fiscal_year), max(fiscal_year) FROM new_annual").fetchone(), standard]).fetchall()


def equivalent_headline(row, index):
    """A confirmed fiscal close exposes a statement line previously unavailable.

    For a switch between two standard tags, both series and all inputs
    must carry exactly the same amounts, dates, units and filing IDs.
    Compare both the annual and 9M statements for a Q4 subtraction.
    """
    from statement_evidence import HEADINGS, INTERVALS, attribution, quarter_id, rounded_end
    from sales_concepts import SEPARATE_SERIES
    if row["tag"] not in SEPARATE_SERIES or row["old_value"] != row["value"] or not row["entity_evidence"]:
        return False
    if row["status"] == "observado":
        checks = [("", "", row["period"], row["value"])]
    elif row["status"] == "calculado_q4" and row["period"] == "Q4":
        checks = [("", "", "FY", row["cumulative_value"]), ("prior_", "ytd_", "9M", row["ytd_value"])]
    else:
        return False
    witnessed = False
    evidence = json.loads(row["entity_evidence"])
    for prefix, src, window, value in checks:
        acc, end, day = (row[src + k] for k in ("accession", "end", "filed"))
        line = index.get(acc, {}).get(INTERVALS[window])
        if (not line or line.accession != acc or line.cik != row["cik"] or line.filed != day
                or line.form != ("10-Q" if src else row["form"]) or line.archive != quarter_id(day)
                or line.period != rounded_end(end) or line.quarters != INTERVALS[window]
                or line.tag != row["tag"] or line.amount is None or value is None
                or Decimal(line.amount) != Decimal(value)
                or " ".join(line.label.lower().split()).rstrip(" :;.") not in HEADINGS
                or any(row[prefix + k] != text for k, text in attribution(line).items()
                       if not prefix or k != "statement_caption")):
            return False
        if row[src + "submissions_end"]:
            item = evidence.get(acc, {})
            if (item.get("cik") != row["cik"] or item.get("verified_end") != end
                    or item.get("submissions_end") != row[src + "submissions_end"] or item.get("member")):
                return False
            witnessed = True
    return witnessed


def proven_headline_change(row, index):
    """Only a disputed direct total can switch to a different standard amount.

    The migration query has already matched both amounts to their raw series.
    Confirm the primary line with its exact period and either the embedded
    XBRL cover or an independently verified closing sequence.
    """
    from statement_evidence import HEADINGS, INTERVALS, attribution, quarter_id, rounded_end
    from sales_concepts import SEPARATE_SERIES
    from sales_focus import supported
    if (row["status"] != "observado" or row["tag"] not in SEPARATE_SERIES
            or row["old_tag"] not in SEPARATE_SERIES or row["tag"] == row["old_tag"]
            or Decimal(row["old_value"]) == Decimal(row["value"])
            or "Varias bases de ingresos" not in (row["old_flag"] or "")):
        return False
    acc = row["accession"]
    window = INTERVALS[row["period"]]
    line = index.get(acc, {}).get(window)
    if (not line or line.accession != acc or line.cik != row["cik"] or line.filed != row["filed"]
            or line.form != row["form"] or line.archive != quarter_id(row["filed"])
            or line.period != rounded_end(row["end"]) or line.quarters != window
            or line.tag != row["tag"] or line.amount is None or Decimal(line.amount) != Decimal(row["value"])
            or line.focus != (row["reported_fy"], row["reported_fp"])
            or " ".join(line.label.lower().split()).rstrip(" :;.") not in HEADINGS
            or any(row[k] != v for k, v in attribution(line).items())):
        return False
    if line.layout and '"filing_focus"' in line.layout:
        proof = json.loads(line.layout)["filing_focus"]
        return (supported(line, row["start"], row["end"]) and proof["rival"] == row["old_tag"]
                and Decimal(proof["api_values"][row["old_tag"]]) == Decimal(row["old_value"]))
    original = row["submissions_end"]
    return bool(original and original != row["end"] and row["form"] == "10-Q"
                and (row["period_evidence"] or "").startswith(
                    f"Cierre de Submissions {original}. Cierre XBRL {row['end']} verificado por balance, 10-K ")
                and f"de {acc} y " in row["period_evidence"])


def retained_sales(db, folder, info, args, fields):
    """A reclassified headline must have both the original series and a proven face.

    Keep the exact old amount in its own raw series, including the operands
    of a prior residual. Independently replay each new statement citation.
    """
    from recovery_audit import sales
    from sales_concepts import SEPARATE_SERIES, SALES
    from statement_evidence import read_index
    if not (folder / INDEX_FILE).is_file():
        return 0, 0
    unchanged = (*fields, "value", "cumulative_value", "ytd_accession", "ytd_start", "ytd_end",
                 "ytd_filed", "ytd_value", "original_ytd_accession", "original_ytd_value")
    match = " AND ".join(f'a."{k}" IS NOT DISTINCT FROM e."{k}"' for k in unchanged)
    same = " AND ".join(f'a."{k}" IS NOT DISTINCT FROM b."{k}"' for k in fields if k not in ("status", "tag"))
    mapping = " OR ".join(f"(a.tag='{tag}' AND e.account='{key}')" for tag, key in SEPARATE_SERIES.items())
    replacement = mapping.replace("a.tag=", "b.tag=").replace("e.account=", "n.account=")
    new_match = match.replace('a."', 'b."').replace('e."', 'n."')
    equivalent = " AND ".join(f'a."{k}" IS NOT DISTINCT FROM b."{k}"' for k in unchanged if k != "tag")
    # Limit each input before joining. A correlated subquery on a 100-column
    # period row can materialize the entire catalogue in DuckDB's spill file.
    base = "SELECT * FROM read_parquet(?) WHERE value IS NOT NULL AND cik BETWEEN ? AND ?"
    sql = base + " AND account='revenue'"
    raw = base + f" AND account IN {tuple(SEPARATE_SERIES.values())}"
    records = db.execute(f"""
        SELECT b.*, a.value AS old_value, a.tag AS old_tag, a.quality_flag AS old_flag FROM ({sql}) a
        JOIN ({sql}) b USING (cik, fiscal_year, period, account)
        JOIN ({raw}) e ON e.cik=a.cik AND e.fiscal_year=a.fiscal_year AND e.period=a.period AND ({mapping})
        LEFT JOIN ({raw}) n ON n.cik=b.cik AND n.fiscal_year=b.fiscal_year AND n.period=b.period
              AND ({replacement}) AND {new_match}
        WHERE a.account='revenue' AND a.unit='USD' AND a.taxonomy='us-gaap' AND {same} AND {match}
          AND ((b.tag IN {tuple(SALES)} AND (b.sales_proof IS NOT NULL OR b.quarter_sale IS NOT NULL))
               OR (a.tag<>b.tag AND b.tag IN {tuple(SEPARATE_SERIES)} AND b.statement_tag=b.tag
                   AND (({equivalent} AND b.entity_evidence IS NOT NULL)
                        OR (a.status='observado' AND b.status='observado' AND a.value<>b.value
                            AND n.cik IS NOT NULL))))
    """, [*args, *args[3:], *args[3:]]).to_arrow_table().to_pylist()
    # The prior Q4 calculation may itself have been confirmed under two
    # different labels. It has no single, separately downloadable tag.
    # Require both individual operands unchanged in their own series and
    # BOTH primary statements to corroborate the same new tag and amount.
    if "ytd_tag" in {c[0] for c in db.execute("DESCRIBE SELECT * FROM read_parquet(?)", [args[0]]).fetchall()}:
        prior = mapping.replace("a.tag=", "a.ytd_tag=").replace("e.account=", "p.account=")
        keys = " AND ".join(f'a."{k}" IS NOT DISTINCT FROM b."{k}"' for k in unchanged if k != "tag")
        records.extend(db.execute(f"""
            SELECT b.*, a.value AS old_value FROM ({sql}) a
            JOIN ({sql}) b USING (cik, fiscal_year, period, account)
            JOIN ({raw}) e ON e.cik=a.cik AND e.fiscal_year=a.fiscal_year AND e.period='FY' AND ({mapping})
            JOIN ({raw}) p ON p.cik=a.cik AND p.fiscal_year=a.fiscal_year AND p.period='9M' AND ({prior})
            WHERE a.account='revenue' AND a.unit='USD' AND a.taxonomy='us-gaap'
              AND a.status='calculado_q4' AND a.period='Q4' AND a.ytd_tag<>a.tag
              AND a.confirmation_tag IN (a.tag,a.ytd_tag) AND a.original_ytd_value IS NULL
              AND b.tag IN {tuple(SALES)} AND b.sales_proof IS NOT NULL AND b.prior_sales_proof IS NOT NULL
              AND {keys}
              AND (e.accession,e.filed,e.form,e.unit,e.taxonomy,e.status,e.tag,e."start",e."end",e.value)
                = (a.accession,a.filed,'10-K','USD','us-gaap','observado',a.tag,a.ytd_start,a."end",a.cumulative_value)
              AND (p.accession,p.filed,p.form,p.unit,p.taxonomy,p.status,p.tag,p."start",p."end",p.value)
                = (a.ytd_accession,a.ytd_filed,'10-Q','USD','us-gaap','observado',a.ytd_tag,a.ytd_start,a.ytd_end,a.ytd_value)
        """, [*args, *args[3:], *args[3:]]).to_arrow_table().to_pylist())
    if not records:
        return 0, 0
    accessions = {r[key] for r in records for key in ("accession", "ytd_accession", "original_ytd_accession")
                  if r.get(key)}
    accessions.update(json.loads(r["quarter_sale"])["accession"] for r in records if r.get("quarter_sale"))
    index = read_index(folder / INDEX_FILE, accessions=accessions)
    hashes = (info.get("presentation") or {}).get("calculations", {})
    for r in records:
        if r["tag"] in SEPARATE_SERIES:
            if not (equivalent_headline(r, index) or proven_headline_change(r, index)):
                raise ValueError(f"Falta el mismo ingreso en el estado verificado de {r['accession']}.")
            continue
        if (not r.get("quarter_sale") and json.loads(r["sales_proof"]).get("no_other_total") is not True
                or not sales(r, index, hashes, Counter())):
            raise ValueError(f"Cambio de etiqueta sin evidencia de ventas en {r['accession']}.")
    return len(records), sum(Decimal(r["value"]) != Decimal(r["old_value"]) for r in records)


def retained_residuals(db, folder, args):
    """Recheck changed Q4 amounts against the two filings and both raw series."""
    from sales_concepts import SEPARATE_SERIES
    from sales_focus import confirmed_residual
    from statement_evidence import read_index
    if not (folder / INDEX_FILE).is_file():
        return 0, 0
    old = db.execute(f"""
        SELECT a.* FROM read_parquet(?) a
        JOIN read_parquet(?) b USING(cik,fiscal_year,period,account)
        WHERE a.cik BETWEEN ? AND ? AND a.account='revenue' AND a.period='Q4'
          AND a.status='calculado_q4' AND a.tag IN {tuple(SEPARATE_SERIES)}
          AND contains(a.quality_flag,'Varias bases de ingresos') AND a.value IS NOT NULL
          AND a.accession=b.accession AND a.ytd_accession=b.ytd_accession
          AND a.tag IS DISTINCT FROM b.tag
          AND (b.status='ingreso_t4_no_verificado' OR
               (b.status='calculado_q4' AND b.tag IN {tuple(SEPARATE_SERIES)}))
    """, [args[0], *args[3:]]).to_arrow_table().to_pylist()
    if not old:
        return 0, 0
    ids = {r[k] for r in old for k in ("accession", "ytd_accession")}
    index = read_index(folder / INDEX_FILE, accessions=ids)
    rows = db.execute("""
        SELECT * FROM read_parquet(?) WHERE cik IN (SELECT unnest(?))
          AND account IN (SELECT unnest(?)) AND period IN ('FY','9M','Q4')
    """, [args[3], [r["cik"] for r in old], ["revenue", *SEPARATE_SERIES.values()]]).to_arrow_table().to_pylist()
    panels = {}
    for r in rows:
        panels.setdefault(r["cik"], {})[r["fiscal_year"], r["period"], r["account"]] = r
    changed = withheld = 0
    for prior in old:
        panel = panels[prior["cik"]]
        current = panel[prior["fiscal_year"], "Q4", "revenue"]
        if not confirmed_residual(prior, current, panel, index):
            raise ValueError(f"Resta anual de ingresos sin respaldo en {prior['accession']}.")
        changed += current["value"] is not None
        withheld += current["value"] is None
    return changed, withheld


def audit_supplements(info, old_info):
    """A failed API cross-check must not silently withdraw a previously verified filing.

    Once the bulk ZIP includes the report it will leave the request queue.
    Only an accession still needing reconciliation requires the prior proof.
    """
    current = info.get("feed_alignment") or {}
    for cik, services in (old_info.get("feed_alignment") or {}).items():
        for source, previous in services.items():
            record = current.get(cik, {}).get(source, {})
            pending = set(record.get("requested", ())) - set(record.get("confirmed", ()))
            lost = set(previous.get("confirmed", ())) & pending
            if lost:
                raise ValueError(f"No se reconfirmó {min(lost)} en {source} para CIK {cik}. "
                                 "Se conserva la carga anterior.")


def audit_migration(folder, info, old_folder, old_info, *, counts=None):
    """Same feeds and date, wider catalog. Newly verified cells may only add coverage.

    Include half-year and nine-month inputs and the IFRS file. A matching
    grand total is insufficient to detect a shift in fiscal year or source.
    A change in fiscal numbering must preserve the original 10-Q and all
    amounts, raw labels, dates and other identifiers. Recheck the evidence
    for the move separately from gains and losses.
    """
    audit_supplements(info, old_info)
    if (info.get("sector_policy") != 2 or old_info.get("sector_policy") != 1
            or not info.get("sources_sha256") or any(info.get(k) != old_info.get(k) for k in (
                "sources_sha256", "as_of", "first_year", "last_year", "fiscal_policy"))):
        return 0
    if (info.get("feed_alignment") or {}) != (old_info.get("feed_alignment") or {}):
        raise ValueError("La migración requiere las mismas comprobaciones de Company Facts y Submissions.")
    fields = ("unit", "form", "filed", "accession", "tag", "start", "end", "taxonomy", "status",
              "reported_fy", "reported_fp")
    changed = " OR ".join(f'a."{k}" IS DISTINCT FROM b."{k}"' for k in fields)
    changed += " OR a.value IS DISTINCT FROM b.value"
    checked = reassigned = reclassified = new_amounts = 0
    from registrant_audit import amended_amounts, corrected_entities, validated_records
    records = validated_records(folder, info) if info.get("registrants") else {}
    replaced = withdrawn = 0
    amended = restated = blocked = 0
    redirected = withheld = 0
    with snapshot_database("768MB", threads=1) as db:
        codes = [r[0] for r in db.execute("SELECT cik FROM read_parquet(?) ORDER BY cik",
                                         [str(old_folder / "issuers.parquet")]).fetchall()]
        for file in ("annual.parquet", "ifrs.parquet"):
            for pos in range(0, len(codes), 256):
                batch = codes[pos:pos + 256]
                query = "SELECT * FROM read_parquet(?) WHERE value IS NOT NULL AND cik BETWEEN ? AND ?"
                args = [str(old_folder / file), batch[0], batch[-1], str(folder / file), batch[0], batch[-1]]
                result = db.execute(f"""
                    SELECT count(*), count(*) FILTER (WHERE {changed})
                    FROM ({query}) a LEFT JOIN ({query}) b USING(cik, fiscal_year, period, account)
                """, args).fetchone()
                moved = 0
                if result[1] and file == "annual.parquet":
                    # Only a previously occupied cell that is now empty is
                    # eligible. A different value in its place remains an error.
                    moved = db.execute(f"""
                        WITH old_rows AS ({query}), new_rows AS ({query})
                        SELECT count(*) FROM old_rows a
                        JOIN new_rows b ON a.cik=b.cik AND a.account=b.account AND a.period=b.period
                          AND b.fiscal_year=a.fiscal_year+1
                        WHERE a.form='10-Q' AND a.period IN ('Q1','Q2','Q3','H1','9M')
                          AND a.reported_fy=CAST(a.fiscal_year AS VARCHAR)
                          AND starts_with(b.period_evidence, 'Secuencia fiscal verificada para ' || a.accession || '.')
                          AND contains(b.period_evidence, 'Cambio de numeración fiscal.')
                          AND NOT ({changed})
                          AND NOT EXISTS (SELECT 1 FROM new_rows c WHERE c.cik=a.cik AND c.account=a.account
                              AND c.period=a.period AND c.fiscal_year=a.fiscal_year)
                          AND NOT EXISTS (SELECT 1 FROM old_rows d WHERE d.cik=b.cik AND d.account=b.account
                              AND d.period=b.period AND d.fiscal_year=b.fiscal_year)
                    """, args).fetchone()[0]
                repointed = 0
                if result[1] > moved and file == "annual.parquet":
                    repointed, differences = retained_sales(db, folder, info, args, fields)
                    reclassified += repointed
                    new_amounts += differences
                scoped = 0
                if result[1] > moved + repointed and records:
                    corrected, removed = corrected_entities(db, records, args, changed)
                    replaced += corrected
                    withdrawn += removed
                    scoped = corrected + removed
                    if result[1] > moved + repointed + scoped:
                        selected, revisions, invalidated = amended_amounts(db, records, args)
                        amended += selected
                        restated += revisions
                        blocked += invalidated
                        scoped += selected + invalidated
                if result[1] > moved + repointed + scoped and file == "annual.parquet":
                    changed_q4, missing_q4 = retained_residuals(db, folder, args)
                    redirected += changed_q4
                    withheld += missing_q4
                    scoped += changed_q4 + missing_q4
                if result[1] != moved + repointed + scoped:
                    raise ValueError(f"Cambió un importe o su origen en {file} al ampliar el catálogo. "
                                     f"Revisar los CIK entre {batch[0]} y {batch[-1]}.")
                checked += result[0]
                reassigned += moved
    if counts is not None:
        counts.update(same_position=(checked - reassigned - reclassified - replaced - withdrawn
                                     - amended - blocked - redirected - withheld),
                      fiscal_renumbering=reassigned, new_headlines=reclassified, different_headlines=new_amounts,
                      redirected_q4=redirected, withheld_q4=withheld,
                      corrected_entity=replaced, withdrawn_entity=withdrawn,
                      amendments=amended, revised_amounts=restated, blocked_residuals=blocked)
    return checked


def audit_unchanged_issuers(folder, info, old_folder, old_info):
    """A new filing for another CIK must not mask a value or provenance change."""
    if not old_info.get("issuer_hash_policy"):
        return 0
    if not info.get("issuer_hash_policy"):
        raise ValueError("Se perdieron las huellas de los datos por emisor.")
    policies = ("issuer_hash_policy", "catalog_version", "fiscal_policy", "verification_policy",
                "balance_policy", "sector_policy", "history_policy")
    if any(info.get(key) != old_info.get(key) for key in policies):
        return 0
    first = max(info["first_year"], old_info["first_year"])
    last = min(info["last_year"], old_info["last_year"])
    fields = ("value", "unit", "form", "filed", "accession", "tag", "start", "end", "status",
              "cumulative_value", "ytd_value", "ytd_accession", "ytd_tag", "original_ytd_accession",
              "confirmation_accession", "confirmation_ytd_accession", "confirmation_tag", "quality_flag")
    if info.get("verification_policy", 0) >= 4:
        fields += RECOVERY_FIELDS
    if info.get("registrants") and old_info.get("registrants"):
        fields += ("entity_evidence",)
    mismatch = " OR ".join(f'a."{k}" IS DISTINCT FROM b."{k}"' for k in fields)
    with snapshot_database("768MB", threads=1) as db:
        db.read_parquet(str(old_folder / "issuers.parquet")).create_view("before_catalog")
        db.read_parquet(str(folder / "issuers.parquet")).create_view("after_catalog")
        db.execute("""
            CREATE TEMP TABLE stable AS
            SELECT cik FROM before_catalog JOIN after_catalog USING (cik, source_sha256)
            WHERE source_sha256 IS NOT NULL
        """)
        codes = [r[0] for r in db.execute("SELECT cik FROM stable ORDER BY cik").fetchall()]
        if not codes:
            return 0
        for file in ("annual.parquet", "ifrs.parquet"):
            # Bound the join by complete issuer groups, even on low-memory runners.
            step = 192 if file == "annual.parquet" else len(codes)
            for i in range(0, len(codes), step):
                batch = codes[i:i + step]
                limits = [batch[0], batch[-1], first, last]
                query = """
                    SELECT * FROM read_parquet(?) SEMI JOIN stable USING (cik)
                    WHERE (value IS NOT NULL {include_later}) AND cik BETWEEN ? AND ? AND fiscal_year BETWEEN ? AND ?
                """
                query = query.format(include_later="OR posterior_value IS NOT NULL" if "posterior_value" in fields else "")
                changed = db.execute(f"""
                    SELECT cik, fiscal_year, period, account FROM ({query}) a
                    FULL JOIN ({query}) b USING (cik, fiscal_year, period, account)
                    WHERE {mismatch} LIMIT 1
                """, [str(old_folder / file), *limits, str(folder / file), *limits]).fetchone()
                if changed:
                    code, year, period, account = changed
                    raise ValueError(f"Cambió un importe o su respaldo con las mismas fuentes del emisor. "
                                     f"CIK {code}, {year} {period}, {account}.")
    return len(codes)


def audit_liabilities(folder):
    """Verify calculated balances and measure the rule against directly filed totals."""
    from decimal import Decimal
    import json

    reports = []
    with snapshot_database("512MB") as db:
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
            evidence = ("balance_layout, balance_capitalization, balance_file, balance_report"
                        if "balance_layout" in columns else "NULL, NULL, NULL, NULL")
            corroboration = "balance_corroboration" if "balance_corroboration" in columns else "NULL"
            rows = db.execute(f"""
                SELECT cik, accession, account, period, value, unit, status, taxonomy, tag,
                       balance_inputs, balance_formula, current_value, noncurrent_value, balance_check_assets,
                       balance_check_equity, balance_check_tag, balance_control, "start", "end", filed, as_of,
                       {redeemable}, {evidence}, {corroboration}
                FROM balances WHERE status = 'calculado_balance' OR balance_inputs IS NOT NULL
            """).fetchall()
            seen, covered = set(), set()
            exact = different = derived = 0
            for (cik, acc, key, period, val, unit, status, tax, tag, inputs, formula, current, long_term,
                 assets, equity, equity_tag, control, start, end, filed, cutoff, redeemable_value,
                 layout, capital, source_file, report, controls) in rows:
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
                    if layout:
                        plan = json.loads(layout)
                        valid = (bool(source_file and report and source_file.startswith(BASE_URL))
                                 and supported_layout(plan, parts, equity_tag, equity, redeemable_value, controls))
                        if plan["capital"]:
                            valid = valid and Decimal(capital) == (
                                Decimal(parts[components[1]]) + Decimal(equity) + Decimal(redeemable_value or 0))
                    equity_tags = CAPITAL_TAGS if layout else {
                        "StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"}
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
            if "balance_layout" in columns:
                if (folder / INDEX_FILE).is_file():
                    db.read_parquet(str(folder / INDEX_FILE)).create_view("layouts", replace=True)
                    bad = db.execute("""
                        SELECT count(*) FROM balances b LEFT JOIN layouts l
                        ON l.cik=b.cik AND b.accession=l.accession AND l.form=b.form AND b.filed=l.filed
                            AND l.quarters='0' AND b.balance_report=l.report AND l.layout=b.balance_layout
                            AND b.balance_file=? || l.archive || '.zip'
                        WHERE b.balance_layout IS NOT NULL AND (l.layout IS NULL OR b.balance_inputs IS NULL)
                    """, [BASE_URL]).fetchone()[0]
                else:
                    bad = db.execute("SELECT count(balance_layout) FROM balances").fetchone()[0]
                if bad:
                    raise ValueError(f"Hay {bad} desgloses sin respaldo en el balance presentado a la SEC.")
            reports.append((taxonomy, len(covered), derived, exact, different))
    return reports


def audit_intervals(folder):
    """Reconcile the serialized US income statements, independent of the UI.

    A conflict between reported figures is retained for review. A calculated
    quarter that cannot be reproduced from the two published rows is a
    release failure, even if its embedded operands happen to be self-consistent.
    """
    flows = [k for k, (_, kind, _) in ACCOUNTS.items() if kind == "duration"]
    with snapshot_database("1GB") as db:
        db.read_parquet(str(folder / "annual.parquet")).create_view("us")
        # Reconstruct candidate pairs from the serialized rows. If the two
        # sources exist, an ordinary absence is an extraction error. An
        # explicit conflict (e.g. a revised but incomplete prior subtotal)
        # still takes precedence over a subtraction.
        skipped = db.execute("""
            WITH inputs AS MATERIALIZED (
                SELECT cik, account, fiscal_year, period, accession, tag, filed::DATE AS published,
                       "start"::DATE AS opening, "end"::DATE AS closing, control_report_date::DATE AS change_date
                FROM us
                WHERE value IS NOT NULL AND "start" IS NOT NULL
                  AND status IN ('observado', 'calculado_componentes')
                  AND ((form='10-K' AND period='FY') OR (form='10-Q' AND period IN ('Q1','H1','9M')))
            ), pairs AS (
                SELECT a.cik, a.account, a.fiscal_year, a.accession, a.closing, b.closing AS prior_close,
                       CASE a.period WHEN 'H1' THEN 'Q2' WHEN '9M' THEN 'Q3' ELSE 'Q4' END AS quarter
                FROM inputs a JOIN inputs b USING (cik, account, fiscal_year, opening)
                WHERE b.period=CASE a.period WHEN 'H1' THEN 'Q1' WHEN '9M' THEN 'H1' WHEN 'FY' THEN '9M' END
                  AND a.tag IS NOT DISTINCT FROM b.tag AND a.accession<>b.accession
                  AND a.change_date IS NOT DISTINCT FROM b.change_date
                  AND b.closing<a.closing AND b.published<=a.published
            )
            SELECT count(*)
            FROM pairs a JOIN us q USING (cik, account, fiscal_year, accession)
            WHERE q.period=a.quarter AND q.status IN ('cuenta_ausente','periodo_incompatible')
              AND q.value IS NULL AND q."end"::DATE=a.closing AND q."start"::DATE=a.prior_close + 1
        """).fetchone()[0]
        if skipped:
            raise ValueError(f"Se omitieron {skipped} trimestres con acumulados compatibles sin indicar un conflicto.")
        windows = (("H1", "Q2", "Q1", "q1+q2"),
                   ("9M", "Q3", "H1", "q1+q2+q3"),
                   ("FY", "Q4", "9M", "q1+q2+q3+q4"))
        # Each component and its cumulative reference share their close and
        # filing by construction, checked separately by verify_downloads.
        projections = []
        for p in PERIODS:
            name = "n9" if p == "9M" else p.lower()
            projections.append(f"max(amount) FILTER(period='{p}') AS {name}")
            if p in ("Q1", "H1", "9M", "FY"):
                projections.append(f"max(event_date) FILTER(period='{p}') AS event_{name}")
            if p in ("Q1", "H1", "9M"):
                projections.append(f"max(document) FILTER(period='{p}') AS doc_{name}")
            if p in ("Q2", "Q3", "Q4"):
                projections.append(f"bool_or(period='{p}' AND derived) AS calculated_{name}")
                projections.append(f"max(used) FILTER(period='{p}' AND derived) AS used_{name}")
                projections.append(f"max(original) FILTER(period='{p}' AND derived) AS original_{name}")
                projections.append(f"max(prior_document) FILTER(period='{p}' AND derived) AS prior_{name}")
        db.execute(f"""
            CREATE TEMP TABLE flows AS
            SELECT cik, fiscal_year, account, {', '.join(projections)}
            FROM (
                SELECT cik, fiscal_year, account, period, value::DECIMAL(38,8) AS amount,
                       ytd_value::DECIMAL(38,8) AS used, original_ytd_value::DECIMAL(38,8) AS original,
                       accession || '/' || filed AS document,
                       CASE WHEN original_ytd_value IS NULL THEN ytd_accession || '/' || ytd_filed
                            WHEN ytd_accession=accession AND ytd_filed=filed
                                THEN original_ytd_accession || '/' || original_ytd_filed END AS prior_document,
                       coalesce(control_report_date::DATE, DATE '0001-01-01') AS event_date,
                       status IN ('calculado_acumulados','calculado_q4') AS derived
                FROM us
                WHERE value IS NOT NULL AND account IN (SELECT unnest(?))
                    AND (form LIKE '10-Q%' OR form LIKE '10-K%')
            ) GROUP BY cik, fiscal_year, account
        """, [flows])
        result, calculated = [], []
        for reference, quarter, prior, parts in windows:
            total = "n9" if reference == "9M" else reference.lower()
            previous = "n9" if prior == "9M" else prior.lower()
            calculated.append(f"calculated_{quarter.lower()}")
            valid = f"({parts}) IS NOT NULL AND {total} IS NOT NULL AND event_q1=event_{total}"
            checked, by_difference, discrepancies, invalid = db.execute(f"""
                SELECT count(*) FILTER (WHERE {valid}),
                       count(*) FILTER (WHERE {valid} AND ({' OR '.join(calculated)})),
                       count(*) FILTER (WHERE {valid} AND ({parts})<>{total}),
                       count(*) FILTER (WHERE {calculated[-1]}
                           AND ({quarter} IS DISTINCT FROM {total}-used_{quarter}
                                OR coalesce(original_{quarter}, used_{quarter}) IS DISTINCT FROM {previous}
                                OR doc_{previous} IS NULL OR prior_{quarter} IS DISTINCT FROM doc_{previous}
                                OR event_{previous} IS DISTINCT FROM event_{total}))
                FROM flows
            """).fetchone()
            if invalid:
                raise ValueError(f"Hay {invalid} cálculos de {quarter} que no coinciden con sus acumulados publicados.")
            result.append((reference, checked, by_difference, discrepancies))
        return result


def review_queue(folder):
    """Keep a per-filing review list outside the UI and the code repository."""
    with snapshot_database("1500MB") as db:
        db.read_parquet(str(folder / "annual.parquet")).create_view("us")
        db.read_parquet(str(folder / "issuers.parquet")).create_view("cat")
        columns = {r[0] for r in db.execute("DESCRIBE us").fetchall()}
        extras = ", ".join(name if name in columns else f"NULL::VARCHAR AS {name}"
                           for name in ("quality_flag", "comparative_value", "reported_value", "original_ytd_value"))
        return db.execute(f"""
            WITH review AS (
                SELECT cik, fiscal_year, period, "end" AS closing, accession, filing_url,
                       name_at_close, control_accession, control_filing_url,
                       string_agg(account, '|' ORDER BY account) FILTER (WHERE value IS NULL) AS absent,
                       string_agg(account || '=' || status, '|' ORDER BY account)
                           FILTER (WHERE value IS NULL) AS reasons,
                       bool_or(balance_control='Diferencia con el desglose') AS mismatch,
                       string_agg(account || '=' || quality_flag, '|' ORDER BY account)
                           FILTER (WHERE value IS NOT NULL AND quality_flag IS NOT NULL) AS alertas,
                       string_agg(account, '|' ORDER BY account)
                           FILTER (WHERE comparative_value IS NOT NULL) AS comparativos_distintos,
                       string_agg(account, '|' ORDER BY account)
                           FILTER (WHERE value IS NOT NULL AND reported_value IS NOT NULL) AS anual_repetido_en_t4,
                       string_agg(account, '|' ORDER BY account)
                           FILTER (WHERE value IS NOT NULL AND original_ytd_value IS NOT NULL) AS acumulado_actualizado,
                       count(value) AS present
                FROM (SELECT cik, fiscal_year, period, "end", accession, filing_url, name_at_close,
                             control_accession, control_filing_url, account, value, status, balance_control, {extras}
                      FROM us)
                WHERE account IN (SELECT unnest(?)) AND period IN ('FY','Q1','Q2','Q3','Q4')
                AND accession IS NOT NULL GROUP BY ALL
            ), changes AS (
                SELECT *, lag(control_accession) OVER (PARTITION BY cik ORDER BY closing, period) AS prior_event,
                       lag(closing) OVER (PARTITION BY cik ORDER BY closing, period) last_close
                FROM review
            )
            SELECT c.cik, ticker, c.fiscal_year, c.period, closing, name_at_close, absent, reasons,
                   mismatch AS diferencia_pasivos, control_accession IS DISTINCT FROM prior_event AND last_close IS NOT NULL
                       AS cambio_control, accession, filing_url, control_filing_url,
                   alertas, comparativos_distintos, anual_repetido_en_t4, acumulado_actualizado
            FROM changes c JOIN cat USING(cik)
            WHERE absent IS NOT NULL OR mismatch OR (control_accession IS DISTINCT FROM prior_event AND last_close IS NOT NULL)
                OR alertas IS NOT NULL OR comparativos_distintos IS NOT NULL OR anual_repetido_en_t4 IS NOT NULL
                OR acumulado_actualizado IS NOT NULL
            ORDER BY c.cik, c.fiscal_year, c.period
        """, [list(BASIC)]).df()


def audit_headlines(folder):
    """Test omissions against a second account path, not only populated cells."""
    # Offline only. Keep the join of reported totals and their alternative
    # concepts in memory. Interactive lookups retain their own smaller limit.
    with snapshot_database("1500MB") as db:
        db.read_parquet(str(folder / "annual.parquet")).create_view("us")
        # The published 'Revenues' concept can also be used in a note. An
        # override needs a matching primary statement AND a separate tagged row.
        joins, other = "", "false"
        if (folder / INDEX_FILE).is_file():
            db.read_parquet(str(folder / INDEX_FILE)).create_view("face")
            joins = """
                LEFT JOIN face f ON f.cik=h.cik AND f.accession=h.accession AND f.form=h.form
                    AND f.filed=h.filed AND f.tag=h.tag AND f.label=h.statement_caption
                    AND f.report || '/' || f.line=h.statement_row AND f.tag=h.statement_tag
                    AND f.quarters=CASE h.period WHEN 'FY' THEN '4' WHEN '9M' THEN '3' WHEN 'H1' THEN '2' ELSE '1' END
                    AND f.amount::DECIMAL(38,8)=h.value::DECIMAL(38,8)
                LEFT JOIN (SELECT * FROM us WHERE account IN ('contract_revenue','net_sales','contract_revenue_incl_tax','bank_total')) e
                    ON e.cik=h.cik AND e.accession=h.accession AND e.period=h.period AND e.tag=h.tag
                    AND e.status='observado' AND e.value=h.value AND e.unit=h.unit
                    AND e."start"=h."start" AND e."end"=h."end"
            """
            from statement_evidence import PRESENTED_TOTALS
            other = f"""h.status='observado' AND (e.value IS NOT NULL OR h.tag IN {tuple(PRESENTED_TOTALS)})
                        AND f.tag IS NOT NULL AND h.statement_file='{BASE_URL}' || f.archive || '.zip'"""
            if "sales_proof" in {row[0] for row in db.execute("DESCRIBE us").fetchall()}:
                from sales_concepts import SALES
                # The raw fact must still be in its own series. A component
                # or an unverified nonzero in another note never qualifies.
                other = f"""({other}) OR (h.status='observado' AND h.tag IN {tuple(SALES)}
                        AND h.sales_proof=f.layout AND json_extract_string(f.layout,'$.no_other_total')='true'
                        AND h.statement_file='{BASE_URL}' || f.archive || '.zip')"""
        repeated = "false"
        if "reported_value" in {row[0] for row in db.execute("DESCRIBE us").fetchall()}:
            repeated = """h.status='calculado_q4' AND h.period='Q4' AND h.reported_tag='Revenues'
                        AND h.reported_value=t.value AND h.annual_value::DECIMAL(38,8)=t.value::DECIMAL(38,8)
                        AND h.ytd_value::DECIMAL(38,8)<>0 AND h.value_evidence IS NOT NULL
                        AND h.value::DECIMAL(38,8)=t.value::DECIMAL(38,8)-h.ytd_value::DECIMAL(38,8)"""
        total, mismatched = db.execute(f"""
            SELECT count(*), count(*) FILTER (WHERE h.accession IS DISTINCT FROM t.accession
                OR h.unit IS DISTINCT FROM t.unit OR h."start" IS DISTINCT FROM t."start"
                OR h."end" IS DISTINCT FROM t."end" OR NOT coalesce(
                  (h.status='observado' AND h.tag='Revenues' AND h.value=t.value)
                  OR ({other}) OR ({repeated}), false))
            FROM us t LEFT JOIN (SELECT * FROM us WHERE account='revenue') h
            USING (cik, fiscal_year, period)
            {joins}
            WHERE t.account='revenues_total' AND t.status='observado'
        """).fetchone()
        if mismatched:
            raise ValueError(f"Hay {mismatched} ingresos totales reportados que faltan o difieren en la cuenta básica.")
        # Separate predicates let Parquet skip unrelated columns and rows.
        # A combined OR forces the sparse monetary checks over the whole grid.
        def count(predicate):
            return db.execute(f"SELECT count(*) FROM us WHERE {predicate}").fetchone()[0]

        errors = count("""
            status IN ('calculado_q4','calculado_acumulados') AND
                (control_report_date > ytd_end OR
                 (account IN ('revenue','net_sales','contract_revenue','contract_revenue_incl_tax',
                              'revenues_total','bank_total','bank_income') AND value::DECIMAL(38,8)<0))
        """)
        errors += count("""
            control_report_date IS NOT NULL AND
            (control_report_date>"end" OR control_accession IS NULL OR control_filing_url IS NULL)
        """)
        errors += count("""
            account='assets' AND tag='AssetsCurrent' AND
            (asset_check_tag IS DISTINCT FROM 'LiabilitiesAndStockholdersEquity'
             OR asset_check_value::DECIMAL(38,8) IS DISTINCT FROM value::DECIMAL(38,8))
        """)
        errors += count("""
            account='cash' AND tag='Cash' AND (cash_check_tag IS NULL OR cash_check_value IS NULL
                OR CASE cash_check_tag
                    WHEN 'CashEquivalentsAtCarryingValue' THEN cash_check_value::DECIMAL(38,8)<>0
                    WHEN 'CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents'
                         THEN cash_check_value::DECIMAL(38,8)<>value::DECIMAL(38,8)
                    ELSE true END)
        """)
        if errors:
            raise ValueError(f"Se encontraron {errors} inconsistencias en efectivo, activos, control o trimestres.")
        withheld = count("account='revenue' AND status='ingreso_t4_no_verificado'")
        cash = count("account='cash' AND tag='Cash' AND period IN ('Q1','Q2','Q3','FY')")
        controls = db.execute("SELECT count(DISTINCT cik) FROM us WHERE control_report_date IS NOT NULL").fetchone()[0]
        transitions = db.execute("SELECT count(DISTINCT cik) FROM us WHERE period_evidence LIKE '%10-KT %'").fetchone()[0]
        return total, withheld, cash, controls, transitions


def audit_sectors(folder):
    """Validate each computed bank subtotal and each additional standalone quarter."""
    with snapshot_database("768MB") as db:
        db.read_parquet(str(folder / "annual.parquet")).create_view("us")
        columns = {r[0] for r in db.execute("DESCRIBE us").fetchall()}
        recast = "original_ytd_value IS NOT NULL" if "original_ytd_value" in columns else "false"
        bad, quarters = db.execute(f"""
            SELECT count(*) FILTER (WHERE period NOT IN ('Q2','Q3') OR form IS NULL OR form NOT IN ('10-Q','10-Q/A')
                   OR ytd_accession IS NULL OR (ytd_accession=accession) <> ({recast}) OR ytd_start IS NULL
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
    with snapshot_database("384MB") as db:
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


def check_csv(source, payload):
    """Read as text so zero, currency, precision and leading CIK zeros survive the check."""
    fields = KEYS + ["ticker", "company", "value", "unit", "status", "taxonomy", "tag", "start",
                     "end", "form", "filed", "accession", "filing_url", "source_check", "source_version"]
    if "source_sha256" in source:
        fields.append("source_sha256")
    if "original_proof" in source and source.account.isin(ACCOUNTS).all():
        fields.extend(k for k in RECOVERY_FIELDS if k in source)
    if "entity_evidence" in source:
        fields.append("entity_evidence")
    precision = "decimales_xbrl" in source
    if precision:
        fields.extend(["decimales_xbrl", "archivo_precision_sec"])
    annotations = ["estado_dato", "revision"]
    if precision:
        annotations.extend(["precision_serie", "redondeo_compatible"])
    decoded = pd.read_csv(BytesIO(payload), encoding="utf-8-sig", dtype="string", keep_default_na=False,
                          usecols=fields + annotations)
    if len(source) != len(decoded) or decoded.duplicated(KEYS).any():
        raise ValueError("El CSV contiene filas repetidas o incompletas.")
    expected = source[fields].astype("string").fillna("").set_index(KEYS)
    actual = decoded[fields].set_index(KEYS)
    if not expected.index.is_unique or not expected.reindex(actual.index).equals(actual):
        raise ValueError("El CSV no conserva los valores y las referencias de la fuente.")
    states = pd.Series("Reportado", index=decoded.index, dtype="string")
    states.loc[decoded.status.isin(CALCULATED)] = "Calculado"
    states.loc[decoded.revision.ne("")] = "Revisar"
    states.loc[decoded.value.eq("")] = "Faltante"
    if not states.equals(decoded.estado_dato):
        raise ValueError("El estado de una cifra del CSV contradice su valor, origen o revisión.")
    if precision:
        rounded = decoded.redondeo_compatible.eq("True")
        if (not decoded.redondeo_compatible.isin(["True", "False"]).all()
                or (rounded & (decoded.precision_serie.eq("") | decoded.value.eq(""))).any()
                or (decoded.decimales_xbrl.eq("") != decoded.archivo_precision_sec.eq("")).any()):
            raise ValueError("La conciliación por precisión no conserva la evidencia de la SEC.")
    return len(decoded)


def audit_suggestions(folder, first, last):
    """Exercise the app's defaults against actual amounts, including zeros and partial series."""
    with snapshot_database("512MB") as db:
        db.read_parquet(str(folder / "annual.parquet")).create_view("us")
        db.read_parquet(str(folder / "issuers.parquet")).create_view("firms")
        groups = db.execute("""
            WITH amounts AS (
                SELECT cik, nullif(sic::VARCHAR, '') AS industry, period='FY' AS annual, account,
                       bool_or(contains(quality_flag::VARCHAR, ?)) AS differs, count(*) AS observations
                FROM us JOIN firms USING(cik)
                WHERE fiscal_year BETWEEN ? AND ? AND period IN ('FY','Q1','Q2','Q3','Q4')
                  AND value IS NOT NULL
                GROUP BY 1, 2, 3, 4
            )
            SELECT grouping(cik) AS by_sic, coalesce(cik, industry) AS identifier, annual, account,
                   min(industry) AS sector, count(*) AS issuers, string_agg(cik, ',') AS members,
                   sum(observations)::BIGINT AS available, coalesce(bool_or(differs), false) AS bank_difference
            FROM amounts
            GROUP BY GROUPING SETS ((cik, annual, account), (industry, annual, account))
            HAVING coalesce(cik, industry) IS NOT NULL
        """, [BANK_DIFFERENCE, first, last]).df()
    totals = [0, 0]
    for (by_sic, code, annual), accounts in groups.groupby(["by_sic", "identifier", "annual"], sort=False):
        available = set(accounts.account)
        counts = accounts.set_index("account")[["available", "issuers", "bank_difference"]].reindex(ACCOUNTS)
        counts["available"] = counts.available.fillna(0).astype(int)
        counts["issuers"] = counts.issuers.fillna(0).astype(int)
        counts["bank_difference"] = counts.bank_difference.eq(True)
        chosen = suggested_accounts(counts)
        amounts, firms = counts.available.to_dict(), counts.issuers.to_dict()
        coverage = {k: set(s.split(",")) for k, s in zip(accounts.account, accounts.members)} if by_sic else {}
        profile = choose_series(industry(accounts.sector.iloc[0]), amounts, firms, coverage=coverage)
        if (not profile.chosen or len(set(profile.slots)) != len(BASIC) or len(profile.slots) != len(BASIC)
                or not available.issuperset(profile.chosen) or len(set(profile.chosen)) != len(profile.chosen)
                or any(coverage.get(b, set()) - coverage.get(a, set()) for a, b in zip(profile.slots, BASIC))
                or any(amounts[a] < amounts[b] or firms[a] < firms[b] or ACCOUNTS[a][1] != ACCOUNTS[b][1]
                       for a, b in zip(profile.slots, BASIC, strict=True))):
            raise ValueError(f"Selección sectorial incompatible con el historial de {code}.")
        required = available.intersection(BASIC)
        if counts.at["revenue", "bank_difference"] and "bank_income" in available:
            required.add("bank_income")
        if (not chosen or len(chosen) != len(set(chosen))
                or not required.issubset(chosen) or not available.issuperset(chosen)):
            key = "SIC" if by_sic else "CIK"
            frequency = "anual" if annual else "trimestral"
            raise ValueError(f"Selección de cuentas incompatible con la cobertura de {key} {code} ({frequency}).")
        totals[by_sic] += 1
    return tuple(totals)


def export_sample(active, month):
    """Retain the extremes in each SIC and rotate all active US issuers over twelve months."""
    if not 1 <= month <= 12:
        raise ValueError("Mes de publicación inválido.")
    # The slot depends only on CIK. Listing changes and reordering do not move
    # another issuer to a later month or lock the sample to the same companies.
    eligible = active.us_years.gt(0) | active.us_quarters.gt(0)
    selected = set(active.loc[eligible & (active.cik.astype("int64") % 12 == month - 1), "cik"])
    # Include both annual and quarterly filers even when they are different
    # companies. Exercise partial series alongside fully populated ones.
    for kind in ("us_years", "us_quarters"):
        candidates = active.loc[active[kind].gt(0)].sort_values([kind, "cik"])
        for keep in ("first", "last"):
            selected.update(candidates.drop_duplicates("sic", keep=keep).cik)
    return selected


def audit_exports(folder, info, index, issuers):
    """Run actual CSV preparation for every represented SIC and all annual IFRS filers."""
    year = max(info["first_year"], min(info["last_year"], int(info["as_of"][:4]) - 1))
    firms = issuers.drop(columns="coverage_gap", errors="ignore")
    active = index.loc[index.fiscal_year.eq(year)].merge(firms[["cik", "sic"]], on="cik", validate="one_to_one")
    selected = export_sample(active, int(info["as_of"][5:7]))

    def prepare(page):
        data = page.merge(firms, on="cik", validate="many_to_one")
        data["source_version"] = info["version"]
        return apply_policy(data)

    us = intl = 0
    if selected:
        for page in snapshot_pages(folder, sorted(selected), [year], ACCOUNTS, PERIODS, 64):
            data = prepare(page)
            checks = reconciliations(data)
            for periods in (("FY",), QUARTERS):
                original = data.loc[data.period.isin(periods)]
                us += check_csv(original, csv_for(export_periods(data, periods, checks)))
    foreign_issuers = issuers.loc[issuers.foreign_forms.notna()]
    foreign = foreign_issuers.cik.tolist()
    if not set(active.loc[active.ifrs_years.gt(0), "cik"]).issubset(foreign):
        raise ValueError("Hay importes IFRS de emisores sin un informe extranjero identificado.")
    if foreign:
        raw = snapshot_ifrs(folder, foreign, [year])
        data = prepare(ifrs_panel(raw, foreign_issuers, [year], info["as_of"],
                                  legacy=info.get("sector_policy", 1) < 2))
        intl = check_csv(data, ifrs_export(data).to_csv(index=False).encode("utf-8-sig"))
    return year, active.sic.nunique(), len(selected | set(foreign)), us, intl


def alignment_summary(checks, ciks):
    """Distinguish verified additions from unsuccessful requests in the build report."""
    if checks is None:
        return []
    if set(checks) - set(ciks):
        raise ValueError("El cruce con la API contiene emisores fuera del catálogo.")
    services = {"submissions": "Submissions", "companyfacts": "Company Facts"}
    lines = ["", "### Informes ausentes de uno de los archivos SEC",
             "| Fuente consultada | Emisores consultados | Informes buscados | Confirmados | Consultas sin respuesta válida |",
             "|---|---:|---:|---:|---:|"]
    for key, title in services.items():
        attempts = requested = confirmed = errors = 0
        for pair in checks.values():
            if not pair or set(pair) - set(services):
                raise ValueError("Fuente incorrecta en el cruce con la API.")
            if key not in pair:
                continue
            item = pair[key]
            wanted, found = item["requested"], item["confirmed"]
            if (not wanted or sorted(set(wanted)) != wanted or sorted(set(found)) != found
                    or set(found) - set(wanted) or (found and item.get("error"))):
                raise ValueError("Las confirmaciones de la API no corresponden a los informes solicitados.")
            attempts += 1
            requested += len(wanted)
            confirmed += len(found)
            errors += bool(item.get("error"))
        lines.append(f"| {title} | {attempts:,} | {requested:,} | {confirmed:,} | {errors:,} |")
    return lines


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
    if info.get("issuer_hash_policy"):
        certified = issuers.set_index("cik").source_sha256.notna()
        if (certified.sum() != info["issuer_hash_count"] or not certified.loc[~missing].all()):
            raise ValueError("Falta la huella de las fuentes SEC de un emisor con cifras.")
    lines = [f"### Cobertura de {len(ciks):,} emisores · {years[0]}–{years[-1]}",
             f"Combinaciones de emisor, intervalo y frecuencia verificadas · {tested:,}",
             f"Periodos anuales o trimestrales con cifras solo en otras cuentas US GAAP · {supplementary:,}",
             f"Sin importes compatibles en todo el intervalo · {missing.sum():,}", "",
             "| Serie | Emisores con datos | Periodos con datos | Periodos con ingresos |",
             "|---|---:|---:|---:|"]
    for (key, title), revenue in zip(SERIES.items(), ("revenue_years", "revenue_quarters", "ifrs_revenue")):
        lines.append(f"| {title} | {totals[key].gt(0).sum():,} | {totals[key].sum():,} | {totals[revenue].sum():,} |")
    lines.extend(alignment_summary(info.get("feed_alignment"), ciks))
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
    if info.get("verification_policy"):
        checks = info["verified"]
        year, industries, sampled, us, intl = audit_exports(folder, info, current, issuers)
        if info.get("verification_policy", 0) >= 4:
            from profile_audit import all_exports
            domestic, foreign = all_exports(folder, info, issuers, check_csv)
            lines.extend(["", "### Descargas de todo el historial",
                          f"Emisores verificados en ambas frecuencias · {len(issuers):,}",
                          f"Filas de CSV releídas · {domestic:,} US GAAP y {foreign:,} IFRS",
                          f"Referencias de ventas conciliadas · {checks.get('verified_sales', 0):,}",
                          f"Referencias de ventas con otras etiquetas conservadas · {checks.get('off_face_checks', 0):,}",
                          f"Ceros con otra partida de ingresos por revisar · {checks.get('zero_revenue_alerts', 0):,}",
                          f"Observaciones del XBRL original · {checks.get('original_facts', 0):,}",
                          f"Comparativos posteriores separados · {checks.get('posterior_facts', 0):,}"])
        # Include businesses only active outside the six-year benchmark.
        # Also test earlier years on their own so later concepts cannot hide omissions.
        start = max(years[0], year - 5)
        for first, last in dict.fromkeys(((years[0], years[-1]), (years[0], start - 1), (start, year))):
            if first > last:
                continue
            firms, sectors = audit_suggestions(folder, first, last)
            lines.extend(["", f"### Selecciones iniciales con datos · {first}–{last}",
                          f"Consultas anuales y trimestrales verificadas · {firms:,} por emisor y {sectors:,} por SIC"])
        if "unassigned_xbrl" in info:
            pending = info["unassigned_xbrl"]
            if not set(pending).issubset(set(ciks)):
                raise ValueError("Los informes sin asignar no corresponden al catálogo.")
            lines.extend(["", "### Asignación de periodos en todo el historial",
                          f"Trimestres con importes verificados por secuencia · {checks.get('verified_quarter_sequences', 0):,}",
                          f"Cierres XBRL de 10-K o 10-Q pendientes · {sum(map(len, pending.values())):,} "
                          f"en {len(pending):,} emisores"])
        lines.extend(["", f"### Prueba de descarga del ejercicio {year}",
                      f"Emisores seleccionados · {sampled:,} en {industries:,} códigos SIC identificados",
                      f"Filas del CSV verificadas contra la base · {us:,} US GAAP y {intl:,} IFRS"])
        lines.extend(["", "### Comprobación de las fuentes antes de publicar",
                      f"Importes cotejados, incluidos los acumulados · {checks['amounts']:,}",
                      f"Insumos verificados en las fuentes de la SEC · {checks['inputs']:,}",
                      f"Importes con contexto de entidad cotejado en XBRL · {checks.get('scoped_values', 0):,}",
                      f"Importes de otros declarantes con miembro propio · {checks.get('member_values', 0):,}",
                      f"Informes con moneda comparativa IFRS verificada · {checks.get('verified_currency_reports', 0):,}",
                      f"Importes en esa moneda IFRS · {checks.get('comparative_currency_values', 0):,}",
                      f"Faltantes contrastados con conceptos individuales · {info.get('checked_direct_gaps', 0):,}",
                      f"Ingresos cotejados con el estado de resultados · {checks.get('presentation_inputs', 0):,}",
                      f"Desgloses cotejados con los renglones del balance · {checks.get('balance_presentations', 0):,}",
                      f"Controles de capital rescatable por serie · {checks.get('stock_class_controls', 0):,}",
                      f"Importes anuales repetidos en T4 y recalculados · {checks.get('repeated_annual', 0):,}",
                      f"Trimestres con un acumulado actualizado en el propio informe · {checks.get('revised_inputs', 0):,}",
                      f"Trimestres verificados con acumulados sin cambios en enmiendas · {checks.get('amended_residuals', 0):,}",
                      f"Ingresos de T4 confirmados con dos comparativos posteriores · {checks.get('confirmed_revenue_quarters', 0):,}",
                      f"Posibles diferencias de escala entre conceptos de ingresos · {checks.get('scale_alerts', 0):,}",
                      f"Trimestres sin calcular por conflicto de escala · {checks.get('withheld_scale', 0):,}",
                      f"Comparativos posteriores distintos · {checks.get('later_differences', 0):,} de {checks.get('later_checks', 0):,}"])
        lines.extend(["", "### Resultados US GAAP con todos los periodos y sin cambio de control",
                      "| Acumulado | Comparaciones | Con trimestres por resta | Diferencias conservadas |",
                      "|---|---:|---:|---:|"])
        for ref, checked, derived, differences in audit_intervals(folder):
            lines.append(f"| {ref} | {checked:,} | {derived:,} | {differences:,} |")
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
            lines.extend(["", "Una cifra reasignada conserva emisor, cuenta, frecuencia, moneda, "
                          "importe, informe, etiqueta y fechas. Solo cambia su posición fiscal.",
                          "", "| Norma | Cuenta | Emisores afectados | Casillas vacías nuevas | Reasignadas | Sin coincidencia |",
                          "|---|---|---:|---:|---:|---:|"])
            for standard, account, n, cells, moved in lost:
                lines.append(f"| {standard} | {account} | {n:,} | {cells:,} | {moved:,} | {cells-moved:,} |")
            if (info.get("sources_sha256") and info["sources_sha256"] == old_info.get("sources_sha256")
                    and info.get("fiscal_policy") == old_info.get("fiscal_policy")
                    and info.get("sector_policy") == old_info.get("sector_policy")
                    and info["as_of"] == old_info["as_of"] and info["first_year"] == old_info["first_year"]):
                raise ValueError("Desaparecieron importes con las mismas fuentes SEC y fecha de corte.")
            reassigned = sum(row[4] for row in lost)
            missing = sum(row[3] for row in lost) - reassigned
            level = "warning" if missing else "notice"
            print(f"::{level}::Casillas vacías nuevas · {reassigned:,} cifras reasignadas "
                  f"y {missing:,} sin la misma cifra y fuente en otra posición fiscal.")
        migration = {}
        retained = audit_migration(folder, info, old_folder, old_info, counts=migration)
        if retained:
            lines.extend(["", f"Importes anteriores comprobados uno por uno · {retained:,}",
                          f"En la misma posición fiscal · {migration['same_position']:,}",
                          f"Con cambio de numeración fiscal verificado · {migration['fiscal_renumbering']:,}",
                          f"Conservados en su serie específica tras verificar el ingreso principal · {migration['new_headlines']:,}",
                          f"De ellos, con importe distinto en la serie de ingresos · {migration['different_headlines']:,}",
                          f"Importes de otro declarante sustituidos con prueba propia · {migration['corrected_entity']:,}",
                          f"Importes de otro declarante retirados por falta de prueba propia · {migration['withdrawn_entity']:,}",
                          f"Enmiendas verificadas en el XML · {migration['amendments']:,} importes",
                          f"De ellos, con cambios de valor · {migration['revised_amounts']:,}",
                          f"Cuartos trimestres sin base comparable tras la enmienda · {migration['blocked_residuals']:,}"])
        stable = audit_unchanged_issuers(folder, info, old_folder, old_info)
        if stable:
            lines.extend(["", f"Emisores con idénticas fuentes y reglas · {stable:,}. "
                          "Se verificaron los importes y sus referencias en ambos sentidos."])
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
