"""Index availability for all issuers and check monthly coverage by filing family."""
from pathlib import Path
import os
import tempfile
import zipfile

import duckdb
import pandas as pd

from annual_sources import current_snapshot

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
                WHERE status IN ('observado', 'calculado_q4') AND period IN ('FY','Q1','Q2','Q3','Q4')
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
                FROM international WHERE status = 'observado_ifrs' GROUP BY cik, fiscal_year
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


def availability_notes(totals, quarterly):
    """Highlight unavailable choices without excluding them or relabeling annual facts."""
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
    return notes[notes.ne("")].to_dict()


def summary(folder, info, previous=None):
    ciks = pd.read_parquet(folder / "issuers.parquet", columns=["cik"]).cik
    years = range(info["first_year"], info["last_year"] + 1)
    current = coverage_index(folder)
    totals = by_issuer(current, ciks, years)
    if len(totals) != info["issuers"] or not totals.index.is_unique:
        raise ValueError("El catálogo no contiene exactamente una fila por CIK.")
    missing = totals[list(SERIES)].sum(axis=1).eq(0)
    lines = [f"### Cobertura de {len(ciks):,} emisores · {years[0]}–{years[-1]}",
             f"Sin importes compatibles en todo el intervalo · {missing.sum():,}", "",
             "| Serie | Emisores con datos | Periodos con datos | Periodos con ingresos |",
             "|---|---:|---:|---:|"]
    for (key, title), revenue in zip(SERIES.items(), ("revenue_years", "revenue_quarters", "ifrs_revenue")):
        lines.append(f"| {title} | {totals[key].gt(0).sum():,} | {totals[key].sum():,} | {totals[revenue].sum():,} |")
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
        report = summary(*current_snapshot(Path(sys.argv[1])), previous)
        print(report)
        if os.getenv("GITHUB_STEP_SUMMARY"):
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as output:
                output.write(report)
