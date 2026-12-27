"""Compare the fixed seven accounts with seven named series for one issuer.

Count the same history, including internal gaps. An alternative is its own
series and can never be credited as a recovery of the original definition.
"""
from collections import defaultdict

import pandas as pd

from annual_data import ACCOUNTS, BASIC, PERIODS, QUARTERS
from annual_sources import snapshot_database, snapshot_ifrs, snapshot_pages
from financial_query import apply_policy, csv_for, export_periods, ifrs_export, ifrs_panel, reconciliations
from historical_coverage import history_page
from sector_profiles import choose_series, industry

WINDOWS = {"Anual": ("FY",), "Trimestral": QUARTERS}


def plans_for(folder, issuers):
    amounts = defaultdict(dict)
    with snapshot_database("512MB") as db:
        rows = db.execute("""
            SELECT cik, period='FY' AS annual, account, count(*) AS n
            FROM read_parquet(?)
            WHERE value IS NOT NULL AND period IN ('FY', 'Q1', 'Q2', 'Q3', 'Q4')
            GROUP BY cik, annual, account
        """, [str(folder / "annual.parquet")]).fetchall()
        for cik, annual, account, n in rows:
            amounts[cik, "Anual" if annual else "Trimestral"][account] = n
    for company in issuers.itertuples(index=False):
        for frequency in WINDOWS:
            key = company.cik, frequency
            available = amounts.pop(key, {})
            plan = choose_series(industry(company.sic), available, {a: 1 for a in available})
            if (len(set(plan.slots)) != len(BASIC) or len(plan.slots) != len(BASIC)
                    or bool(available) != bool(plan.chosen) or set(plan.chosen) - available.keys()
                    or any(available.get(a, 0) < available.get(b, 0) or ACCOUNTS[a][1] != ACCOUNTS[b][1]
                           for a, b in zip(plan.slots, BASIC, strict=True))):
                raise ValueError(f"Selección sin respaldo en el historial del CIK {key[0]}.")
            yield key, plan, available
    if amounts:
        raise ValueError("Hay cifras fuera del catálogo de empresas.")


def profile_quality(folder, info, issuers, changed):
    """Read the named series with the same calendar and checks used for downloads."""
    codes = sorted({cik for cik, _ in changed})
    if not codes:
        return {}
    years = range(info["first_year"], info["last_year"] + 1)
    keys = {k for series in changed.values() for k in series}
    accounts = [k for k in ACCOUNTS if k in keys]
    results = {}
    for page in snapshot_pages(folder, codes, years, accounts, PERIODS, 32):
        batch = page.cik.unique()
        pairs = [(c, a) for c in batch for a in dict.fromkeys(
            k for freq in WINDOWS for k in changed.get((c, freq), ()))]
        source = page.merge(pd.DataFrame(pairs, columns=["cik", "account"]),
                            on=["cik", "account"], validate="many_to_one")
        source = apply_policy(source.merge(issuers, on="cik", validate="many_to_one"))
        checks = reconciliations(source)
        for freq, periods in WINDOWS.items():
            selected = [(c, a) for c in batch for a in changed.get((c, freq), ())]
            if not selected:
                continue
            keys = pd.DataFrame(selected, columns=["cik", "account"])
            data = export_periods(source, periods, checks).merge(
                keys, on=["cik", "account"], validate="many_to_one")
            if (len(data) != len(years) * len(periods) * len(keys)
                    or data.duplicated(["cik", "fiscal_year", "period", "account"]).any()):
                raise ValueError("El historial del perfil no contiene exactamente siete series por periodo.")
            for row in history_page(data, freq, info, by_account=False):
                results[row["cik"], freq] = row
    if set(results) != set(changed):
        raise ValueError("Faltan empresas en el control del historial por perfil.")
    return results


def profile_table(folder, history, info=None):
    """One row per issuer and frequency. No credit for removing an empty account."""
    issuers = pd.read_parquet(folder / "issuers.parquet", columns=["cik", "sic", "ticker", "company", "first_sec_filing"])
    records, changed = [], {}
    original = {(r["cik"], r["frecuencia"]): r for r in history}
    for (cik, frequency), plan, amounts in plans_for(folder, issuers):
        count = lambda keys: sum(amounts.get(k, 0) for k in keys)
        periods = original[cik, frequency]["esperados"] // len(BASIC)
        if any(amounts.get(k, 0) > periods for k in (*BASIC, *plan.slots)):
            raise ValueError("Una serie supera el historial asignado a la empresa.")
        full = lambda keys: sum(periods > 0 and amounts.get(k, 0) == periods for k in keys)
        row = dict(cik=cik, frecuencia=frequency, perfil=plan.profile,
                   basicas=count(BASIC), disponibles_perfil=count(plan.slots),
                   cuentas_completas_basicas=full(BASIC), cuentas_completas_perfil=full(plan.slots),
                   otras_definiciones=sum(a != b for a, b in zip(plan.slots, BASIC, strict=True)),
                   cuentas_visibles=" | ".join(ACCOUNTS[k][0] for k in plan.chosen))
        for n, key in enumerate(plan.slots, 1):
            row[f"serie_{n}"] = ACCOUNTS[key][0]
            row[f"datos_{n}"] = amounts.get(key, 0)
        if plan.slots != BASIC:
            changed[cik, frequency] = plan.slots
        records.append(row)
    if info:
        checks = profile_quality(folder, info, issuers, changed)
        for row in records:
            key = row["cik"], row["frecuencia"]
            prior = original[key]
            result = checks.get(key, prior)
            if (row["disponibles_perfil"] != result["disponibles"] or any(
                    prior[k] != result[k] for k in ("primer_periodo", "ultimo_periodo", "esperados", "historial"))):
                raise ValueError("Los intervalos de las series básicas y las del perfil no coinciden.")
            for field in ("sin_alertas", "revisar", "historial_continuo_sin_alertas", "mayor_serie_sin_alertas"):
                row[field + "_basicas"] = prior[field]
                row[field + "_perfil"] = result[field]
    issuers = issuers.drop(columns="first_sec_filing")
    keys = ["cik", "frecuencia"]
    period = pd.DataFrame(history)[keys + ["historial", "primer_periodo", "ultimo_periodo", "esperados", "disponibles"]]
    output = issuers.merge(period, on="cik", validate="one_to_many").merge(
        pd.DataFrame(records), on=keys, validate="one_to_one")
    if (len(output) != 2 * len(issuers) or not output.basicas.eq(output.disponibles).all()
            or (output.disponibles_perfil > output.esperados).any()):
        raise ValueError("El perfil y el historial usan bases de comparación distintas.")
    output = output.drop(columns="disponibles")
    output["faltantes_perfil"] = output.esperados - output.disponibles_perfil
    for key in ("ticker", "sic", "company"):
        output[key] = output[key].astype("string").str.replace(r"^(?=\s*[=+@-])", "'", regex=True)
    return output.sort_values(["ticker", *keys])


def all_exports(folder, info, issuers, check_csv, *, page_size=32, progress=None):
    """Read back the real CSV for every issuer and fiscal year, including blanks.

    Exercise seven slots even when the UI hides empty series. Include unusual
    defaults that only appear in filings with no basic or related accounts.
    """
    years = range(info["first_year"], info["last_year"] + 1)
    firms = issuers.drop(columns="coverage_gap", errors="ignore")
    wanted = {}
    totals = {}
    for key, plan, amounts in plans_for(folder, issuers):
        chosen = tuple(dict.fromkeys((*plan.slots, *plan.chosen)))
        wanted[key] = chosen
        totals[key] = sum(amounts.get(k, 0) for k in chosen)
    if len(wanted) != info["issuers"] * 2:
        raise ValueError("La selección no abarca a todos los emisores.")
    keys = {a for chosen in wanted.values() for a in chosen}
    accounts = [k for k in ACCOUNTS if k in keys]

    def prepare(page):
        data = page.merge(firms, on="cik", validate="many_to_one")
        data["source_version"] = info["version"]
        return apply_policy(data)

    us = intl = completed = 0
    for page in snapshot_pages(folder, sorted(firms.cik), years, accounts, PERIODS, page_size):
        codes = page.cik.unique()
        selected = [(cik, a) for cik in codes for a in dict.fromkeys(
            a for freq in WINDOWS for a in wanted[cik, freq])]
        query = page.merge(pd.DataFrame(selected, columns=["cik", "account"]),
                           on=["cik", "account"], validate="many_to_one")
        data = prepare(query)
        checks = reconciliations(data)
        for frequency, periods in WINDOWS.items():
            keys = [(cik, a) for cik in codes for a in wanted[cik, frequency]]
            ids = pd.DataFrame(keys, columns=["cik", "account"])
            source = data.loc[data.period.isin(periods)].merge(ids, on=["cik", "account"], validate="many_to_one")
            actual = source.groupby("cik", observed=True).value.count().to_dict()
            if (len(source) != len(keys) * len(periods) * len(years)
                    or any(actual.get(cik) != totals.pop((cik, frequency)) for cik in codes)):
                raise ValueError("La descarga y las cuentas disponibles difieren.")
            export = export_periods(data, periods, checks).merge(ids, on=["cik", "account"], validate="many_to_one")
            us += check_csv(source, csv_for(export))
        completed += len(codes)
        if progress and completed % (page_size * 10) == 0:
            progress(completed, us)
    if totals or completed != info["issuers"]:
        raise ValueError("Faltan descargas de emisores del catálogo.")
    foreign = issuers.loc[issuers.foreign_forms.notna()].sort_values("cik")
    for i in range(0, len(foreign), page_size * 2):
        group = foreign.iloc[i:i + page_size * 2]
        raw = snapshot_ifrs(folder, group.cik.tolist(), years)
        data = prepare(ifrs_panel(raw, group, years, info["as_of"]))
        intl += check_csv(data, ifrs_export(data).to_csv(index=False).encode("utf-8-sig"))
    return us, intl
