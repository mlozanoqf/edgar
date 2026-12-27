"""Issuer-specific coverage of the full published grid and changes across releases."""
from collections import namedtuple
from datetime import date, timedelta
from decimal import Decimal
from itertools import groupby

import pandas as pd

from annual_data import ACCOUNTS, BASIC, filing_url
from annual_sources import snapshot_database

LABELS = {
    "assets": "activos", "liabilities": "pasivos", "equity": "capital_controladora",
    "cash": "efectivo", "revenue": "ingresos", "operating_income": "utilidad_operativa",
    "net_income": "utilidad_neta_controladora",
}
STATES = {"Reportado": "reportados", "Calculado": "calculados",
          "Revisar": "revisar", "Faltante": "faltantes"}
PER_ACCOUNT = [LABELS[k] + "_sin_alertas" for k in BASIC]


def longest_span(rows, pending):
    """All seven accounts clean. Calendar adjacency also needs matching calendar dates and control."""
    length = best = 0
    start = left = right = None
    previous = None
    for row in rows:
        if (row.sin_alertas != len(BASIC) or not row.inicio or not row.cierre
                or row.inicio > row.cierre or row.inicio < row.control <= row.cierre
                or any(row.inicio <= day <= row.cierre for _, day in pending)):
            length = 0
            previous = None
            continue
        if (not previous or previous.control != row.control
                or date.fromisoformat(previous.cierre) + timedelta(days=1) != date.fromisoformat(row.inicio)):
            length = 0
            start = row.etiqueta
        length += 1
        if length >= best:
            best, left, right = length, start, row.etiqueta
        previous = row
    return dict(mayor_serie_sin_alertas=best, serie_desde=left, serie_hasta=right)


def history_page(data, frequency, info, *, by_account=True):
    """Count *slots*, not only nonempty observations. Keep issuers with no assigned periods."""
    annual = frequency == "Anual"
    # Rejected filings keep the accession as a diagnostic. Only an assigned
    # fiscal year (even without any usable amounts) establishes a boundary.
    assigned = data.accession.notna() & data.reported_fy.notna()
    clean = data.estado_dato.isin(("Reportado", "Calculado"))
    if ((data.value.notna() & ~assigned).any()
            or not clean.eq(data.value.notna() & data.revision.isna()).all()):
        raise ValueError("Existen importes sin informe asignado o con un estado incoherente.")
    keys = ["cik", "fiscal_year", "period"]
    mask = data[keys].copy()
    mask["asignado"] = assigned
    mask["trimestral"] = assigned & data.form.isin(("10-Q", "10-Q/A"))
    mask["cierre"] = data.end.where(assigned)
    mask["inicio"] = data.start.where(clean)
    mask["control"] = data.control_report_date.fillna("")
    mask["sin_alertas"] = clean
    mask["disponibles"] = data.value.notna()
    mask["redondeo_compatible"] = clean & data.get("redondeo_compatible", False)
    counts = [*STATES.values(), "redondeo_compatible"]
    for label, field in STATES.items():
        mask[field] = data.estado_dato.eq(label)
    if by_account:
        counts.extend(PER_ACCOUNT)
        for key, field in zip(BASIC, PER_ACCOUNT, strict=True):
            mask[field] = clean & data.account.eq(key)
    periods = mask.groupby(keys, sort=True).agg({
        "asignado": "max", "trimestral": "max", "cierre": "first", "inicio": "first",
        "control": "first", "sin_alertas": "sum", "disponibles": "sum", **dict.fromkeys(counts, "sum")
    }).reset_index()
    periods["etiqueta"] = periods.fiscal_year.astype(str) + ("" if annual else " " + periods.period)
    for field in ("inicio", "cierre"):
        periods[field] = periods[field].fillna("")
    fields = ["disponibles", "sin_alertas", *counts]
    for cik, group in groupby(periods.itertuples(index=False), key=lambda r: r.cik):
        grid = list(group)
        valid = [i for i, r in enumerate(grid) if r.asignado]
        slots = grid[valid[0]:valid[-1]+1] if valid else []
        unmatched = [(kind, d) for kind, d in info.get("unassigned_xbrl", {}).get(cik, ())
                     if not annual or kind == "10-K"]
        totals = {name: sum(getattr(r, name) for r in slots) for name in fields}
        expected = len(BASIC) * len(slots)
        if (totals["disponibles"] + totals["faltantes"] != expected
                or totals["sin_alertas"] + totals["revisar"] != totals["disponibles"]
                or totals["reportados"] + totals["calculados"] != totals["sin_alertas"]
                or by_account and sum(totals[k] for k in PER_ACCOUNT) != totals["sin_alertas"]):
            raise ValueError("El historial no coincide con los estados de la descarga.")
        status = "Con informes"
        if not slots:
            status = "Sin informes asignados"
        elif not annual and not any(r.trimestral for r in slots):
            status = "Solo cierres anuales"
        span = longest_span(slots, unmatched)
        complete = (status == "Con informes" and not unmatched
                    and span["mayor_serie_sin_alertas"] == len(slots))
        yield dict(cik=cik, frecuencia=frequency, corte=info["as_of"], historial=status,
                   primer_periodo=slots[0].etiqueta if slots else None,
                   ultimo_periodo=slots[-1].etiqueta if slots else None,
                   primer_cierre=slots[0].cierre if slots else None,
                   ultimo_cierre=slots[-1].cierre if slots else None,
                   periodos_por_cuenta=len(slots), periodos_con_informe=len(valid),
                   huecos_internos=len(slots)-len(valid), esperados=expected, **totals,
                   periodos_completos_sin_alertas=sum(r.sin_alertas == len(BASIC) for r in slots),
                   **span, historial_continuo_sin_alertas=complete if "unassigned_xbrl" in info else None,
                   cierres_xbrl_sin_asignar=len(unmatched) if "unassigned_xbrl" in info else None,
                   informes_sin_asignar=" | ".join(f"{kind} {d}" for kind, d in unmatched))


def continuous_benchmark(data, frequency, info, totals, cells):
    """Check continuity only inside the fixed window. Preserve the per-cell counts."""
    if "unassigned_xbrl" not in info:
        return pd.Series(pd.NA, index=totals.index, dtype="boolean")
    result = pd.Series(False, index=totals.index, dtype="boolean")
    complete = totals.index[totals.sin_alertas.eq(totals.esperados)]
    if len(complete):
        for row in history_page(data.loc[data.cik.isin(complete)], frequency, info):
            result.at[row["cik"]] = (row["historial"] == "Con informes"
                                     and row["mayor_serie_sin_alertas"] == cells)
    return result


def historical_table(rows, quality, info):
    table = pd.DataFrame(rows)
    identifiers = ["ticker", "cik", "company", "sic", "frecuencia"]
    keys = ["cik", "frecuencia"]
    if len(table) != info["issuers"] * 2 or table.duplicated(keys).any():
        raise ValueError("Falta una frecuencia o un emisor en el historial.")
    if set(info.get("unassigned_xbrl", {})) - set(table.cik):
        raise ValueError("Hay cierres pendientes fuera del catálogo.")
    out = quality[identifiers].merge(table, on=keys, how="left", validate="one_to_one")
    if out.historial.isna().any():
        raise ValueError("El historial no corresponde al catálogo.")
    return out


Observation = namedtuple("Observation", "value accession form start end unit tag status ytd_accession")


def changed_inputs(previous, current):
    """Drop unchanged amounts before matching sources. Compare only common CIKs and fiscal years."""
    first = max(m["first_year"] for _, m in (previous, current))
    last = min(m["last_year"] for _, m in (previous, current))
    with snapshot_database("1500MB") as db:
        for name, (folder, _) in zip(("prior", "latest"), (previous, current), strict=True):
            db.read_parquet(str(folder / "issuers.parquet")).create_view(name + "_catalog")
            db.read_parquet(str(folder / "annual.parquet")).create_view(name + "_rows")
        db.execute("""CREATE TEMP TABLE common AS
                      SELECT cik, ticker FROM latest_catalog SEMI JOIN prior_catalog USING (cik)""")
        for name in ("prior", "latest"):
            db.execute(f"""
                CREATE TEMP TABLE {name}_data AS
                SELECT cik, account, fiscal_year, period,
                       struct_pack(value := value, accession := accession, form := form,
                                   "start" := "start", "end" := "end", unit := unit, tag := tag,
                                   status := status, ytd_accession := ytd_accession) AS obs
                FROM {name}_rows SEMI JOIN common USING(cik)
                WHERE fiscal_year BETWEEN ? AND ? AND value IS NOT NULL
                  AND period IN ('FY','Q1','Q2','Q3','Q4') AND account IN (SELECT unnest(?))
            """, [first, last, list(BASIC)])
        changed = db.execute("""
            SELECT ticker, cik, account, fiscal_year, period, p.obs, n.obs
            FROM prior_data p FULL OUTER JOIN latest_data n USING(cik, account, fiscal_year, period)
            JOIN common USING(cik)
            WHERE p.obs IS DISTINCT FROM n.obs
        """).fetchall()
    return changed


def pair_changes(changes):
    """Match the same filing and dates first. A moved observation is neither gained nor lost."""
    old, new = {}, {}
    before, after = {}, {}
    for ticker, cik, account, year, period, prev, now in changes:
        key = ticker, cik, account, year, period
        for value, cells, sources in ((prev, old, before), (now, new, after)):
            if value is None:
                continue
            obs = Observation(**value)
            identity = cik, account, period == "FY", obs.form, obs.accession, obs.start, obs.end, obs.unit
            if not obs.accession or not obs.end or obs.unit != "USD" or key in cells or identity in sources:
                raise ValueError("Fuente incompleta o repetida en los cambios históricos.")
            cells[key], sources[identity] = obs, key
    for identity in before.keys() & after.keys():
        left, right = before[identity], after[identity]
        yield left, old.pop(left), right, new.pop(right)
    for key in old.keys() | new.keys():
        yield key if key in old else None, old.get(key), key if key in new else None, new.get(key)


def historical_changes(previous, current):
    """Return raw USD strings without routing large values through floating point."""
    def detail(cik, key, obs):
        if not obs:
            return [None] * 11
        return [*key[-2:], obs.value, obs.form, obs.accession, obs.start, obs.end, obs.tag, obs.status,
                obs.ytd_accession, filing_url(cik, obs.accession)]

    rows = []
    for left, prev, right, now in pair_changes(changed_inputs(previous, current)):
        ticker, cik, account, _, _ = right or left
        if not prev:
            change = "Incorporado"
        elif not now:
            change = "Retirado"
        elif left != right:
            change = "Reasignado" if Decimal(prev.value) == Decimal(now.value) else "Reasignado y modificado"
        elif Decimal(prev.value) != Decimal(now.value):
            change = "Modificado"
        elif prev[1:] != now[1:]:
            change = "Cambio de fuente o método"
        else:
            continue
        rows.append([ticker, cik, ACCOUNTS[account][0], change, previous[1]["as_of"], current[1]["as_of"],
                     *detail(cik, left, prev), *detail(cik, right, now)])
    fields = ["ejercicio", "periodo", "importe_usd", "formulario", "informe", "inicio", "cierre",
              "etiqueta", "estado", "informe_acumulado", "fuente"]
    columns = ["ticker", "cik", "cuenta", "cambio", "corte_anterior", "corte_actual",
               *(f"{field}_{suffix}" for suffix in ("anterior", "actual") for field in fields)]
    table = pd.DataFrame(rows, columns=columns, dtype=object)
    table["ticker"] = table.ticker.astype("string").str.replace(r"^(?=\s*[=+@-])", "'", regex=True)
    return table.sort_values(["ticker", "ejercicio_actual", "periodo_actual", "ejercicio_anterior",
                              "periodo_anterior", "cuenta"], ignore_index=True)
