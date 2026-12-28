"""Query and display rules shared by companies, SIC industries and CSV exports."""
from decimal import Decimal
from io import BytesIO
import re
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from annual_data import (ACCOUNTS, BASIC, BALANCE_FIELDS, CALCULATED, CHECK_FIELDS, CONFIRMATION_FIELDS,
                         HISTORY_FIELDS, REPORT_PERIOD, REVENUE_LABELS, REVENUE_COMPARISONS, filing_url,
                         missing_rows)
from ifrs_data import IFRS_ACCOUNTS, IFRS_CORE
from sector_data import BANK_DIFFERENCE, COMPONENT_FIELDS
from rounding import COMPATIBLE, PROOF as PRECISION_PROOF, classify
from precision_index import ARCHIVE as PRECISION_ARCHIVE, DECIMALS

SCALES = {"Millones": 1_000_000, "USD": 1, "Miles de USD": 1_000, "Millones de USD": 1_000_000}
KEYS = ["cik", "fiscal_year", "period", "account"]
REASONS = {
    "observado": "Reportado en USD",
    "observado_ifrs": "Reportado en la moneda indicada",
    "sin_anual_ifrs": "Sin cifras IFRS identificables del informe de ese ejercicio en Company Facts",
    "sin_concepto_ifrs": "Sin importe IFRS de esta cuenta para las fechas del informe",
    "moneda_ifrs_incompatible": "Sin moneda común inequívoca para esta cifra y los totales del informe",
    "calculado_balance": "Pasivo corriente y no corriente, verificado contra el balance",
    "calculado_acumulados": "Trimestre calculado por diferencia de acumulados fiscales",
    "cambio_control_trimestre": "Cambio de control entre los dos informes. Trimestre sin calcular",
    "ingreso_trimestral_no_verificado": "La diferencia de ingresos acumulados es negativa y no se pudo verificar",
    "sin_acumulados_compatibles": "Los dos acumulados no tienen el mismo concepto.",
    "calculado_componentes": "Margen de intereses más ingresos distintos de intereses, conciliado antes de impuestos",
    "solo_componente_bancario": "El importe de contratos o ventas es parcial. Consulta el desglose bancario",
    "desglose_no_conciliado": "El desglose bancario no concilia con el resultado antes de impuestos",
    "calculado_q4": "T4 calculado · año menos nueve meses",
    "solo_reportados": "Solo disponible por cálculo",
    "antes_del_historial_sec": "Año anterior a la primera presentación de este CIK en EDGAR",
    "sin_10k_identificado": "Sin informe anual US GAAP identificable para ese ejercicio al corte",
    "sin_contexto_anual": "Existe el 10-K. Falta su contexto de cierre en Company Facts",
    "sin_10q_identificado": "Sin 10-Q identificable para ese trimestre al corte",
    "cuenta_ausente": "Existe el informe. Falta la etiqueta de esta cuenta en Company Facts",
    "periodo_incompatible": "La etiqueta existe con otra duración o fecha de inicio",
    "ventas_individuales_sin_confirmar": "El importe trimestral de ventas requiere confirmar su periodo o su unidad",
    "cierre_sin_confirmar": "El cierre del informe difiere del índice y no se pudo confirmar con los acumulados",
    "unidad_incompatible": "La cuenta está en otra unidad o moneda",
    "valor_ambiguo": "Hay importes distintos para el mismo concepto y periodo",
    "inicio_anual_no_verificado": "No se pudo verificar el inicio del ejercicio",
    "inicio_trimestral_no_verificado": "No se pudo verificar el inicio del trimestre",
    "cambio_control_t4": "Cambio de control entre los dos informes. T4 sin calcular",
    "cambio_control_confirmacion": "Cambio de control durante el intervalo de confirmación. T4 sin calcular",
    "ingreso_t4_no_verificado": "El acumulado de nueve meses supera los ingresos anuales. T4 sin verificar",
    "sin_base_q4_compatible": "Falta un acumulado compatible de nueve meses",
    "acumulado_previo_ambiguo": "El informe presenta un acumulado anterior incompatible o ambiguo",
    "escala_acumulados_incompatible": "Escala dudosa en un acumulado. Trimestre sin calcular",
    "acumulado_enmendado_sin_confirmar": "No se confirmó el mismo acumulado en el original y sus enmiendas",
    "sin_formulario_compatible": "El índice de la SEC no contiene un 10-K, 10-Q, 20-F o 40-F compatible al corte",
    "sin_importes_verificados": "Hay informes en la SEC, pero no se verificaron importes para las cuentas y periodos cubiertos",
    "sin_companyfacts": "La SEC no ofrece Company Facts para este CIK",
    "sin_submissions": "Sin índice de presentaciones de la SEC",
    "cik_no_verificable": "La SEC no identificó al emisor en Company Facts",
    "cik_incompatible": "El CIK de la respuesta difiere del solicitado",
    "filing_ambiguo": "Varios informes candidatos para el mismo cierre",
    "cronologia_incompatible": "El cierre contradice el orden fiscal de los informes y no se pudo confirmar el periodo",
    "fuera_ejercicio_transicion": "El 10-Q con esa etiqueta no corresponde al nuevo ejercicio fiscal",
    "ejercicio_ambiguo": "El ejercicio o trimestre del informe es ambiguo",
    "error_consulta_red": "Falló la conexión a la SEC",
    "respuesta_sec_invalida": "La SEC devolvió una respuesta incompleta o inválida",
}


def status_label(code):
    if code.startswith("error_consulta_http_"):
        return f"Error de la SEC · HTTP {code.rsplit('_', 1)[1]}"
    return REASONS.get(code, code)


def apply_policy(frame, allow_calculated=True):
    frame = frame.copy()
    if not allow_calculated:
        mask = frame.status.isin(CALCULATED)
        values = ["value", "unit", "tag", "taxonomy", "annual_value", "ytd_value",
                  "ytd_start", "ytd_end", "ytd_accession", "ytd_filed", "ytd_filing_url"]
        extra = (*BALANCE_FIELDS, *COMPONENT_FIELDS, *CHECK_FIELDS, "cumulative_value", "entity_evidence")
        frame.loc[mask, values + [c for c in extra if c in frame]] = None
        frame.loc[mask, "status"] = "solo_reportados"
    if "first_sec_filing" in frame:
        first = pd.to_numeric(frame.first_sec_filing.astype("string").str[:4], errors="coerce")
        missing_report = frame.status.isin(["sin_10k_identificado", "sin_10q_identificado", "sin_companyfacts",
                                            "sin_formulario_compatible", "sin_anual_ifrs"])
        frame.loc[missing_report & (frame.fiscal_year < first), "status"] = "antes_del_historial_sec"
    return frame


def live_coverage(frame, periods):
    available = frame[frame.period.isin(periods) & frame.value.notna()].copy()
    available["calculated"] = available.status.isin(CALCULATED)
    available["bank_difference"] = (available.quality_flag.astype("string").str.contains(
        BANK_DIFFERENCE, regex=False, na=False) if "quality_flag" in available else False)
    grouped = available.groupby("account")
    result = grouped.agg(available=("cik", "size"), issuers=("cik", "nunique"),
                         issuer_ids=("cik", lambda ids: ",".join(sorted(set(ids.astype(str))))),
                         calculated=("calculated", "sum"), single_tag=("tag", "first"),
                         bank_difference=("bank_difference", "any"))
    result.loc[grouped.tag.nunique(dropna=False).ne(1), "single_tag"] = None
    return result.reset_index()


def account_coverage(coverage, total):
    """Collapse a revenue alias only when it uses the same fact in every cell.

    Both rows come from the same report and period in extract_statements. An
    identical tag on a complete grid identifies the same source, including
    both inputs to a derived Q4. Equal amounts alone are never sufficient.
    """
    counts = coverage.set_index("account").reindex(ACCOUNTS)
    for col in ("available", "issuers", "calculated"):
        counts[col] = counts[col].fillna(0).astype(int)
    tag = counts.at["revenue", "single_tag"]
    alias = None
    if total and pd.notna(tag) and counts.at["revenue", "available"] == total:
        for key in ("contract_revenue", "revenues_total", "net_sales", "contract_revenue_incl_tax", "bank_total",
                    "goods_sales", "service_sales", "real_estate_revenue", "operating_leases", "regulated_revenue",
                    "utility_revenue"):
            if (ACCOUNTS[key][2] == (tag,) and counts.at[key, "available"] == total
                    and pd.notna(counts.at[key, "single_tag"]) and counts.at[key, "single_tag"] == tag
                    and counts.at[key, "calculated"] == counts.at["revenue", "calculated"]):
                alias = key
                break
    return counts, alias


# Suggestions only. Each alternative retains its own financial definition and CSV key.
RELATED = {
    "cash": ("bank_cash", "cash_only", "cash_with_restrictions"),
    "equity": ("total_equity", "partners_capital", "members_equity"),
    "revenue": ("premiums", "lease_income", "investment_income"),
    "operating_income": ("pretax",),
    "net_income": ("profit_loss", "income_common"),
}


def suggested_accounts(counts):
    """Rank related series in the expanded list, keeping partial originals accessible."""
    n = counts.available.to_dict()
    selected = {key for key in BASIC if n[key]}
    for main, choices in RELATED.items():
        if main == "revenue":
            if (n[main] and n["bank_income"] and "bank_difference" in counts
                    and counts.at[main, "bank_difference"]):
                selected.add("bank_income")
            # A bank can also have rental income. Suggest its complete breakdown
            # before an incidental line even if the latter has more periods.
            if n["net_interest"] and n["noninterest_income"]:
                choices = ("bank_income", "net_interest", "noninterest_income")
            elif n["bank_income"]:
                choices = ("bank_income",)
            elif n["premiums"] > n[main]:
                choices = ("premiums",)
        best = max(choices, key=lambda key: n[key])
        if n[best] <= n[main]:
            continue
        selected.add(best)
        if best in ("net_interest", "noninterest_income"):
            selected.update(("net_interest", "noninterest_income"))
            if n["bank_income"]:
                selected.add("bank_income")
    if not selected:
        return [key for key in ACCOUNTS if n[key]]
    return [key for key in ACCOUNTS if key in selected]


def period_label(frame):
    return frame.fiscal_year.astype(str) + frame.period.map({
        "FY": "", "Q1": " T1", "Q2": " T2", "Q3": " T3", "Q4": " T4",
    })


def scaled(value, scale):
    if pd.isna(value):
        return None
    return Decimal(str(value)) / SCALES[scale]


def display_value(value, scale):
    number = scaled(value, scale)
    if number is None:
        return "—"
    # Show every reported digit, including small nonzero amounts.
    text = format(number, ",f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def scale_warnings(frame):
    if "revision" not in frame:
        return pd.Series(False, index=frame.index)
    return frame.value.notna() & frame.revision.astype("string").str.contains(
        "diferencia de escala", regex=False, na=False)


def table_for(frame, accounts, scale):
    display = frame[["ticker", "account"]].copy()
    display["Periodo"] = period_label(frame)
    display["Importe"] = frame.value.map(lambda v: display_value(v, scale))
    calculated = frame.status.isin(CALCULATED)
    display.loc[calculated, "Importe"] += " *"
    display.loc[scale_warnings(frame), "Importe"] += " ⚠"
    wide = display.pivot(index=["ticker", "Periodo"], columns="account", values="Importe")
    wide = wide.reindex(columns=accounts).rename(columns={a: ACCOUNTS[a][0] for a in accounts})
    result = wide.reset_index().rename(columns={"ticker": "Empresa"})
    if "revision" in frame and frame.revision.notna().any():
        review = display.loc[frame.revision.notna()].copy()
        review["name"] = review.account.map({k: v[0] for k, v in ACCOUNTS.items()})
        names = review.groupby(["ticker", "Periodo"]).name.agg(", ".join)
        result.insert(2, "Revisar", names.reindex(wide.index).fillna("").to_numpy())
    if "end" in frame:
        close = display.assign(fecha=frame.end.where(frame.value.notna())).groupby(["ticker", "Periodo"]).fecha.first()
        result.insert(2, "Cierre", close.reindex(wide.index).fillna("—").to_numpy())
    if "name_at_close" in frame and frame.name_at_close.notna().any():
        # Keep the present ticker as the lookup key but separate historical identities.
        names = display.assign(nombre=frame.name_at_close).groupby(["ticker", "Periodo"]).nombre.first()
        if "company" not in frame or (frame.name_at_close.notna() & frame.name_at_close.ne(frame.company)).any():
            result.insert(1, "Nombre al cierre", names.reindex(wide.index).fillna("—").to_numpy())
    return result


def csv_for(frame, header=True):
    export = frame.copy()
    if "joint_cik" in export:
        export.loc[export.joint_cik.notna(), "ticker"] = ""
    export["cuenta"] = export.account.map({a: spec[0] for a, spec in ACCOUNTS.items()})
    export["definicion_ingresos"] = export.tag.map(REVENUE_LABELS)
    export["motivo"] = export.status.map(status_label)
    export["etiquetas_buscadas"] = export.account.map({a: " | ".join(spec[2]) for a, spec in ACCOUNTS.items()})
    first = ["ticker", "cik", "company", "fiscal_year", "period", "cuenta", "value", "unit", "motivo"]
    first.extend(k for k in ("estado_dato", "revision") if k in export)
    # Keep a stable schema when the notes have not arrived or the live
    # query runs without an installed release. Missing precision is unknown.
    evidence = [DECIMALS, PRECISION_ARCHIVE, PRECISION_PROOF, "redondeo_compatible"]
    for field in evidence:
        if field not in export:
            export[field] = False if field == "redondeo_compatible" else None
    ordered = export[first + [c for c in export if c not in first + evidence] + evidence]
    return ordered.to_csv(index=False, header=header).encode("utf-8-sig" if header else "utf-8")


def validate_grid(rows, ciks, years, periods, accounts):
    """Every requested cell must occur once, including those with no reported value."""
    axes = dict(cik=ciks, fiscal_year=years, period=periods, account=accounts)
    if (not set(axes).issubset(rows)
            or len(rows) != len(ciks) * len(years) * len(periods) * len(accounts)
            or rows.duplicated(KEYS).any()
            or any(set(rows[key].unique()) != set(values) for key, values in axes.items())):
        raise ValueError("El panel no contiene exactamente las empresas, periodos y cuentas solicitados.")


def ifrs_panel(rows, issuers, years, cutoff, *, legacy=False):
    """Preserve every selected foreign filer, including known source gaps.

    Company Facts can be absent even when Submissions lists a 20-F or 40-F.
    Only a documented issuer-wide gap may explain a missing CIK. A truncated
    series, a failed request or a missing period in an existing grid is an error.
    """
    definitions = IFRS_CORE if legacy else IFRS_ACCOUNTS
    codes = issuers.cik.tolist()
    if len(codes) != len(set(codes)) or issuers.foreign_forms.isna().any():
        raise ValueError("El catálogo de declarantes extranjeros es inconsistente.")
    absent = set(codes) - set(rows.cik)
    if absent:
        gaps = []
        for issuer in issuers.loc[issuers.cik.isin(absent)].itertuples(index=False):
            status = getattr(issuer, "coverage_gap", None)
            if pd.isna(status) or status not in ("sin_companyfacts", "cik_no_verificable"):
                raise ValueError("Falta un declarante en el panel IFRS sin una causa verificada.")
            fields = {k: getattr(issuer, k, None) for k in
                      ("first_sec_filing", "foreign_forms", "sic", "sicDescription", "source_sha256")}
            for row in missing_rows(issuer.cik, years, definitions, cutoff, status):
                gaps.append(row | fields | {"taxonomy": "ifrs-full"})
        missing = pd.DataFrame.from_records(gaps, columns=rows.columns).astype(rows.dtypes.to_dict())
        rows = pd.concat([rows, missing], ignore_index=True)
    validate_grid(rows, codes, years, ("FY",), definitions)
    if not (rows.taxonomy.eq("ifrs-full") & rows.as_of.eq(cutoff)).fillna(False).all():
        raise ValueError("La norma o el corte del panel IFRS es incompatible.")
    return rows


def zipped_csv(batches, name, expected, *, selection=None):
    """Write one schema, verifying whole issuer pages in bounded memory."""
    output = BytesIO()
    count = 0
    columns = None
    if selection is not None:
        ciks, years, periods, accounts = selection
        remaining = set(ciks)
    with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=2) as archive:
        with archive.open(name, "w", force_zip64=True) as stream:
            for batch in batches:
                if not batch.columns.is_unique:
                    raise ValueError("La descarga contiene columnas repetidas.")
                if columns is None:
                    columns = batch.columns
                elif not batch.columns.equals(columns):
                    if set(batch.columns) != set(columns):
                        raise ValueError("Las columnas de la descarga cambian entre páginas.")
                    batch = batch.loc[:, columns]
                if selection is not None:
                    codes = set(batch.cik.unique()) if "cik" in batch else set()
                    if not codes or not codes <= remaining:
                        raise ValueError("La descarga repite o sustituye una empresa entre páginas.")
                    validate_grid(batch, codes, years, periods, accounts)
                    remaining.difference_update(codes)
                stream.write(csv_for(batch, header=count == 0))
                count += len(batch)
    if count != expected or (selection is not None and remaining):
        raise ValueError("La descarga no contiene todos los periodos y cuentas solicitados.")
    return output.getvalue()


def reconciliations(frame):
    """Exact USD checks on unscaled amounts. Never modify an observation to close a gap."""
    output = []
    index = ["cik", "ticker", "fiscal_year", "account"]
    grouped = frame.set_index(index + ["period"])
    values = grouped.value.unstack()
    # The panel index omits empty observations. A missing status is never a calculation.
    labels = grouped.status.unstack(fill_value="")
    tags = grouped.tag.unstack()
    breaks = {}
    if "control_report_date" in frame and frame.control_report_date.notna().any():
        dates = frame.loc[frame["end"].notna(), ["cik", "fiscal_year", "period", "control_report_date"]]
        for (code, year), periods in dates.drop_duplicates().groupby(["cik", "fiscal_year"]):
            events = dict(zip(periods.period, periods.control_report_date.fillna("")))
            if len(set(events.values())) > 1:
                breaks[code, year] = events
    # The three pivots share a grid. Read each row once instead of performing
    # a separate multi-index lookup for every component of a sector download.
    records = (column.itertuples(index=False, name=None) for column in (values, labels, tags))
    for key, amounts, statuses, names in zip(values.index, *records, strict=True):
        by_period = dict(zip(values.columns, amounts))
        by_status = dict(zip(labels.columns, statuses))
        by_name = dict(zip(tags.columns, names))
        stock = ACCOUNTS[key[-1]][1] == "instant"
        checks = [("FY", ("Q4",))] if stock else [
            ("H1", ("Q1", "Q2")), ("9M", ("Q1", "Q2", "Q3")), ("FY", ("Q1", "Q2", "Q3", "Q4"))]
        for total, parts in checks:
            annual = by_period.get(total)
            items = [by_period.get(p) for p in parts]
            ready = not pd.isna(annual) and not any(pd.isna(x) for x in items)
            difference = None
            derived = not stock and total == "FY" and by_status.get("Q4") == "calculado_q4"
            # A switch of definition remains relevant even if a different
            # quarter is missing and the full arithmetic cannot be checked.
            concepts = {by_name[p] for p in (*parts, total)
                        if p in by_period and not pd.isna(by_period[p]) and not pd.isna(by_name[p])}
            changed = True if len(concepts) > 1 else False if ready else None
            events = breaks.get((key[0], key[2]))
            split = bool(not stock and events and len({events[p] for p in (*parts, total) if p in events}) > 1)
            if ready and not split:
                difference = str(sum(Decimal(x) for x in items) - Decimal(annual))
            # A missing Q1 need not hide a conflict between H1 + Q3 and 9M.
            # Compare the published cumulative rows, even when the 10-K
            # supplied a different nine-month figure for a residual.
            prior = None if stock else {"9M": "H1", "FY": "9M"}.get(total)
            pair, pair_difference = None, None
            if prior and not split:
                pair = f"{prior} + {parts[-1]}"
                previous = by_period.get(prior)
                same_entity = not events or len({events[p] for p in (prior, parts[-1], total)
                                                 if p in events}) <= 1
                if same_entity and not any(pd.isna(x) for x in (previous, items[-1], annual)):
                    delta = Decimal(previous) + Decimal(items[-1]) - Decimal(annual)
                    pair_difference = str(delta) if delta else "0"
            residual = not stock and any(by_status[p] == "calculado_acumulados"
                                         for p in parts if p in by_period)
            if split:
                status = "Cambio de control"
            elif not ready:
                status = "Faltan datos"
            elif Decimal(difference):
                status = "Diferencia"
            elif stock:
                status = "Mismo saldo de cierre"
            elif residual:
                status = "Coincide con trimestres calculados"
            elif derived:
                status = "Coincide con T4 calculado"
            else:
                status = "Coincide"
            output.append((*key, " + ".join(parts), total, difference, status, derived, changed, pair, pair_difference))
    checks = pd.DataFrame(output, columns=index + ["componentes", "referencia", "diferencia_usd",
                                                  "control", "t4_calculado", "cambio_etiqueta",
                                                  "acumulado_mas_trimestre", "diferencia_acumulado_usd"])
    return classify(frame, checks)


RESIDUAL_SOURCES = {"Q2": ("H1", "Q1"), "Q3": ("9M", "H1"), "Q4": ("FY", "9M")}


def validate_revenue_confirmations(data):
    """Check the serialized evidence, including both independent post-year-end reports."""
    if data.empty:
        return
    required = [*CONFIRMATION_FIELDS, "cik", "account", "period", "status", "value", "tag", "form",
                "accession", "ytd_accession", "filed", "ytd_filed", "as_of", "quality_flag", "value_evidence",
                "unit", "annual_value", "ytd_value", "cumulative_value"]
    message = "Falta la confirmación de ingresos con dos informes posteriores."
    if not set(required).issubset(data) or data[required].isna().any().any():
        raise ValueError(message)
    for r in data.itertuples(index=False):
        tags = {r.tag, r.ytd_tag}
        reports = {r.accession, r.ytd_accession, r.confirmation_accession, r.confirmation_ytd_accession}
        if (r.account != "revenue" or r.period != "Q4" or r.form != "10-K" or r.status != "calculado_q4"
                or len(tags) != 2 or not tags <= REVENUE_COMPARISONS or r.confirmation_tag not in tags
                or not r.quality_flag.strip() or r.unit != "USD"
                or not Decimal(r.annual_value) == Decimal(r.cumulative_value) > Decimal(r.ytd_value) > 0
                or Decimal(r.value) != Decimal(r.annual_value) - Decimal(r.ytd_value)
                or not r.ytd_filed < r.filed < r.confirmation_ytd_filed < r.confirmation_filed <= r.as_of
                or len(reports) != 4 or not all(re.fullmatch(r"\d{10}-\d{2}-\d{6}", acc) for acc in reports)
                or not all(s in r.value_evidence for s in (
                    r.confirmation_tag, r.confirmation_accession, r.confirmation_ytd_accession))):
            raise ValueError(message)


def validate_residuals(frame):
    """Link both operands to their actual rows, even when two filings have equal amounts."""
    evidence = [field for field in CONFIRMATION_FIELDS if field in frame]
    if evidence:
        confirmed = frame.loc[frame[evidence].notna().any(axis=1)]
        if not confirmed.empty:
            validate_revenue_confirmations(confirmed)
            tags = frame.loc[frame.account.eq("revenue") & frame.tag.notna()].set_index(KEYS).tag.to_dict()
            for r in confirmed.itertuples(index=False):
                if (tags.get((r.cik, r.fiscal_year, "FY", "revenue")) != r.tag
                        or tags.get((r.cik, r.fiscal_year, "9M", "revenue")) != r.ytd_tag):
                    raise ValueError("Las etiquetas originales de los ingresos no coinciden con los acumulados.")
    derived = frame.status.isin(["calculado_q4", "calculado_acumulados"]) & frame.value.notna()
    if not derived.any():
        return
    fields = ["accession", "filed", "start", "end", "value"]
    inputs = ["cumulative_value", "ytd_accession", "ytd_filed", "ytd_start", "ytd_end", "ytd_value"]
    original = ["original_ytd_accession", "original_ytd_filed", "original_ytd_value"]
    if not set(fields + inputs).issubset(frame):
        raise ValueError("Faltan referencias a los acumulados de un trimestre calculado.")
    sources = frame.loc[frame.period.isin(["Q1", "H1", "9M", "FY"]) & frame.value.notna(), KEYS + fields]
    lookup = {(r.cik, r.fiscal_year, r.period, r.account): r for r in sources.dropna().itertuples(index=False)}
    rows = frame.loc[derived].reindex(columns=KEYS + fields + inputs + original)
    message = "Los acumulados del trimestre no coinciden con los informes de la consulta."
    if rows[fields + inputs].isna().any().any() or not rows.period.isin(RESIDUAL_SOURCES).all():
        raise ValueError(message)
    for q in rows.itertuples(index=False):
        current, previous = RESIDUAL_SOURCES[q.period]
        a = lookup.get((q.cik, q.fiscal_year, current, q.account))
        b = lookup.get((q.cik, q.fiscal_year, previous, q.account))
        # A revised prior amount used in the subtraction belongs to the
        # current filing. Its original must still match the earlier 10-Q.
        prior, day, earlier = q.ytd_accession, q.ytd_filed, q.ytd_value
        old = (q.original_ytd_accession, q.original_ytd_filed, q.original_ytd_value)
        if any(pd.notna(v) for v in old):
            if any(pd.isna(v) for v in old) or (prior, day) != (q.accession, q.filed):
                raise ValueError(message)
            prior, day, earlier = old
        if (not a or not b or (a.accession, a.filed, a.start, a.end) != (q.accession, q.filed, q.ytd_start, q.end)
                or (b.accession, b.filed, b.start, b.end) != (prior, day, q.ytd_start, q.ytd_end)
                or Decimal(a.value) != Decimal(q.cumulative_value) or Decimal(b.value) != Decimal(earlier)
                or Decimal(q.cumulative_value) - Decimal(q.ytd_value) != Decimal(q.value)):
            raise ValueError(message)


def export_periods(frame, periods, checks):
    """The annual, half-year and nine-month checks travel with both downloads."""
    validate_closes(frame)
    validate_residuals(frame)
    keys = ["cik", "fiscal_year", "account"]
    annual = checks.loc[checks.referencia.eq("FY"), keys + [
        "control", "diferencia_usd", "t4_calculado", "cambio_etiqueta", "diferencia_acumulado_usd"]
        + ([PRECISION_PROOF] if PRECISION_PROOF in checks else [])].rename(columns={
            "control": "control_anual", "diferencia_usd": "diferencia_anual_usd",
            "diferencia_acumulado_usd": "diferencia_nueve_meses_t4_usd",
            "cambio_etiqueta": "cambio_etiqueta_anual"})
    data = select_periods(frame, periods).merge(annual, on=keys, how="left", validate="many_to_one")
    if data.control_anual.isna().any():
        raise ValueError("Falta un control anual en la descarga.")
    # The issuer history or the sign check can disqualify a residual after
    # its inputs have been identified. Keep them, but never describe a
    # discarded calculation as the value selected for download.
    if "value_evidence" in data:
        for field, note in (
            ("original_ytd_value", "El informe incluye otro importe para el acumulado anterior."),
            ("reported_value", "El dato de T4 repite el importe anual."),
        ):
            if field in data:
                discarded = (data.value.isna() & data[field].notna()
                             & data.status.ne("escala_acumulados_incompatible"))
                data.loc[discarded, "value_evidence"] = note + " Cálculo descartado."
    if "ytd_accession" in data and "form" in frame:
        # Resolve the actual form of the prior amount, including amendments
        # and revised YTD figures carried by the current filing.
        forms = frame.loc[frame.accession.notna(), ["cik", "accession", "form"]].drop_duplicates()
        data = data.merge(forms.rename(columns={"accession": "ytd_accession", "form": "ytd_form"}),
                          on=["cik", "ytd_accession"], how="left", validate="many_to_one")
        if (data.value.notna() & data.ytd_accession.notna() & data.ytd_form.isna()).any():
            raise ValueError("El acumulado no tiene un formulario en la consulta.")
    if "confirmation_tag" in data:
        # Keep the same columns in every page of a multi-company ZIP.
        for prefix in ("confirmation_", "confirmation_ytd_"):
            key = prefix + "accession"
            data[prefix+"url"] = pd.Series(pd.NA, index=data.index, dtype="string")
            mask = data[key].notna()
            if mask.any():
                data.loc[mask, prefix+"url"] = [filing_url(cik, acc) for cik, acc in
                                                data.loc[mask, ["cik", key]].itertuples(index=False, name=None)]
        data["ytd_tag"] = data.ytd_tag.fillna(data.tag.where(data.ytd_accession.notna() & data.value.notna()))
    for reference, label in (("H1", "semestre"), ("9M", "nueve_meses")):
        controls = ["control", "diferencia_usd", "cambio_etiqueta"]
        if reference == "9M":
            controls.append("diferencia_acumulado_usd")
        part = checks.loc[checks.referencia.eq(reference), keys + controls].rename(columns={
                "control": f"control_{label}", "diferencia_usd": f"diferencia_{label}_usd",
                "diferencia_acumulado_usd": "diferencia_semestre_t3_usd",
                "cambio_etiqueta": f"cambio_etiqueta_{label}"})
        data = data.merge(part, on=keys, how="left", validate="many_to_one")
    # Source checks may flag an operand after the residual was computed.
    # Only follow inputs actually used, never a superseded cumulative value.
    computed = data.status.isin(["calculado_q4", "calculado_acumulados"])
    if computed.any():
        columns = keys + ["period"]
        changed, alerts = set(), {}
        if "comparative_value" in frame:
            rows = frame.loc[frame.comparative_value.notna(), columns]
            changed = set(rows.itertuples(index=False, name=None))
        if "quality_flag" in frame:
            rows = frame.loc[frame.quality_flag.notna(), columns + ["quality_flag"]]
            alerts = dict(rows.set_index(columns).quality_flag.items())
        if changed or alerts:
            for i, code, year, account, period in data.loc[computed, columns].itertuples(index=True, name=None):
                revised = "original_ytd_value" in data and pd.notna(data.at[i, "original_ytd_value"])
                used = RESIDUAL_SOURCES[period][:1] if revised else RESIDUAL_SOURCES[period]
                sources = [(code, year, account, p) for p in used]
                current = data.at[i, "quality_flag"] if "quality_flag" in data else None
                reasons = [] if pd.isna(current) else current.split(" · ")
                if any(key in changed for key in sources):
                    reasons.append("Un acumulado usado en la resta cambió en un informe posterior")
                for key in sources:
                    if key in alerts:
                        for note in alerts[key].split(" · "):
                            if note not in reasons:
                                reasons.append(f"Acumulado {key[-1]} usado en la resta ({note})")
                if reasons:
                    data.at[i, "quality_flag"] = " · ".join(reasons)
    return annotate(data)


def annotate(data):
    """Flag series requiring review, keeping gaps, genuine zero and provenance distinct."""
    valid = data.value.notna()
    notes = pd.Series("", index=data.index, dtype="string")

    def mark(mask, text):
        matched = mask.fillna(False) & valid
        if matched.any():
            notes.loc[matched] = notes.loc[matched] + text + " · "

    if "quality_flag" in data:
        notes = (data.quality_flag.astype("string") + " · ").where(valid, "").fillna("")
    if "reported_value" in data:
        mark(data.reported_value.notna(), "T4 repite el anual en la fuente")
    if "original_ytd_value" in data:
        mark(data.original_ytd_value.notna(), "El mismo informe actualiza el acumulado usado en la resta")
    if "balance_control" in data:
        mark(data.balance_control.eq("Diferencia con el desglose"), "Diferencia con el desglose de pasivos")
    if "comparative_value" in data:
        mark(data.comparative_value.notna(), "Otro importe en un informe posterior")
    if "control_anual" in data:
        # Count a resolved review only on the observations the exact
        # reconciliation would have flagged. The whole year keeps its proof.
        resolved = pd.Series(False, index=data.index)
        if PRECISION_PROOF in data:
            for reference, affected in (("anual", valid), ("semestre", data.period.isin(["FY", "Q1", "Q2"])),
                                         ("nueve_meses", data.period.ne("Q4"))):
                mask = data["control_"+reference].eq(COMPATIBLE) & affected
                if mask.any():
                    diff = data.loc[mask, "diferencia_"+reference+"_usd"]
                    resolved.loc[mask] = [prior or (pd.notna(v) and Decimal(v) != 0)
                                          for prior, v in zip(resolved.loc[mask], diff)]
        mark(data.control_anual.eq("Cambio de control"), "Cambio de control")
        mark(data.control_anual.eq("Diferencia"), "La suma trimestral difiere del anual")
        mark(data.control_semestre.eq("Diferencia") & data.period.isin(["FY", "Q1", "Q2"]),
             "Diferencia en el semestre")
        mark(data.control_nueve_meses.eq("Diferencia") & data.period.ne("Q4"),
             "Diferencia en nueve meses")
        for column, quarter, control, note in (
            ("diferencia_semestre_t3_usd", "Q3", "control_nueve_meses", "Semestre más T3 difiere de nueve meses"),
            ("diferencia_nueve_meses_t4_usd", "Q4", "control_anual", "Nueve meses más T4 difiere del anual"),
        ):
            if column in data:
                mismatch = data[column].notna() & data[column].ne("0") & data.period.isin(["FY", quarter])
                resolved |= (mismatch & data[control].eq(COMPATIBLE)).fillna(False)
                mark(mismatch & ~data[control].isin(["Diferencia", COMPATIBLE]), note)
        if PRECISION_PROOF in data:
            data["redondeo_compatible"] = resolved & valid & data[PRECISION_PROOF].notna()
        mark(data.cambio_etiqueta_anual.eq(True)
             | (data.cambio_etiqueta_semestre.eq(True) & data.period.isin(["FY", "Q1", "Q2"]))
             | (data.cambio_etiqueta_nueve_meses.eq(True) & data.period.ne("Q4")),
             "Cambio de etiqueta durante el año")
    data["revision"] = notes.str.rstrip(" ·").replace("", pd.NA)
    data["estado_dato"] = "Reportado"
    data.loc[data.status.isin(CALCULATED), "estado_dato"] = "Calculado"
    data.loc[data.revision.notna(), "estado_dato"] = "Revisar"
    data.loc[~valid, "estado_dato"] = "Faltante"
    return data


def quality_summary(data):
    """Count each exported row once, including a reported or calculated amount under review."""
    counts = data.estado_dato.value_counts()
    parts = []
    for state in ("Reportado", "Calculado", "Revisar", "Faltante"):
        n = counts.get(state, 0)
        if state == "Revisar":
            if n:
                parts.append(f"{n:,} para revisar")
        else:
            parts.append(f"{n:,} {state.lower()}{'' if n == 1 else 's'}")
    return " · ".join(parts)


def select_periods(frame, periods, accumulated=False):
    subset = frame[frame.period.isin(periods)].copy()
    stocks = subset.account.isin([k for k, spec in ACCOUNTS.items() if spec[1] == "instant"])
    if accumulated:
        subset["period"] = subset.period.replace({"H1": "Q2", "9M": "Q3", "FY": "Q4"})
        basis = "acumulado"
    else:
        basis = "anual" if tuple(periods) == ("FY",) else "trimestre"
    subset["base"] = basis
    subset.loc[stocks, "base"] = "saldo_al_cierre"
    return subset.sort_values(["ticker", "fiscal_year", "period", "account"]).reset_index(drop=True)


def validate_closes(frame, *, ifrs=False):
    """Check the fiscal grid at the CSV boundary, including live API queries."""
    keys = ["cik", "fiscal_year", "period"]
    fields = keys + ["end", "accession", "unit"]
    if not frame.value.notna().any():
        return
    required = fields + ["start", "account"]
    if not set(required).issubset(frame):
        raise ValueError("Faltan datos de inicio, cierre, informe o moneda.")
    filled = frame.loc[frame.value.notna(), required]
    actual = filled[fields].drop_duplicates()
    actual["period"] = actual.period.map(REPORT_PERIOD)
    actual = actual.drop_duplicates()
    if (actual.isna().any().any() or actual.duplicated(keys).any()
            or actual.accession.str.strip().eq("").any()
            or pd.to_datetime(actual.end, format="%Y-%m-%d", errors="coerce").isna().any()):
        raise ValueError("Hay importes sin un cierre, informe y moneda únicos para la empresa y periodo.")
    if not actual.unit.str.fullmatch("[A-Z]{3}" if ifrs else "USD").all():
        raise ValueError("Moneda incompatible con la descarga.")
    # H1, 9M and FY have already been mapped to the reports that closed
    # them. An accession must never stand for two different reports.
    actual["period"] = actual.period.replace({"FY": "Q4"})
    ordered = actual.sort_values(keys)
    prior = ordered.groupby("cik").end.shift()
    span = pd.to_datetime(ordered.end).groupby([ordered.cik, ordered.fiscal_year]).agg(["min", "max"])
    if (ordered.duplicated(["cik", "accession"]).any() or ordered.end.le(prior).any()
            or (span["max"] - span["min"]).dt.days.ge(364).any()
            or (ifrs and not filled.period.eq("FY").all())):
        raise ValueError("El orden de los cierres o de los informes es incompatible.")

    definitions = IFRS_ACCOUNTS if ifrs else ACCOUNTS
    flows = [key for key, spec in definitions.items() if spec[1] == "duration"]
    if not filled.account.isin(definitions).all() or filled.start.notna().ne(filled.account.isin(flows)).any():
        raise ValueError("La fecha de inicio no corresponde al tipo de cuenta.")
    ranges = filled.loc[filled.start.notna(), keys + ["start", "end"]].drop_duplicates()
    if ranges.empty:
        return
    if (ranges.duplicated(keys).any() or ranges.start.ge(ranges.end).any()
            or pd.to_datetime(ranges.start, format="%Y-%m-%d", errors="coerce").isna().any()):
        raise ValueError("Los intervalos de resultados tienen fechas de inicio incompatibles.")
    cumulative = ranges.loc[ranges.period.isin(["Q1", "H1", "9M", "FY"])]
    if cumulative.groupby(["cik", "fiscal_year"]).start.nunique().gt(1).any():
        raise ValueError("Los acumulados no comparten el inicio del ejercicio.")
    # A missing neighbor cannot establish a boundary. Where it exists,
    # the next standalone quarter must begin on the very next day.
    following = ranges.loc[ranges.period.isin(["Q2", "Q3", "Q4"]), keys + ["start"]].copy()
    if not following.empty:
        following["period"] = following.period.map({"Q2": "Q1", "Q3": "Q2", "Q4": "Q3"})
        pairs = following.merge(actual[keys + ["end"]], on=keys, validate="one_to_one")
        if (pd.to_datetime(pairs.start) - pd.to_datetime(pairs.end)).ne(pd.Timedelta(days=1)).any():
            raise ValueError("El inicio del trimestre no sigue al cierre anterior.")


def ifrs_export(frame):
    """Unscaled annual IFRS figures, including gaps and their evidence."""
    validate_closes(frame, ifrs=True)
    data = annotate(apply_policy(frame).sort_values(["ticker", "fiscal_year", "account"]).copy())
    data["cuenta"] = data.account.map({tag: name for tag, (name, _) in IFRS_ACCOUNTS.items()})
    data["base"] = data.account.map({tag: "saldo_al_cierre" if kind == "instant" else "anual"
                                    for tag, (_, kind) in IFRS_ACCOUNTS.items()})
    data["motivo"] = data.status.map(status_label)
    cols = ["ticker", "cik", "company", "fiscal_year", "period", "cuenta", "value", "unit", "motivo",
            "estado_dato", "revision", "account", "base", "status", "taxonomy", "tag", "reported_units", "start", "end", "form", "filed",
            "accession", "filing_url", "as_of", "source", "source_version", "source_sha256", "queried_at",
            "catalog_version", "sic", "sicDescription", *HISTORY_FIELDS, *BALANCE_FIELDS,
            "source_check", "reported_fy", "reported_fp", "period_evidence", "comparative_value",
            "comparative_accession", "comparative_filed", "comparative_url", "entity_evidence"]
    return data[[c for c in cols if c in data]]


def ifrs_choices(data):
    """One annual list for the whole IFRS panel. Keep every issuer of the original series."""
    counts = data.groupby("account", observed=True).value.count().to_dict()
    options = [k for k in IFRS_ACCOUNTS if k in counts and (counts[k] or k in IFRS_CORE)]
    selected = ["Assets", "Liabilities", "Equity", "CashAndCashEquivalents",
                "Revenue", "ProfitLossFromOperatingActivities", "ProfitLoss"]
    issuers = data.loc[data.value.notna()].groupby("account", observed=True).cik.agg(set).to_dict()
    operating, pretax = selected[5], "ProfitLossBeforeTax"
    if (counts.get(pretax, 0) > counts.get(operating, 0)
            and issuers.get(operating, set()) <= issuers.get(pretax, set())):
        selected[5] = pretax
    if not counts.get("Revenue"):
        sources = ("RevenueFromContractsWithCustomers", "InsuranceRevenue",
                   "InterestRevenueCalculatedUsingEffectiveInterestMethod")
        nonempty = [k for k in sources if counts.get(k)]
        if nonempty:
            selected[4] = max(nonempty, key=lambda k: (len(issuers[k]), counts[k]))
    default = [k for k in selected if counts.get(k)] or [k for k in options if counts[k]][:7]
    return counts, options, default


def ifrs_table(data):
    index = ["ticker", "fiscal_year"]
    groups = data.groupby(index)
    if groups.unit.nunique().gt(1).any():
        raise ValueError("No se pueden combinar monedas de un mismo ejercicio.")
    display = data.assign(importe=data.value.map(lambda v: display_value(v, "Millones")))
    display.loc[display.status.isin(CALCULATED), "importe"] += " *"
    display.loc[scale_warnings(data), "importe"] += " ⚠"
    wide = display.pivot(index=index, columns="account", values="importe")
    wide = wide.reindex(columns=[k for k in IFRS_ACCOUNTS if k in wide.columns])
    wide.insert(0, "Moneda", groups.unit.first().fillna("—"))
    if "revision" in data and data.revision.notna().any():
        review = data.loc[data.revision.notna(), index + ["account"]].copy()
        review["name"] = review.account.map({tag: spec[0] for tag, spec in IFRS_ACCOUNTS.items()})
        names = review.groupby(index).name.agg(", ".join)
        wide.insert(1, "Revisar", names.reindex(wide.index).fillna(""))
    if "end" in data:
        close = data.assign(fecha=data.end.where(data.value.notna())).groupby(index).fecha.first()
        wide.insert(0, "Cierre", close.reindex(wide.index).fillna("—"))
    return wide.reset_index().rename(columns={
        "ticker": "Empresa", "fiscal_year": "Ejercicio",
        **{tag: spec[0] for tag, spec in IFRS_ACCOUNTS.items()}})
