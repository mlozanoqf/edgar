"""Query and display rules shared by companies, SIC industries and CSV exports."""
from decimal import Decimal
from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from annual_data import ACCOUNTS, BASIC, BALANCE_FIELDS, CALCULATED, HISTORY_FIELDS, REVENUE_BASES
from ifrs_data import IFRS_ACCOUNTS
from sector_data import COMPONENT_FIELDS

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
    "sin_10q_identificado": "Sin 10-Q identificable para ese trimestre al corte",
    "cuenta_ausente": "Existe el informe. Falta la etiqueta de esta cuenta en Company Facts",
    "periodo_incompatible": "La etiqueta existe con otra duración o fecha de inicio",
    "unidad_incompatible": "La cuenta está en otra unidad o moneda",
    "valor_ambiguo": "Hay importes distintos para el mismo concepto y periodo",
    "inicio_anual_no_verificado": "No se pudo verificar el inicio del ejercicio",
    "inicio_trimestral_no_verificado": "No se pudo verificar el inicio del trimestre",
    "cambio_control_t4": "Cambio de control entre los dos informes. T4 sin calcular",
    "ingreso_t4_no_verificado": "El acumulado de nueve meses supera los ingresos anuales. T4 sin verificar",
    "sin_base_q4_compatible": "Falta un acumulado compatible de nueve meses",
    "sin_formulario_compatible": "El índice de la SEC no contiene un 10-K, 10-Q, 20-F o 40-F compatible al corte",
    "sin_importes_verificados": "Hay informes en la SEC, pero no se verificaron importes para las cuentas y periodos cubiertos",
    "sin_companyfacts": "La SEC no ofrece Company Facts para este CIK",
    "sin_submissions": "Sin índice de presentaciones de la SEC",
    "cik_no_verificable": "La SEC no identificó al emisor en Company Facts",
    "cik_incompatible": "El CIK de la respuesta difiere del solicitado",
    "filing_ambiguo": "Varios informes candidatos para el mismo cierre",
    "cronologia_incompatible": "El cierre contradice el orden fiscal de los informes y no se pudo confirmar el periodo",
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
        frame.loc[mask, values + [c for c in (*BALANCE_FIELDS, *COMPONENT_FIELDS, "cumulative_value") if c in frame]] = None
        frame.loc[mask, "status"] = "solo_reportados"
    if "first_sec_filing" in frame:
        first = pd.to_numeric(frame.first_sec_filing.astype("string").str[:4], errors="coerce")
        missing_report = frame.status.isin(["sin_10k_identificado", "sin_10q_identificado", "sin_companyfacts", "sin_anual_ifrs"])
        frame.loc[missing_report & (frame.fiscal_year < first), "status"] = "antes_del_historial_sec"
    return frame


def live_coverage(frame, periods):
    available = frame[frame.period.isin(periods) & frame.value.notna()].copy()
    available["calculated"] = available.status.isin(CALCULATED)
    grouped = available.groupby("account")
    result = grouped.agg(available=("cik", "size"), issuers=("cik", "nunique"),
                         calculated=("calculated", "sum"), single_tag=("tag", "first"))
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
        for key in ("contract_revenue", "revenues_total", "net_sales", "contract_revenue_incl_tax", "bank_total"):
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
    """Keep partially available originals. Never splice alternatives into the same series."""
    selected = set(BASIC)
    n = counts.available.to_dict()
    for main, choices in RELATED.items():
        if main == "revenue":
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
        if not n[main]:
            selected.discard(main)
        selected.add(best)
        if best in ("net_interest", "noninterest_income"):
            selected.update(("net_interest", "noninterest_income"))
            if n["bank_income"]:
                selected.add("bank_income")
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


def table_for(frame, accounts, scale):
    display = frame[["ticker", "account"]].copy()
    display["Periodo"] = period_label(frame)
    display["Importe"] = frame.value.map(lambda v: display_value(v, scale))
    calculated = frame.status.isin(CALCULATED)
    display.loc[calculated, "Importe"] += " *"
    wide = display.pivot(index=["ticker", "Periodo"], columns="account", values="Importe")
    wide = wide.reindex(columns=accounts).rename(columns={a: ACCOUNTS[a][0] for a in accounts})
    result = wide.reset_index().rename(columns={"ticker": "Empresa"})
    if "name_at_close" in frame and frame.name_at_close.notna().any():
        # Keep the present ticker as the lookup key but separate historical identities.
        names = display.assign(nombre=frame.name_at_close).groupby(["ticker", "Periodo"]).nombre.first()
        if "company" not in frame or (frame.name_at_close.notna() & frame.name_at_close.ne(frame.company)).any():
            result.insert(1, "Nombre al cierre", names.reindex(wide.index).fillna("—").to_numpy())
    return result


def csv_for(frame, header=True):
    export = frame.copy()
    export["cuenta"] = export.account.map({a: spec[0] for a, spec in ACCOUNTS.items()})
    export["definicion_ingresos"] = export.tag.map(REVENUE_BASES)
    export["motivo"] = export.status.map(status_label)
    export["etiquetas_buscadas"] = export.account.map({a: " | ".join(spec[2]) for a, spec in ACCOUNTS.items()})
    first = ["ticker", "cik", "company", "fiscal_year", "period", "cuenta", "value", "unit", "motivo"]
    ordered = export[first + [c for c in export if c not in first]]
    return ordered.to_csv(index=False, header=header).encode("utf-8-sig" if header else "utf-8")


def zipped_csv(batches, name, expected):
    """Write one header and the complete grid, holding only compressed bytes between batches."""
    output = BytesIO()
    count = 0
    with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=2) as archive:
        with archive.open(name, "w", force_zip64=True) as stream:
            for batch in batches:
                stream.write(csv_for(batch, header=count == 0))
                count += len(batch)
    if count != expected:
        raise ValueError("La descarga no contiene todos los periodos y cuentas solicitados.")
    return output.getvalue()


def reconciliations(frame):
    """Exact USD checks on unscaled amounts. Never modify an observation to close a gap."""
    output = []
    index = ["cik", "ticker", "fiscal_year", "account"]
    grouped = frame.set_index(index + ["period"])
    values = grouped.value.unstack()
    labels = grouped.status.unstack()
    tags = grouped.tag.unstack()
    breaks = {}
    if "control_report_date" in frame and frame.control_report_date.notna().any():
        dates = frame.loc[frame["end"].notna(), ["cik", "fiscal_year", "period", "control_report_date"]]
        for (code, year), periods in dates.drop_duplicates().groupby(["cik", "fiscal_year"]):
            events = dict(zip(periods.period, periods.control_report_date.fillna("")))
            if len(set(events.values())) > 1:
                breaks[code, year] = events
    for key, amounts in zip(values.index, values.itertuples(index=False, name=None)):
        by_period = dict(zip(values.columns, amounts))
        stock = ACCOUNTS[key[-1]][1] == "instant"
        checks = [("FY", ("Q4",))] if stock else [
            ("H1", ("Q1", "Q2")), ("9M", ("Q1", "Q2", "Q3")), ("FY", ("Q1", "Q2", "Q3", "Q4"))]
        for total, parts in checks:
            annual = by_period.get(total)
            items = [by_period.get(p) for p in parts]
            ready = not pd.isna(annual) and not any(pd.isna(x) for x in items)
            difference = None
            derived = (not stock and total == "FY" and "Q4" in by_period
                       and labels.at[key, "Q4"] == "calculado_q4")
            changed = None
            events = breaks.get((key[0], key[2]))
            split = bool(not stock and events and len({events[p] for p in (*parts, total) if p in events}) > 1)
            if ready and not split:
                difference = str(sum(Decimal(x) for x in items) - Decimal(annual))
                changed = len({tags.at[key, p] for p in (*parts, total)}) > 1
            residual = not stock and any(labels.at[key, p] == "calculado_acumulados"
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
            output.append((*key, " + ".join(parts), total, difference, status, derived, changed))
    return pd.DataFrame(output, columns=index + ["componentes", "referencia", "diferencia_usd",
                                                "control", "t4_calculado", "cambio_etiqueta"])


def export_periods(frame, periods, checks):
    """Attach one annual check per issuer, year and account without changing any source value."""
    keys = ["cik", "fiscal_year", "account"]
    annual = checks.loc[checks.referencia.eq("FY"), keys + [
        "control", "diferencia_usd", "t4_calculado", "cambio_etiqueta"]].rename(columns={
            "control": "control_anual", "diferencia_usd": "diferencia_anual_usd",
            "cambio_etiqueta": "cambio_etiqueta_anual"})
    data = select_periods(frame, periods).merge(annual, on=keys, how="left", validate="many_to_one")
    if data.control_anual.isna().any():
        raise ValueError("Falta un control anual en la descarga.")
    return data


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


def ifrs_export(frame):
    """Unscaled annual IFRS figures, including gaps and their evidence."""
    data = apply_policy(frame).sort_values(["ticker", "fiscal_year", "account"]).copy()
    data["cuenta"] = data.account.map({tag: name for tag, (name, _) in IFRS_ACCOUNTS.items()})
    data["base"] = data.account.map({tag: "saldo_al_cierre" if kind == "instant" else "anual"
                                    for tag, (_, kind) in IFRS_ACCOUNTS.items()})
    data["motivo"] = data.status.map(status_label)
    cols = ["ticker", "cik", "company", "fiscal_year", "period", "cuenta", "value", "unit", "motivo",
            "account", "base", "status", "taxonomy", "tag", "reported_units", "start", "end", "form", "filed",
            "accession", "filing_url", "as_of", "source", "source_version", "source_sha256", "queried_at",
            "catalog_version", "sic", "sicDescription", *HISTORY_FIELDS, *BALANCE_FIELDS]
    return data[[c for c in cols if c in data]]


def ifrs_table(data):
    index = ["ticker", "fiscal_year"]
    groups = data.groupby(index)
    if groups.unit.nunique().gt(1).any():
        raise ValueError("No se pueden combinar monedas de un mismo ejercicio.")
    display = data.assign(importe=data.value.map(lambda v: display_value(v, "Millones")))
    display.loc[display.status.isin(CALCULATED), "importe"] += " *"
    wide = display.pivot(index=index, columns="account", values="importe")
    wide = wide.reindex(columns=IFRS_ACCOUNTS)
    wide.insert(0, "Moneda", groups.unit.first().fillna("—"))
    return wide.reset_index().rename(columns={
        "ticker": "Empresa", "fiscal_year": "Ejercicio",
        **{tag: spec[0] for tag, spec in IFRS_ACCOUNTS.items()}})
