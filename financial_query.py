"""Query and display rules shared by companies, SIC industries and CSV exports."""
from decimal import Decimal
from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from annual_data import ACCOUNTS, BASIC, BALANCE_FIELDS, CALCULATED, CHECK_FIELDS, HISTORY_FIELDS, REVENUE_BASES
from ifrs_data import IFRS_ACCOUNTS
from sector_data import BANK_DIFFERENCE, COMPONENT_FIELDS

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
    "acumulado_previo_ambiguo": "El informe presenta un acumulado anterior incompatible o ambiguo",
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
        frame.loc[mask, values + [c for c in (*BALANCE_FIELDS, *COMPONENT_FIELDS, *CHECK_FIELDS, "cumulative_value") if c in frame]] = None
        frame.loc[mask, "status"] = "solo_reportados"
    if "first_sec_filing" in frame:
        first = pd.to_numeric(frame.first_sec_filing.astype("string").str[:4], errors="coerce")
        missing_report = frame.status.isin(["sin_10k_identificado", "sin_10q_identificado", "sin_companyfacts", "sin_anual_ifrs"])
        frame.loc[missing_report & (frame.fiscal_year < first), "status"] = "antes_del_historial_sec"
    return frame


def live_coverage(frame, periods):
    available = frame[frame.period.isin(periods) & frame.value.notna()].copy()
    available["calculated"] = available.status.isin(CALCULATED)
    available["bank_difference"] = (available.quality_flag.astype("string").str.contains(
        BANK_DIFFERENCE, regex=False, na=False) if "quality_flag" in available else False)
    grouped = available.groupby("account")
    result = grouped.agg(available=("cik", "size"), issuers=("cik", "nunique"),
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
    if "revision" in frame and frame.revision.notna().any():
        review = display.loc[frame.revision.notna()].copy()
        review["name"] = review.account.map({k: v[0] for k, v in ACCOUNTS.items()})
        names = review.groupby(["ticker", "Periodo"]).name.agg(", ".join)
        result.insert(2, "Revisar", names.reindex(wide.index).fillna("").to_numpy())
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
    export["definicion_ingresos"] = export.tag.map(REVENUE_BASES)
    export["motivo"] = export.status.map(status_label)
    export["etiquetas_buscadas"] = export.account.map({a: " | ".join(spec[2]) for a, spec in ACCOUNTS.items()})
    first = ["ticker", "cik", "company", "fiscal_year", "period", "cuenta", "value", "unit", "motivo"]
    first.extend(k for k in ("estado_dato", "revision") if k in export)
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
    return pd.DataFrame(output, columns=index + ["componentes", "referencia", "diferencia_usd",
                                                "control", "t4_calculado", "cambio_etiqueta",
                                                "acumulado_mas_trimestre", "diferencia_acumulado_usd"])


def export_periods(frame, periods, checks):
    """The annual, half-year and nine-month checks travel with both downloads."""
    keys = ["cik", "fiscal_year", "account"]
    annual = checks.loc[checks.referencia.eq("FY"), keys + [
        "control", "diferencia_usd", "t4_calculado", "cambio_etiqueta", "diferencia_acumulado_usd"]].rename(columns={
            "control": "control_anual", "diferencia_usd": "diferencia_anual_usd",
            "diferencia_acumulado_usd": "diferencia_nueve_meses_t4_usd",
            "cambio_etiqueta": "cambio_etiqueta_anual"})
    data = select_periods(frame, periods).merge(annual, on=keys, how="left", validate="many_to_one")
    if data.control_anual.isna().any():
        raise ValueError("Falta un control anual en la descarga.")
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
            windows = {"Q2": ("H1", "Q1"), "Q3": ("9M", "H1"), "Q4": ("FY", "9M")}
            for i, code, year, account, period in data.loc[computed, columns].itertuples(index=True, name=None):
                revised = "original_ytd_value" in data and pd.notna(data.at[i, "original_ytd_value"])
                used = windows[period][:1] if revised else windows[period]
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
                mark(data[column].notna() & data[column].ne("0") & data[control].ne("Diferencia")
                     & data.period.isin(["FY", quarter]), note)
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


def ifrs_export(frame):
    """Unscaled annual IFRS figures, including gaps and their evidence."""
    data = annotate(apply_policy(frame).sort_values(["ticker", "fiscal_year", "account"]).copy())
    data["cuenta"] = data.account.map({tag: name for tag, (name, _) in IFRS_ACCOUNTS.items()})
    data["base"] = data.account.map({tag: "saldo_al_cierre" if kind == "instant" else "anual"
                                    for tag, (_, kind) in IFRS_ACCOUNTS.items()})
    data["motivo"] = data.status.map(status_label)
    cols = ["ticker", "cik", "company", "fiscal_year", "period", "cuenta", "value", "unit", "motivo",
            "estado_dato", "revision", "account", "base", "status", "taxonomy", "tag", "reported_units", "start", "end", "form", "filed",
            "accession", "filing_url", "as_of", "source", "source_version", "source_sha256", "queried_at",
            "catalog_version", "sic", "sicDescription", *HISTORY_FIELDS, *BALANCE_FIELDS,
            "source_check", "period_evidence", "comparative_value", "comparative_accession", "comparative_filed", "comparative_url"]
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
    if "revision" in data and data.revision.notna().any():
        review = data.loc[data.revision.notna(), index + ["account"]].copy()
        review["name"] = review.account.map({tag: spec[0] for tag, spec in IFRS_ACCOUNTS.items()})
        names = review.groupby(index).name.agg(", ".join)
        wide.insert(1, "Revisar", names.reindex(wide.index).fillna(""))
    return wide.reset_index().rename(columns={
        "ticker": "Empresa", "fiscal_year": "Ejercicio",
        **{tag: spec[0] for tag, spec in IFRS_ACCOUNTS.items()}})
