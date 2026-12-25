"""Company and industry selection, account availability and auditable downloads."""
import os
import re
from datetime import date, datetime, timezone
from pathlib import Path
from zipfile import BadZipFile

import pandas as pd
import pyarrow as pa
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from annual_data import ACCOUNTS, BALANCE_FIELDS, BASIC, CALCULATED, CATALOG_VERSION, FIELDS, PERIODS, QUARTERS, REVENUE_BASES
from sector_data import COMPONENT_FIELDS
from annual_sources import (
    DEFAULT_ROOT, current_snapshot, get_json, live_catalog, live_rows,
    snapshot_coverage, snapshot_ifrs, snapshot_pages, snapshot_rows, valid_contact,
)
from coverage_audit import availability_notes, by_issuer, coverage_index, has_coverage, live_index, other_periods
from snapshot_release import refresh
from financial_query import (
    KEYS, suggested_accounts, account_coverage, apply_policy, csv_for, ifrs_export, ifrs_table, live_coverage, period_label, reconciliations,
    export_periods, status_label, table_for, zipped_csv,
)

cached_json = st.cache_data(ttl=3600, max_entries=20, show_spinner=False)(get_json)
cached_catalog = st.cache_data(ttl=86400, max_entries=4, show_spinner=False)(live_catalog)
cached_index = st.cache_data(max_entries=2, show_spinner=False)(coverage_index)
cached_coverage = st.cache_data(max_entries=64, show_spinner=False)(snapshot_coverage)
cached_issuers = st.cache_data(max_entries=3, show_spinner=False)(pd.read_parquet)
LIVE_FIELDS = (*FIELDS, "first_sec_filing", "foreign_forms", "sic", "sicDescription", "source_sha256")
LIVE_SCHEMA = pa.schema([(k, pa.int32() if k == "fiscal_year" else pa.string()) for k in LIVE_FIELDS])


@st.cache_resource(ttl=300, show_spinner=False)
def sync_release(root, catalog_version):
    # Include the schema version in Streamlit's cache key across hot deployments.
    refresh(root)
    dataset = current_snapshot(root)
    if not dataset or dataset[1]["catalog_version"] != catalog_version:
        raise ValueError("La actualización del catálogo no se ha completado.")
    return dataset[1]["version"]


def monthly_dataset(root):
    if "EDGAR_SNAPSHOT_ROOT" in os.environ:
        return current_snapshot(root)
    try:
        sync_release(root, CATALOG_VERSION)
    except (OSError, ValueError, KeyError, BadZipFile):
        local = current_snapshot(root)
        if local:
            st.caption("La actualización está pendiente. Se utiliza la última carga compatible disponible.")
        return local
    # Recover even if the local catalog changed or disappeared during the cache TTL.
    try:
        local = current_snapshot(root)
    except (OSError, ValueError, KeyError):
        local = None
    if not local:
        sync_release.clear(root, CATALOG_VERSION)
        sync_release(root, CATALOG_VERSION)
        local = current_snapshot(root)
    return local


def configured_contact():
    try:
        agent = st.secrets.get("SEC_USER_AGENT") or st.secrets.get("SEC_CONTACT_EMAIL")
    except StreamlitSecretNotFoundError:
        agent = None
    agent = agent or os.getenv("SEC_USER_AGENT") or os.getenv("SEC_CONTACT_EMAIL")
    return agent if valid_contact(agent) else None


def toggle_catalog():
    st.session_state["whole_catalog"] = not st.session_state.get("whole_catalog", False)


def issuer_label(row, requested, notes=None):
    # The SEC groups several securities under a single CIK. Alphabetical
    # ordering does not establish which security the user requested.
    symbols = row.ticker.split(" / ")
    primary = symbols[0] if len(symbols) == 1 else next((s for s in requested if s in symbols), "")
    parts = [primary, row.company]
    if notes is not None:
        parts.extend((notes.get(row.cik), " / ".join(s for s in symbols if s != primary)))
    return " · ".join(x for x in parts if x)


def pick_issuers(issuers, mode, default_sample, notes, eligible=None):
    industry = mode == "Industria SIC"
    if industry:
        sectors = issuers.dropna(subset=["sic"]).drop_duplicates("sic")
        labels = {r.sic: f"{r.sic} · {r.sicDescription}" for r in sectors.itertuples() if r.sic != "0"}
        if not labels:
            st.warning("La clasificación por industria requiere el catálogo de la SEC de la carga masiva.")
            return issuers.iloc[:0]
        code = st.selectbox("Industria", sorted(labels), index=None, format_func=labels.get,
                            placeholder="Nombre en inglés o código SIC")
        issuers = issuers[issuers.sic.eq(code)] if code else issuers.iloc[:0]
        if issuers.empty:
            return issuers

    key = f"companies_{mode}" if not industry else f"companies_sic_{code}"
    defaults = []
    if not industry:
        ticker = st.query_params.get("ticker", "AMZN" if default_sample else "").upper()
        defaults = [r.cik for r in issuers.itertuples() if ticker in r.ticker.split(" / ")]
    choices = issuers
    if eligible is not None:
        ok = issuers.cik.isin(eligible)
        if industry:
            st.caption(f"{ok.sum():,} de {len(issuers):,} con datos. La industria completa incluye los faltantes.")
        else:
            whole = st.session_state.get("whole_catalog", False)
            if not whole:
                # Keep explicit selections across frequency and date changes, including deep links.
                current = st.session_state.get(key, defaults)
                choices = issuers[ok | issuers.cik.isin(current)]
            with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
                st.markdown(f"**{ok.sum():,} con datos**", width="content")
                st.button("Solo con datos" if whole else "Ver todas", type="tertiary", on_click=toggle_catalog)
        choices = choices.sort_values("cik", key=lambda s: ~s.isin(eligible), kind="stable")
    requested = () if industry else (ticker,)
    names = {row.cik: issuer_label(row, requested, notes) for row in choices.itertuples()}
    ciks = st.multiselect("Limitar a empresas" if industry else "Empresas", list(names),
                          format_func=names.get, default=[c for c in defaults if c in names], key=key,
                          label_visibility="collapsed" if eligible is not None and not industry else "visible",
                          placeholder="Toda la industria" if industry else "Ticker o razón social")
    if industry:
        return issuers[issuers.cik.isin(ciks)] if ciks else issuers
    with st.expander("Pegar una lista de tickers"):
        raw = st.text_area("Separados por espacios, comas o líneas", placeholder="NVDA, JPM, WMT", key="pasted_tickers")
        ticker_map = {t: r.cik for r in issuers.itertuples() for t in r.ticker.split(" / ")}
        symbols = set(re.findall(r"[^,;\s]+", raw.upper()))
        unknown = sorted(symbols - ticker_map.keys())
        if unknown:
            st.warning("Fuera del catálogo · " + ", ".join(unknown))
        if symbols:
            ciks = [ticker_map[t] for t in symbols if t in ticker_map]
            st.caption("La lista sustituye la selección de arriba.")
    return issuers[issuers.cik.isin(ciks)]


def choose_periods(first, last):
    frequency = st.radio("Frecuencia", ["Anual", "Trimestral"], horizontal=True,
                         index=int(st.query_params.get("frecuencia") == "trimestral"), key="frequency")
    left, right = st.columns(2)
    years = list(range(last, first - 1, -1))
    end = min(last, max(first, date.today().year - 1))
    if st.query_params.get("hasta") in {str(y) for y in years}:
        end = int(st.query_params["hasta"])
    start = max(first, end - 2)
    if st.query_params.get("desde") in {str(y) for y in years}:
        start = int(st.query_params["desde"])
    start_year = left.selectbox("Desde", years, index=years.index(start), key="first_fy")
    end_year = right.selectbox("Hasta", years, index=years.index(end), key="last_fy")
    periods = QUARTERS if frequency == "Trimestral" else ("FY",)
    return tuple(range(start_year, end_year + 1)), periods


def read_live(selected, years, contact, cutoff):
    # For a single company retain the published history to suggest years without a second query.
    query_years = tuple(range(2009, int(cutoff[:4]) + 2)) if len(selected) == 1 else years
    signature = (CATALOG_VERSION, tuple(selected.cik), query_years, cutoff)
    if len(selected) > 20:
        st.caption(f"Esta consulta en vivo puede requerir {2 * len(selected):,} solicitudes o más.")
    if st.button("Consultar la SEC", type="primary"):
        bar = st.progress(0)
        batches = []
        for i, cik in enumerate(selected.cik, 1):
            rows = live_rows(cik, query_years, ACCOUNTS, cutoff, contact, cached_json, PERIODS, include_ifrs=True)
            batches.append(pa.RecordBatch.from_pylist(rows, schema=LIVE_SCHEMA))
            bar.progress(i / len(selected), text=f"{i} de {len(selected)} empresas")
        bar.empty()
        data = pa.Table.from_batches(batches).to_pandas(types_mapper=pd.ArrowDtype)
        st.session_state["statements"] = signature, data
    result = st.session_state.get("statements")
    return result[1] if result and result[0] == signature else None


def restore_selection():
    st.session_state["manual_accounts"] = False


def select_accounts(accounts):
    st.session_state["manual_accounts"] = True
    st.session_state["selected_accounts"] = list(accounts)
    for key in ACCOUNTS:
        st.session_state[f"pick_{key}"] = key in accounts


def change_account(key):
    st.session_state["manual_accounts"] = True
    chosen = set(st.session_state["selected_accounts"])
    if st.session_state[f"pick_{key}"]:
        chosen.add(key)
    else:
        chosen.discard(key)
    st.session_state["selected_accounts"] = [a for a in ACCOUNTS if a in chosen]


def account_pickers(coverage, total):
    counts, alias = account_coverage(coverage, total)
    manual = st.session_state.get("manual_accounts", False)
    defaults = suggested_accounts(counts)
    chosen = st.session_state["selected_accounts"] if manual else defaults
    available = [a for a in ACCOUNTS if counts.at[a, "available"]]
    if available and not set(chosen).intersection(available):
        if manual:
            st.info("Hay cifras en otras cuentas.")
        else:
            chosen = available
    # Preserve an explicitly chosen tag across queries. Do not export it twice.
    duplicate = "revenue" if alias in chosen else alias
    visible = [a for a in ACCOUNTS if a != duplicate and (a in BASIC or a in available or a in chosen)]
    chosen = [a for a in visible if a in chosen]
    st.session_state["selected_accounts"] = chosen
    complete = [a for a in visible if counts.at[a, "available"] == total]
    head, action = st.columns([2, 1], vertical_alignment="center")
    head.caption(f"{total:,} observaciones por cuenta · {len(complete)} cuentas completas")
    with action.container(horizontal=True, horizontal_alignment="right"):
        if manual and (not complete or chosen == complete):
            st.button("Volver a las sugeridas", on_click=restore_selection)
        elif complete:
            st.button("Elegir las completas", on_click=select_accounts,
                      args=(complete,), help="Selecciona todas las cuentas con datos en cada empresa y periodo.")

    def account_row(key):
        widget = f"pick_{key}"
        if not manual or widget not in st.session_state:
            st.session_state[widget] = key in chosen
        n = counts.at[key, "available"]
        color = "green" if n == total else "orange" if n else "gray"
        label = ACCOUNTS[key][0]
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center", gap="xsmall"):
            st.checkbox(label, key=widget, on_change=change_account, args=(key,))
            st.markdown(f":{color}-badge[{n:,}/{total:,}]")

    for col, kind, title in zip(st.columns(2), ("instant", "duration"), ("Balance general", "Estado de resultados")):
        options = [a for a in visible if ACCOUNTS[a][1] == kind]
        primary = [a for a in options if a in defaults or a == "income_tax" or a in chosen
                   or (a == alias and duplicate == "revenue")]
        extra = sorted((a for a in options if a not in primary), key=lambda a: -counts.at[a, "available"])
        with col.container(border=True, gap="xsmall"):
            n = sum(a in chosen for a in options)
            with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
                st.markdown(f"**{title}**")
                st.caption(f"{n} seleccionadas" if n != 1 else "1 seleccionada")
            for key in primary:
                account_row(key)
            other = sum(a in chosen for a in extra)
            if extra:
                with st.expander(f"Otras cuentas ({len(extra)})" + (f" · {other} en la selección" if other else "")):
                    for key in extra:
                        account_row(key)
    return chosen


def show_evidence(data):
    detail = data.copy()
    detail["cuenta"] = detail.account.map({k: v[0] for k, v in ACCOUNTS.items()})
    detail["definicion_ingresos"] = detail.tag.map(REVENUE_BASES)
    detail["periodo"] = period_label(detail)
    detail["motivo"] = detail.status.map(status_label)
    detail["edgar"] = "https://www.sec.gov/edgar/browse/?CIK=" + detail.cik
    return detail


@st.fragment
def industry_download(full_export, name):
    # Keep generation and download in this session. A changed query clears the prepared file.
    action = st.empty()
    if action.button("Preparar CSV completo", type="primary"):
        action.empty()
        with st.spinner("Comprimiendo todas las filas…"):
            try:
                data = full_export(name + ".csv")
            except (OSError, ValueError):
                st.error("El archivo quedó incompleto. Vuelve a preparar la descarga.")
                return
        action.download_button("Descargar todo · CSV en ZIP", data, name + ".zip",
                               mime="application/zip", type="primary", on_click="ignore")


def show_results(frame, accounts, periods, years, full_export=None):
    if frame.duplicated(KEYS).any():
        st.error("Hay más de una observación para la misma empresa, periodo y cuenta.")
        return
    checks = reconciliations(frame)
    data = export_periods(frame, periods, checks)
    missing = data.value.isna()
    derived = data.status.isin(CALCULATED)
    direct = len(data) - missing.sum() - derived.sum()
    left, right = st.columns([2, 1], vertical_alignment="center")
    count = f"{len(accounts)} cuentas" if len(accounts) > 1 else "1 cuenta"
    left.write(f"**{count}** · {direct:,} reportados · {derived.sum():,} calculados · {missing.sum():,} faltantes")
    kind = "anual" if periods == ("FY",) else "trimestral"
    name = f"edgar_{kind}_{years[0]}_{years[-1]}"
    if full_export:
        with right:
            industry_download(full_export, name)
    else:
        right.download_button("Descargar CSV en USD", csv_for(data), f"{name}.csv", mime="text/csv", type="primary", on_click="ignore")
    annual = checks[checks.referencia.eq("FY")]
    if "control_report_date" in data and data.control_report_date.notna().any():
        dates = data.loc[data["end"].notna(), ["cik", "control_report_date"]].drop_duplicates()
        changes_by_cik = dates.groupby("cik").size().gt(1)
        if changes_by_cik.any() or annual.control.eq("Cambio de control").any():
            st.warning("Hay cambios de control en este historial. Revisa el nombre al cierre de cada periodo.")
    gaps = annual.control.eq("Diferencia").sum()
    changes = annual.cambio_etiqueta.sum()
    differences = data.get("balance_control", pd.Series(dtype=str)).eq("Diferencia con el desglose").sum()
    if gaps or changes or differences:
        alerts = [f"{n:,} {text}" for n, text in ((gaps, "diferencias anuales"), (changes, "cambios de etiqueta"),
                                                 (differences, "diferencias en pasivos")) if n]
        st.caption(" · ".join(alerts))
    mode = st.segmented_control("Revisar", ["Tabla", "Faltantes", "Conciliación", "Fuentes"], default="Tabla",
                                label_visibility="collapsed", key="review")
    if mode == "Faltantes":
        if not missing.any():
            st.success("Todos los importes solicitados están disponibles.")
            return
        absent = show_evidence(data[missing])
        st.caption("La primera presentación en EDGAR identifica el inicio del historial disponible para ese CIK. La fecha de constitución puede ser anterior.")
        if absent.status.eq("valor_ambiguo").any():
            st.info("Si los ingresos son ambiguos, selecciona Ingresos totales, Ingresos de contratos o Ventas netas por separado.")
        if absent.status.eq("cuenta_ausente").any():
            st.caption("Una cuenta puede estar agrupada, tener una etiqueta propia del emisor o no aplicar. Consulta el informe original.")
        if absent.foreign_forms.notna().any():
            st.caption("Esta descarga incluye US GAAP en USD. Las cifras IFRS disponibles en 20-F y 40-F se descargan en la vista anual por separado.")
        st.dataframe(absent[["ticker", "periodo", "cuenta", "motivo", "reported_units", "first_sec_filing",
                             "foreign_forms", "filing_url", "edgar"]], hide_index=True,
                     column_config={"first_sec_filing": "Primer filing SEC", "foreign_forms": "Otros formularios",
                                    "reported_units": "Unidades encontradas", "filing_url": st.column_config.LinkColumn("Informe", display_text="Ver"),
                                    "edgar": st.column_config.LinkColumn("Historial", display_text="EDGAR")})
    elif mode == "Conciliación":
        st.caption("Por ejercicio completo. El balance de T4 usa el cierre del 10-K. Los informes 20-F y 40-F solo aportan cifras anuales. En resultados se resta el acumulado publicado de la suma de trimestres, en USD.")
        if frame.status.eq("calculado_q4").any():
            st.caption("Cuando T4 se obtiene por resta, la coincidencia anual depende de ese cálculo.")
        checks["cuenta"] = checks.account.map({a: ACCOUNTS[a][0] for a in accounts})
        st.dataframe(checks.drop(columns=["account", "cik"]), hide_index=True)
        st.download_button("Controles de esta página" if full_export else "Descargar controles",
                           checks.to_csv(index=False).encode("utf-8-sig"),
                           f"{name}_controles.csv", mime="text/csv")
    elif mode == "Fuentes":
        st.caption("Valores en USD. Company Facts agrupa conceptos estándar a nivel del emisor y omite el identificador XML del contexto.")
        detail = show_evidence(data)
        basis = [k for k in (*COMPONENT_FIELDS, "cumulative_value", "ytd_value", "name_at_close", "control_report_date", "control_filing_url", "cash_check_tag", "cash_check_value", "asset_check_tag", "asset_check_value", "balance_check_assets_tag", *BALANCE_FIELDS) if k in detail and detail[k].notna().any()]
        st.dataframe(detail[["ticker", "periodo", "cuenta", "value", "motivo", "definicion_ingresos", "start", "end",
                             "filed", "tag", *basis, "reported_fp", "period_evidence",
                             "filing_url", "ytd_filing_url"]], hide_index=True,
                     column_config={"component_formula": "Fórmula", "component_inputs": "Cifras y controles",
                                    "ytd_component_inputs": "Componentes del acumulado anterior",
                                    "cumulative_value": "Acumulado", "ytd_value": "Acumulado anterior",
                                    "name_at_close": "Nombre al cierre", "control_report_date": "Fecha informe de control",
                                    "control_filing_url": st.column_config.LinkColumn("Cambio de control", display_text="8-K"),
                                    "definicion_ingresos": "Definición de ingresos", "reported_fp": "Periodo declarado",
                                    "balance_formula": "Suma", "balance_inputs": "Componentes",
                                    "balance_control": "Control de pasivos", "current_value": "Pasivo corriente",
                                    "noncurrent_value": "Pasivo no corriente", "period_evidence": "Verificación del periodo",
                                    "filing_url": st.column_config.LinkColumn("Informe", display_text="Ver"),
                                    "ytd_filing_url": st.column_config.LinkColumn("Acumulado anterior", display_text="Ver")})
    else:
        note = "Millones de USD en pantalla · CSV en USD sin escalar"
        if derived.any():
            note += " · \\* Importe calculado"
        if missing.any():
            note += " · — Dato faltante"
        st.caption(note)
        st.dataframe(table_for(data, accounts, "Millones de USD"), hide_index=True, height=395)


def select_fiscal_year(year, quarterly):
    st.session_state["first_fy"] = year
    st.session_state["last_fy"] = year
    st.session_state["frequency"] = "Trimestral" if quarterly else "Anual"


def offer_fiscal_year(year, quarterly, rows):
    """Only link to an actual observation. The proposed year is never applied implicitly."""
    periods = QUARTERS if quarterly else ("FY",)
    available = rows[rows.period.isin(periods) & rows.fiscal_year.eq(year) & rows.value.notna()]
    if available.empty:
        return False
    first = available.sort_values("end").iloc[0]
    label = "trimestres" if quarterly else "datos anuales"
    st.subheader(f"Hay {label} en el ejercicio fiscal {year}")
    if quarterly:
        close = date.fromisoformat(first.end).strftime("%d/%m/%Y")
        st.write(f"El primer trimestre disponible de ese ejercicio ({first.period.replace('Q', 'T')}) "
                 f"cerró el {close}. La búsqueda usa el año fiscal que figura en el informe.")
    else:
        st.write(f"El informe {first.form} contiene importes anuales para ese ejercicio.")
    st.button(f"Ver {label} de {year}", type="primary", on_click=select_fiscal_year, args=(year, quarterly))
    st.link_button("Ver informe en la SEC", first.filing_url)
    return True


def switch_to_annual():
    st.session_state["frequency"] = "Anual"


def show_ifrs(data, years):
    export = ifrs_export(data)
    reported = export.value.notna()
    calculated = export.status.isin(CALCULATED)
    currencies = sorted(export.unit.dropna().unique())
    label = currencies[0] if len(currencies) == 1 else "moneda por fila"
    st.markdown("**Balance y resultados anuales · IFRS**")
    st.caption(f"{reported.sum() - calculated.sum():,} reportados · {calculated.sum():,} calculados · "
               f"{(~reported).sum():,} faltantes · Millones en pantalla, unidades en el CSV" +
               (r" · \* Importe calculado" if calculated.any() else ""))
    st.download_button(f"Descargar CSV anual IFRS · {label}", export.to_csv(index=False).encode("utf-8-sig"),
                       f"edgar_ifrs_anual_{years[0]}_{years[-1]}.csv", mime="text/csv",
                       type="primary", on_click="ignore")
    st.dataframe(ifrs_table(export), hide_index=True)
    with st.expander("Fuentes y faltantes IFRS"):
        st.dataframe(export[["ticker", "fiscal_year", "cuenta", "value", "unit", "motivo", "start", "end",
                             "form", "filed", "account", *[k for k in BALANCE_FIELDS if k in export], "filing_url"]], hide_index=True, column_config={
            "fiscal_year": "Ejercicio", "value": "Importe", "unit": "Moneda", "account": "Etiqueta buscada",
            "filing_url": st.column_config.LinkColumn("Informe", display_text="Ver")})


def foreign_panel(companies, annual, years, periods, only_foreign, has_us_annual):
    """Explain foreign filing coverage without substituting annual observations for quarters."""
    forms = sorted({form for entry in companies.foreign_forms for form in entry.split(", ")})
    found = annual[annual.value.notna()]
    annual_count = found[["cik", "fiscal_year"]].drop_duplicates().shape[0]
    units = sorted(found.unit.unique())
    form_label = " y ".join(forms)
    if only_foreign:
        if periods == QUARTERS:
            st.subheader("Sin serie trimestral compatible")
        if has_us_annual and periods == QUARTERS:
            st.caption("Hay cifras anuales US GAAP en USD para esta selección.")
            st.button("Ver datos anuales", type="primary", on_click=switch_to_annual)
        elif not annual_count:
            if annual.status.eq("moneda_ifrs_incompatible").any():
                st.info("Hay varias monedas en los estados IFRS y no se pudo determinar una moneda común "
                        "para los importes. Consulta los informes de la SEC.")
            else:
                st.info(f"El historial contiene informes {form_label}. No se encontraron cifras anuales "
                        "compatibles para las cuentas y ejercicios seleccionados en Company Facts.")
        elif periods == QUARTERS:
            currency = units[0] if len(units) == 1 else "moneda por fila"
            if len(companies) == 1:
                st.caption(f"IFRS · {currency} · {annual_count} de {len(years)} ejercicios con datos.")
            else:
                st.caption(f"Hay datos anuales IFRS para {found.cik.nunique():,} empresas.")
            st.button("Ver datos anuales IFRS", type="primary", on_click=switch_to_annual)
        else:
            show_ifrs(annual, years)
        if len(companies) == 1:
            cik = companies.cik.iloc[0]
            st.link_button("Ver informes en la SEC", f"https://www.sec.gov/edgar/browse/?CIK={cik}")
    elif annual_count:
        if periods == QUARTERS:
            st.caption(f"Emisores con datos IFRS anuales · {found.cik.nunique():,}. "
                       "Para descargarlos por separado, elige Anual.")
        else:
            with st.expander(f"Descarga anual IFRS por separado · {found.cik.nunique():,} con datos"):
                show_ifrs(annual, years)


def render_explorer():
    st.set_page_config(page_title="EDGAR Explorer", layout="wide", initial_sidebar_state="expanded")
    st.html("""<style>
        .stMainBlockContainer {padding-top: 3.5rem; padding-bottom: 2rem}
        [data-testid="stSidebarUserContent"] {padding-top: 0}
        [data-testid="stVerticalBlock"] {gap: .75rem}
        [data-testid="stHeadingWithActionElements"] h1 {font-size: 2rem; letter-spacing: -.04em}
        .stMain [data-testid="stCaptionContainer"] p, .stMain .stCaptionContainer p {color: #425864}
    </style>""")
    st.title("Estados financieros")
    st.sidebar.header("EDGAR Explorer")
    mode = st.sidebar.radio("Seleccionar por", ["Empresa", "Industria SIC"], horizontal=True)
    contact = configured_contact()
    use_live = mode == "Empresa" and (st.query_params.get("fuente") == "sec" or bool(contact))
    root = Path(os.getenv("EDGAR_SNAPSHOT_ROOT", DEFAULT_ROOT))
    dataset = None
    if not use_live:
        try:
            dataset = monthly_dataset(root)
        except (KeyError, OSError, ValueError, BadZipFile):
            dataset = None
        if not dataset:
            if mode == "Industria SIC":
                st.warning("El catálogo mensual de industrias no está disponible. Puedes consultar por empresa.")
                return
            st.info("La carga mensual no está disponible. La consulta por empresa usará la API de la SEC.")
            use_live = True

    with st.sidebar:
        live = None
        if use_live:
            if not contact:
                contact = st.text_input("Correo de contacto para la SEC", type="password",
                                        help="Se envía a la SEC para identificar las solicitudes.").strip()
            if not valid_contact(contact):
                st.info("Introduce un correo de contacto para consultar la SEC.")
                return
            try:
                issuers = cached_catalog(contact, None)
            except (OSError, ValueError, KeyError):
                st.error("No se pudo cargar el catálogo de la SEC. Revisa el contacto o vuelve a intentarlo.")
                return
            with st.expander("Fecha de publicación"):
                cutoff = st.date_input("Usar informes publicados hasta", max_value=date.today(),
                                       min_value=date(2009, 1, 1)).isoformat()
            first, last = 2009, int(cutoff[:4]) + 1
        else:
            folder, info = dataset
            issuers = cached_issuers(folder / "issuers.parquet")
            cutoff = info["as_of"]
            first, last = info["first_year"], info["last_year"]
        picker = st.container()
        years, periods = choose_periods(first, last)
        notes, alternatives, eligible = {}, {}, None
        if not use_live and years:
            index = cached_index(folder)
            totals = by_issuer(index, issuers.cik, years)
            covered = has_coverage(totals, periods == QUARTERS)
            eligible = totals.index[covered]
            alternatives = other_periods(index, years, periods == QUARTERS)
            notes = availability_notes(totals, periods == QUARTERS, alternatives)
        with picker:
            selected = pick_issuers(issuers, mode, not use_live, notes, eligible)
        if use_live and not selected.empty and years and periods:
            live = read_live(selected, years, contact, cutoff)

    if selected.empty or not years or not periods:
        st.info("Selecciona empresas o una industria y un intervalo fiscal válido en el panel lateral.")
        return
    if use_live and live is None:
        st.info("Pulsa Consultar la SEC para ver las cuentas disponibles.")
        return
    ciks = tuple(selected.cik)
    total = len(years) * len(periods) * len(ciks)
    span = str(years[0]) if len(years) == 1 else f"{years[0]}–{years[-1]}"
    issuers_caption = f"{len(ciks):,} empresas"
    if len(ciks) == 1:
        requested = ()
        if mode == "Empresa":
            requested = re.findall(r"[^,;\s]+", st.session_state.get("pasted_tickers", "").upper())
            requested = requested or (st.query_params.get("ticker", "").upper(),)
        issuers_caption = issuer_label(selected.iloc[0], requested)
    source = "API de la SEC" if use_live else "Carga mensual SEC"
    basis = "Anual" if periods == ("FY",) else "Trimestres individuales"
    if use_live:
        if len(ciks) == 1:
            history = live
            alternatives = other_periods(live_index(history), years, periods == QUARTERS)
            live = history[history.fiscal_year.isin(years)]
        is_ifrs = live.taxonomy.eq("ifrs-full").fillna(False)
        native = live[is_ifrs]
        live = apply_policy(live[~is_ifrs])
        foreign = live.loc[live.foreign_forms.notna(), ["cik", "foreign_forms"]].drop_duplicates()
        coverage = live_coverage(live, periods)
    else:
        foreign = selected[selected.foreign_forms.notna()]
        coverage = cached_coverage(folder, ciks, years, periods)
        if not foreign.empty:
            native = snapshot_ifrs(folder, foreign.cik, years)
    only_foreign = coverage.empty and len(foreign) == len(ciks)
    descriptor = f"{issuers_caption} · Ejercicios fiscales {span} · {basis} · {source} al {cutoff}"
    st.caption(descriptor if only_foreign else f"{descriptor} · US GAAP en USD")
    if len(ciks) == 1 and ciks[0] in alternatives:
        year, quarterly = alternatives[ciks[0]]
        if year not in years or (periods == ("FY",) and quarterly):
            if use_live:
                candidates = history
            elif quarterly or index.loc[index.cik.eq(ciks[0]) & index.fiscal_year.eq(year), "us_years"].gt(0).any():
                candidates = snapshot_rows(folder, ciks, [year], ACCOUNTS, QUARTERS if quarterly else ("FY",))
            else:
                candidates = snapshot_ifrs(folder, ciks, [year])
            if offer_fiscal_year(year, quarterly, candidates):
                return
    if not use_live and len(ciks) > 1 and mode == "Empresa":
        missing = selected[~selected.cik.isin(eligible)]
        if not missing.empty:
            with st.expander(f"{len(missing):,} de {len(ciks):,} sin cifras para esta consulta"):
                st.caption("El panel conserva las empresas solicitadas y sus faltantes.")
                st.dataframe(missing[["ticker", "company"]].assign(
                    disponibilidad=missing.cik.map(notes)), hide_index=True)
    if not use_live and len(ciks) == 1 and "coverage_gap" in selected and selected.coverage_gap.notna().all():
        reason = selected.coverage_gap.iloc[0]
        st.subheader("Sin importes compatibles en el historial disponible")
        if reason == "sin_companyfacts":
            st.write("El emisor figura en EDGAR, pero faltan sus datos en el archivo Company Facts de la SEC.")
        elif reason == "unidad_incompatible":
            st.write("Los importes identificados usan otra unidad o moneda. Esta consulta US GAAP requiere USD.")
        elif reason == "moneda_ifrs_incompatible":
            st.write("Los informes IFRS incluyen varias monedas y no se pudo verificar una sola moneda común.")
        else:
            st.write(status_label(reason))
        st.link_button("Ver informes en la SEC", f"https://www.sec.gov/edgar/browse/?CIK={ciks[0]}")
        return
    queried_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if not foreign.empty:
        companies = selected[["cik", "ticker", "company"]] if use_live else selected
        native = native.merge(companies, on="cik", validate="many_to_one")
        native["source"] = "SEC API" if use_live else "SEC bulk"
        native["source_version"] = None if use_live else dataset[1]["version"]
        native["queried_at"] = queried_at
        has_us_annual = (live.loc[live.period.eq("FY"), "value"].notna().any() if use_live
                         else totals.loc[list(ciks), "us_years"].gt(0).any())
        foreign_panel(foreign, native, years, periods, only_foreign, has_us_annual)
        if only_foreign:
            return
    if coverage.empty and len(ciks) == 1:
        rows = (live[live.period.isin(periods)] if use_live
                else apply_policy(snapshot_rows(folder, ciks, years, ACCOUNTS, periods)
                                  .merge(selected, on="cik", validate="many_to_one")))
        st.subheader("Sin importes compatibles en este intervalo")
        if rows.status.eq("sin_companyfacts").any():
            st.write("El emisor figura en EDGAR, pero la SEC no ofrece una ficha de Company Facts "
                     "para este CIK. No hay cifras estructuradas que descargar desde esa fuente.")
        else:
            st.write(status_label(rows.status.value_counts().index[0]))
        if periods == QUARTERS:
            us_annual = (live.loc[live.period.eq("FY"), "value"].notna().any() if use_live
                         else totals.at[ciks[0], "us_years"] > 0)
            if us_annual:
                st.button("Ver datos anuales", type="primary", on_click=switch_to_annual)
        st.link_button("Ver informes en la SEC", f"https://www.sec.gov/edgar/browse/?CIK={ciks[0]}")
        return
    accounts = account_pickers(coverage, total)
    if not accounts:
        st.info("Selecciona una o más cuentas.")
        return
    query_periods = PERIODS

    def prepare(rows):
        if use_live:
            companies = selected[["cik", "ticker", "company"]]
        else:
            companies = selected.drop(columns="coverage_gap", errors="ignore")
        rows = rows.merge(companies, on="cik", validate="many_to_one")
        if not use_live:
            # The first SEC filing date is supplied by the issuer catalog.
            rows = apply_policy(rows)
        rows["source"] = "SEC API" if use_live else "SEC bulk"
        rows["source_version"] = None if use_live else dataset[1]["version"]
        rows["queried_at"] = queried_at
        return rows

    def read_page(companies):
        if use_live:
            rows = live[live.cik.isin(companies) & live.account.isin(accounts) & live.period.isin(query_periods)]
        else:
            rows = snapshot_rows(folder, companies, years, accounts, query_periods)
        return prepare(rows)

    def full_export(filename):
        # Keep a complete fiscal year together even across Parquet batch boundaries.
        def batches():
            if use_live:
                pages = (read_page(ciks[i:i + page_size]) for i in range(0, len(ciks), page_size))
            else:
                pages = (prepare(batch) for batch in
                         snapshot_pages(folder, ciks, years, accounts, query_periods, page_size))
            for rows in pages:
                yield export_periods(rows, periods, reconciliations(rows))

        return zipped_csv(batches(), filename, total * len(accounts))

    page_size = max(1, 30000 // (len(years) * len(query_periods) * len(accounts)))
    paged = len(ciks) > page_size
    shown = ciks
    if paged:
        st.caption(f"El ZIP contiene las {total * len(accounts):,} filas en USD. Los conteos y controles de abajo corresponden a la página visible.")
        offset = st.selectbox("Empresas en pantalla", list(range(0, len(ciks), page_size)),
                              format_func=lambda i: f"{i + 1} a {min(i + page_size, len(ciks))} de {len(ciks)}")
        shown = ciks[offset:offset + page_size]
    frame = read_page(shown)
    if len(frame) != len(shown) * len(years) * len(query_periods) * len(accounts):
        st.error("La consulta devolvió una cuadrícula incompleta. Revisa la fuente seleccionada.")
        return
    show_results(frame, accounts, periods, years, full_export if paged else None)


if __name__ == "__main__":
    render_explorer()
