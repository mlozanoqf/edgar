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

from annual_data import ACCOUNTS, BASIC, CUMULATIVE, FIELDS, PERIODS, QUARTERS
from annual_sources import (
    DEFAULT_ROOT, current_snapshot, get_json, live_catalog, live_rows,
    snapshot_batches, snapshot_coverage, snapshot_rows, valid_contact,
)
from snapshot_release import refresh
from financial_query import (
    KEYS, SCALES, apply_policy, csv_for, period_label, reconciliations,
    select_periods, status_label, table_for, zipped_csv,
)

cached_json = st.cache_data(ttl=3600, max_entries=20, show_spinner=False)(get_json)
cached_catalog = st.cache_data(ttl=86400, max_entries=4, show_spinner=False)(live_catalog)
cached_coverage = st.cache_data(max_entries=64, show_spinner=False)(snapshot_coverage)
cached_issuers = st.cache_data(max_entries=3, show_spinner=False)(pd.read_parquet)
LIVE_FIELDS = (*FIELDS, "first_sec_filing", "foreign_forms", "sic", "sicDescription", "source_sha256")
LIVE_SCHEMA = pa.schema([(k, pa.int32() if k == "fiscal_year" else pa.string()) for k in LIVE_FIELDS])


@st.cache_resource(ttl=3600, show_spinner=False)
def sync_release(root):
    refresh(root)


def sec_contact():
    try:
        agent = st.secrets.get("SEC_USER_AGENT") or st.secrets.get("SEC_CONTACT_EMAIL")
    except StreamlitSecretNotFoundError:
        agent = None
    agent = agent or os.getenv("SEC_USER_AGENT") or os.getenv("SEC_CONTACT_EMAIL")
    if not valid_contact(agent):
        agent = st.text_input("Correo de contacto para la SEC", type="password",
                              help="Se envía a la SEC para identificar las solicitudes.").strip()
    return agent


def pick_issuers(issuers, default_sample):
    mode = st.radio("Seleccionar por", ["Empresa", "Industria SIC"], horizontal=True)
    if mode == "Industria SIC":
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
        st.caption(f"{len(issuers):,} empresas · clasificación SIC actual")
    names = {r.cik: f"{r.ticker} · {r.company}" for r in issuers.itertuples()}
    defaults = []
    if mode == "Empresa" and default_sample:
        defaults = [c for c in ("0000320193", "0000789019") if c in names]
    industry = mode == "Industria SIC"
    ciks = st.multiselect("Limitar a empresas" if industry else "Empresas", list(names),
                          format_func=names.get, default=defaults,
                          placeholder="Toda la industria" if industry else "Ticker o razón social")
    if industry:
        return issuers[issuers.cik.isin(ciks)] if ciks else issuers
    with st.expander("Pegar una lista de tickers"):
        raw = st.text_area("Separados por espacios, comas o líneas", placeholder="NVDA, JPM, WMT")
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
    frequency = st.radio("Frecuencia", ["Anual", "Trimestral"], horizontal=True)
    left, right = st.columns(2)
    end = min(last, max(first, date.today().year - 1))
    years = list(range(last, first - 1, -1))
    start_year = left.selectbox("Desde", years, index=years.index(max(first, end - 2)))
    end_year = right.selectbox("Hasta", years, index=years.index(end))
    periods = ("FY",)
    cumulative = calculated = False
    if frequency == "Trimestral":
        selected = st.multiselect("Trimestres fiscales", QUARTERS, default=QUARTERS,
                                  format_func=lambda p: p.replace("Q", "T"))
        cumulative = st.toggle("Resultados acumulados", help="Del inicio del ejercicio al cierre de cada trimestre. El balance siempre es al cierre.")
        bases = CUMULATIVE if cumulative else QUARTERS
        periods = tuple(p for q, p in zip(QUARTERS, bases) if q in selected)
        if "Q4" in selected and not cumulative:
            calculated = st.toggle("Permitir T4 por diferencia", help="Usa el año menos los nueve meses reportados si coinciden la cuenta, la moneda y el ejercicio. Cada cálculo queda marcado.")
            if not calculated:
                st.caption("Muchas empresas solo publican el resultado anual. T4 queda vacío si falta el trimestre directo.")
    return tuple(range(start_year, end_year + 1)), periods, cumulative, calculated


def read_live(selected, years, contact, cutoff):
    signature = (tuple(selected.cik), years, cutoff)
    if len(selected) > 20:
        st.caption(f"Esta consulta puede requerir {2 * len(selected):,} solicitudes o más. Para grupos grandes, la carga mensual suele ser más rápida.")
    if st.button("Consultar la SEC", type="primary"):
        bar = st.progress(0)
        batches = []
        for i, cik in enumerate(selected.cik, 1):
            rows = live_rows(cik, years, ACCOUNTS, cutoff, contact, cached_json, PERIODS)
            batches.append(pa.RecordBatch.from_pylist(rows, schema=LIVE_SCHEMA))
            bar.progress(i / len(selected), text=f"{i} de {len(selected)} empresas")
        bar.empty()
        data = pa.Table.from_batches(batches).to_pandas(types_mapper=pd.ArrowDtype)
        st.session_state["statements"] = signature, data
    result = st.session_state.get("statements")
    return result[1] if result and result[0] == signature else None


def apply_preset(visible):
    preset = st.session_state.pop("preset", None)
    if preset:
        chosen = {"Básicas": BASIC, "Todas las visibles": visible, "Limpiar": ()}[preset]
        for kind in ("instant", "duration"):
            st.session_state[f"selection_{kind}"] = [
                a for a in chosen if a in visible and ACCOUNTS[a][1] == kind]


def account_pickers(coverage, companies, total):
    counts = coverage.set_index("account").reindex(ACCOUNTS).fillna(0).astype(int)
    scope = st.radio("Disponibilidad de cuentas", ["Todas", "En cada empresa", "En cada empresa y periodo"],
                     horizontal=True, help="En cada empresa exige al menos un periodo disponible por empresa. La última opción exige cobertura completa.")
    if scope == "En cada empresa":
        counts = counts[counts.issuers.eq(companies)]
    elif scope == "En cada empresa y periodo":
        counts = counts[counts.available.eq(total)]
    if counts.empty:
        st.warning("Ninguna cuenta cumple ese filtro. Elige Todas para revisar los faltantes.")
        return []
    st.caption(f"Cada cuenta muestra las observaciones disponibles de {total:,} solicitadas.")
    st.pills("Selección rápida", ["Básicas", "Todas las visibles", "Limpiar"],
             label_visibility="collapsed", key="preset", on_change=apply_preset, args=(tuple(counts.index),))
    chosen = []
    for column, kind, label in zip(st.columns(2), ("instant", "duration"), ("Balance general", "Estado de resultados")):
        options = [a for a in counts.index if ACCOUNTS[a][1] == kind]
        key = f"selection_{kind}"
        previous = st.session_state.get(key, list(BASIC))
        st.session_state[key] = [a for a in previous if a in options]
        def display(a):
            return f"{ACCOUNTS[a][0]} · {counts.at[a, 'available']:,}/{total:,}"
        chosen += column.multiselect(label, options, format_func=display, key=key, placeholder="Elegir cuentas")
    return chosen


def show_evidence(data):
    detail = data.copy()
    detail["cuenta"] = detail.account.map({k: v[0] for k, v in ACCOUNTS.items()})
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


def show_results(frame, accounts, periods, cumulative, calculated, years, full_export=None):
    data = select_periods(frame, periods, cumulative)
    if data.duplicated(KEYS).any():
        st.error("Hay más de una observación para la misma empresa, periodo y cuenta.")
        return
    missing = data.value.isna()
    derived = data.status.eq("calculado_q4")
    direct = len(data) - missing.sum() - derived.sum()
    left, right = st.columns([2, 1], vertical_alignment="center")
    left.write(f"**{direct:,} reportados** · {derived.sum():,} calculados · {missing.sum():,} faltantes")
    kind = "anual" if periods == ("FY",) and not cumulative else "acumulado" if cumulative else "trimestral"
    name = f"edgar_{kind}_{years[0]}_{years[-1]}"
    if full_export:
        with right:
            industry_download(full_export, name)
    else:
        right.download_button("Descargar CSV en USD", csv_for(data), f"{name}.csv", mime="text/csv", type="primary", on_click="ignore")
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
            st.caption("Se detectaron emisores con 20-F o 40-F en su historial. Esta descarga cubre 10-K y 10-Q.")
        st.dataframe(absent[["ticker", "periodo", "cuenta", "motivo", "reported_units", "first_sec_filing",
                             "foreign_forms", "filing_url", "edgar"]], hide_index=True,
                     column_config={"first_sec_filing": "Primer filing SEC", "foreign_forms": "Otros formularios",
                                    "reported_units": "Unidades encontradas", "filing_url": st.column_config.LinkColumn("Informe", display_text="Ver"),
                                    "edgar": st.column_config.LinkColumn("Historial", display_text="EDGAR")})
    elif mode == "Conciliación":
        st.caption("Por ejercicio completo. Balance: T4 y cierre anual comparten el saldo del 10-K. Resultados: suma de trimestres individuales menos el acumulado publicado, en USD.")
        if calculated:
            st.caption("Cuando T4 se obtiene por resta, la coincidencia anual depende de ese cálculo.")
        checks = reconciliations(frame)
        checks["cuenta"] = checks.account.map({a: ACCOUNTS[a][0] for a in accounts})
        st.dataframe(checks.drop(columns=["account", "cik"]), hide_index=True)
        st.download_button("Controles de esta página" if full_export else "Descargar controles",
                           checks.to_csv(index=False).encode("utf-8-sig"),
                           f"{name}_controles.csv", mime="text/csv")
    elif mode == "Fuentes":
        st.caption("Valores en USD. Company Facts agrupa conceptos estándar a nivel del emisor y omite el identificador XML del contexto.")
        detail = show_evidence(data)
        st.dataframe(detail[["ticker", "periodo", "cuenta", "value", "motivo", "start", "end", "filed", "tag",
                             "filing_url", "ytd_filing_url"]], hide_index=True,
                     column_config={"filing_url": st.column_config.LinkColumn("Informe", display_text="Ver"),
                                    "ytd_filing_url": st.column_config.LinkColumn("9 meses", display_text="Ver")})
    else:
        scale = st.radio("Escala en pantalla", SCALES.keys(), index=2, horizontal=True)
        st.caption(f"{scale} en pantalla · CSV en dólares sin escalar · Las celdas con — indican faltantes.")
        if derived.any():
            st.caption("* T4 calculado con el total anual y el acumulado de nueve meses.")
        st.dataframe(table_for(data, accounts, scale), hide_index=True, height=395)
        if missing.any():
            st.caption("En Faltantes puedes consultar el motivo de cada celda vacía y el enlace al informe.")


def render_explorer():
    st.set_page_config(page_title="EDGAR Explorer", layout="wide", initial_sidebar_state="expanded")
    st.html("""<style>
        .stMainBlockContainer {padding-top: 3.5rem; padding-bottom: 2rem}
        [data-testid="stSidebarUserContent"] {padding-top: 2.6rem}
        [data-testid="stVerticalBlock"] {gap: .75rem}
        [data-testid="stHeadingWithActionElements"] h1 {font-size: 2rem; letter-spacing: -.04em}
        .stMain [data-testid="stCaptionContainer"] p {color: #425864}
    </style>""")
    st.title("Estados financieros")
    st.sidebar.header("EDGAR Explorer")
    use_live = st.sidebar.toggle("Consultar la SEC en vivo", value=st.query_params.get("fuente") == "sec",
                                 help="Consulta por empresa sin descargar el paquete mensual. Para industrias y grupos grandes puedes usar la versión masiva.")
    root = Path(os.getenv("EDGAR_SNAPSHOT_ROOT", DEFAULT_ROOT))
    if not use_live and "EDGAR_SNAPSHOT_ROOT" not in os.environ:
        try:
            sync_release(root)
        except (OSError, ValueError, KeyError, BadZipFile):
            st.caption("No se pudo actualizar la versión masiva. Revisa la fecha de corte de la consulta.")
    try:
        dataset = current_snapshot(root)
    except (KeyError, OSError, ValueError) as exc:
        st.warning(str(exc))
        dataset = None
    with st.sidebar:
        if not dataset and not use_live:
            st.info("La versión masiva no está disponible. Activa la consulta en vivo para buscar empresas.")
            return
        folder = dataset[0] if dataset else None
        live = None
        if use_live:
            contact = sec_contact()
            if not valid_contact(contact):
                st.info("Introduce un correo de contacto para consultar la SEC.")
                return
            try:
                issuers = cached_catalog(contact, folder)
            except (OSError, ValueError, KeyError):
                st.error("No se pudo cargar el catálogo de la SEC. Revisa el contacto o vuelve a intentarlo.")
                return
            cutoff = st.date_input("Corte de publicación", max_value=date.today(),
                                   min_value=date(2009, 1, 1)).isoformat()
            first, last = 2009, int(cutoff[:4]) + 1
        else:
            info = dataset[1]
            issuers = cached_issuers(folder / "issuers.parquet")
            cutoff = info["as_of"]
            first, last = info["first_year"], info["last_year"]
        selected = pick_issuers(issuers, not use_live)
        years, periods, cumulative, calculated = choose_periods(first, last)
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
    issuers_caption = "1 empresa" if len(ciks) == 1 else f"{len(ciks):,} empresas"
    source = "API de la SEC" if use_live else "Carga mensual SEC"
    st.caption(f"{issuers_caption} · {span} · {source} al {cutoff} · US GAAP en USD")
    if use_live:
        live = apply_policy(live, calculated)
        available = live[live.period.isin(periods) & live.value.notna()]
        coverage = available.groupby("account").agg(available=("cik", "size"), issuers=("cik", "nunique")).reset_index()
    else:
        coverage = cached_coverage(folder, ciks, years, periods, calculated)
    accounts = account_pickers(coverage, len(ciks), total)
    if not accounts:
        st.info("Selecciona una o más cuentas.")
        return
    query_periods = PERIODS if st.session_state.get("review") == "Conciliación" else periods
    queried_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    def prepare(rows):
        if use_live:
            companies = selected[["cik", "ticker", "company"]]
        else:
            rows = apply_policy(rows, calculated)
            companies = selected
        rows = rows.merge(companies, on="cik", validate="many_to_one")
        rows["source"] = "SEC API" if use_live else "SEC bulk"
        rows["source_version"] = None if use_live else dataset[1]["version"]
        rows["queried_at"] = queried_at
        return rows

    def full_export(filename):
        if use_live:
            batches = (live[live.cik.isin(ciks[i:i + page_size]) & live.account.isin(accounts)
                            & live.period.isin(periods)].copy() for i in range(0, len(ciks), page_size))
        else:
            batches = snapshot_batches(folder, ciks, years, accounts, periods)
        export = (select_periods(prepare(rows), periods, cumulative) for rows in batches)
        return zipped_csv(export, filename, total * len(accounts))

    page_size = max(1, 30000 // (len(years) * len(query_periods) * len(accounts)))
    paged = len(ciks) > page_size
    shown = ciks
    if paged:
        st.caption(f"El ZIP contiene las {total * len(accounts):,} filas en USD. Los conteos y controles de abajo corresponden a la página visible.")
        offset = st.selectbox("Empresas en pantalla", list(range(0, len(ciks), page_size)),
                              format_func=lambda i: f"{i + 1} a {min(i + page_size, len(ciks))} de {len(ciks)}")
        shown = ciks[offset:offset + page_size]
    if use_live:
        frame = live[live.cik.isin(shown) & live.account.isin(accounts) & live.period.isin(query_periods)].copy()
    else:
        frame = snapshot_rows(folder, shown, years, accounts, query_periods)
    frame = prepare(frame)
    if len(frame) != len(shown) * len(years) * len(query_periods) * len(accounts):
        st.error("La consulta devolvió una cuadrícula incompleta. Revisa la fuente seleccionada.")
        return
    show_results(frame, accounts, periods, cumulative, calculated, years, full_export if paged else None)


if __name__ == "__main__":
    render_explorer()
