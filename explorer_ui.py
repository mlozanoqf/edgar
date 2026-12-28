"""Common selection, coverage, tables and charts across every issuer scope."""
from datetime import date
import os
from threading import Lock

import duckdb
import streamlit as st

from annual_data import ACCOUNTS, BASIC, QUARTERS
from history_export import history_zip
from history_query import FIRST_YEAR, Query, display_rows, display_table, names_table, select_companies
from panel_export import panel_zip
from panel_selection import fiscal_grid, label
from release_data import history_file, series_file
from snapshot_release import BASE, digest, file_stamp
from statement_charts import plot

ALL = "Todas las empresas"
INDUSTRY = "Industria SIC"
COMPANY = "Empresa"
BALANCE = [a for a in ACCOUNTS if ACCOUNTS[a][1] == "instant"]
INCOME = [a for a in ACCOUNTS if ACCOUNTS[a][1] == "duration"]


def defaults():
    st.session_state.panel_balance = [k for k in BASIC if k in BALANCE]
    st.session_state.panel_income = [k for k in BASIC if k in INCOME]


def panel_periods(info, history):
    quarterly = st.radio("Frecuencia", ["Anual", "Trimestral"], horizontal=True,
                         index=int(st.query_params.get("frecuencia") == "trimestral"),
                         key="panel_frequency") == "Trimestral"
    first, last = max(FIRST_YEAR, info["first_year"]), info["last_year"]
    grid = fiscal_grid(first, last, quarterly)
    if history:
        return grid
    choices = tuple(label(slot) for slot in grid)

    def option(name, default, quarter):
        raw = st.query_params.get(name, "")
        if raw.isascii() and raw.isdigit() and len(raw) == 4:
            default = min(last, max(first, int(raw)))
        q = st.query_params.get("t_" + name, "")
        return label((default, (q if q in QUARTERS else quarter) if quarterly else "FY"))

    end = min(last, max(first, date.fromisoformat(info["as_of"]).year - 1))
    right = option("hasta", end, "Q4")
    left = option("desde", max(first, int(right[:4]) - 2), "Q1")
    start_col, end_col = st.columns(2)
    suffix = "q" if quarterly else "a"
    # Preserve edited fiscal years when switching between annual and quarterly views.
    previous = st.session_state.get("panel_window")
    if previous:
        was_quarterly, left, right = previous
        if was_quarterly != quarterly:
            left = label((int(left[:4]), "Q1" if quarterly else "FY"))
            right = label((int(right[:4]), "Q4" if quarterly else "FY"))
        if left not in choices or right not in choices:
            left, right = choices[0], choices[-1]
    newest = choices[::-1]
    a = start_col.selectbox("Desde", newest, index=newest.index(left), key="panel_from_" + suffix)
    b = end_col.selectbox("Hasta", newest, index=newest.index(right), key="panel_to_" + suffix)
    st.session_state.panel_window = (quarterly, a, b)
    return grid[choices.index(a):choices.index(b) + 1]


def choose_accounts():
    head, reset = st.columns([3, 2], vertical_alignment="center")
    head.subheader("Cuentas")
    with reset.container(horizontal=True, horizontal_alignment="right"):
        st.button("Restablecer las 7 básicas", on_click=defaults, type="tertiary")
    if "panel_balance" not in st.session_state or "panel_income" not in st.session_state:
        defaults()
    slots = st.columns(2)
    chosen = []
    for col, title, keys, group in zip(slots, ("Balance general", "Estado de resultados"),
                                       (BALANCE, INCOME), ("panel_balance", "panel_income")):
        ordered = sorted(keys, key=lambda k: (k not in BASIC, ACCOUNTS[k][0].lower()))
        chosen.extend(col.multiselect(title, ordered, format_func=lambda a: ACCOUNTS[a][0],
                                      key=group, placeholder="Buscar cuenta", wrap=True, select_all=False))
    return tuple(chosen)


@st.cache_resource(max_entries=4, show_spinner=False)
def verified_file(folder, stamp, remote, kind):
    load = history_file if kind == "history" else series_file
    return load(folder, remote=remote)


@st.cache_resource(show_spinner=False)
def export_lock():
    return Lock()


def lookup(folder, stamp, kind):
    remote = "EDGAR_SNAPSHOT_ROOT" not in os.environ
    args = (folder, stamp, remote, kind)
    path, check = verified_file(*args)
    if not path.exists() or digest(path) != check:
        verified_file.clear(*args)
        path, check = verified_file(*args)
    return path, check


def choose_scope(issuers, mode, pick_issuers):
    if mode == ALL:
        return issuers
    if mode == COMPANY:
        return pick_issuers(issuers, mode, False, {})
    sectors = issuers.dropna(subset=["sic"]).drop_duplicates("sic")
    labels = {r.sic: f"{str(r.sic).zfill(4)} · {r.sicDescription}" for r in sectors.itertuples()
              if str(r.sic).isdigit() and int(r.sic)}
    code = st.selectbox("Industria SIC", sorted(labels, key=int), index=None, format_func=labels.get,
                        placeholder="Nombre o código SIC", key="panel_sic")
    return issuers[issuers.sic.eq(code)] if code else issuers.iloc[:0]


def show_panel(folder, info, issuers, mode, pick_issuers):
    with st.sidebar:
        catalog = choose_scope(issuers, mode, pick_issuers)
        history = st.segmented_control("Periodo fiscal", ["Rango", "Todo el historial"], required=True,
                                       default="Todo el historial" if st.query_params.get("historial") == "1" else "Rango",
                                       key="panel_range") == "Todo el historial"
        periods = panel_periods(info, history)
        if history:
            st.caption(f"Desde la primera hasta la última cifra de las cuentas elegidas en cada empresa, a partir de {max(FIRST_YEAR, info['first_year'])}.")
        complete = st.checkbox("Solo empresas sin faltantes ni alertas", value=not history,
                               key="clean_history" if history else "clean_range",
                               help="Se revisan todas las cuentas elegidas en cada periodo. Se admiten cálculos verificados.")
    source = "SEC" if "EDGAR_SNAPSHOT_ROOT" in os.environ else f"[SEC]({BASE}/tag/sec-{info['version']})"
    st.caption(f"Balance general y estado de resultados · US GAAP en USD · {source} al {info['as_of']}")
    accounts = choose_accounts()
    if catalog.empty:
        st.info("Selecciona una industria en el panel lateral." if mode == INDUSTRY else "Elige una empresa o pega una lista de tickers.")
        return
    if not periods:
        st.warning("El periodo inicial debe ser anterior o igual al final.")
        return
    if not accounts:
        st.info("Elige al menos una cuenta del balance o del estado de resultados.")
        return
    query = Query(accounts, periods, history, complete)
    try:
        stamp = file_stamp(folder, info)
        with st.spinner("Verificando la cobertura…"):
            index, index_hash = lookup(folder, stamp, "index") if complete else (None, None)
            path, history_hash = lookup(folder, stamp, "history") if history or not complete else (None, None)
            firms, plan = select_companies(info, query, catalog, index, path)
        if firms.empty:
            if complete:
                st.info("Ninguna empresa cumple toda la selección. Desmarca el filtro de faltantes y alertas para ver los datos disponibles.")
            else:
                st.info("Sin cifras US GAAP en USD para estas cuentas y frecuencia.")
            return
        show_results(folder, info, stamp, catalog, firms, query, plan, index, index_hash, path, history_hash)
    except (ValueError, KeyError, OSError, duckdb.Error):
        st.error("No se pudo verificar esta consulta con la carga actual. Vuelve a intentarlo.")


def show_results(folder, info, stamp, catalog, firms, query, plan, index, index_hash, path, history_hash):
    count, n = len(firms), int(firms.rows.sum())
    first, last = label(query.periods[0]), label(query.periods[-1])
    dates = "Historial por empresa" if query.history else (first if first == last else f"{first}–{last}")
    title, action = st.columns([3, 2], vertical_alignment="center")
    title.subheader(f"{count:,} {'empresas' if count != 1 else 'empresa'} de {len(catalog):,}")
    title.caption(f"{dates} · {n:,} {'filas' if n != 1 else 'fila'} · {firms.observed.sum():,} importes")
    lock = export_lock()

    def download():
        with lock:
            if (file_stamp(folder, info) != stamp or (index and digest(index) != index_hash)
                    or (path and digest(path) != history_hash)):
                raise ValueError("La carga cambió después de seleccionar los datos.")
            if plan is not None:
                return panel_zip(folder, info, plan, firms)
            return history_zip(path, info, query, firms)

    scope = "historial" if query.history else dates.replace("–", "_").replace(" ", "")
    name = "edgar_" + scope + ("_trimestral" if query.quarterly else "_anual")
    with action.container(horizontal=True, horizontal_alignment="right"):
        st.download_button("Descargar todas · ZIP", data=download, file_name=name + ".zip",
                           mime="application/zip", type="primary", icon=":material/download:", on_click="ignore")
    if not query.complete:
        st.caption(f"{firms.missing.sum():,} faltantes · {firms.alerts.sum():,} alertas" +
                   (f" · {len(catalog) - count:,} empresas sin cifras para estas cuentas" if query.history and count < len(catalog) else ""))
    st.caption("El ZIP contiene el panel en USD sin escalar y las fuentes de cada importe.")
    view = st.segmented_control("Vista", ["Empresas", "Tabla", "Gráficos"],
                                default="Tabla" if st.session_state.selection_mode == COMPANY else "Empresas",
                                label_visibility="collapsed", key="panel_view", required=True)
    if view == "Empresas":
        st.dataframe(names_table(firms, query), hide_index=True, width="stretch",
                     column_config={"Ticker": st.column_config.TextColumn(width=120),
                                    "SIC": st.column_config.TextColumn(width=63),
                                    "CIK": st.column_config.TextColumn(width=113)})
        return
    if path is None:
        with st.spinner("Abriendo las cifras verificadas…"):
            path, _ = lookup(folder, stamp, "history")
    if view == "Tabla":
        show_table(path, info, query, firms)
    else:
        show_charts(path, info, query, firms)


def keep_choices(key, options, initial):
    current = st.session_state.get(key)
    if current is None:
        st.session_state[key] = initial
    else:
        valid = [c for c in current if c in options]
        if valid != current:
            st.session_state[key] = valid or initial


def issuer_choices(firms, key, *, chart=False):
    options = dict(zip(firms.cik, firms.ticker + " · " + firms.company))
    keep_choices(key, options, list(options)[:3] if chart else [])
    return st.multiselect("Empresas del gráfico" if chart else "Filtrar la tabla", list(options),
                          format_func=options.get, key=key,
                          placeholder="Buscar por ticker o nombre", select_all=False, wrap=True,
                          max_selections=8 if chart else None)


def show_table(path, info, query, firms):
    if len(firms) > 1:
        selected = issuer_choices(firms, "table_issuers")
        if selected:
            firms = firms[firms.cik.isin(selected)]
    page_size = min(40, max(1, 25000 // (len(query.periods) * len(query.accounts))))
    if len(firms) > page_size:
        total = len(firms)
        options = list(range(0, total, page_size))
        if st.session_state.get("table_page", 0) not in options:
            st.session_state.table_page = 0
        start = st.selectbox("Empresas en pantalla", options, key="table_page",
                             format_func=lambda i: f"{i + 1} a {min(i + page_size, total)} de {total:,}")
        firms = firms.iloc[start:start + page_size]
    rows = display_rows(path, info, query, firms)
    st.caption("Millones de USD · — Faltante · \\* Calculado · Los filtros de la vista no cambian el ZIP.")
    st.dataframe(display_table(rows, query.accounts), hide_index=True, height=430, width="stretch")
    issues = rows[rows.revision.notna()]
    if not issues.empty:
        with st.expander("Alertas en esta tabla"):
            st.dataframe(issues[["ticker", "fiscal_year", "period", "account", "revision"]].assign(
                account=issues.account.map(lambda a: ACCOUNTS[a][0])), hide_index=True,
                column_config={"ticker": "Empresa", "fiscal_year": "Ejercicio", "period": "Periodo",
                               "account": "Cuenta", "revision": "Revisar"})


def show_charts(path, info, query, firms):
    if len(firms) > 1:
        selected = issuer_choices(firms, "chart_issuers", chart=True)
        if not selected:
            st.info("Elige una o varias empresas para comparar.")
            return
        firms = firms[firms.cik.isin(selected)]
    preferred = "revenue" if "revenue" in query.accounts else query.accounts[0]
    if len(firms) == 1:
        st.text(firms.ticker.iloc[0])
        keep_choices("chart_metrics", query.accounts, [preferred])
        keys = st.multiselect("Cuentas del gráfico", query.accounts,
                              key="chart_metrics", format_func=lambda a: ACCOUNTS[a][0],
                              select_all=False, max_selections=8, wrap=True)
        if not keys:
            st.info("Elige una cuenta para el gráfico.")
            return
    else:
        if st.session_state.get("chart_metric") not in query.accounts:
            st.session_state.chart_metric = preferred
        keys = [st.selectbox("Cuenta del gráfico", query.accounts,
                             key="chart_metric", format_func=lambda a: ACCOUNTS[a][0])]
    frame = display_rows(path, info, query, firms)
    plot(frame, keys)
    st.caption("La selección del gráfico no cambia la descarga.")
