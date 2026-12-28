"""Streamlit controls for a single download of every qualifying company."""
from datetime import date
import os
from threading import Lock

import duckdb
import streamlit as st

from annual_data import ACCOUNTS, BASIC, QUARTERS
from panel_export import panel_zip
from panel_selection import fiscal_grid, label, select_panel
from snapshot_release import BASE, digest, file_stamp, series_file

MODE = "Series completas"
BALANCE = [a for a in ACCOUNTS if ACCOUNTS[a][1] == "instant"]
INCOME = [a for a in ACCOUNTS if ACCOUNTS[a][1] == "duration"]


def defaults():
    st.session_state.panel_balance = [k for k in BASIC if k in BALANCE]
    st.session_state.panel_income = [k for k in BASIC if k in INCOME]


def panel_periods(info):
    quarterly = st.radio("Frecuencia", ["Anual", "Trimestral"], horizontal=True,
                         index=int(st.query_params.get("frecuencia") == "trimestral"),
                         key="panel_frequency") == "Trimestral"
    first, last = info["first_year"], info["last_year"]
    grid = fiscal_grid(first, last, quarterly)
    choices = tuple(label(slot) for slot in grid)

    def option(name, default, quarter):
        raw = st.query_params.get(name, "")
        if raw.isascii() and raw.isdigit() and len(raw) == 4 and first <= int(raw) <= last:
            default = int(raw)
        q = st.query_params.get("t_" + name, "")
        return label((default, (q if q in QUARTERS else quarter) if quarterly else "FY"))

    end = min(last, max(first, date.fromisoformat(info["as_of"]).year - 1))
    right = option("hasta", end, "Q4")
    left = option("desde", max(first, int(right[:4]) - 2), "Q1")
    start_col, end_col = st.columns(2)
    suffix = "q" if quarterly else "a"
    # Preserve edited fiscal years when switching between annual and quarterly views.
    previous = st.session_state.get("panel_window")
    if previous and previous[0] != quarterly:
        _, prev_start, prev_end = previous
        left = label((int(prev_start[:4]), "Q1" if quarterly else "FY"))
        right = label((int(prev_end[:4]), "Q4" if quarterly else "FY"))
        if left not in choices or right not in choices:
            left, right = choices[0], choices[-1]
    newest = choices[::-1]
    a = start_col.selectbox("Desde", newest, index=newest.index(left), key="panel_from_" + suffix)
    b = end_col.selectbox("Hasta", newest, index=newest.index(right), key="panel_to_" + suffix)
    st.session_state.panel_window = (quarterly, a, b)
    return grid[choices.index(a):choices.index(b) + 1]


def industry_filter(issuers):
    sectors = issuers.dropna(subset=["sic"]).drop_duplicates("sic")
    labels = {r.sic: f"{str(r.sic).zfill(4)} · {r.sicDescription}" for r in sectors.itertuples()
              if str(r.sic).isdigit() and int(r.sic)}
    return st.selectbox("Industria SIC (opcional)", sorted(labels, key=int), index=None,
                        format_func=labels.get, placeholder="Todas las industrias", key="panel_sic")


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


@st.cache_resource(max_entries=2, show_spinner=False)
def verified_index(folder, stamp, remote):
    return series_file(folder, remote=remote)


@st.cache_resource(show_spinner=False)
def export_lock():
    # Keep peak memory bounded even if several visitors request a large panel at once.
    return Lock()


def show_panel(folder, info, issuers):
    with st.sidebar:
        periods = panel_periods(info)
        sic = industry_filter(issuers)
    remote = "EDGAR_SNAPSHOT_ROOT" not in os.environ
    source = "SEC"
    if remote:
        source = f"[SEC]({BASE}/tag/sec-{info['version']})"
    st.caption(f"Solo empresas con datos continuos y sin alertas para tu selección · US GAAP · USD · "
               f"{source} al {info['as_of']}")
    accounts = choose_accounts()
    if not periods:
        st.warning("El periodo inicial debe ser anterior o igual al final.")
        return
    if not accounts:
        st.info("Elige al menos una cuenta del balance o del estado de resultados.")
        return
    stamp = file_stamp(folder, info)
    try:
        with st.spinner("Buscando series completas…"):
            path, expected = verified_index(folder, stamp, remote)
            if not path.exists() or digest(path) != expected:
                verified_index.clear(folder, stamp, remote)
                path, expected = verified_index(folder, stamp, remote)
            result = select_panel(path, info, accounts, periods)
    except (ValueError, KeyError, OSError, duckdb.Error):
        st.error("No se pudo verificar el índice de series completas. Vuelve a intentar la consulta.")
        return

    catalog = issuers[issuers.sic.eq(sic)] if sic else issuers
    selected = catalog[catalog.cik.isin(result.sources)][["ticker", "company", "sic", "cik"]].copy()
    if selected.empty:
        st.info("Ninguna empresa cumple todos los requisitos. Prueba con menos cuentas o un intervalo más corto.")
        return

    count, n = len(selected), len(periods)
    label_period = "trimestre" if result.quarterly else "ejercicio"
    length = f"{n} {label_period}{'s' if n != 1 else ''}"
    period_from, period_to = label(periods[0]), label(periods[-1])
    dates = period_from if n == 1 else f"{period_from}–{period_to}"
    title, action = st.columns([3, 2], vertical_alignment="center")
    title.subheader(f"{count:,} {'empresas' if count != 1 else 'empresa'} de {len(catalog):,}")
    title.caption(f"{dates} · {length} · {count * n:,} {'filas' if count * n != 1 else 'fila'} · "
                  f"{count * n * len(accounts):,} {'importes' if count * n * len(accounts) != 1 else 'importe'}")
    lock = export_lock()

    def download():
        with lock:
            if file_stamp(folder, info) != stamp or digest(path) != expected:
                raise ValueError("La carga cambió durante la consulta.")
            return panel_zip(folder, info, result, selected)

    name = "edgar_" + dates.replace("–", "_").replace(" ", "") + (f"_SIC{sic}" if sic else "")
    with action.container(horizontal=True, horizontal_alignment="right"):
        st.download_button("Descargar todas · ZIP", data=download, file_name=name + ".zip",
                           mime="application/zip", type="primary", icon=":material/download:", on_click="ignore")
    st.caption("Una fila por empresa y periodo en USD. El segundo CSV identifica la fuente y los cálculos verificados.")
    names = selected.rename(columns={"ticker": "Ticker", "company": "Empresa", "sic": "SIC", "cik": "CIK"})
    names["SIC"] = names["SIC"].astype("string").str.zfill(4)
    st.dataframe(names, hide_index=True, width="stretch", column_config={
        "Ticker": st.column_config.TextColumn(width=130),
        "SIC": st.column_config.TextColumn(width=74),
        "CIK": st.column_config.TextColumn(width=118)})
