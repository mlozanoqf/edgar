"""Streamlit UI for a single, consistently defined annual download."""
import hashlib
import os
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path

import pandas as pd
import streamlit as st

from annual_data import ACCOUNTS
from annual_sources import (DEFAULT_ROOT, current_snapshot, get_json, live_catalog,
                            live_rows, snapshot_rows, valid_contact)

cached_json = st.cache_data(ttl=3600, max_entries=32, show_spinner=False)(get_json)
cached_catalog = st.cache_data(ttl=86400, max_entries=4, show_spinner=False)(live_catalog)


@st.cache_data(max_entries=3, show_spinner=False)
def read_issuers(folder):
    return pd.read_parquet(folder / "issuers.parquet")


def run_query(issuers, years, accounts, cutoff, snapshot, contact):
    ciks = issuers["cik"].tolist()
    if snapshot:
        frame = snapshot_rows(snapshot[0], ciks, years, accounts)
    else:
        rows = []
        bar = st.progress(0)
        for i, cik in enumerate(ciks, start=1):
            rows.extend(live_rows(cik, years, accounts, cutoff, contact, cached_json))
            bar.progress(i / len(ciks), text=f"Emisores consultados · {i} de {len(ciks)}")
        bar.empty()
        frame = pd.DataFrame(rows)
    if len(frame) != len(ciks) * len(years) * len(accounts) or frame.duplicated(["cik", "fiscal_year", "account"]).any():
        raise ValueError("El resultado contiene observaciones duplicadas o faltan filas.")
    frame = frame.merge(issuers, on="cik", how="left", validate="many_to_one")
    frame["source"] = "SEC bulk" if snapshot else "SEC API"
    frame["source_version"] = snapshot[1]["version"] if snapshot else None
    frame["queried_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return frame.sort_values(["cik", "fiscal_year", "account"]).reset_index(drop=True)


def render_annual():
    st.title("Descargar estados financieros")
    st.caption("Cifras anuales consolidadas en USD de formularios 10-K y sus enmiendas financieras.")
    try:
        snapshot = current_snapshot(Path(os.getenv("EDGAR_SNAPSHOT_ROOT", DEFAULT_ROOT)))
    except (KeyError, OSError, ValueError) as exc:
        st.warning(f"No se pudo abrir la versión local. {exc}")
        snapshot = None
    contact = ""
    if snapshot:
        source = st.radio("Fuente", ["Versión guardada", "API de la SEC"], horizontal=True)
        if source == "API de la SEC":
            snapshot = None
    if snapshot:
        folder, info = snapshot
        st.caption(f"Versión {info['version'][:8]} · corte {info['as_of']} · {info['issuers']:,} emisores en el catálogo.")
        issuers = read_issuers(folder)
        cutoff = info["as_of"]
        first, last = info["first_year"], info["last_year"]
    else:
        from streamlit.errors import StreamlitSecretNotFoundError
        try:
            contact = st.secrets.get("SEC_USER_AGENT") or st.secrets.get("SEC_CONTACT_EMAIL")
        except StreamlitSecretNotFoundError:
            contact = None
        contact = contact or os.getenv("SEC_USER_AGENT") or os.getenv("SEC_CONTACT_EMAIL")
        if not valid_contact(contact):
            contact = st.text_input("Correo de contacto para solicitudes a la SEC").strip()
        if not valid_contact(contact):
            st.info("Introduce tu correo para cargar el catálogo de empresas de EDGAR.")
            return
        try:
            issuers = cached_catalog(contact)
        except Exception as exc:
            st.error(f"No se pudo cargar el catálogo de emisores. {exc}")
            return
        cutoff = st.date_input("Incluir filings presentados hasta", value=date.today(),
                               min_value=date(2009, 1, 1), max_value=date.today()).isoformat()
        first, last = 2009, int(cutoff[:4]) + 1

    mode = st.radio("Selección", ["Empresas", "Industria SIC"], horizontal=True)
    if mode == "Empresas":
        names = {r.cik: f"{r.ticker} · {r.company}" for r in issuers.itertuples()}
        ciks = st.multiselect("Empresas", list(names), format_func=names.get)
        selected = issuers[issuers.cik.isin(ciks)]
    else:
        sectors = issuers.dropna(subset=["sic"]).drop_duplicates("sic")
        labels = {r.sic: f"{r.sic} · {r.sicDescription}" for r in sectors.itertuples() if r.sic != "0"}
        sic = st.selectbox("Industria", sorted(labels), format_func=labels.get, index=None)
        selected = issuers[issuers.sic == sic] if sic else issuers.iloc[:0]
        st.caption(f"{len(selected):,} emisores del catálogo actual. El SIC y la lista de tickers describen el universo de la consulta, incluso al pedir ejercicios anteriores.")

    with st.form("annual_query"):
        left, right = st.columns(2)
        default = max(first, min(last, date.today().year - 1))
        start = left.number_input("Primer ejercicio fiscal", first, last, default, step=1)
        end = right.number_input("Último ejercicio fiscal", first, last, default, step=1)
        accounts = st.multiselect("Cuentas", list(ACCOUNTS), default=["assets", "revenue"],
                                  format_func=lambda a: ACCOUNTS[a][0])
        submit = st.form_submit_button("Preparar descarga", type="primary")
    with st.expander("Cómo se elige cada cifra"):
        st.write("Para cada ejercicio se usa el 10-K del emisor o la última enmienda de ese ejercicio con datos del catálogo al corte elegido. Los saldos corresponden al cierre y los flujos al ejercicio completo. El CSV conserva el tag y el filing. Company Facts no proporciona el identificador XML del contexto, por lo que context_ref queda vacío.")
    signature = (snapshot[1]["version"] if snapshot else "API", cutoff, tuple(selected.cik), start, end, tuple(accounts))
    if submit:
        if not accounts or selected.empty or start > end:
            st.warning("Elige al menos un emisor y una cuenta, con los años en orden.")
            return
        with st.spinner("Preparando observaciones…"):
            frame = run_query(selected, range(start, end + 1), accounts, cutoff, snapshot, contact)
        frame["universe_sha256"] = hashlib.sha256(issuers.to_csv(index=False).encode()).hexdigest()
        st.session_state["annual_result"] = (signature, frame)
    saved = st.session_state.get("annual_result")
    if saved is None or saved[0] != signature:
        return
    frame = saved[1]
    observed = frame.status.eq("observado")
    st.subheader("Resultado")
    covered = frame.loc[observed, "cik"].nunique()
    st.write(f"{covered:,} de {frame.cik.nunique():,} emisores con datos. "
             f"{len(frame):,} observaciones solicitadas · {observed.sum():,} con valor · {(~observed).sum():,} faltantes.")
    if (~observed).any():
        st.dataframe(frame.loc[~observed, "status"].value_counts().rename("Filas"))
    st.download_button("Descargar CSV", frame.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"edgar_anual_{start}_{end}.csv", mime="text/csv")
    st.dataframe(frame.head(500), hide_index=True,
                 column_config={"filing_url": st.column_config.LinkColumn("Filing SEC")})
    if len(frame) > 500:
        st.caption("Vista previa de las primeras 500 filas. El CSV incluye todas las filas.")
    if start == end and len(selected) > 1 and observed.any():
        with st.expander("Ranking por cuenta"):
            metric = st.selectbox("Cuenta para ordenar", accounts, format_func=lambda a: ACCOUNTS[a][0])
            ranking = frame[observed & frame.account.eq(metric)].copy()
            ranking = ranking.sort_values("value", key=lambda col: col.map(Decimal), ascending=False)
            st.dataframe(ranking[["company", "cik", "end", "value", "unit", "filing_url"]], hide_index=True)
