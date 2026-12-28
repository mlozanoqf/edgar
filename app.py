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

from annual_data import ACCOUNTS, BALANCE_FIELDS, BASIC, CALCULATED, CATALOG_VERSION, FIELDS, PERIODS, QUARTERS, REVENUE_LABELS
from sector_data import COMPONENT_FIELDS
from ifrs_data import IFRS_ACCOUNTS
from sector_profiles import plan_for
from annual_sources import (
    DEFAULT_ROOT, current_snapshot, get_json, live_catalog, live_rows,
    snapshot_coverage, snapshot_ifrs, snapshot_pages, snapshot_rows, valid_contact,
)
from coverage_audit import availability_notes, by_issuer, has_coverage, live_index, other_periods, search_index
from joint_history import JOINT_FILE, related_issuers
import registrant_index
import registrant_live
from period_evidence import FISCAL_POLICY
from snapshot_release import BASE as RELEASES, digest, file_stamp, refresh, validate
from source_checks import VERIFICATION_POLICY
from statement_evidence import INDEX_FILE, INDEX_POLICY, read_index
import num_review
from precision_index import FILE as PRECISION_FILE, POLICY as PRECISION_POLICY, attach_precision
from financial_query import (
    KEYS, account_coverage, apply_policy, csv_for, ifrs_choices, ifrs_export, ifrs_panel, ifrs_table,
    live_coverage, period_label, reconciliations,
    export_periods, quality_summary, scale_warnings, status_label, suggested_accounts, table_for, validate_grid, zipped_csv,
)

cached_json = st.cache_data(ttl=3600, max_entries=20, show_spinner=False)(get_json)
cached_report = st.cache_data(ttl=86400, max_entries=300, show_spinner=False)(registrant_live.check_report)
cached_catalog = st.cache_data(ttl=86400, max_entries=4, show_spinner=False)(live_catalog)
cached_index = st.cache_data(max_entries=2, show_spinner=False)(search_index)
cached_coverage = st.cache_data(max_entries=64, show_spinner=False)(snapshot_coverage)
cached_issuers = st.cache_data(max_entries=3, show_spinner=False)(pd.read_parquet)


@st.cache_data(max_entries=2, ttl=300, show_spinner=False)
def company_periods(folder, version_stamp, cik, years):
    """Read once for the picker, display, controls and both download frequencies.

    Only the public snapshot is cached. Include file identity in the cache key
    so replacing a snapshot in place cannot serve a previous issuer extract.
    """
    return snapshot_rows(folder, (cik,), years, ACCOUNTS, PERIODS)


LIVE_FIELDS = (*FIELDS, "first_sec_filing", "foreign_forms", "sic", "sicDescription", "source_sha256")
LIVE_SCHEMA = pa.schema([(k, pa.int32() if k == "fiscal_year" else pa.string()) for k in LIVE_FIELDS])


@st.cache_resource(ttl=300, show_spinner=False)
def sync_release(root, catalog_version):
    # Include the schema version in Streamlit's cache key across hot deployments.
    refresh(root)
    dataset = current_snapshot(root)
    if not dataset or dataset[1]["catalog_version"] != catalog_version:
        raise ValueError("La actualización del catálogo no se ha completado.")
    return file_stamp(*dataset)


def monthly_dataset(root):
    if "EDGAR_SNAPSHOT_ROOT" in os.environ:
        local = current_snapshot(root)
        if local:
            validate(*local)
        return local
    try:
        verified = sync_release(root, CATALOG_VERSION)
        try:
            local = current_snapshot(root)
            unchanged = local is not None and file_stamp(*local) == verified
        except (OSError, ValueError, KeyError):
            unchanged = False
        if not unchanged:
            # A cached network check does not establish local integrity.
            # Reinstall or validate a replacement before serving any rows.
            sync_release.clear(root, CATALOG_VERSION)
            verified = sync_release(root, CATALOG_VERSION)
            local = current_snapshot(root)
            if not local or file_stamp(*local) != verified:
                raise ValueError("La versión local cambió durante la verificación.")
        return local
    except (OSError, ValueError, KeyError, BadZipFile):
        local = current_snapshot(root)
        if local:
            validate(*local)
            st.caption("La actualización está pendiente. Se utiliza la última carga compatible disponible.")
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


def sic_caption(rows):
    """Only describe a selection by a SIC shared by every issuer in it."""
    if "sic" not in rows:
        return ""
    codes = rows.sic.unique()
    if len(codes) != 1:
        return ""
    code = str(codes[0]).strip()
    if not re.fullmatch(r"[0-9]{1,4}", code) or not int(code):
        return ""
    label = f"SIC actual {code}"
    if "sicDescription" not in rows:
        return label
    names = rows.sicDescription.dropna().unique()
    if len(names) != 1 or not str(names[0]).strip():
        return label
    name = re.sub(r"([\\\[\]_*$<>])", r"\\\1", " ".join(str(names[0]).split()))
    return f"{label} ({name})"


def pick_issuers(issuers, mode, default_sample, notes, eligible=None, separate=()):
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
                choices = issuers[ok | issuers.cik.isin(current) | issuers.cik.isin(separate)]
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
    first = max(first, 2009)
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


def installed_evidence(root):
    """Direct API queries must work without a release or an auxiliary download."""
    try:
        cached = current_snapshot(root)
    except (OSError, ValueError, KeyError):
        cached = None

    def verified(key, policy, name):
        if cached:
            metadata = cached[1].get(key) or {}
            path = cached[0] / name
            try:
                # The first index covers a subset of the same SEC precision keys.
                # Unindexed facts keep an unknown precision.
                compatible = metadata.get("policy") == policy or (key == "precision" and metadata.get("policy") == 1)
                if compatible and digest(path) == metadata.get("sha256"):
                    return path, metadata["sha256"]
            except OSError:
                pass
        return None, None

    registry = verified("registrants", registrant_index.POLICY, registrant_index.FILE)
    precision = verified("precision", PRECISION_POLICY, PRECISION_FILE)
    certificates, checked = {}, {}
    if registry[0] or precision[0]:
        path = cached[0] / "issuers.parquet"
        expected = cached[1].get("file_hashes", {}).get(path.name)
        try:
            intact = expected and digest(path) == expected
        except OSError:
            intact = False
        if intact:
            issuers = cached_issuers(path)
            if "num_evidence" in issuers:
                checked = dict(issuers.dropna(subset=["num_evidence"]).set_index("cik").num_evidence)
            if registry[0] and "scope_sha256" in issuers:
                certificates = {r.cik: (r.cik, cached[1]["as_of"], r.scope_sha256) for r in issuers.itertuples()}
    return verified("presentation", INDEX_POLICY, INDEX_FILE), precision, registry, certificates, checked


def read_live(selected, years, contact, cutoff, root):
    # For a single company retain the published history to suggest years without a second query.
    # A cutoff limits filings, not the shape of the requested panel.
    query_years = tuple(range(2009, date.today().year + 2)) if len(selected) == 1 else years
    presentation, decimal_index, registered, certs, checked = installed_evidence(root)
    evidence, evidence_hash = presentation
    precision, precision_hash = decimal_index
    registry, roles_hash = registered
    signature = (CATALOG_VERSION, VERIFICATION_POLICY, FISCAL_POLICY, INDEX_POLICY,
                 evidence_hash, precision_hash, roles_hash, tuple((c, certs.get(c), checked.get(c)) for c in selected.cik),
                 query_years, cutoff)
    if len(selected) > 20:
        st.caption(f"Esta consulta en vivo puede requerir {2 * len(selected):,} solicitudes o más.")
    if st.button("Consultar la SEC", type="primary"):
        bar = st.progress(0)
        batches = []
        disputes = num_review.reviews(precision)
        for i, cik in enumerate(selected.cik, 1):
            index = read_index(evidence, cik) if evidence else None
            rows = live_rows(cik, query_years, ACCOUNTS, cutoff, contact, cached_json, PERIODS,
                             include_ifrs=True, statement_index=index, num_reviews=disputes,
                             num_evidence=checked.get(cik) if precision else None,
                             registrants=registrant_index.read(registry, cik) if registry else None,
                             certificate=certs.get(cik), check_report=cached_report)
            batches.append(pa.RecordBatch.from_pylist(rows, schema=LIVE_SCHEMA))
            bar.progress(i / len(selected), text=f"{i} de {len(selected)} empresas")
        bar.empty()
        data = pa.Table.from_batches(batches).to_pandas(types_mapper=pd.ArrowDtype)
        st.session_state["statements"] = signature, attach_precision(data, precision.parent if precision else None)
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


def account_pickers(coverage, total, codes):
    counts, alias = account_coverage(coverage, total)
    manual = st.session_state.get("manual_accounts", False)
    plan = plan_for(counts, codes)
    related = suggested_accounts(counts)
    defaults = plan.chosen
    chosen = st.session_state["selected_accounts"] if manual else defaults
    available = [a for a in ACCOUNTS if counts.at[a, "available"]]
    no_matches = not set(chosen).intersection(available)
    if manual and available and no_matches:
        st.info("Hay cifras en otras cuentas.")
    # Preserve an explicitly chosen tag across queries. Do not export it twice.
    duplicate = "revenue" if alias in chosen else alias
    visible = [a for a in ACCOUNTS if a != duplicate and (a in BASIC or a in available or a in chosen)]
    chosen = [a for a in visible if a in chosen]
    st.session_state["selected_accounts"] = chosen
    complete = [a for a in visible if counts.at[a, "available"] == total]
    head, action = st.columns([2, 1], vertical_alignment="center")
    complete_label = "cuenta sin faltantes" if len(complete) == 1 else "cuentas sin faltantes"
    observation_label = "observación" if total == 1 else "observaciones"
    head.caption(f"{total:,} {observation_label} por cuenta · {len(complete)} {complete_label}",
                 help="Cada serie conserva su definición en todo el panel. La cobertura incluye cifras calculadas o con alertas.")
    with action.container(horizontal=True, horizontal_alignment="right"):
        if manual:
            st.button("Volver a las sugeridas", on_click=restore_selection)
        if complete and chosen != complete:
            st.button("Elegir las completas", on_click=select_accounts,
                      args=(complete,), help="Selecciona cuentas con datos en cada empresa y periodo. Pueden incluir importes calculados o marcados para revisión.")

    def account_row(key):
        widget = f"pick_{key}"
        if not manual or widget not in st.session_state:
            st.session_state[widget] = key in chosen
        n = counts.at[key, "available"]
        color = "blue" if n == total else "orange" if n else "gray"
        label = ACCOUNTS[key][0]
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center", gap="xsmall"):
            st.checkbox(label, key=widget, on_change=change_account, args=(key,))
            st.markdown(f":{color}-badge[{n:,}/{total:,}]")

    for col, kind, title in zip(st.columns(2), ("instant", "duration"), ("Balance general", "Estado de resultados")):
        options = [a for a in visible if ACCOUNTS[a][1] == kind]
        primary = [a for a in options if a in defaults or a == "income_tax" or a in chosen
                   or (a == alias and duplicate == "revenue")]
        extra = sorted((a for a in options if a not in primary),
                       key=lambda a: (a not in plan.priority, a not in related, -counts.at[a, "available"]))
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
    detail["definicion_ingresos"] = detail.tag.map(REVENUE_LABELS)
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
        action.download_button("Descargar CSV en USD · ZIP", data, name + ".zip",
                               mime="application/zip", type="primary", on_click="ignore")


def show_results(frame, accounts, periods, years, full_export=None):
    if frame.duplicated(KEYS).any():
        st.error("Hay más de una observación para la misma empresa, periodo y cuenta.")
        return
    try:
        checks = reconciliations(frame)
        data = export_periods(frame, periods, checks)
    except ValueError:
        st.error("No se pudieron verificar los informes, cierres o importes. Se detuvo la descarga.")
        return
    missing = data.value.isna()
    derived = data.status.isin(CALCULATED)
    left, right = st.columns([2, 1], vertical_alignment="center")
    count = f"{len(accounts)} cuentas" if len(accounts) > 1 else "1 cuenta"
    left.write(f"**{count}** · {quality_summary(data)}")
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
    if scale_warnings(data).any():
        st.caption("⚠ Posible diferencia de escala. Revisa los importes señalados en Fuentes o en «revision» del CSV.")
    elif data.revision.notna().any():
        st.caption("Consulta el motivo de cada alerta en Fuentes o en la columna «revision» del CSV.")
    mode = st.segmented_control("Revisar", ["Tabla", "Gráficos", "Faltantes", "Conciliación", "Fuentes"], default="Tabla",
                                label_visibility="collapsed", key="review")
    if mode == "Gráficos":
        from statement_charts import plot
        visible = data[["ticker", "cik"]].drop_duplicates()
        if len(visible) > 1:
            series = st.multiselect("Empresas del gráfico", visible.ticker.tolist(),
                                    default=visible.ticker.tolist()[:3], max_selections=8, select_all=False)
            data = data[data.ticker.isin(series)]
        account = st.selectbox("Cuenta del gráfico", accounts, format_func=lambda a: ACCOUNTS[a][0])
        plot(data, [account])
        return
    if mode == "Faltantes":
        if not missing.any():
            st.success("Todos los importes solicitados están disponibles.")
            return
        absent = show_evidence(data[missing])
        if "posterior_value" in absent and absent.posterior_value.notna().any():
            st.caption("El CSV separa los importes publicados después en «posterior_value». El original sigue en blanco.")
        st.caption("La primera presentación en EDGAR identifica el inicio del historial disponible para ese CIK. La fecha de constitución puede ser anterior.")
        if absent.status.eq("valor_ambiguo").any():
            st.info("Si los ingresos son ambiguos, selecciona Ingresos totales, Ingresos de contratos o Ventas netas por separado.")
        if absent.status.eq("cuenta_ausente").any():
            st.caption("Una cuenta puede estar agrupada, tener una etiqueta propia del emisor o no aplicar. Consulta el informe original.")
        if absent.foreign_forms.notna().any():
            st.caption("Esta descarga incluye US GAAP en USD. Las cifras IFRS disponibles en 20-F y 40-F se descargan en la vista anual por separado.")
        later = [k for k in ("posterior_value", "posterior_filed", "posterior_url")
                 if k in absent and absent[k].notna().any()]
        st.dataframe(absent[["ticker", "periodo", "cuenta", "motivo", *later, "reported_units", "first_sec_filing",
                             "foreign_forms", "filing_url", "edgar"]], hide_index=True,
                     column_config={"first_sec_filing": "Primer filing SEC", "foreign_forms": "Otros formularios",
                                    "posterior_value": "Comparativo posterior (USD)", "posterior_filed": "Publicado el",
                                    "posterior_url": st.column_config.LinkColumn("Informe posterior", display_text="Ver"),
                                    "reported_units": "Unidades encontradas", "filing_url": st.column_config.LinkColumn("Informe", display_text="Ver"),
                                    "edgar": st.column_config.LinkColumn("Historial", display_text="EDGAR")})
    elif mode == "Conciliación":
        st.caption("El balance compara T4 con el cierre del 10-K. En resultados se resta el total publicado de la suma de trimestres y se verifica también el acumulado anterior más el trimestre, en USD. Los informes 20-F y 40-F solo aportan cifras anuales.")
        if frame.status.eq("calculado_q4").any():
            st.caption("Cuando T4 se obtiene por resta, la coincidencia anual depende de ese cálculo.")
        if "precision_serie" in checks and checks.precision_serie.notna().any():
            st.caption("El redondeo declarado permite conciliar las cifras. Se conserva la diferencia exacta en USD.")
        checks["cuenta"] = checks.account.map({a: ACCOUNTS[a][0] for a in accounts})
        st.dataframe(checks.drop(columns=["account", "cik"]), hide_index=True,
                     column_config={"precision_serie": "Precisión e informes SEC"})
        st.download_button("Controles de esta página" if full_export else "Descargar controles",
                           checks.to_csv(index=False).encode("utf-8-sig"),
                           f"{name}_controles.csv", mime="text/csv")
    elif mode == "Fuentes":
        st.caption("Valores en USD. El identificador del contexto está disponible cuando se leyó el XBRL original.")
        detail = show_evidence(data)
        basis = [k for k in ("source_check", "decimales_xbrl", "archivo_precision_sec", "precision_serie",
                              "context_ref", "entity_evidence", "original_proof", "sales_proof", "prior_sales_proof", "quarter_sale",
                              "sales_basis_start", "sales_basis_value",
                              "posterior_value", "posterior_tag", "posterior_filed", "posterior_url",
                              "statement_caption", "statement_tag", "statement_file",
                              "statement_row", "reported_fy", "value_evidence", "reported_value", "reported_tag",
                              "submissions_end", "ytd_form", "comparative_value", "comparative_filed", "comparative_url",
                              "ytd_tag", "confirmation_tag", "confirmation_url", "confirmation_ytd_url",
                              "original_ytd_value", "original_ytd_filed", "original_ytd_filing_url", "original_ytd_component_inputs",
                              "balance_file", "balance_report", "balance_capitalization", "balance_corroboration",
                              *COMPONENT_FIELDS, "cumulative_value", "ytd_value", "name_at_close", "control_report_date", "control_filing_url", "cash_check_tag", "cash_check_value", "asset_check_tag", "asset_check_value", "balance_check_assets_tag", *BALANCE_FIELDS) if k in detail and detail[k].notna().any()]
        detail = detail.sort_values("revision", kind="stable", na_position="last")
        st.dataframe(detail[["ticker", "periodo", "cuenta", "value", "revision", "filing_url", "motivo", "definicion_ingresos", "start", "end",
                             "filed", "tag", *basis, "reported_fp", "period_evidence",
                             "ytd_filing_url"]], hide_index=True,
                     column_config={"component_formula": "Fórmula", "component_inputs": "Cifras y controles",
                                    "context_ref": "Contexto XBRL", "original_proof": "Evidencia del documento",
                                    "entity_evidence": "Entidad y contexto del XML",
                                    "sales_proof": "Comprobación de ventas", "prior_sales_proof": "Comprobación anterior",
                                    "quarter_sale": "Ventas del trimestre conciliadas con utilidad bruta",
                                    "sales_basis_start": "Inicio del acumulado de ventas",
                                    "sales_basis_value": "Acumulado de ventas (USD)",
                                    "posterior_value": "Comparativo posterior (USD)", "posterior_filed": "Fecha del comparativo",
                                    "posterior_tag": "Etiqueta posterior",
                                    "posterior_url": st.column_config.LinkColumn("Informe posterior", display_text="Ver"),
                                    "revision": "Revisar", "value": "USD", "source_check": "Comprobación",
                                    "decimales_xbrl": "Decimales XBRL", "archivo_precision_sec": "Archivo SEC",
                                    "precision_serie": "Precisión e informes SEC",
                                    "submissions_end": "Cierre en el índice SEC",
                                    "reported_fy": "Ejercicio declarado", "reported_tag": "Etiqueta original",
                                    "value_evidence": "Criterio del cálculo", "reported_value": "T4 original",
                                    "statement_caption": "Renglón de ingresos", "statement_tag": "Etiqueta del estado",
                                    "statement_file": st.column_config.LinkColumn("Archivo SEC", display_text="ZIP"),
                                    "balance_file": st.column_config.LinkColumn("Balance SEC", display_text="ZIP"),
                                    "balance_report": "Número de estado", "balance_capitalization": "Capitalización",
                                    "balance_corroboration": "Controles del balance excluidos de la suma",
                                    "statement_row": "Estado / renglón", "comparative_value": "Comparativo posterior",
                                    "comparative_filed": "Publicado el",
                                    "comparative_url": st.column_config.LinkColumn("Informe posterior", display_text="Ver"),
                                    "ytd_component_inputs": "Componentes del acumulado anterior",
                                    "ytd_form": "Informe del acumulado restado",
                                    "ytd_tag": "Etiqueta del acumulado restado",
                                    "confirmation_tag": "Etiqueta común posterior",
                                    "confirmation_url": st.column_config.LinkColumn("Confirmación anual", display_text="10-K"),
                                    "confirmation_ytd_url": st.column_config.LinkColumn("Confirmación de nueve meses", display_text="10-Q"),
                                    "cumulative_value": "Acumulado", "ytd_value": "Acumulado restado",
                                    "original_ytd_value": "Acumulado en el 10-Q original",
                                    "original_ytd_filed": "Fecha del 10-Q original",
                                    "original_ytd_filing_url": st.column_config.LinkColumn("10-Q original", display_text="Ver"),
                                    "original_ytd_component_inputs": "Componentes originales del 10-Q",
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
        st.dataframe(table_for(data, accounts, "Millones de USD"), hide_index=True, height=395,
                     column_config={"Revisar": st.column_config.TextColumn("Revisar", width="medium")})


def select_fiscal_year(year, quarterly, last=None):
    st.session_state["first_fy"] = year
    st.session_state["last_fy"] = last if last is not None else year
    st.session_state["frequency"] = "Trimestral" if quarterly else "Anual"


def offer_history(index, ciks, years, quarterly):
    """Expand on request to the union of observed years. Never trim the CSV to complete periods."""
    selected = index[index.cik.isin(ciks)]
    active = selected.loc[has_coverage(selected, quarterly), "fiscal_year"]
    if active.empty:
        return
    first, last = int(active.min()), int(active.max())
    if first < last and (first < years[0] or last > years[-1]):
        st.sidebar.button(f"Ver historial {first}–{last}", type="tertiary", key="full_history",
                          on_click=select_fiscal_year, args=(first, quarterly, last),
                          help="Del primer al último ejercicio con cifras de la selección. Se conservan los faltantes.")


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
                 f"cerró el {close}. La búsqueda usa ejercicios fiscales.")
    else:
        st.write(f"El informe {first.form} contiene importes anuales para ese ejercicio.")
    st.button(f"Ver {label} de {year}", type="primary", on_click=select_fiscal_year, args=(year, quarterly))
    st.link_button("Ver informe en la SEC", first.filing_url)
    return True


def switch_to_annual():
    st.session_state["frequency"] = "Anual"


def show_ifrs(data, years):
    try:
        export = ifrs_export(data)
    except ValueError:
        st.error("No se pudieron verificar los informes, cierres o monedas IFRS. Se detuvo la descarga.")
        return
    total = len(years) * export.cik.nunique()
    counts, options, default = ifrs_choices(export)
    st.markdown("**Balance y resultados anuales · IFRS**")
    with st.expander("Elegir cuentas IFRS"):
        chosen = st.multiselect("Cuentas IFRS", options, default=default, label_visibility="collapsed",
                                format_func=lambda k: f"{IFRS_ACCOUNTS[k][0]} · {counts[k]:,}/{total:,}")
    if not chosen:
        st.info("Elige al menos una cuenta IFRS.")
        return
    export = export[export.account.isin(chosen)]
    calculated = export.status.isin(CALCULATED)
    currencies = sorted(export.unit.dropna().unique())
    label = currencies[0] if len(currencies) == 1 else "moneda por fila"
    st.caption(f"{quality_summary(export)} · Millones en pantalla, unidades en el CSV" +
               (r" · \* Importe calculado" if calculated.any() else ""))
    if scale_warnings(export).any():
        st.caption("⚠ Posible diferencia de escala. Revisa los importes señalados en «revision» del CSV.")
    elif export.revision.notna().any():
        st.caption("Consulta el motivo de cada alerta en Fuentes y faltantes IFRS o en la columna «revision» del CSV.")
    st.download_button(f"Descargar CSV anual IFRS · {label}", export.to_csv(index=False).encode("utf-8-sig"),
                       f"edgar_ifrs_anual_{years[0]}_{years[-1]}.csv", mime="text/csv",
                       type="primary", on_click="ignore")
    st.dataframe(ifrs_table(export), hide_index=True,
                 column_config={"Revisar": st.column_config.TextColumn("Revisar", width="medium")})
    with st.expander("Fuentes y faltantes IFRS"):
        optional = ("source_check", "entity_evidence", "comparative_value", "comparative_filed", "comparative_url",
                    "period_evidence", *BALANCE_FIELDS)
        detail = export.sort_values("revision", kind="stable", na_position="last")
        st.dataframe(detail[["ticker", "fiscal_year", "cuenta", "value", "unit", "revision", "filing_url",
                             "motivo", "start", "end", "form", "filed", "account",
                             *[k for k in optional if k in export and export[k].notna().any()]]], hide_index=True, column_config={
            "fiscal_year": "Ejercicio", "value": "Importe", "unit": "Moneda", "account": "Etiqueta buscada",
            "revision": "Revisar", "comparative_value": "Comparativo posterior",
            "entity_evidence": "Entidad y contexto del XML",
            "comparative_filed": "Publicado el", "source_check": "Comprobación", "period_evidence": "Verificación del periodo",
            "comparative_url": st.column_config.LinkColumn("Informe posterior", display_text="Ver"),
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
                        "compatibles para las cuentas y ejercicios seleccionados.")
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


def separate_history(selected, folder, info, years, periods):
    """A second CIK is an explicit single-company query, never an extension of a ticker."""
    code = selected.cik.iloc[0]
    matches = related_issuers(info, code, years, periods)
    if not matches:
        return selected, folder
    labels = {m["cik"]: f"{m['company']} · CIK {m['cik']}" for m in matches}
    if len(matches) == 1:
        name = next(iter(labels.values()))
        show = st.toggle(f"Ver historial separado de {name}", key=f"joint_{code}",
                         help="El informe conjunto identifica dos declarantes. Cada serie conserva su propio CIK.")
        item = matches[0] if show else None
    else:
        other = st.selectbox("Otros declarantes con informes conjuntos", list(labels), index=None,
                             format_func=labels.get, placeholder="Consultar un historial separado",
                             key=f"joint_{code}")
        item = next((m for m in matches if m["cik"] == other), None)
    if not item:
        return selected, folder
    st.caption(f"Serie separada del CIK {code} · [{item['joint_form']} conjunto del "
               f"{item['joint_report_date']}]({item['joint_filing_url']})")
    metadata = {k: v for k, v in item.items() if k != "earlier"}
    # The former registrant has no current exchange symbol. Use its CIK as
    # a display label only and leave the ticker column empty in the CSV.
    metadata.update(ticker=f"CIK {item['cik']}", foreign_forms=None)
    return pd.DataFrame([metadata]), (folder / JOINT_FILE).parent


def render_explorer():
    st.set_page_config(page_title="EDGAR Explorer", layout="wide", initial_sidebar_state="expanded")
    st.html("""<style>
        .stMainBlockContainer {padding-top: 3.5rem; padding-bottom: 2rem}
        [data-testid="stSidebarUserContent"] {padding-top: 0}
        [data-testid="stVerticalBlock"] {gap: .75rem}
        [data-testid="stHeadingWithActionElements"] h1 {font-size: 2rem; letter-spacing: -.04em}
        .stMain [data-testid="stCaptionContainer"] p, .stMain .stCaptionContainer p {color: #425864}
    </style>""")
    st.sidebar.header("EDGAR Explorer")
    from explorer_ui import ALL, COMPANY, INDUSTRY, show_panel
    direct = st.query_params.get("fuente") == "sec"
    linked = bool(st.query_params.get("ticker")) and st.query_params.get("modo") != "panel"
    mode = st.sidebar.radio("Seleccionar por", [ALL, COMPANY, INDUSTRY],
                            index=1 if direct or linked else 0, key="selection_mode")
    detail = direct and mode == COMPANY
    if mode == COMPANY and not direct:
        detail = st.sidebar.toggle("Detalle por empresa e IFRS", value=linked, key="issuer_detail",
                                   help="Consulta individual, informes de origen y acceso directo a la SEC.")
    elif mode == INDUSTRY and st.query_params.get("vista") == "detalle":
        detail = True
    st.title("Estados financieros")
    contact = configured_contact()
    use_live = detail and mode == COMPANY and (direct or bool(contact))
    root = Path(os.getenv("EDGAR_SNAPSHOT_ROOT", DEFAULT_ROOT))
    dataset = None
    if not use_live:
        try:
            dataset = monthly_dataset(root)
        except (KeyError, OSError, ValueError, BadZipFile):
            dataset = None
        if not dataset:
            if "EDGAR_SNAPSHOT_ROOT" in os.environ:
                st.error("No se pudo verificar la versión local de los estados financieros.")
                return
            if mode != COMPANY:
                st.warning("El catálogo mensual no está disponible. Puedes consultar por empresa.")
                return
            st.info("La carga mensual no está disponible. La consulta por empresa usará la API de la SEC.")
            use_live = True

    if not detail and not use_live:
        folder, info = dataset
        show_panel(folder, info, cached_issuers(folder / "issuers.parquet"), mode, pick_issuers)
        return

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
                selected_date = st.date_input("Usar informes publicados hasta", max_value=date.today(),
                                              min_value=date(2009, 1, 1))
                if not selected_date:
                    st.info("Elige una fecha de publicación válida.")
                    return
                cutoff = selected_date.isoformat()
            first, last = 2009, date.today().year + 1
        else:
            folder, info = dataset
            issuers = cached_issuers(folder / "issuers.parquet")
            cutoff = info["as_of"]
            first, last = info["first_year"], info["last_year"]
        picker = st.container()
        years, periods = choose_periods(first, last)
        notes, alternatives, eligible = {}, {}, None
        separate = []
        if not use_live and years:
            index = cached_index(folder)
            totals = by_issuer(index, issuers.cik, years)
            covered = has_coverage(totals, periods == QUARTERS)
            eligible = totals.index[covered]
            alternatives = other_periods(index, years, periods == QUARTERS)
            notes = availability_notes(totals, periods == QUARTERS, alternatives)
            if mode == "Empresa":
                for code in (info.get("cofilers") or {}).get("links", {}):
                    if code not in eligible and related_issuers(info, code, years, periods):
                        separate.append(code)
                        notes[code] = "Historial separado de otro CIK"
        with picker:
            selected = pick_issuers(issuers, mode, not use_live, notes, eligible, separate)
        if use_live and not selected.empty and years and periods:
            live = read_live(selected, years, contact, cutoff, root)

    if selected.empty or not years or not periods:
        st.info("Selecciona empresas o una industria y un intervalo fiscal válido en el panel lateral.")
        return
    if use_live and live is None:
        st.info("Pulsa Consultar la SEC para ver las cuentas disponibles.")
        return
    if not use_live and mode == "Empresa" and len(selected) == 1:
        selected, folder = separate_history(selected, folder, info, years, periods)
    if use_live:
        failed = live.loc[live.status.str.startswith("error_consulta") | live.status.isin(
            ["sin_submissions", "respuesta_sec_invalida", "cik_incompatible", "cik_no_verificable"]), "cik"].unique()
        if len(failed):
            names = selected.loc[selected.cik.isin(failed), "ticker"].tolist()
            st.error(f"No se pudo verificar la consulta de {', '.join(names[:5])}. Vuelve a consultar la SEC.")
            return
    ciks = tuple(selected.cik)
    total = len(years) * len(periods) * len(ciks)
    span = f"Ejercicio fiscal {years[0]}" if len(years) == 1 else f"Ejercicios fiscales {years[0]}–{years[-1]}"
    issuers_caption = f"{len(ciks):,} empresas"
    if len(ciks) == 1:
        requested = ()
        if mode == "Empresa":
            requested = re.findall(r"[^,;\s]+", st.session_state.get("pasted_tickers", "").upper())
            requested = requested or (st.query_params.get("ticker", "").upper(),)
        issuers_caption = issuer_label(selected.iloc[0], requested)
    # The profile suggests accounts. Only the SEC's current classification
    # identifies the industry, including for annual-only foreign issuers.
    industry = sic_caption(live if use_live else selected)
    if industry:
        issuers_caption += f" · {industry}"
    source = "API de la SEC" if use_live else "Carga mensual SEC"
    if not use_live and "EDGAR_SNAPSHOT_ROOT" not in os.environ:
        source = f"[{source}]({RELEASES}/tag/sec-{info['version']})"
    basis = "Anual" if periods == ("FY",) else "Trimestres individuales"
    company_data = None
    if use_live:
        if len(ciks) == 1:
            history = live
            index = live_index(history)
            alternatives = other_periods(index, years, periods == QUARTERS)
            live = history[history.fiscal_year.isin(years)]
        is_ifrs = live.taxonomy.eq("ifrs-full").fillna(False)
        native = live[is_ifrs]
        # Preserve the actual 404 reason before the first-filing policy
        # specializes it for dates preceding the issuer's history.
        foreign = live.loc[~is_ifrs & live.foreign_forms.notna(), [
            "cik", "foreign_forms", "first_sec_filing", "sic", "sicDescription", "source_sha256", "status"]].copy()
        foreign["coverage_gap"] = foreign.pop("status").where(lambda s: s.eq("sin_companyfacts"))
        foreign = foreign.drop_duplicates()
        live = apply_policy(live[~is_ifrs])
        coverage = live_coverage(live, periods)
    else:
        foreign = selected[selected.foreign_forms.notna()]
        if len(ciks) == 1 and "joint_cik" not in selected:
            company_data = company_periods(folder, file_stamp(folder, info), ciks[0], tuple(years))
            coverage = live_coverage(company_data, periods)
        else:
            coverage = cached_coverage(folder, ciks, years, periods)
        if not foreign.empty:
            native = snapshot_ifrs(folder, foreign.cik, years)
    only_foreign = coverage.empty and len(foreign) == len(ciks)
    # Multi-company direct API calls only hold the requested years. A joint
    # registrant has a different CIK and a separate file from this index.
    if (not use_live or len(ciks) == 1) and "joint_cik" not in selected:
        offer_history(index, ciks, years, periods == QUARTERS)
    descriptor = f"{issuers_caption} · {span} · {basis} · {source} al {cutoff}"
    st.caption(descriptor if only_foreign else f"{descriptor} · US GAAP en USD")
    if len(ciks) == 1 and "joint_cik" not in selected and ciks[0] in alternatives:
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
        try:
            native = ifrs_panel(native, foreign, years, cutoff,
                                legacy=not use_live and dataset[1].get("sector_policy", 1) < 2)
        except ValueError:
            st.error("No se pudo verificar el panel IFRS completo. Se detuvo la descarga IFRS.")
        else:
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
        if use_live:
            rows = live[live.period.isin(periods)]
        else:
            rows = (company_data[company_data.period.isin(periods)] if company_data is not None
                    else snapshot_rows(folder, ciks, years, ACCOUNTS, periods))
            rows = apply_policy(rows.merge(selected, on="cik", validate="many_to_one"))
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
    codes = (live[["cik", "sic"]].drop_duplicates() if use_live else selected)
    accounts = account_pickers(coverage, total, codes.sic.tolist() if "sic" in codes else [])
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
        elif company_data is not None:
            rows = company_data[company_data.account.isin(accounts)]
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

        return zipped_csv(batches(), filename, total * len(accounts),
                          selection=(ciks, years, periods, accounts))

    page_size = max(1, 30000 // (len(years) * len(query_periods) * len(accounts)))
    paged = len(ciks) > page_size
    shown = ciks
    if paged:
        st.caption(f"El ZIP contiene las {total * len(accounts):,} filas en USD. Los conteos y controles de abajo corresponden a la página visible.")
        offset = st.selectbox("Empresas en pantalla", list(range(0, len(ciks), page_size)),
                              format_func=lambda i: f"{i + 1} a {min(i + page_size, len(ciks))} de {len(ciks)}")
        shown = ciks[offset:offset + page_size]
    frame = read_page(shown)
    try:
        validate_grid(frame, shown, years, query_periods, accounts)
    except ValueError:
        st.error("La consulta devolvió una cuadrícula incompleta. Revisa la fuente seleccionada.")
        return
    show_results(frame, accounts, periods, years, full_export if paged else None)


if __name__ == "__main__":
    render_explorer()
