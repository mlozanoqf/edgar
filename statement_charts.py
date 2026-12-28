"""Financial observations only. Do not interpolate gaps or connect different control histories."""
import pandas as pd
import streamlit as st

from annual_data import ACCOUNTS
from financial_query import period_label


def chart_data(data, keys):
    rows = data[data.account.isin(keys)].copy()
    rows["periodo"] = period_label(rows)
    rows["cuenta"] = rows.account.map({a: ACCOUNTS[a][0] for a in keys})
    rows["orden"] = rows.fiscal_year * 4 + rows.period.map({"FY": 0, "Q1": 0, "Q2": 1, "Q3": 2, "Q4": 3})
    rows = rows.loc[rows.value.notna()].sort_values(["cik", "account", "orden"]).copy()
    if rows.empty:
        return rows
    if rows.duplicated(["cik", "account", "orden"]).any():
        raise ValueError("El gráfico requiere una sola cifra por periodo y cuenta.")
    rows["millones"] = pd.to_numeric(rows.value, errors="raise").astype(float) / 1_000_000
    rows["exacto"] = rows.value.astype(str)
    rows["serie"] = rows.ticker if len(keys) == 1 else rows.cuenta
    # A missing period or a change of accounting entity starts a new line.
    steps = rows.period.map({"FY": 4, "Q1": 1, "Q2": 1, "Q3": 1, "Q4": 1})
    split = (rows.cik.ne(rows.cik.shift()) | rows.account.ne(rows.account.shift())
             | rows.orden.diff().ne(steps))
    if "control_report_date" in rows:
        event = rows.control_report_date.astype("string").fillna("")
        split |= event.ne(event.shift())
    rows["tramo"] = split.fillna(True).astype("int64").cumsum().astype(str)
    return rows[["serie", "cuenta", "ticker", "periodo", "orden", "millones", "exacto",
                 "estado_dato", "end", "tramo"]].rename(columns={"end": "cierre"})


def chart_spec(rows, periods):
    colors = ["#00695e", "#3266a0", "#68541c", "#805eaa", "#aa3965", "#007d98", "#857128", "#647888"]
    one = len(periods) == 1
    x = {"field": "serie", "type": "nominal", "axis": {"labelAngle": 0, "title": None}} if one else {
        "field": "periodo", "type": "ordinal", "scale": {"domain": periods}, "sort": periods,
        "axis": {"title": None, "labelAngle": -42 if len(periods) > 7 else 0,
                 "labelOverlap": "greedy", "labelLimit": 100}}
    tooltip = [{"field": k, "type": "nominal", "title": title} for k, title in
               (("ticker", "Empresa"), ("cuenta", "Cuenta"), ("periodo", "Periodo"), ("cierre", "Cierre"),
                ("exacto", "USD"), ("estado_dato", "Estado"))]
    legend = None if one or rows.serie.nunique() == 1 else {"orient": "bottom", "title": None, "labelLimit": 280}
    spec = {"height": 325, "encoding": {
        "x": x, "y": {"field": "millones", "type": "quantitative", "title": "Millones de USD",
                       "axis": {"format": ",.6~g"}, "scale": {"zero": one}},
        "color": {"field": "serie", "type": "nominal", "scale": {"range": colors}, "legend": legend}}}
    warning = {"condition": {"test": "datum.estado_dato === 'Revisar'", "value": "#c4580a"},
               "field": "serie", "type": "nominal", "legend": legend, "scale": {"range": colors}}
    if one:
        spec["mark"] = {"type": "bar", "cornerRadiusEnd": 3, "width": {"band": 0.65}}
        spec["encoding"].update(tooltip=tooltip, color=warning)
    else:
        spec["layer"] = [
            {"mark": {"type": "line", "strokeWidth": 2.3},
             "encoding": {"detail": {"field": "tramo", "type": "nominal"},
                          "order": {"field": "orden", "type": "quantitative"}}},
            {"mark": {"type": "point", "filled": True, "size": 52},
             "encoding": {"tooltip": tooltip, "color": warning,
                          "shape": {"condition": {"test": "datum.estado_dato === 'Revisar'", "value": "diamond"},
                                    "value": "circle"}}},
        ]
    return spec


def plot(frame, accounts):
    rows = chart_data(frame, accounts)
    if rows.empty:
        st.info("No hay cifras para este gráfico.")
        return
    periods = period_label(frame.sort_values(["fiscal_year", "period"])).drop_duplicates().tolist()
    st.vega_lite_chart(rows, chart_spec(rows, periods), width="stretch", theme=None,
                       alt="Importes por periodo fiscal en millones de USD")
    if rows.estado_dato.eq("Revisar").any():
        st.caption("El naranja identifica importes con alerta.")
    if len(periods) > 1:
        st.caption("Los huecos y cambios de control interrumpen la línea. Pasa el cursor para consultar el importe en USD.")
