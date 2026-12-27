"""Issuer counts across the full assigned history, keeping separate definitions.

Neither an empty time span nor a single annual close can qualify a quarterly
series as complete. Presence, continuity and available observations differ.
"""
import pandas as pd


def company_guide(profiles, availability, issuers, cutoff):
    """A single row per CIK. Count periods with data separately from complete histories."""
    from financial_query import status_label

    keys = ["ticker", "cik", "company", "sic", "perfil"]
    fields = {"primer_periodo": "desde", "ultimo_periodo": "hasta", "esperados": "celdas",
              "basicas": "disponibles_basicas", "disponibles_perfil": "disponibles_perfil",
              "cuentas_completas_basicas": "cuentas_completas_basicas",
              "cuentas_completas_perfil": "cuentas_completas_perfil",
              "historial_continuo_sin_alertas_basicas": "basicas_continuas_sin_alertas",
              "historial_continuo_sin_alertas_perfil": "perfil_continuo_sin_alertas"}
    if (issuers.cik.duplicated().any() or availability.duplicated(["cik", "fiscal_year"]).any()
            or not availability.cik.isin(issuers.cik).all()
            or (availability.ifrs_years.gt(0) != availability.currency.notna()).any()):
        raise ValueError("La guía requiere una referencia única por empresa y ejercicio.")
    out = profiles[keys].drop_duplicates().merge(
        issuers[["cik", "coverage_gap"]], on="cik", how="outer", validate="one_to_one", indicator=True)
    if not out._merge.eq("both").all() or len(profiles) != 2 * len(out):
        raise ValueError("Faltan empresas en la guía del catálogo.")
    out = out.drop(columns="_merge").assign(corte=cutoff)
    out["sic"] = out.sic.fillna("").astype(str).str.strip().replace(["", "0", "0000"], "Sin SIC")
    slots = {"us_years": "ejercicios_us_gaap", "us_quarters": "trimestres_us_gaap", "ifrs_years": "ejercicios_ifrs"}
    totals = availability.groupby("cik")[list(slots)].sum().rename(columns=slots)
    out = out.join(totals, on="cik")
    counts = list(slots.values())
    out[counts] = out[counts].fillna(0).astype("int64")
    if (out[counts].sum(axis=1).eq(0) != out.coverage_gap.notna()).any():
        raise ValueError("No concuerdan la guía de empresas y las cifras del catálogo.")
    currencies = availability.dropna(subset=["currency"]).groupby("cik").currency.agg(
        lambda s: " | ".join(sorted(set(s))))
    out["monedas_ifrs"] = out.cik.map(currencies)
    out["sin_cifras"] = out.pop("coverage_gap").map(status_label, na_action="ignore")
    for frequency, prefix in (("Anual", "anual"), ("Trimestral", "trimestral")):
        cut = profiles.loc[profiles.frecuencia.eq(frequency), ["cik", *fields]].set_index("cik")
        if not cut.index.is_unique or set(cut.index) != set(out.cik):
            raise ValueError("La guía requiere una fila por empresa y frecuencia.")
        out = out.join(cut.rename(columns=fields).add_prefix(prefix + "_"), on="cik")
    return out.rename(columns={"company": "empresa"}).sort_values(["ticker", "cik"])


def overview(profiles, cutoff):
    ids = ["cik", "frecuencia"]
    if (profiles.empty or profiles.duplicated(ids).any()
            or set(profiles.frecuencia) != {"Anual", "Trimestral"}):
        raise ValueError("El resumen requiere un único registro por empresa y frecuencia.")
    data = profiles.copy()
    # EDGAR also uses zero for issuers without a classification. These
    # are available by ticker but must not inflate the count of industries.
    data["sic"] = data.sic.fillna("").astype(str).str.strip().replace(["", "0", "0000"], "Sin SIC")
    group = ["cik", "perfil", "sic"]
    if len(data[group].drop_duplicates()) * 2 != len(data):
        raise ValueError("Faltan empresas o cambió su clasificación entre frecuencias.")
    # Each set of three counts partitions the complete issuer catalog.
    # With only a year-end balance, there can be numbers but no 10-Q.
    data["con_informes"] = data.historial.eq("Con informes") & data.esperados.gt(0)
    for version, field in (("basicas", "basicas"), ("perfil", "disponibles_perfil")):
        filled = data[field]
        clean = data["sin_alertas_" + version]
        continuous = data["historial_continuo_sin_alertas_" + version]
        if (filled.gt(data.esperados).any() or clean.gt(filled).any() or clean.lt(0).any()
                or continuous.isna().any() or (continuous & (~data.con_informes | clean.ne(data.esperados))).any()):
            raise ValueError("Los estados del historial no cuadran con la disponibilidad.")
        data["completas_" + version] = data.con_informes & filled.eq(data.esperados)
        data["continuas_sin_alertas_" + version] = continuous
        data["con_cifras_" + version] = filled.gt(0)
        data["importes_" + version] = filled
        data["faltantes_" + version] = data.esperados - filled
        data["en_revision_" + version] = filled - clean
    if (data.importes_perfil < data.importes_basicas).any():
        raise ValueError("El perfil pierde cobertura frente a las definiciones básicas.")
    sums = ["esperados"] + [prefix + suffix for suffix in ("basicas", "perfil")
                            for prefix in ("importes_", "faltantes_", "en_revision_")]
    both = ["con_informes"] + [prefix + suffix for suffix in ("basicas", "perfil")
                               for prefix in ("completas_", "continuas_sin_alertas_")]
    # In the combined row, a company with only one frequency has some data,
    # but cannot be complete. The sum of missing slots only includes periods
    # in each frequency's own history, including gaps inside that history.
    any_data = ["con_cifras_basicas", "con_cifras_perfil"]
    rules = {**dict.fromkeys(sums, "sum"), **dict.fromkeys(both, "all"), **dict.fromkeys(any_data, "any")}
    pairs = data.groupby(group, as_index=False, sort=False).agg(rules).assign(frecuencia="Ambas")
    combined = pd.concat([data[group + ["frecuencia", *rules]], pairs], ignore_index=True)
    for version in ("basicas", "perfil"):
        available = combined["con_cifras_" + version]
        combined["parciales_" + version] = available & ~combined["completas_" + version]
        combined["sin_cifras_" + version] = ~available
    combined["empresas"] = 1
    counts = ["empresas", "con_informes"] + [
        prefix + suffix for suffix in ("basicas", "perfil")
        for prefix in ("completas_", "parciales_", "sin_cifras_", "continuas_sin_alertas_")]
    groups = []
    for level, category in (("Catálogo", None), ("Perfil", "perfil"), ("SIC", "sic")):
        sector = combined[category] if category else "Todos"
        summary = (combined.assign(grupo=sector).groupby(["grupo", "frecuencia"], as_index=False)
                   [counts + sums].sum())
        by_frequency = summary.groupby("frecuencia").empresas.sum()
        if not by_frequency.eq(len(pairs)).all():
            raise ValueError("El resumen de cobertura omite empresas del catálogo.")
        groups.append(summary.assign(nivel=level, corte=cutoff))
    out = pd.concat(groups, ignore_index=True)
    return out[["corte", "nivel", "grupo", "frecuencia", *counts, *sums]]

