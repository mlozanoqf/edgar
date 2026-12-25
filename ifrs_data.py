"""Foreign annual filings. Identify IFRS and US GAAP facts by taxonomy independently of form."""
from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal
import re

from annual_data import (ACCOUNTS, CONCEPTS, TAG_ACCOUNTS, Report, allowed_lengths, empty_row,
                         filing_url, liability_total, select_value, us_liabilities, verify_assets, verify_cash)
from statement_evidence import attach_headlines
from balance_evidence import SOURCE_TAGS
from period_evidence import latest_submission, matching_balances

IFRS_FORMS = {"20-F", "20-F/A", "40-F", "40-F/A"}
# Standard consolidated IFRS concepts only. Equity and profit include non-controlling interests.
IFRS_ACCOUNTS = {
    "Revenue": ("Ingresos", "duration"),
    "ProfitLossFromOperatingActivities": ("Utilidad operativa", "duration"),
    "ProfitLoss": ("Utilidad neta consolidada", "duration"),
    "IncomeTaxExpenseContinuingOperations": ("Impuesto de operaciones continuas", "duration"),
    "Assets": ("Activos totales", "instant"),
    "Liabilities": ("Pasivos totales", "instant"),
    "Equity": ("Capital total", "instant"),
    "CashAndCashEquivalents": ("Efectivo y equivalentes", "instant"),
    "CurrentAssets": ("Activos circulantes", "instant"),
    "CurrentLiabilities": ("Pasivos circulantes", "instant"),
}


IFRS_INPUTS = {**IFRS_ACCOUNTS, "NoncurrentLiabilities": ("", "instant"),
               "EquityAndLiabilities": ("", "instant")}


def currency_for(observations):
    """Require one shared unit for the reported anchors, never prefer USD by default."""
    anchors = [set(observations[tag]) for tag in ("Assets", "Revenue") if observations.get(tag)]
    units = anchors or [set(units) for units in observations.values() if units]
    common = set.intersection(*units) if units else set()
    return next(iter(common)) if len(common) == 1 else None


def first_annual(facts, taxonomy, entries, tags, acc, form, filed, end, year):
    """Require the full year in two concepts plus both comparative balance identities."""
    if form.endswith("/A"):
        return None, None
    units = {unit for tag, unit, start, _ in entries if tag == "Assets" and start is None}
    if len(units) != 1:
        return None, None
    unit, = units
    if taxonomy == "us-gaap" and unit != "USD":
        return None, None
    durations = defaultdict(lambda: defaultdict(set))
    close = date.fromisoformat(end)
    for tag, currency, start, value in entries:
        if (start and currency == unit and tags[tag][1] == "duration"
                and (close - date.fromisoformat(start)).days + 1 in allowed_lengths("FY")):
            durations[start][tag].add(Decimal(str(value)))
    if len(durations) != 1:
        return None, None
    start, = durations
    concepts = {k for k, values in durations[start].items() if len(values) == 1}
    anchors = {"Revenue", "ProfitLoss", "ProfitLossFromOperatingActivities", "NetIncomeLoss",
               "OperatingIncomeLoss", "Revenues"}
    if len(concepts) < 2 or not concepts.intersection(anchors):
        return None, None
    prior = (date.fromisoformat(start) - timedelta(days=1)).isoformat()
    total = "EquityAndLiabilities" if taxonomy == "ifrs-full" else "LiabilitiesAndStockholdersEquity"
    if not matching_balances(facts["facts"][taxonomy], acc, form, filed, unit, total,
                             (prior, end), (str(year), "FY")):
        return None, None
    return start, (f"Balances en {unit} conciliados al {prior} y {end} en {acc}. "
                   f"Inicio {start} confirmado por {', '.join(sorted(concepts))}.")


def annual_reports(facts, filings, cutoff, taxonomy, tags, *, accepted_at=None):
    reports = {a: (form, end, filed) for a, form, end, filed in filings
               if form in IFRS_FORMS and end <= filed <= cutoff}
    by_close = defaultdict(list)
    for acc, (form, end, filed) in reports.items():
        by_close[end].append(acc)
    focus, items = defaultdict(set), defaultdict(list)
    for tag, concept in facts.get("facts", {}).get(taxonomy, {}).items():
        for unit, entries in concept.get("units", {}).items():
            for fact in entries:
                acc = fact.get("accn")
                if (acc not in reports or fact.get("fp") != "FY" or fact.get("segment")
                        or fact.get("scenario") or fact.get("val") is None
                        or (fact.get("form"), fact.get("end"), fact.get("filed")) != reports[acc]):
                    continue
                year = str(fact.get("fy"))
                if not re.fullmatch(r"[0-9]{4}", year):
                    continue
                focus[acc].add(int(year))
                if tag in tags and re.fullmatch("[A-Z]{3}", unit):
                    items[acc].append((tag, unit, fact.get("start"), fact["val"]))

    # An earlier annual filing may have a valid close in Submissions but predate tagged IFRS.
    originals = sorted(end for end, group in by_close.items()
                       if any(not reports[a][0].endswith("/A") for a in group))
    calendar = defaultdict(list)
    for end, group in by_close.items():
        keys = set().union(*(focus[a] for a in group))
        if not keys:
            continue
        base = [a for a in group if not reports[a][0].endswith("/A")]
        amendments = [a for a in group if reports[a][0].endswith("/A") and focus[a]]
        acc, proof = latest_submission([(a, reports[a][0], reports[a][2]) for a in base + amendments],
                                       accepted_at)
        if not acc or len(keys) != 1:
            for year in keys:
                calendar[year].append(None)
            continue
        form, _, filed = reports[acc]
        previous = max((d for d in originals if d < end), default=None)
        year, = keys
        start, evidence = None, None
        if previous:
            prior = date.fromisoformat(previous)
            if (date.fromisoformat(end) - prior).days in allowed_lengths("FY"):
                start = (prior + timedelta(days=1)).isoformat()
        else:
            start, evidence = first_annual(facts, taxonomy, items[acc], tags, acc, form, filed, end, year)
        observations = defaultdict(lambda: defaultdict(set))
        for tag, unit, since, value in items[acc]:
            duration = tags[tag][1] == "duration"
            if (duration and start and since == start) or (not duration and since is None):
                observations[tag][unit].add(Decimal(str(value)))
        calendar[year].append((acc, form, filed, end, start, observations, proof or evidence))
    return calendar


def extract_ifrs(cik, facts, filings, years, as_of, *, accepted_at=None):
    if not facts.get("cik") or int(facts["cik"]) != int(cik):
        return []
    calendar = annual_reports(facts, filings, as_of, "ifrs-full", IFRS_INPUTS, accepted_at=accepted_at)
    rows = []
    for year in years:
        candidates = calendar.get(year, [])
        report = candidates[0] if len(candidates) == 1 else None
        status = "filing_ambiguo" if candidates else "sin_anual_ifrs"
        if report:
            acc, form, filed, end, start, observations, evidence = report
            currency = currency_for({t: v for t, v in observations.items() if t in IFRS_ACCOUNTS})
        for tag, (_, kind) in IFRS_ACCOUNTS.items():
            row = empty_row(cik, year, tag, as_of, status)
            row["taxonomy"] = "ifrs-full"
            rows.append(row)
            if not report:
                continue
            units = observations.get(tag, {})
            values = units.get(currency, set())
            row.update(accession=acc, form=form, filed=filed, end=end, reported_fp="FY",
                       reported_fy=str(year), period_evidence=evidence if kind == "duration" or form.endswith("/A") else None,
                       start=start if kind == "duration" else None, filing_url=filing_url(cik, acc),
                       reported_units=", ".join(sorted(units)) or None)
            if kind == "duration" and not start:
                row["status"] = "inicio_anual_no_verificado"
            elif not units:
                row["status"] = "sin_concepto_ifrs"
            elif not values:
                row["status"] = "moneda_ifrs_incompatible"
            elif len(values) != 1:
                row["status"] = "valor_ambiguo"
            else:
                row.update(status="observado_ifrs", unit=currency, tag=tag,
                           value=format(next(iter(values)), "f"))
            if tag == "Liabilities" and currency:
                amounts = {}
                for role, name in (("current", "CurrentLiabilities"), ("noncurrent", "NoncurrentLiabilities"),
                                   ("assets", "Assets"), ("total", "EquityAndLiabilities"), ("equity", "Equity")):
                    candidates_for_unit = observations.get(name, {}).get(currency, set())
                    if len(candidates_for_unit) == 1:
                        pair = (name, next(iter(candidates_for_unit)))
                        amounts[role] = [pair] if role == "noncurrent" else pair
                liability_total(row, amounts, "ifrs-full", currency)
    return rows


US_TAGS = {tag: CONCEPTS[keys[0]] for tag, keys in TAG_ACCOUNTS.items()}
US_TAGS.update({tag: ("", "instant", (tag,)) for tag in SOURCE_TAGS})


def include_foreign_us_annual(cik, facts, filings, as_of, rows, statement_index=None, *, accepted_at=None):
    """Use 20-F/40-F US GAAP facts in USD only for a missing entire annual report."""
    if not facts.get("facts", {}).get("us-gaap"):
        return
    targets = defaultdict(list)
    for row in rows:
        if row["period"] == "FY" and row["status"] == "sin_10k_identificado":
            targets[row["fiscal_year"]].append(row)
    if not targets:
        return
    calendar = annual_reports(facts, filings, as_of, "us-gaap", US_TAGS, accepted_at=accepted_at)
    domestic_closes = {end for _, form, end, filed in filings if form.startswith("10-K") and filed <= as_of}
    for year, annual in targets.items():
        candidates = calendar.get(year, [])
        if not candidates:
            continue
        if len(candidates) != 1 or candidates[0] is None:
            for row in annual:
                row["status"] = "filing_ambiguo"
            continue
        acc, form, filed, end, start, observations, evidence = candidates[0]
        if end in domestic_closes:
            continue
        report = Report(acc, form, end, filed, defaultdict(list))
        for tag, units in observations.items():
            since = start if US_TAGS[tag][1] == "duration" else None
            if statement_index and tag in SOURCE_TAGS and "USD" in units:
                report.face_values[tag].update(units["USD"])
            for key in TAG_ACCOUNTS.get(tag, ()):
                for unit, values in units.items():
                    report.entries[key].extend((tag, unit, since, value) for value in values)
        if statement_index:
            attach_headlines(report, {"FY": start}, statement_index, cik, {(year, "FY")})
        for row in annual:
            key = row["account"]
            duration = ACCOUNTS[key][1] == "duration"
            row.update(accession=acc, form=form, filed=filed, end=end, reported_fp="FY",
                       reported_fy=str(year), period_evidence=evidence if duration or form.endswith("/A") else None,
                       start=start if duration else None, filing_url=filing_url(cik, acc))
            if duration and not start:
                row["status"] = "inicio_anual_no_verificado"
            else:
                row.update(select_value(report, key, row["start"]))
                if key == "liabilities":
                    us_liabilities(row, report)
                elif key == "cash":
                    verify_cash(row, report)
                elif key == "assets":
                    verify_assets(row, report)
