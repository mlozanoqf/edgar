"""Annual IFRS observations, kept separate from the US GAAP panel."""
from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal
import re

from annual_data import allowed_lengths, empty_row, filing_url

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


def currency_for(observations):
    """Require one shared unit for the reported anchors, never prefer USD by default."""
    anchors = [set(observations[tag]) for tag in ("Assets", "Revenue") if observations.get(tag)]
    units = anchors or [set(units) for units in observations.values() if units]
    common = set.intersection(*units) if units else set()
    return next(iter(common)) if len(common) == 1 else None


def annual_reports(facts, filings, cutoff):
    reports = {a: (form, end, filed) for a, form, end, filed in filings
               if form in IFRS_FORMS and end <= filed <= cutoff}
    by_close = defaultdict(list)
    for acc, (form, end, filed) in reports.items():
        by_close[end].append(acc)
    focus, items = defaultdict(set), defaultdict(list)
    for tag, concept in facts.get("facts", {}).get("ifrs-full", {}).items():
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
                if tag in IFRS_ACCOUNTS and re.fullmatch("[A-Z]{3}", unit):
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
        if (len(base) != 1 or len(keys) != 1
                or any(reports[a][0] != reports[base[0]][0] + "/A"
                       or reports[a][2] <= reports[base[0]][2] for a in amendments)
                or len({reports[a][2] for a in amendments}) != len(amendments)):
            for year in keys:
                calendar[year].append(None)
            continue
        acc = max(amendments, key=lambda a: reports[a][2]) if amendments else base[0]
        form, _, filed = reports[acc]
        previous = max((d for d in originals if d < end), default=None)
        start = None
        if previous:
            prior = date.fromisoformat(previous)
            if (date.fromisoformat(end) - prior).days in allowed_lengths("FY"):
                start = (prior + timedelta(days=1)).isoformat()
        observations = defaultdict(lambda: defaultdict(set))
        for tag, unit, since, value in items[acc]:
            duration = IFRS_ACCOUNTS[tag][1] == "duration"
            if (duration and start and since == start) or (not duration and since is None):
                observations[tag][unit].add(Decimal(str(value)))
        calendar[next(iter(keys))].append((acc, form, filed, end, start, observations))
    return calendar


def extract_ifrs(cik, facts, filings, years, as_of):
    if not facts.get("cik") or int(facts["cik"]) != int(cik):
        return []
    calendar = annual_reports(facts, filings, as_of)
    rows = []
    for year in years:
        candidates = calendar.get(year, [])
        report = candidates[0] if len(candidates) == 1 else None
        status = "filing_ambiguo" if candidates else "sin_anual_ifrs"
        if report:
            acc, form, filed, end, start, observations = report
            currency = currency_for(observations)
        for tag, (_, kind) in IFRS_ACCOUNTS.items():
            row = empty_row(cik, year, tag, as_of, status)
            row["taxonomy"] = "ifrs-full"
            rows.append(row)
            if not report:
                continue
            units = observations.get(tag, {})
            values = units.get(currency, set())
            row.update(accession=acc, form=form, filed=filed, end=end, reported_fp="FY",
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
    return rows
