"""Foreign annual filings. Identify IFRS and US GAAP facts by taxonomy independently of form."""
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
import re

from annual_data import (ACCOUNTS, CONCEPTS, TAG_ACCOUNTS, Report, allowed_lengths, empty_row,
                         filing_url, liability_total, select_value, us_liabilities, verify_assets, verify_cash)
from statement_evidence import attach_headlines
from balance_evidence import SOURCE_TAGS
from period_evidence import latest_submission, matching_balances
from ifrs_currency import comparative_currency
import foreign_sequence

IFRS_FORMS = {"20-F", "20-F/A", "40-F", "40-F/A"}
# Standard consolidated IFRS concepts only. Equity and profit include non-controlling interests.
IFRS_CORE = {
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

IFRS_ACCOUNTS = {**IFRS_CORE,
    "EquityAttributableToOwnersOfParent": ("Capital de la controladora", "instant"),
    "RetainedEarnings": ("Utilidades retenidas", "instant"),
    "NoncurrentLiabilities": ("Pasivos no circulantes", "instant"),
    "PropertyPlantAndEquipment": ("Propiedades, planta y equipo", "instant"),
    "InvestmentProperty": ("Propiedades de inversión", "instant"),
    "Inventories": ("Inventarios", "instant"),
    "TradeAndOtherCurrentReceivables": ("Deudores comerciales y otras cuentas por cobrar a corto plazo", "instant"),
    "Goodwill": ("Crédito mercantil", "instant"),
    "RevenueFromContractsWithCustomers": ("Ingresos de contratos con clientes", "duration"),
    "InsuranceRevenue": ("Ingresos de seguros", "duration"),
    "InterestRevenueCalculatedUsingEffectiveInterestMethod": ("Intereses según la tasa efectiva", "duration"),
    "CostOfSales": ("Costo de ventas", "duration"),
    "GrossProfit": ("Utilidad bruta", "duration"),
    "FinanceCosts": ("Costos financieros", "duration"),
    "ProfitLossBeforeTax": ("Resultado antes de impuestos", "duration"),
    "ProfitLossAttributableToOwnersOfParent": ("Utilidad neta de la controladora", "duration"),
}

IFRS_INPUTS = {**IFRS_ACCOUNTS, "EquityAndLiabilities": ("", "instant")}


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
    proof = None
    units = {unit for tag, unit, start, _ in entries if tag == "Assets" and start is None}
    if len(units) == 1:
        unit, = units
    elif taxonomy == "ifrs-full" and (proof := comparative_currency(facts, acc, form, filed, end, year)):
        unit = proof.unit
    else:
        return None, None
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
        if not proof or proof.opening != prior or proof.start != start or not proof.by_components:
            return None, None
    return start, (f"Balances en {unit} conciliados al {prior} y {end} en {acc}. "
                   f"Inicio {start} confirmado por {', '.join(sorted(concepts))}.")


IFRS_EXHIBIT = "Anexo IFRS de la enmienda"


@dataclass(frozen=True)
class Exhibit:
    raw_form: str
    year: int
    start: str
    opening: str
    unit: str
    evidence: str
    checks: tuple


def annual_exhibits(facts, reports, accepted_at):
    """Some first XBRL exhibits omit /A in Company Facts. Never replace an original.

    Limit the exception to one original with no facts, one later amendment,
    one label across all taxonomies and two balanced statements. All input
    facts remain on the amendment accession. No date or value is carried
    from the earlier submission.
    """
    reports = {a: r for a, r in reports.items() if r[0] in IFRS_FORMS}
    groups = defaultdict(list)
    for a, (form, end, filed) in reports.items():
        groups[end].append((a, form, filed))
    pairs = {}
    for end, group in groups.items():
        if len(group) != 2 or not any(form.endswith("/A") for _, form, _ in group):
            continue
        acc, receipt = latest_submission(group, accepted_at)
        if acc:
            pairs[acc] = next(a for a, _, _ in group if a != acc), receipt
    if not pairs:
        return {}

    labels = defaultdict(set)
    entries = defaultdict(list)
    occupied = defaultdict(set)
    for taxonomy, concepts in facts.get("facts", {}).items():
        for tag, concept in concepts.items():
            for unit, items in concept.get("units", {}).items():
                for item in items:
                    acc = item.get("accn")
                    if acc not in reports or item.get("val") is None:
                        continue
                    year = str(item.get("fy"))
                    labels[acc].add((item.get("form"), item.get("filed"), year, item.get("fp")))
                    if (taxonomy != "ifrs-full" or item.get("segment") or item.get("scenario")
                            or item.get("end") != reports[acc][1]):
                        continue
                    occupied[year].add(acc)
                    if acc in pairs and tag in IFRS_INPUTS and re.fullmatch("[A-Z]{3}", unit):
                        entries[acc].append((tag, unit, item.get("start"), item["val"]))

    result = {}
    for acc, (other, receipt) in pairs.items():
        form, end, filed = reports[acc]
        raw = form[:-2]
        if labels[other] or len(labels[acc]) != 1 or not entries[acc]:
            continue
        label, = labels[acc]
        year = label[2]
        if (label != (raw, filed, year, "FY") or occupied[year] != {acc}
                or not re.fullmatch("[0-9]{4}", year) or abs(int(year) - int(end[:4])) > 1):
            continue
        units = {unit for tag, unit, start, _ in entries[acc] if tag == "Assets" and not start}
        if len(units) != 1:
            continue
        unit, = units
        start, note = first_annual(facts, "ifrs-full", entries[acc], IFRS_INPUTS, acc, raw, filed, end, year)
        if not start:
            continue
        opening = (date.fromisoformat(start) - timedelta(days=1)).isoformat()
        prior = max((day for day, group in groups.items()
                     if day < end and any(not f.endswith("/A") for _, f, _ in group)), default=None)
        if prior and prior != opening:
            continue
        totals = matching_balances(facts["facts"]["ifrs-full"], acc, raw, filed, unit,
                                   "EquityAndLiabilities", (opening, end), (year, "FY"))
        income = defaultdict(set)
        for tag, currency, since, number in entries[acc]:
            if (since == start and currency == unit and IFRS_INPUTS[tag][1] == "duration"):
                income[tag].add(Decimal(str(number)))
        if (not totals or min(totals.values()) <= 0 or len(income) < 2 or "ProfitLoss" not in income
                or any(len(v) != 1 for v in income.values())):
            continue
        checks = [(tag, None, day, amount) for day, amount in totals.items()
                  for tag in ("Assets", "EquityAndLiabilities")]
        checks.extend((tag, start, end, next(iter(values))) for tag, values in income.items())
        evidence = (f"{IFRS_EXHIBIT} {acc}. Submissions indica {form} y Company Facts indica {raw}. "
                    f"Original {other} sin hechos en Company Facts. {note}")
        result[acc] = Exhibit(raw, int(year), start, opening, unit, " ".join(filter(None, (evidence, receipt))),
                              tuple(checks))
    return result


def preserve_verified_years(calendar, tags):
    """A subsequent transition or repeated FY focus cannot erase a complete annual.

    Require an unambiguous prior FY and contiguous annual statements with
    duration facts. Do not relabel the subsequent statement by guessing its FY
    from the date. The conflict and both filings travel with the selected row.
    """
    def complete(item):
        if not item or not item[4] or "Assets" not in item[5]:
            return False
        amounts = item[5]
        return any(len(values) == 1 and any(
            tags[tag][1] == "duration" and len(units.get(unit, ())) == 1
            for tag, units in amounts.items()) for unit, values in amounts["Assets"].items())

    resolved = {}
    repeats = {}
    for year, candidates in calendar.items():
        prior = calendar.get(year - 1, [])
        if (len(candidates) != 2 or not all(candidates) or len(prior) != 1
                or not complete(prior[0])):
            continue
        first, other = sorted(candidates, key=lambda r: r[3])
        acc, form, filed, end, start, amounts, proof = first
        if (not complete(first) or end >= other[3] or filed >= other[2]
                or prior[0][2] >= filed or other[1].endswith("/A")
                or {r[1].removesuffix("/A") for r in (*prior, first, other)} != {other[1]}
                or date.fromisoformat(start) != date.fromisoformat(prior[0][3]) + timedelta(days=1)):
            continue
        note = (f"Cierre anual {end} en {acc} tras {prior[0][3]} en {prior[0][0]}. "
                f"{other[0]} repite FY {year} con cierre {other[3]}. No se reasignó ese informe.")
        resolved[year] = [(acc, form, filed, end, start, amounts, " ".join(filter(None, [proof, note])))]
        repeats[year + 1] = other
    calendar.update(resolved)
    return repeats


def confirm_sequences(calendar, repeats, facts, filings, cutoff, taxonomy):
    """Fill only an empty annual slot between already located, unambiguous filings."""
    confirmed = {}
    reports = {a: (form, end, filed) for a, form, end, filed in filings if end <= filed <= cutoff}
    for year, other in repeats.items():
        following = calendar.get(year + 1, ())
        if year in calendar or len(following) != 1 or not following[0]:
            continue
        first, = calendar[year - 1]
        proof = foreign_sequence.prove(facts, reports, taxonomy, other[0], year)
        if (not proof or proof.filings != (first[0], other[0], following[0][0])
                or other[4] != proof.start or not following[0][4]):
            continue
        if taxonomy == "ifrs-full":
            core = {k: v for k, v in other[5].items() if k in IFRS_CORE}
            if currency_for(core) != proof.unit:
                continue
        confirmed[year] = proof
    for year, proof in confirmed.items():
        previous, = calendar[year - 1]
        calendar[year - 1] = [(*previous[:6], previous[6].removesuffix(" No se reasignó ese informe."))]
        calendar[year] = [(*repeats[year][:6], proof.note)]
    return confirmed


def annual_reports(facts, filings, cutoff, taxonomy, tags, *, accepted_at=None, sequences=None):
    filings = list(filings)
    reports = {a: (form, end, filed) for a, form, end, filed in filings
               if form in IFRS_FORMS and end <= filed <= cutoff}
    by_close = defaultdict(list)
    for acc, (form, end, filed) in reports.items():
        by_close[end].append(acc)
    exhibits = annual_exhibits(facts, reports, accepted_at) if taxonomy == "ifrs-full" else {}
    focus, items = defaultdict(set), defaultdict(list)
    for tag, concept in facts.get("facts", {}).get(taxonomy, {}).items():
        for unit, entries in concept.get("units", {}).items():
            for fact in entries:
                acc = fact.get("accn")
                if (acc not in reports or fact.get("fp") != "FY" or fact.get("segment")
                        or fact.get("scenario") or fact.get("val") is None
                        or (fact.get("end"), fact.get("filed")) != reports[acc][1:]
                        or fact.get("form") != (exhibits[acc].raw_form if acc in exhibits else reports[acc][0])):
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
        if acc in exhibits:
            start, proof = exhibits[acc].start, exhibits[acc].evidence
        elif previous:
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
    repeats = preserve_verified_years(calendar, tags)
    if sequences is not None and repeats:
        sequences.update(confirm_sequences(calendar, repeats, facts, filings, cutoff, taxonomy))
    return calendar


def annual_evidence(evidence, form, kind):
    if (kind == "duration" or form.endswith("/A") or "repite FY" in (evidence or "")
            or (evidence or "").startswith(foreign_sequence.MARKER)):
        return evidence
    return None


def extract_ifrs(cik, facts, filings, years, as_of, *, accepted_at=None):
    if not facts.get("cik") or int(facts["cik"]) != int(cik):
        return []
    sequences = {}
    calendar = annual_reports(facts, filings, as_of, "ifrs-full", IFRS_INPUTS, accepted_at=accepted_at,
                              sequences=sequences)
    rows = []
    for year in years:
        candidates = calendar.get(year, [])
        report = candidates[0] if len(candidates) == 1 else None
        status = "filing_ambiguo" if candidates else "sin_anual_ifrs"
        if report:
            acc, form, filed, end, start, observations, evidence = report
            core = {t: v for t, v in observations.items() if t in IFRS_CORE}
            currency = currency_for(core or {t: v for t, v in observations.items() if t in IFRS_ACCOUNTS})
            comparative = None
            if currency is None and start:
                proof = comparative_currency(facts, acc, form, filed, end, year)
                if proof and proof.start == start:
                    currency, comparative = proof.unit, proof.note
        for tag, (_, kind) in IFRS_ACCOUNTS.items():
            row = empty_row(cik, year, tag, as_of, status)
            row["taxonomy"] = "ifrs-full"
            rows.append(row)
            if not report:
                continue
            units = observations.get(tag, {})
            values = units.get(currency, set())
            row.update(accession=acc, form=form, filed=filed, end=end, reported_fp="FY",
                       reported_fy=str(sequences[year].declared if year in sequences else year),
                       period_evidence=annual_evidence(evidence, form, kind),
                       start=start if kind == "duration" else None, filing_url=filing_url(cik, acc),
                       reported_units=", ".join(sorted(units)) or None)
            if comparative:
                row["period_evidence"] = " ".join(filter(None, (row["period_evidence"], comparative)))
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
    sequences = {}
    calendar = annual_reports(facts, filings, as_of, "us-gaap", US_TAGS, accepted_at=accepted_at,
                              sequences=sequences)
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
            declared = sequences[year].declared if year in sequences else year
            attach_headlines(report, {"FY": start}, statement_index, cik, {(declared, "FY")}, facts=facts)
        for row in annual:
            key = row["account"]
            duration = ACCOUNTS[key][1] == "duration"
            row.update(accession=acc, form=form, filed=filed, end=end, reported_fp="FY",
                       reported_fy=str(sequences[year].declared if year in sequences else year),
                       period_evidence=annual_evidence(evidence, form, ACCOUNTS[key][1]),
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
