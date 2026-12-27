"""Corroborate one repeated fiscal label across three original annual reports.

Submissions supplies the filing history. Two successive pairs must each have
the same dates, currency, balance identity and annual income figures in
Company Facts. The report in the middle remains the sole source of its values.
"""
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
import re

from period_evidence import allowed_lengths

MARKER = "Ejercicio anual confirmado por dos comparativos"
WARNING = "Ejercicio distinto del declarado. Confirmado por los informes anterior y posterior."
FORMS = {"20-F", "40-F"}
RESULTS = {
    "ifrs-full": {"Revenue", "ProfitLoss", "ProfitLossFromOperatingActivities",
                  "ProfitLossBeforeTax", "RevenueFromContractsWithCustomers"},
    "us-gaap": {"Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
                "NetIncomeLoss", "ProfitLoss", "OperatingIncomeLoss"},
}
OTHER = {
    "ifrs-full": {"GrossProfit", "FinanceCosts", "CostOfSales", "IncomeTaxExpenseContinuingOperations",
                  "ProfitLossAttributableToOwnersOfParent", "InsuranceRevenue"},
    "us-gaap": {"GrossProfit", "IncomeTaxExpenseBenefit", "OperatingExpenses", "CostOfRevenue",
                "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"},
}


@dataclass(frozen=True)
class Sequence:
    declared: int
    start: str
    end: str
    unit: str
    filings: tuple
    checks: tuple

    @property
    def note(self):
        first, disputed, last = self.filings
        return (f"{MARKER} en {self.unit}. {disputed} declaró FY {self.declared}. "
                f"Se asignó FY {self.declared + 1} del {self.start} al {self.end}. "
                f"Balance y resultados coincidentes entre {first} y {disputed}, y entre {disputed} y {last}.")


def prove(facts, reports, tax, accession, year):
    """Read raw reports through the cutoff, without using the extraction calendar."""
    if accession not in reports or tax not in RESULTS:
        return None
    form, close, _ = reports[accession]
    if form not in FORMS:
        return None
    by_close = defaultdict(list)
    for acc, (kind, end, filed) in reports.items():
        if kind.removesuffix("/A") in FORMS | {"10-K", "10-KT"}:
            by_close[end].append(acc)
    closes = sorted(by_close)
    pos = closes.index(close)
    if pos < 2 or pos + 1 == len(closes):
        return None
    window = closes[pos - 2:pos + 2]
    if not any(reports[a][0] == form for a in by_close[window[0]]) or any(
            len(by_close[d]) != 1 or reports[by_close[d][0]][0] != form for d in window[1:]):
        return None
    ids = tuple(by_close[d][0] for d in window[1:])
    days = [reports[a][2] for a in ids]
    if not days[0] < days[1] < days[2]:
        return None
    starts = {}
    for before, end in zip(window, window[1:]):
        prior = date.fromisoformat(before)
        if (date.fromisoformat(end) - prior).days not in allowed_lengths("FY"):
            return None
        starts[end] = (prior + timedelta(days=1)).isoformat()
    focus = {ids[0]: year - 1, ids[1]: year - 1, ids[2]: year + 1}
    total = "EquityAndLiabilities" if tax == "ifrs-full" else "LiabilitiesAndStockholdersEquity"
    balance = {"Assets", total}
    flows = RESULTS[tax] | OTHER[tax]
    currencies = defaultdict(set)
    values = defaultdict(lambda: defaultdict(set))
    declared = {str(n) for n in range(year - 1, year + 2)}
    controls = balance | flows
    for tag, concept in facts.get("facts", {}).get(tax, {}).items():
        for unit, entries in concept.get("units", {}).items():
            for item in entries:
                a = item.get("accn")
                if (a not in reports or item.get("segment") or item.get("scenario")
                        or item.get("val") is None):
                    continue
                kind, end, filed = reports[a]
                stop = item.get("end")
                if a not in focus:
                    if item.get("fp") == "FY" and stop == end and str(item.get("fy")) in declared:
                        return None
                    continue
                if (item.get("filed") != filed or item.get("form") != form or item.get("fp") != "FY"
                        or str(item.get("fy")) != str(focus[a])):
                    return None
                if stop not in starts or tag not in controls:
                    continue
                start = None if tag in balance else starts[stop]
                if item.get("start") != start:
                    continue
                if tag in balance:
                    currencies[a, stop].add(unit)
                values[a, stop, unit][tag].add(Decimal(str(item["val"])))

    # Never use a translated or supplementary column to complete a pair.
    units = currencies[accession, close]
    if len(units) != 1:
        return None
    unit, = units
    if not re.fullmatch("[A-Z]{3}", unit) or (tax == "us-gaap" and unit != "USD"):
        return None
    checks = []
    for i, end in enumerate(window[1:]):
        group = ids[i:i + 2]
        pool = {}
        for a in group:
            if currencies[a, end] != units:
                return None
            fields = values[a, end, unit]
            if not balance <= fields.keys() or any(len(row) != 1 for row in fields.values()):
                return None
            amounts = {k: next(iter(v)) for k, v in fields.items()}
            if (not all(v.is_finite() for v in amounts.values()) or amounts["Assets"] <= 0
                    or amounts["Assets"] != amounts[total]):
                return None
            pool[a] = amounts
        shared = set.intersection(*(set(row) for row in pool.values()))
        if (len(shared & flows) < 2 or not any(pool[group[0]][k] for k in shared & RESULTS[tax])
                or any(len({r[k] for r in pool.values()}) != 1 for k in shared)):
            return None
        for a in group:
            for k in sorted(shared):
                checks.append((a, k, None if k in balance else starts[end], end, pool[a][k]))
    return Sequence(year - 1, starts[close], close, unit, ids, tuple(checks))
