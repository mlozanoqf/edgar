"""Choose only an explicitly reported, comparable currency inside a single 20-F or 40-F."""
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from fractions import Fraction
import re

from period_evidence import allowed_lengths

MARKER = "Moneda comparativa IFRS"


@dataclass(frozen=True)
class CurrencyProof:
    unit: str
    start: str
    opening: str
    earlier: str
    inputs: tuple

    @property
    def by_components(self):
        return any(key == "Liabilities" for key, *_ in self.inputs)

    @property
    def note(self):
        components = " Activos iguales a pasivos más patrimonio en ambos cierres." if self.by_components else ""
        return (f"{MARKER} {self.unit}. Dos balances cuadrados y resultados anuales del mismo informe. "
                f"Comparativo de {self.earlier} a {self.opening}. Sin conversión.{components}")


def comparative_currency(facts, acc, form, filed, close, year):
    """Require two complete fiscal years, consecutive and in the very same filing.

    An issuer can also present a translated column for the current year.
    Only the currency actually used for BOTH the comparative balance and
    comparative profit is eligible. Never infer it from domicile, amounts,
    the currency in another filing, or the number of matching accounts.
    """
    concepts = facts["facts"].get("ifrs-full", {})
    if len(concepts.get("Assets", {}).get("units", {})) < 2:
        return None
    positions = defaultdict(lambda: defaultdict(set))
    starts = defaultdict(set)
    # If either side of the reported identity is ambiguous, do not
    # override it with a second test. Only use components when the total
    # is absent from this filing.
    components = not any(item.get("accn") == acc for items in
                         concepts.get("EquityAndLiabilities", {}).get("units", {}).values() for item in items)
    identity = ("Liabilities", "Equity") if components else ("EquityAndLiabilities",)
    for tag in ("Assets", *identity, "ProfitLoss", "Revenue"):
        duration = tag in ("ProfitLoss", "Revenue")
        for unit, items in concepts.get(tag, {}).get("units", {}).items():
            if not re.fullmatch("[A-Z]{3}", unit):
                continue
            for item in items:
                if (item.get("accn") != acc or item.get("form") != form or item.get("filed") != filed
                        or item.get("val") is None or item.get("segment") or item.get("scenario")):
                    continue
                b, e = item.get("start"), item.get("end")
                if not e or e > close or duration != bool(b):
                    continue
                if duration:
                    if (date.fromisoformat(e) - date.fromisoformat(b)).days + 1 not in allowed_lengths("FY"):
                        continue
                    if tag == "ProfitLoss":
                        starts[e].add(b)
                if (str(item.get("fy")), item.get("fp")) != (str(year), "FY"):
                    return None
                positions[tag, b, e][unit].add(Decimal(str(item["val"])))
    if len(starts[close]) != 1:
        return None
    start, = starts[close]
    opening = (date.fromisoformat(start) - timedelta(days=1)).isoformat()
    if len(starts[opening]) != 1:
        return None
    earlier, = starts[opening]
    currencies = positions["Assets", None, close].keys() & positions["ProfitLoss", start, close].keys()
    if revenue := positions["Revenue", start, close]:
        currencies &= revenue.keys()
    if len(currencies) < 2:
        return None
    before = set(positions["Assets", None, opening])
    if len(before) != 1 or not before <= currencies:
        return None
    unit, = before
    evidence = []
    for b, e in ((earlier, opening), (start, close)):
        checks = [(key, None) for key in ("Assets", *identity)] + [("ProfitLoss", b)]
        for tag, since in checks:
            values = positions[tag, since, e]
            # An equity roll-forward may also carry a translated opening.
            # Currency must be unique for assets, liabilities and net income
            # and the same identity must close in both years.
            if ((e == opening and tag != "Equity" and values.keys() != before)
                    or len(values.get(unit, ())) != 1):
                return None
            amount, = values[unit]
            if not amount.is_finite():
                return None
            evidence.append((tag, since, e, amount))
        assets = evidence[-len(checks)][3]
        if components:
            liabilities, equity = evidence[-3][3], evidence[-2][3]
            if liabilities < 0 or assets <= 0 or Fraction(assets) != Fraction(liabilities) + Fraction(equity):
                return None
        elif assets <= 0 or assets != evidence[-2][3]:
            return None
    return CurrencyProof(unit, start, opening, earlier, tuple(evidence))
