"""Select the exact intersection of error-free SEC series for a requested fiscal window."""
from dataclasses import dataclass
from datetime import date, timedelta

from annual_data import ACCOUNTS, QUARTERS
from period_evidence import possible_length


def fiscal_grid(first_year, last_year, quarterly):
    periods = QUARTERS if quarterly else ("FY",)
    return tuple((year, period) for year in range(first_year, last_year + 1) for period in periods)


def label(slot):
    year, period = slot
    return str(year) if period == "FY" else f"{year} T{period[1]}"


@dataclass(frozen=True)
class Selection:
    version: str
    accounts: tuple
    periods: tuple
    # In requested period order. Each entry is the exact filing, start and close.
    sources: dict

    @property
    def quarterly(self):
        return self.periods[0][1] != "FY"

    @property
    def rows(self):
        return len(self.sources) * len(self.periods)


def check_request(info, accounts, periods):
    if not accounts or len(accounts) != len(set(accounts)) or not set(accounts) <= ACCOUNTS.keys():
        raise ValueError("Selecciona cuentas válidas sin repetirlas.")
    if not periods:
        raise ValueError("Selecciona un intervalo fiscal válido.")
    grid = fiscal_grid(info["first_year"], info["last_year"], periods[0][1] != "FY")
    if periods[0] not in grid:
        raise ValueError("Periodo fuera de la carga.")
    start = grid.index(periods[0])
    if tuple(periods) != grid[start:start + len(periods)]:
        raise ValueError("El intervalo debe ser continuo y de una sola frecuencia.")


def continuous(rows, pending, has_flows):
    """Require uninterrupted fiscal coverage. Stocks have no duration of their own."""
    previous = control = None
    filings = set()
    for _, _, period, accession, start, end, event in rows:
        if not accession or not end or accession in filings:
            return False
        filings.add(accession)
        close = date.fromisoformat(end)
        if start:
            begin = date.fromisoformat(start)
            if begin >= close or (previous and previous + timedelta(days=1) != begin):
                return False
        elif has_flows:
            return False
        elif previous:
            # No income context. Require consecutive reported closes even for a stock-only request.
            # This is a veto, never a way to infer a start or create a fact.
            if not possible_length(period, (close - previous).days):
                return False
        if previous and (previous >= close or event != control):
            return False
        if event and start and start < event <= end:
            return False
        left = start or (previous.isoformat() if previous else end)
        if any(left <= day <= end for day in pending):
            return False
        previous, control = close, event
    return True


def select_panel(index, info, accounts, periods):
    """Select a balanced panel for one continuous fiscal interval."""
    from panel_eligibility import eligible_sources
    accounts, periods = tuple(accounts), tuple(periods)
    return Selection(info["version"], accounts, periods, eligible_sources(index, info, accounts, periods))
