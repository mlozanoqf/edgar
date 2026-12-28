"""Select the exact intersection of error-free SEC series for a requested fiscal window."""
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import groupby

from annual_data import ACCOUNTS, QUARTERS
from annual_sources import snapshot_database
from panel_index import check_index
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
    """Evaluate once across all issuers. An optional SIC filter can reuse the same result."""
    accounts, periods = tuple(accounts), tuple(periods)
    check_request(info, accounts, periods)
    check_index(index, info)
    quarterly = periods[0][1] != "FY"
    has_flows = any(ACCOUNTS[a][1] == "duration" for a in accounts)
    # Account identifiers are whitelisted above. No ticker or other user text enters the SQL.
    condition = " AND ".join(f'"{a}"' for a in accounts)
    sql = f"""
        SELECT cik, fiscal_year, period, accession, "start", "end", control_report_date
        FROM read_parquet(?)
        WHERE {condition} AND fiscal_year BETWEEN ? AND ? AND (period <> 'FY') = ?
          AND (fiscal_year > ? OR period >= ?) AND (fiscal_year < ? OR period <= ?)
        ORDER BY cik, fiscal_year, period
    """
    sources = {}
    with snapshot_database("96MB", threads=1) as db:
        cursor = db.execute(sql, [str(index), periods[0][0], periods[-1][0], quarterly, *periods[0], *periods[-1]])

        def read():
            while batch := cursor.fetchmany(8192):
                yield from batch

        for cik, group in groupby(read(), key=lambda row: row[0]):
            rows = list(group)
            if len(rows) != len(periods):
                continue
            if tuple(row[1:3] for row in rows) != periods:
                raise ValueError("Cierres repetidos o no identificados en el índice.")
            pending = [d for form, d in info["unassigned_xbrl"].get(cik, ()) if quarterly or form == "10-K"]
            if continuous(rows, pending, has_flows):
                sources[cik] = tuple((r[3], r[4] if has_flows else None, r[5]) for r in rows)
    return Selection(info["version"], accounts, periods, sources)
