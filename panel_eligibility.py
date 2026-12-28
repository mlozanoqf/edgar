"""One pass over the account flags for a common window or one window per issuer."""
from itertools import groupby

from annual_data import ACCOUNTS
from annual_sources import snapshot_database
from panel_index import check_index
from panel_selection import check_request, continuous


def eligible_sources(index, info, accounts, periods, windows=None):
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
            if windows is not None:
                if cik not in windows:
                    continue
                left, right = windows[cik]
                required = periods[left:right + 1]
            else:
                required = periods
            if len(rows) != len(required):
                continue
            if tuple(row[1:3] for row in rows) != required:
                raise ValueError("Cierres repetidos o no identificados en el índice.")
            pending = [d for form, d in info["unassigned_xbrl"].get(cik, ()) if quarterly or form == "10-K"]
            if continuous(rows, pending, has_flows):
                sources[cik] = tuple((r[3], r[4] if has_flows else None, r[5]) for r in rows)
    return sources
