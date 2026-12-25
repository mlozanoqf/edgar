"""Secondary evidence from the SEC Financial Statement Data Sets.

The index identifies the presentation of revenues and liabilities. It never supplies
a missing monetary value, a fiscal boundary, a currency, or an issuer.
"""
from calendar import monthrange
from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
import hashlib
import json
from io import BufferedReader
from pathlib import Path
import re
from typing import NamedTuple
from zipfile import ZipFile

import pyarrow as pa
import pyarrow.parquet as pq
import requests
from balance_evidence import CLASS_TAGS, CURRENT, layout, stock_class_total

BASE_URL = "https://www.sec.gov/files/dera/data/financial-statement-data-sets/"
INDEX_FILE = "statement_lines.parquet"
INDEX_POLICY = 6
# These may be segment amounts. They are eligible only as the documented
# consolidated revenue line, never as an unconditional sector fallback.
PRESENTED_TOTALS = {
    "RegulatedAndUnregulatedOperatingRevenue": "Ingresos operativos regulados y no regulados",
    "RegulatedOperatingRevenue": "Ingresos operativos regulados",
    "RegulatedOperatingRevenueGas": "Ingresos operativos regulados de gas",
    "RegulatedOperatingRevenueWater": "Ingresos operativos regulados de agua",
    "RegulatedOperatingRevenueElectric": "Ingresos operativos regulados de electricidad",
}
TAGS = frozenset(("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                  "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet",
                  "RevenuesNetOfInterestExpense", *PRESENTED_TOTALS))
RESULTS = frozenset(("NetIncomeLoss", "OperatingIncomeLoss", "ProfitLoss",
                     "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"))
# Exact consolidated headings only. Descriptions of fees, product lines and
# other individual components are deliberately ineligible to override a total.
HEADINGS = frozenset(("sales", "net sales", "total sales", "total net sales", "revenue", "revenues",
                      "total revenue", "total revenues", "net revenue", "net revenues",
                      "operating revenue", "operating revenues", "total operating revenue",
                      "net operating revenue", "net operating revenues",
                      "total revenue net of interest expense", "total revenues net of interest expense",
                      "total revenue, net of interest expense", "total revenues, net of interest expense",
                      "total net interest and non-interest income",
                      "total operating revenues", "total net revenues", "total net revenue",
                      "sales, net", "revenue, net", "revenues, net", "total revenue, net",
                      "total revenues, net", "net sales and other revenue", "net sales and other revenues"))


class Line(NamedTuple):
    cik: str
    accession: str
    form: str
    filed: str
    period: str
    fy: str
    fp: str
    report: str
    line: str
    tag: str
    label: str
    quarters: str
    amount: str | None
    archive: str
    layout: str | None = None


SCHEMA = pa.schema([(name, pa.string()) for name in Line._fields])


def quarter_id(filed):
    return f"{filed[:4]}q{(int(filed[5:7]) - 1) // 3 + 1}"


def rounded_end(end):
    """FSDS dates are rounded to month end. Exact dates stay in Company Facts."""
    d = date.fromisoformat(end)
    previous = d.replace(day=1) - timedelta(days=1)
    this = d.replace(day=monthrange(d.year, d.month)[1])
    return min((previous, this), key=lambda v: abs(d - v)).strftime("%Y%m%d")


def read_lines(bundle, name, fields, contains=None):
    with bundle.open(name + ".txt") as stream, BufferedReader(stream, buffer_size=2**20) as source:
        names = source.readline().decode("utf-8-sig").rstrip("\r\n").split("\t")
        indices = [names.index(key) for key in fields.split()]
        for raw in source:
            if isinstance(contains, tuple):
                if contains[0] not in raw and contains[1] not in raw:
                    continue
            elif contains and contains not in raw:
                continue
            columns = raw.rstrip(b"\r\n").split(b"\t")
            if len(columns) != len(names):
                continue
            yield tuple(columns[i].decode("utf-8", errors="replace") for i in indices)


def statement_lines(path, quarter):
    """Cross-reference filer, IS presentation, main numeric context and exact unit."""
    documents, reports = {}, defaultdict(lambda: defaultdict(list))
    balances = defaultdict(lambda: defaultdict(list))
    with ZipFile(path) as z:
        for adsh, cik, form, filed, period, fy, fp in read_lines(z, "sub", "adsh cik form filed period fy fp"):
            if (form not in {"10-K", "10-Q", "10-K/A", "10-Q/A", "20-F", "40-F", "20-F/A", "40-F/A"}
                    or not cik.isdigit() or not re.fullmatch(r"\d{10}-\d{2}-\d{6}", adsh)
                    or not re.fullmatch(r"\d{8}", filed) or not re.fullmatch(r"\d{8}", period)):
                continue
            day = f"{filed[:4]}-{filed[4:6]}-{filed[6:]}"
            if quarter_id(day) == quarter:
                documents[adsh] = (cik.zfill(10), adsh, form, day, period, fy, fp)
        fields = "adsh report line stmt inpth tag version plabel negating"
        for adsh, report, line, stmt, paren, tag, version, label, negated in read_lines(z, "pre", fields, (b"\tIS\t", b"\tBS\t")):
            if adsh not in documents or paren != "0" or not line.isdigit() or not report.isdigit():
                continue
            if stmt == "BS":
                balances[adsh][report].append((line, tag, version if negated == "0" else "", label))
                continue
            if stmt != "IS":
                continue
            caption = " ".join(label.lower().split()).rstrip(" :.")
            if tag in TAGS or tag in RESULTS or caption in HEADINGS:
                reports[adsh][report].append((tag, version if negated == "0" else "", caption, label, line))

        class_lines = {}
        for adsh, sheets in balances.items():
            if len(sheets) != 1:
                continue
            report, rows = next(iter(sheets.items()))
            plan = layout(rows)
            if plan:
                line, name, formula = plan
                sheet = Line(*documents[adsh], report, line, CURRENT, name, "0", None, quarter, formula)
                plan = json.loads(formula)
                tag = plan["redeemable"]
                if tag in CLASS_TAGS and not plan["capital"]:
                    version = next(v for _, t, v, _ in rows if t == tag)
                    class_lines[adsh] = (sheet, tag, version, plan)
                else:
                    yield sheet
        balances.clear()
        chosen = {}
        for adsh, statements in reports.items():
            if len(statements) != 1:
                continue
            report, rows = next(iter(statements.items()))
            if not any(k in RESULTS and ver.startswith("us-gaap/") for k, ver, *_ in rows):
                continue
            lines = [row for row in rows if row[0] in TAGS or row[2] in HEADINGS]
            # A separate total plus a sales component requires an explicit total.
            if len(lines) > 1:
                lines = [row for row in lines if row[2].startswith("total ") and row[2] in HEADINGS]
            if len(lines) != 1:
                continue
            tag, version, caption, label, line = lines[0]
            if tag in TAGS and version.startswith("us-gaap/") and caption in HEADINGS:
                chosen[adsh] = (tag, version, report, line, label)

        amounts = defaultdict(set)
        fields = "adsh tag version ddate qtrs uom segments coreg value"
        marks = (b"Revenue", b"RedeemableNoncontrollingInterestEquity") if class_lines else b"Revenue"
        individual, invalid = defaultdict(dict), set()
        for adsh, tag, version, day, count, unit, segments, coreg, amount in read_lines(z, "num", fields, marks):
            if adsh in class_lines and tag == class_lines[adsh][1] and day == documents[adsh][4]:
                # Only the complete, single-axis disclosure can check the
                # amount outside permanent equity. Do not mix detail and totals.
                if (coreg or count != "0" or unit != "USD" or not segments
                        or version != class_lines[adsh][2] or segments in individual[adsh]):
                    invalid.add(adsh)
                else:
                    individual[adsh][segments] = amount
            if (adsh not in chosen or unit != "USD" or segments or coreg or not amount
                    or chosen[adsh][:2] != (tag, version) or documents[adsh][4] != day
                    or count not in ("1", "2", "3", "4")):
                continue
            try:
                number = Decimal(amount)
            except InvalidOperation:
                continue
            if number.is_finite():
                amounts[adsh, count].add(number)
        for adsh, (sheet, _, _, plan) in class_lines.items():
            classes = individual.get(adsh)
            if adsh not in invalid and stock_class_total(classes) is not None:
                plan["stock_classes"] = dict(sorted(classes.items()))
                sheet = sheet._replace(layout=json.dumps(plan, separators=(",", ":")))
            yield sheet
    for (adsh, count), values in sorted(amounts.items()):
        if len(values) != 1:
            continue
        tag, _, report, line, label = chosen[adsh]
        yield Line(*documents[adsh], report, line, tag, label, count, str(next(iter(values))), quarter)


def table(lines):
    columns = list(zip(*lines))
    return (pa.Table.from_arrays(columns, schema=SCHEMA) if columns
            else pa.Table.from_batches([], schema=SCHEMA))


def read_index(path, cik=None):
    data = pq.read_table(path, filters=[("cik", "=", str(cik).zfill(10))] if cik is not None else None)
    result = defaultdict(dict)
    for line in map(Line._make, zip(*(column.to_pylist() for column in data.columns))):
        by_interval = result[line.accession]
        if line.quarters in by_interval:
            raise ValueError(f"Estado de resultados duplicado para {line.accession}")
        by_interval[line.quarters] = line
    return dict(result)


def matches_focus(line, report, focus, resolved):
    """A presentation cannot decide fiscal boundaries or resolve conflicting labels."""
    if len(focus) != 1:
        return False
    year, fp = next(iter(focus))
    if (line.fy, line.fp) == (str(year), fp):
        return True
    # Some SEC tables use the year confirmed by the sequence of 10-Ks
    # and 10-Qs while Company Facts still carries the original year.
    return bool(resolved and (line.fy, line.fp) == (str(resolved[0]), resolved[1])
                and report.reported_fy == year and (report.reported_fp or fp) == fp
                and report.period_evidence)


def corroborated(line, cik, report, focus, candidates, *, resolved=None):
    if not line or not matches_focus(line, report, focus, resolved):
        return False
    if (line.cik, line.accession, line.form, line.filed, line.period) != (
            str(cik).zfill(10), report.accession, report.form, report.filed, rounded_end(report.end)):
        return False
    amounts = {Decimal(str(v)) for tag, unit, _, v in candidates if tag == line.tag and unit == "USD"}
    return amounts == {Decimal(line.amount)}


INTERVALS = {"FY": "4", "9M": "3", "H1": "2", "Q1": "1", "Q2": "1", "Q3": "1", "Q4": "1"}


def attach_headlines(report, starts, index, cik, focus, *, resolved=None):
    lines = index.get(report.accession, {})
    sheet = lines.get("0")
    if (sheet and sheet.quarters == "0" and sheet.tag == CURRENT and sheet.layout
            and sheet.cik == str(cik).zfill(10) and sheet.accession == report.accession
            and sheet.filed == report.filed and sheet.form == report.form
            and sheet.period == rounded_end(report.end) and sheet.archive == quarter_id(report.filed)
            and matches_focus(sheet, report, focus, resolved)):
        report.balance_line = sheet
    for period, start in starts.items():
        if not start or period not in INTERVALS:
            continue
        count = INTERVALS[period]
        line = lines.get(count)
        if (not line or line.quarters != count or line.tag not in TAGS
                or line.archive != quarter_id(report.filed)):
            continue
        # In a 10-K a discrete amount may appear in a quarterly note. The
        # concept must be on the annual statement AND have an independently
        # matched one-quarter value. A four-quarter number alone never suffices.
        if period == "Q4":
            annual = report.headlines.get(starts.get("FY"))
            if not annual or annual.tag != line.tag or annual.report != line.report:
                continue
        entries = (item for item in report.entries.get("revenue", ()) if item[2] == start)
        if corroborated(line, cik, report, focus, entries, resolved=resolved):
            report.headlines[start] = line


def attribution(line):
    return {"statement_caption": line.label, "statement_tag": line.tag,
            "statement_file": f"{BASE_URL}{line.archive}.zip", "statement_row": f"{line.report}/{line.line}"}


def archive_keys(as_of):
    """Only closed filing quarters. The most recent archive may still be pending."""
    return [f"{year}q{quarter}" for year in range(2009, as_of.year + 1) for quarter in range(1, 5)
            if year < as_of.year or quarter * 3 < as_of.month]


def prepare_index(path, as_of, download, *, previous=None):
    """Reuse verified archival rows, download only missing quarters, one at a time."""
    import tempfile

    wanted = archive_keys(as_of)
    hashes, chunks = {}, []
    if previous:
        folder, info = previous
        prior = info.get("presentation") or {}
        if prior.get("policy") == INDEX_POLICY and prior.get("archives"):
            with (folder / INDEX_FILE).open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != prior["sha256"]:
                    raise ValueError("El índice anterior no pasó el control de integridad.")
            hashes = {k: v for k, v in prior["archives"].items() if k in wanted}
            if hashes:
                chunks.append(pq.read_table(folder / INDEX_FILE, filters=[("archive", "in", list(hashes))]))
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        for q in wanted:
            if q in hashes:
                continue
            target = Path(tmp) / (q + ".zip")
            try:
                download(f"{BASE_URL}{q}.zip", target)
            except requests.HTTPError as exc:
                if exc.response is not None and exc.response.status_code == 404 and q == wanted[-1]:
                    print(f"SEC aún no ha publicado {q}. Se conservan los trimestres anteriores.", flush=True)
                    break
                raise
            with target.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            chunk = table(list(statement_lines(target, q)))
            if not len(chunk) and q != "2009q1":
                raise ValueError(f"Archivo SEC sin renglones de ingresos verificables en {q}.")
            hashes[q] = digest
            chunks.append(chunk)
            target.unlink()
            print(f"Estados financieros SEC · {q} · {len(chunk):,} periodos", flush=True)
    data = pa.concat_tables(chunks) if chunks else table([])
    data = data.sort_by([("cik", "ascending"), ("accession", "ascending"), ("quarters", "ascending")])
    pq.write_table(data, path, compression="zstd", row_group_size=16384)
    return hashes
