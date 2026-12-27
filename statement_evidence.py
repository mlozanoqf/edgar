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
from balance_evidence import CLASS_TAGS, CURRENT, TOTAL, layout, linked_layout, stock_class_total
from sales_concepts import SEPARATE_SERIES
from face_review import ORIGINAL, Review, SALES, sales_controls
from calculation_links import load_quarter, quarter
import fund_totals

BASE_URL = "https://www.sec.gov/files/dera/data/financial-statement-data-sets/"
INDEX_FILE = "statement_lines.parquet"
INDEX_POLICY = 7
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

    @property
    def focus(self):
        """Keep the two labels from SUB intact, including after a monthly reload."""
        if self.layout and '"filing_focus"' in self.layout:
            source = json.loads(self.layout)["filing_focus"]
            return source["fy"], source["fp"]
        return self.fy, self.fp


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
                if not any(token in raw for token in contains):
                    continue
            elif contains and contains not in raw:
                continue
            columns = raw.rstrip(b"\r\n").split(b"\t")
            if len(columns) != len(names):
                continue
            yield tuple(columns[i].decode("utf-8", errors="replace") for i in indices)


def statement_lines(path, quarter, *, include_leads=False, links=None):
    """Cross-reference filer, IS presentation, main numeric context and exact unit."""
    documents, reports = {}, defaultdict(lambda: defaultdict(list))
    links = links or {}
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
        review = Review(documents, HEADINGS, TAGS, RESULTS, include_leads)
        fields = "adsh report line stmt inpth tag version plabel negating"
        unidentified = defaultdict(lambda: defaultdict(list))
        for adsh, report, line, stmt, paren, tag, version, label, negated in read_lines(
                z, "pre", fields, (b"\tIS\t", b"\tBS\t", b"\tUN\t")):
            if adsh not in documents or paren != "0" or not line.isdigit() or not report.isdigit():
                continue
            if stmt == "UN":
                if "GrossProfit" in links.get(adsh, {}):
                    unidentified[adsh][report].append((line, tag, version, label, negated))
                continue
            review.present(adsh, report, line, stmt, tag, version, label, negated)
            if stmt == "BS":
                balances[adsh][report].append((line, tag, version if negated == "0" else "", label))
                continue
            if stmt != "IS":
                continue
            caption = " ".join(label.lower().split()).rstrip(" :.")
            if tag in TAGS or tag in RESULTS or caption in HEADINGS:
                reports[adsh][report].append((tag, version if negated == "0" else "", caption, label, line))

        for adsh, groups in unidentified.items():
            review.unidentified(adsh, groups)
        unidentified.clear()
        review.trim()
        class_lines = {}
        for adsh, sheets in balances.items():
            if len(sheets) != 1:
                continue
            report, rows = next(iter(sheets.items()))
            fund = links.get(adsh, {}).get(fund_totals.NET)
            if fund:
                lead = fund_totals.statement(Line, documents[adsh], report, rows, fund, quarter)
                if lead:
                    yield lead
            plan = layout(rows)
            link = links.get(adsh, {}).get(TOTAL)
            if link:
                plan = linked_layout(rows, link, documents[adsh][3], plan) or plan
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
        marks = b"\tUSD\t" if not class_lines else (b"\tUSD\t", b"RedeemableNoncontrollingInterestEquity")
        individual, invalid = defaultdict(dict), set()
        for adsh, tag, version, day, count, unit, segments, coreg, amount in read_lines(z, "num", fields, marks):
            review.number(adsh, tag, version, day, count, unit, segments, coreg, amount)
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
        yield from review.lines(Line, quarter, chosen, links)
    for (adsh, count), values in sorted(amounts.items()):
        if len(values) != 1:
            continue
        tag, _, report, line, label = chosen[adsh]
        yield Line(*documents[adsh], report, line, tag, label, count, str(next(iter(values))), quarter)


def table(lines):
    columns = list(zip(*lines))
    return (pa.Table.from_arrays(columns, schema=SCHEMA) if columns
            else pa.Table.from_batches([], schema=SCHEMA))


def read_index(path, cik=None, *, accessions=None):
    import pyarrow.dataset as ds

    result = defaultdict(dict)
    condition = ds.field("cik") == str(cik).zfill(10) if cik is not None else None
    if accessions is not None:
        wanted = ds.field("accession").isin(list(accessions))
        condition = wanted if condition is None else (condition & wanted)
    for batch in ds.dataset(path, format="parquet").to_batches(filter=condition, batch_size=16384):
        for line in map(Line._make, zip(*(column.to_pylist() for column in batch.columns))):
            by_interval = result[line.accession]
            if line.quarters in by_interval:
                raise ValueError(f"Estado de resultados duplicado para {line.accession}")
            by_interval[line.quarters] = line
    return dict(result)


def save_originals(path, index, changed):
    """Preserve previous verified extracts across monthly loads, without double counting."""
    if not changed:
        return
    import pyarrow.compute as pc

    updated = path.with_suffix(".new")
    with pq.ParquetFile(path) as source, pq.ParquetWriter(updated, SCHEMA, compression="zstd") as writer:
        replace = pa.array(sorted(changed))
        for block in source.iter_batches(batch_size=16384):
            skip = pc.is_in(block["accession"], value_set=replace)
            writer.write_batch(block.filter(pc.invert(skip)))
        # Each changed accession retains all its rows. A verified cover can
        # supplement just one of several sales durations in that accession.
        writer.write_table(table([index[a][k] for a in sorted(changed) for k in sorted(index[a])]))
    updated.replace(path)


def matches_focus(line, report, focus, resolved):
    """A presentation cannot decide fiscal boundaries or resolve conflicting labels."""
    if len(focus) != 1:
        return False
    year, fp = next(iter(focus))
    if line.focus == (str(year), fp):
        return True
    # Some SEC tables use the year confirmed by the sequence of 10-Ks
    # and 10-Qs while Company Facts still carries the original year.
    return bool(resolved and line.focus == (str(resolved[0]), resolved[1])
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


def admissible_income_line(line):
    """The normal title rule, or a proof of the issuer's only revenue input."""
    return (" ".join(line.label.lower().split()).rstrip(" :;.") in HEADINGS
            or bool(line.layout and '"sole_source"' in line.layout
                    and json.loads(line.layout).get("sole_source") and sales_controls(line)))


def exclusive_controls(line, start, end, concepts):
    """Never turn a component into the total when another revenue basis is present."""
    if not line.layout or '"sole_source"' not in line.layout:
        return True
    proof = sales_controls(line)
    if not proof or line.form not in ("10-K", "10-Q"):
        return False
    record = json.loads(line.layout).get("cost_instance")
    if record and (record["start"], record["end"]) != (start, end):
        return False
    for tag in set(SALES) | TAGS | {"InterestIncomeExpenseNet", "NoninterestIncome"} | proof.keys():
        for unit, items in concepts.get(tag, {}).get("units", {}).items():
            for item in items:
                if (item.get("accn") == line.accession and item.get("start") == start
                        and item.get("end") == end and item.get("val") is not None
                        and not item.get("segment") and not item.get("scenario")
                        and (unit != "USD" or tag not in proof)):
                    return False
    return True


INTERVALS = {"FY": "4", "9M": "3", "H1": "2", "Q1": "1", "Q2": "1", "Q3": "1", "Q4": "1"}


def confirmed_sale(line, report, start, facts):
    """Only one presented total, independently reconciled in the exact context.

    A fact in a note can conflict with the income statement. Only resolve
    it if the primary statement has no competing total. Preserve the exact
    fact in its own series. The size or sign of the fact is immaterial.
    """
    if not facts or not admissible_income_line(line) or report.entries.get("noninterest_income"):
        return None
    controls = sales_controls(line)
    if not controls:
        return None
    if report.entries.get("net_interest") and "InterestIncomeExpenseNet" not in controls:
        from sales_focus import separate_interest
        if not separate_interest(line):
            return None
    if '"filing_focus"' in line.layout:
        from sales_focus import supported
        if not supported(line, start, report.end):
            return None
    competing = [r for r in report.entries.get("revenue", ()) if r[0] not in SALES]
    if competing:
        if '"sole_source"' in line.layout or json.loads(line.layout).get("no_other_total") is not True:
            return None
        separate = defaultdict(set)
        for tag, unit, since, value in competing:
            if tag not in SEPARATE_SERIES or unit != "USD":
                return None
            separate[tag, since].add(Decimal(str(value)))
        if any(len(values) != 1 for values in separate.values()):
            return None
    concepts = facts["facts"].get("us-gaap", {})
    if not exclusive_controls(line, start, report.end, concepts):
        return None
    for tag, amount in controls.items():
        values = set()
        for item in concepts.get(tag, {}).get("units", {}).get("USD", ()):
            if (item.get("accn") != report.accession or item.get("start") != start
                    or item.get("end") != report.end or item.get("segment") or item.get("scenario")
                    or item.get("val") is None):
                continue
            if (item.get("form"), item.get("filed"), str(item.get("fy")), item.get("fp")) != (
                    report.form, report.filed, *line.focus):
                return None
            values.add(Decimal(str(item["val"])))
        if values != {amount}:
            return None
        if tag == line.tag:
            reported = values.pop()
    return line.tag, "USD", start, str(reported)


def attach_headlines(report, starts, index, cik, focus, *, resolved=None, facts=None):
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
        if (not line or line.quarters != count or (line.tag not in TAGS and line.tag not in SALES)
                or line.archive != quarter_id(report.filed)):
            continue
        # In a 10-K a discrete amount may appear in a quarterly note. The
        # concept must be on the annual statement AND have an independently
        # matched one-quarter value. A four-quarter number alone never suffices.
        if period == "Q4":
            annual = report.headlines.get(starts.get("FY"))
            if not annual or annual.tag != line.tag or annual.report != line.report:
                continue
        if line.tag in SALES:
            sale = confirmed_sale(line, report, start, facts)
            if sale and corroborated(line, cik, report, focus, [sale], resolved=resolved):
                report.entries["revenue"].append(sale)
                report.headlines[start] = line
            continue
        if line.layout and '"filing_focus"' in line.layout:
            from sales_focus import supported
            if not supported(line, start, report.end):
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


def prepare_index(path, as_of, download, *, previous=None, notes=(), contact=None, calculations=None):
    """Reuse verified archival rows, download only missing quarters, one at a time."""
    import tempfile

    wanted = archive_keys(as_of)
    hashes, chunks = {}, []
    by_quarter = defaultdict(list)
    for name in notes:
        by_quarter[quarter(name)].append(name)
    if calculations is None:
        calculations = {}
    if previous:
        folder, info = previous
        prior = info.get("presentation") or {}
        if prior.get("policy") == INDEX_POLICY and prior.get("archives"):
            with (folder / INDEX_FILE).open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != prior["sha256"]:
                    raise ValueError("El índice anterior no pasó el control de integridad.")
            previous_links = prior.get("calculations", {})
            for key, value in prior["archives"].items():
                cached = {name: sha for name, sha in previous_links.items() if quarter(name) == key}
                if key in wanted and (not notes or set(by_quarter[key]) == set(cached)):
                    hashes[key] = value
                    calculations.update(cached)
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
            links, digests = load_quarter(by_quarter[q], contact, Path(tmp))
            calculations.update(digests)
            chunk = table(list(statement_lines(target, q, include_leads=True, links=links)))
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
