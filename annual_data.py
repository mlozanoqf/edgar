"""Annual US-GAAP observations for EDGAR Explorer. No network or UI dependencies."""
from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal

CATALOG_VERSION = "annual-usgaap-1"
# Ordered synonyms. Conflicting values always remain unresolved.
ACCOUNTS = {
    "assets": ("Activos", "instant", ("Assets",)),
    "liabilities": ("Pasivos", "instant", ("Liabilities",)),
    "equity": ("Patrimonio atribuible a la controladora", "instant", ("StockholdersEquity",)),
    "cash": ("Efectivo y equivalentes", "instant", ("CashAndCashEquivalentsAtCarryingValue",)),
    "revenue": ("Ingresos", "duration", ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet")),
    "net_income": ("Utilidad neta atribuible a la controladora", "duration", ("NetIncomeLoss",)),
    "operating_cash_flow": ("Flujo de efectivo operativo", "duration", ("NetCashProvidedByUsedInOperatingActivities",)),
}
FORMS = {"10-K", "10-K/A"}
FIELDS = ("cik", "fiscal_year", "account", "value", "unit", "status", "start", "end",
          "form", "filed", "accession", "filing_url", "taxonomy", "tag", "context_ref",
          "as_of", "catalog_version")


def annual_filings(block):
    """Parse one SEC recent or historical submissions block."""
    keys = ("accessionNumber", "form", "reportDate", "filingDate")
    for accession, form, end, filed in zip(*(block[k] for k in keys), strict=True):
        if form in FORMS and end and filed:
            yield accession, form, end, filed


def empty_row(cik, year, account, as_of, status):
    return dict.fromkeys(FIELDS) | {
        "cik": str(cik).zfill(10), "fiscal_year": year, "account": account,
        "status": status, "as_of": as_of, "catalog_version": CATALOG_VERSION,
    }


def missing_rows(cik, years, accounts, as_of, status):
    return [empty_row(cik, y, a, as_of, status) for y in years for a in accounts]


def extract_annual(cik, facts, filings, years, accounts, as_of):
    """Latest financial 10-K(/A) for the issuer's own period, filed on/before as_of."""
    if not facts.get("cik"):
        return missing_rows(cik, years, accounts, as_of, "cik_no_verificable")
    if int(facts["cik"]) != int(cik):
        return missing_rows(cik, years, accounts, as_of, "cik_incompatible")
    reports = {a: (form, end, filed) for a, form, end, filed in filings if filed <= as_of}
    focus = defaultdict(set)
    by_report = defaultdict(lambda: defaultdict(list))
    tag_accounts = {tag: key for key, (_, _, tags) in ACCOUNTS.items() for tag in tags}
    for taxonomy, concepts in facts["facts"].items():
        for tag, concept in concepts.items():
            account = tag_accounts.get(tag) if taxonomy == "us-gaap" else None
            for unit, observations in concept["units"].items():
                for fact in observations:
                    acc = fact.get("accn")
                    report = reports.get(acc)
                    if not report or fact.get("end") != report[1] or fact.get("form") != report[0]:
                        continue
                    if fact.get("fp") != "FY" or fact.get("filed") != report[2]:
                        continue
                    if fact.get("fy") is not None:
                        focus[acc].add(int(fact["fy"]))
                    if account and not fact.get("segment") and fact.get("val") is not None:
                        by_report[acc][account].append((tag, unit, fact.get("start"), fact["val"]))

    originals = defaultdict(set)
    candidates = defaultdict(list)
    unresolved = set()
    for acc, (form, end, filed) in reports.items():
        if form == "10-K":
            originals[end].update(focus[acc])
        if form == "10-K" or by_report.get(acc):
            candidates[end].append((filed, acc))
    ends_by_year = defaultdict(list)
    previous_end = {}
    ordered_ends = sorted(originals)
    for i, end in enumerate(ordered_ends):
        if i:
            previous_end[end] = ordered_ends[i - 1]
        if len(originals[end]) == 1:
            year = next(iter(originals[end]))
            ends_by_year[year].append(end)
        else:
            unresolved.update(originals[end] or [int(end[:4])])

    rows = []
    for year in years:
        ends = ends_by_year[year]
        if len(ends) != 1 or year in unresolved:
            reason = "ejercicio_ambiguo" if ends or year in unresolved else "sin_10k_identificado"
            rows.extend(missing_rows(cik, [year], accounts, as_of, reason))
            continue
        end = ends[0]
        latest = max(filed for filed, _ in candidates[end])
        accessions = [acc for filed, acc in candidates[end] if filed == latest]
        if len(accessions) != 1:
            rows.extend(missing_rows(cik, [year], accounts, as_of, "filing_ambiguo"))
            continue
        acc = accessions[0]
        prev = previous_end.get(end)
        start = None
        if prev:
            # Full calendar years and 52/53-week fiscal years only.
            days = (date.fromisoformat(end) - date.fromisoformat(prev)).days
            if days in {364, 365, 366, 371}:
                start = (date.fromisoformat(prev) + timedelta(days=1)).isoformat()
        for account in accounts:
            row = empty_row(cik, year, account, as_of, "cuenta_ausente")
            row.update(end=end, form=reports[acc][0], filed=latest, accession=acc,
                       filing_url=f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}/{acc}-index.htm")
            duration = ACCOUNTS[account][1] == "duration"
            row["start"] = start if duration else None
            entries = by_report[acc][account]
            matching = [x for x in entries if x[2] == row["start"]]
            usd = [x for x in matching if x[1] == "USD"]
            if duration and not start:
                row["status"] = "inicio_anual_no_verificado"
            elif len({Decimal(str(x[3])) for x in usd}) > 1:
                row["status"] = "valor_ambiguo"
            elif usd:
                tags = ACCOUNTS[account][2]
                tag, unit, _, value = min(usd, key=lambda x: tags.index(x[0]))
                row.update(status="observado", taxonomy="us-gaap", tag=tag, unit=unit, value=str(value))
            elif matching:
                row["status"] = "unidad_incompatible"
            elif entries:
                row["status"] = "periodo_incompatible"
            rows.append(row)
    return rows
