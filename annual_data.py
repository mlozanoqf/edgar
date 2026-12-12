"""Consolidated USD facts for fiscal years and discrete quarters from SEC Company Facts."""
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal

CATALOG_VERSION = "statements-usgaap-4"
# No fallback to broader totals (e.g. cash including restricted cash or debt plus leases).
ACCOUNTS = {
    "assets": ("Activos totales", "instant", ("Assets",)),
    "liabilities": ("Pasivos totales", "instant", ("Liabilities",)),
    "equity": ("Capital de la controladora", "instant", ("StockholdersEquity",)),
    "cash": ("Efectivo y equivalentes", "instant", ("CashAndCashEquivalentsAtCarryingValue",)),
    "current_assets": ("Activos circulantes", "instant", ("AssetsCurrent",)),
    "receivables": ("Cuentas por cobrar netas a corto plazo", "instant", ("AccountsReceivableNetCurrent",)),
    "inventory": ("Inventarios netos", "instant", ("InventoryNet",)),
    "ppe": ("Propiedades, planta y equipo netos", "instant", ("PropertyPlantAndEquipmentNet",)),
    "goodwill": ("Crédito mercantil", "instant", ("Goodwill",)),
    "current_liabilities": ("Pasivos circulantes", "instant", ("LiabilitiesCurrent",)),
    "payables": ("Cuentas por pagar a corto plazo", "instant", ("AccountsPayableCurrent",)),
    "long_term_debt": ("Deuda a largo plazo, porción no circulante", "instant", ("LongTermDebtNoncurrent",)),
    "retained_earnings": ("Utilidades retenidas o déficit", "instant", ("RetainedEarningsAccumulatedDeficit",)),
    "total_equity": ("Capital con participación no controladora", "instant",
                     ("StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",)),
    "revenue": ("Ingresos", "duration", ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet")),
    "revenues_total": ("Ingresos totales · Revenues", "duration", ("Revenues",)),
    "contract_revenue": ("Ingresos de contratos sin impuestos cobrados", "duration",
                         ("RevenueFromContractWithCustomerExcludingAssessedTax",)),
    "net_sales": ("Ventas netas · SalesRevenueNet", "duration", ("SalesRevenueNet",)),
    "cost_of_revenue": ("Costo de ingresos", "duration", ("CostOfRevenue",)),
    "gross_profit": ("Utilidad bruta", "duration", ("GrossProfit",)),
    "operating_expenses": ("Gastos operativos", "duration", ("OperatingExpenses",)),
    "research": ("Investigación y desarrollo", "duration", ("ResearchAndDevelopmentExpense",)),
    "sga": ("Gastos de venta, generales y administrativos", "duration", ("SellingGeneralAndAdministrativeExpense",)),
    "operating_income": ("Utilidad operativa", "duration", ("OperatingIncomeLoss",)),
    "interest_expense": ("Gasto por intereses", "duration", ("InterestExpense",)),
    "income_tax": ("Impuesto a las utilidades", "duration", ("IncomeTaxExpenseBenefit",)),
    "net_income": ("Utilidad neta de la controladora", "duration", ("NetIncomeLoss",)),
}
BASIC = ("assets", "liabilities", "equity", "cash", "revenue", "operating_income", "net_income")
TAG_ACCOUNTS = defaultdict(list)
for key, (_, _, tags) in ACCOUNTS.items():
    for tag in tags:
        TAG_ACCOUNTS[tag].append(key)
QUARTERS = ("Q1", "Q2", "Q3", "Q4")
CUMULATIVE = ("Q1", "H1", "9M", "FY")
PERIODS = ("FY", *QUARTERS, "H1", "9M")
REPORT_PERIOD = {"FY": "FY", "Q1": "Q1", "Q2": "Q2", "Q3": "Q3", "Q4": "FY", "H1": "Q2", "9M": "Q3"}
FORMS = {"10-K", "10-K/A", "10-Q", "10-Q/A"}
FIELDS = ("cik", "fiscal_year", "period", "account", "value", "unit", "status", "start", "end",
          "form", "filed", "accession", "filing_url", "taxonomy", "tag", "context_ref",
          "as_of", "catalog_version", "reported_units", "annual_value", "ytd_value", "ytd_start",
          "ytd_end", "ytd_accession", "ytd_filed", "ytd_filing_url")


def statement_filings(block):
    keys = ("accessionNumber", "form", "reportDate", "filingDate")
    for accession, form, end, filed in zip(*(block[k] for k in keys), strict=True):
        if form in FORMS and end and filed and accession:
            yield accession, form, end, filed


def annual_filings(block):
    return (row for row in statement_filings(block) if row[1].startswith("10-K"))


def empty_row(cik, year, account, as_of, status, period="FY"):
    return dict.fromkeys(FIELDS) | {
        "cik": str(cik).zfill(10), "fiscal_year": year, "period": period, "account": account,
        "status": status, "as_of": as_of, "catalog_version": CATALOG_VERSION,
    }


def missing_rows(cik, years, accounts, as_of, status, periods=("FY",)):
    return [empty_row(cik, y, a, as_of, status, p) for y in years for p in periods for a in accounts]


@dataclass
class Report:
    accession: str
    form: str
    end: str
    filed: str
    entries: dict


def filing_url(cik, accession):
    folder = accession.replace("-", "")
    return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{folder}/{accession}-index.htm"


def fiscal_reports(facts, filings, as_of):
    """Identify one filing per fiscal close, independently of the accounts requested."""
    reports = {a: Report(a, form, end, filed, defaultdict(list)) for a, form, end, filed in filings
               if form in FORMS and filed <= as_of and end <= filed}
    focus = defaultdict(set)
    for taxonomy, concepts in facts["facts"].items():
        for tag, concept in concepts.items():
            accounts = TAG_ACCOUNTS.get(tag, ()) if taxonomy == "us-gaap" else ()
            for unit, observations in concept["units"].items():
                for fact in observations:
                    report = reports.get(fact.get("accn"))
                    if not report or fact.get("end") != report.end or fact.get("filed") != report.filed:
                        continue
                    if fact.get("form") != report.form or fact.get("segment") or fact.get("val") is None:
                        continue
                    period = fact.get("fp")
                    allowed = ("FY",) if report.form.startswith("10-K") else ("Q1", "Q2", "Q3")
                    if period not in allowed or fact.get("fy") is None:
                        continue
                    focus[report.accession].add((int(fact["fy"]), period))
                    for account in accounts:
                        report.entries[account].append((tag, unit, fact.get("start"), fact["val"]))

    by_close = defaultdict(list)
    for report in reports.values():
        if not report.form.endswith("/A") or report.entries:
            by_close[report.form[:4], report.end].append(report)

    by_period = defaultdict(list)
    errors = {}
    for (form, end), group in by_close.items():
        originals = [r for r in group if r.form == form]
        keys = set().union(*(focus[r.accession] for r in group))
        if not originals or len(keys) != 1:
            for key in keys:
                errors[key] = "ejercicio_ambiguo"
            continue
        key = next(iter(keys))
        last = max(r.filed for r in group)
        newest = [r for r in group if r.filed == last]
        if len(newest) != 1 or len(originals) > 1:
            errors[key] = "filing_ambiguo"
        else:
            by_period[key].append(newest[0])
    calendar = {}
    for key, group in by_period.items():
        if len(group) == 1 and key not in errors:
            calendar[key] = group[0]
        else:
            errors[key] = "ejercicio_ambiguo"
    return calendar, errors


def period_start(calendar, year, period, end):
    # Require adjacent fiscal closings, not an inferred start based on duration alone.
    if period in CUMULATIVE:
        previous = calendar.get((year - 1, "FY"))
    else:
        previous = calendar.get((year, QUARTERS[QUARTERS.index(period) - 1]))
    if previous is None:
        return None
    close = date.fromisoformat(previous.end)
    days = (date.fromisoformat(end) - close).days
    # Calendar year / quarter or 52- and 53-week calendars.
    lengths = {"FY": {364, 365, 366, 371}, "H1": {181, 182, 183, 184, 189},
               "9M": {273, 274, 275, 276, 280}}.get(period, {89, 90, 91, 92, 98})
    if days in lengths:
        return (close + timedelta(days=1)).isoformat()
    return None


def select_value(report, account, start):
    entries = report.entries.get(account, ())
    matching = [x for x in entries if x[2] == start]
    if not matching:
        return {"status": "periodo_incompatible" if entries else "cuenta_ausente"}
    units = ", ".join(sorted({x[1] for x in matching}))
    usd = [x for x in matching if x[1] == "USD"]
    if not usd:
        return {"status": "unidad_incompatible", "reported_units": units}
    if len({Decimal(str(x[3])) for x in usd}) > 1:
        return {"status": "valor_ambiguo", "reported_units": units}
    tags = ACCOUNTS[account][2]
    tag, unit, _, value = min(usd, key=lambda x: tags.index(x[0]))
    return {"status": "observado", "tag": tag, "taxonomy": "us-gaap", "value": str(value),
            "unit": unit, "reported_units": units}


def calculate_q4(row, annual, third, annual_start):
    """Residual only for additive monetary concepts with matching annual and YTD facts."""
    if not annual_start or not third or annual.form != "10-K" or third.form != "10-Q":
        return
    if not (annual_start < third.end <= third.filed <= annual.filed):
        return
    account = row["account"]
    total = select_value(annual, account, annual_start)
    ytd = select_value(third, account, annual_start)
    if total["status"] != "observado":
        row.update(total)
        return
    if ytd["status"] != "observado" or ytd["tag"] != total["tag"]:
        row["status"] = "sin_base_q4_compatible"
        return
    row.update(total)
    row.update(status="calculado_q4", value=str(Decimal(total["value"]) - Decimal(ytd["value"])),
               annual_value=total["value"], ytd_value=ytd["value"], ytd_start=annual_start,
               ytd_end=third.end, ytd_accession=third.accession, ytd_filed=third.filed,
               ytd_filing_url=filing_url(row["cik"], third.accession))


def extract_statements(cik, facts, filings, years, accounts, as_of, periods=PERIODS):
    if not facts.get("cik"):
        return missing_rows(cik, years, accounts, as_of, "cik_no_verificable", periods)
    if int(facts["cik"]) != int(cik):
        return missing_rows(cik, years, accounts, as_of, "cik_incompatible", periods)
    calendar, errors = fiscal_reports(facts, filings, as_of)
    rows = []
    for year in years:
        for period in periods:
            key = (year, REPORT_PERIOD[period])
            report = calendar.get(key)
            if not report:
                default = "sin_10k_identificado" if key[1] == "FY" else "sin_10q_identificado"
                rows.extend(missing_rows(cik, [year], accounts, as_of, errors.get(key, default), [period]))
                continue
            start = period_start(calendar, year, period, report.end)
            url = filing_url(cik, report.accession)
            for account in accounts:
                row = empty_row(cik, year, account, as_of, "cuenta_ausente", period)
                row.update(end=report.end, form=report.form, filed=report.filed,
                           accession=report.accession, filing_url=url)
                duration = ACCOUNTS[account][1] == "duration"
                if duration and not start:
                    row["status"] = "inicio_anual_no_verificado" if period == "FY" else "inicio_trimestral_no_verificado"
                else:
                    row["start"] = start if duration else None
                    row.update(select_value(report, account, row["start"]))
                    if period == "Q4" and duration and row["status"] == "periodo_incompatible":
                        annual_start = period_start(calendar, year, "FY", report.end)
                        third = calendar.get((year, "Q3"))
                        if third and annual_start and period_start(calendar, year, "9M", third.end) == annual_start:
                            calculate_q4(row, report, third, annual_start)
                rows.append(row)
    return rows


def extract_annual(cik, facts, filings, years, accounts, as_of):
    return extract_statements(cik, facts, filings, years, accounts, as_of, ("FY",))
