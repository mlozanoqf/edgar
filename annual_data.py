"""Consolidated USD facts for fiscal years and discrete quarters from SEC Company Facts."""
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
import json

from sector_data import (ADDITIONAL, BANK_TOTAL, BANK_DIFFERENCE, COMPONENT_FIELDS, COMPONENT_TAGS, SECTOR_ACCOUNTS,
                         component_value, verified_bank_sum)
from period_evidence import (SHARED_START, allowed_lengths, amended_focus, comparative_boundary, confirm_annual_sequence,
                             confirm_quarter_sequence, corroborate_periods, different_scale,
                             index_represented_periods, latest_submission, missing_annual_context, one_year,
                             possible_length, reconcile_annual_labels)
from statement_evidence import attach_headlines, attribution, PRESENTED_TOTALS
from sales_concepts import SALES, SEPARATE_SERIES
from sales_alignment import match_disclosure
from filing_identity import annual_dates, filing_identities
from quarter_evidence import recover_annual_dates, recover_quarters, recover_supplements
from balance_evidence import (CAPITALIZATION, CONSOLIDATED, CONSOLIDATED_PARTNERS, CURRENT, EQUITY,
                              SOURCE_TAGS, TEMPORARY_EQUITY, TOTAL, capital_tag, corroborated_subtotal,
                              independent_equity, stock_class_total, valid_layout)

CATALOG_VERSION = "statements-8"
TAX_INCLUSIVE = "RevenueFromContractWithCustomerIncludingAssessedTax"
REVENUE_COMPARISONS = frozenset({"Revenues", "SalesRevenueNet",
                                 "RevenueFromContractWithCustomerExcludingAssessedTax"})
REVENUE_BASES = {
    "RevenueFromContractWithCustomerExcludingAssessedTax": "Ingresos de contratos sin impuestos cobrados",
    "Revenues": "Ingresos totales · Revenues",
    "SalesRevenueNet": "Ventas netas · SalesRevenueNet",
    TAX_INCLUSIVE: "Ingresos de contratos con impuestos aplicables",
    BANK_TOTAL: "Ingresos después de gastos por intereses",
    **PRESENTED_TOTALS,
}
REVENUE_LABELS = REVENUE_BASES | SALES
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
    "revenue": ("Ingresos", "duration", tuple(REVENUE_BASES)),
    **{key: (REVENUE_BASES[tag], "duration", (tag,)) for key, tag in (
        ("revenues_total", "Revenues"),
        ("contract_revenue", "RevenueFromContractWithCustomerExcludingAssessedTax"),
        ("net_sales", "SalesRevenueNet"),
        ("contract_revenue_incl_tax", TAX_INCLUSIVE),
    )},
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
# Keep the amendment test stable as the optional concepts grow. For example, a
# five-year pay-versus-performance table may repeat ProfitLoss in a proxy amendment.
ORIGINAL_ACCOUNTS = tuple(ACCOUNTS)
CALENDAR_FACTS = ("net_income", "operating_income", "revenue", "contract_revenue",
                  "net_sales", "net_interest", "profit_loss", "pretax")
ACCOUNTS.update(SECTOR_ACCOUNTS)
ACCOUNTS_V1 = {key: spec for key, spec in ACCOUNTS.items() if key not in ADDITIONAL}
BASIC = ("assets", "liabilities", "equity", "cash", "revenue", "operating_income", "net_income")
# Exact XBRL inputs for independent checks. They are not extra choices in the UI.
SUPPORT = {
    **COMPONENT_TAGS,
    "_noncurrent_assets": ("", "instant", ("AssetsNoncurrent", "NoncurrentAssets")),
    "_cash_only": ("", "instant", ("Cash",)),
    "_equivalents": ("", "instant", ("CashEquivalentsAtCarryingValue",)),
    "_cash_including_restricted": ("", "instant", ("CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",)),
    "_restricted": ("", "instant", ("RestrictedCashAndCashEquivalentsAtCarryingValue",
                                      "RestrictedCashAndCashEquivalentsNoncurrent", "RestrictedCash",
                                      "RestrictedCashCurrent", "RestrictedCashNoncurrent")),
    "_operating_lease": ("", "instant", ("OperatingLeaseLiabilityNoncurrent",)),
    "_finance_lease": ("", "instant", ("FinanceLeaseLiabilityNoncurrent",)),
    "_other_noncurrent": ("", "instant", ("OtherLiabilitiesNoncurrent",
                                              "DeferredIncomeTaxesAndOtherLiabilitiesNoncurrent",
                                              "DeferredTaxAndOtherLiabilitiesNoncurrent")),
    "_other_only": ("", "instant", ("OtherLiabilitiesNoncurrent",)),
    "_tax_and_other": ("", "instant", ("DeferredTaxAndOtherLiabilitiesNoncurrent",)),
    "_other_than_debt": ("", "instant", ("LiabilitiesOtherThanLongtermDebtNoncurrent",)),
    "_debt_with_leases": ("", "instant", ("LongTermDebtAndCapitalLeaseObligations",)),
    "_deferred_tax": ("", "instant", ("DeferredIncomeTaxLiabilitiesNet",)),
    "_redeemable": ("", "instant", ("RedeemableNoncontrollingInterestEquityCarryingAmount",)),
    "_balance_total": ("", "instant", ("LiabilitiesAndStockholdersEquity",)),
    "_noncurrent_liabilities": ("", "instant", ("LiabilitiesNoncurrent",)),
}
CONCEPTS = {**ACCOUNTS, **SUPPORT}
TAG_ACCOUNTS = defaultdict(list)
for key, (_, _, tags) in CONCEPTS.items():
    for tag in tags:
        TAG_ACCOUNTS[tag].append(key)
QUARTERS = ("Q1", "Q2", "Q3", "Q4")
CUMULATIVE = ("Q1", "H1", "9M", "FY")
PERIODS = ("FY", *QUARTERS, "H1", "9M")
REPORT_PERIOD = {"FY": "FY", "Q1": "Q1", "Q2": "Q2", "Q3": "Q3", "Q4": "FY", "H1": "Q2", "9M": "Q3"}
FORMS = {"10-K", "10-K/A", "10-Q", "10-Q/A", "10-KT", "10-KT/A", "10-QT", "10-QT/A"}
FLOW_TAGS = frozenset(t for _, kind, tags in ACCOUNTS_V1.values() if kind == "duration" for t in tags)
BASE_FIELDS = ("cik", "fiscal_year", "period", "account", "value", "unit", "status", "start", "end",
          "form", "filed", "accession", "filing_url", "taxonomy", "tag", "context_ref",
          "as_of", "catalog_version", "reported_units", "annual_value", "ytd_value", "ytd_start",
          "ytd_end", "ytd_accession", "ytd_filed", "ytd_filing_url", "reported_fp", "period_evidence")

BALANCE_FIELDS_V1 = ("balance_formula", "balance_inputs", "balance_control", "current_value", "noncurrent_value", "balance_check_tag",
                  "balance_check_assets", "balance_check_equity")
BALANCE_FIELDS = BALANCE_FIELDS_V1 + ("balance_check_redeemable",)
HISTORY_FIELDS = ("name_at_close", "control_report_date", "control_accession", "control_filing_url")
CASH_FIELDS = ("cash_check_tag", "cash_check_value")
ASSET_FIELDS = ("asset_check_tag", "asset_check_value", "balance_check_assets_tag")
PRE_SECTOR_FIELDS = BASE_FIELDS + BALANCE_FIELDS + HISTORY_FIELDS + CASH_FIELDS + ASSET_FIELDS
PRE_CHECK_FIELDS = PRE_SECTOR_FIELDS + COMPONENT_FIELDS + ("cumulative_value",)
CHECK_FIELDS_V1 = ("reported_fy", "submissions_end", "ytd_submissions_end",
                "original_ytd_value", "original_ytd_accession", "original_ytd_filed",
                "original_ytd_filing_url", "original_ytd_component_inputs",
                "statement_caption", "statement_tag", "statement_file", "statement_row",
                "prior_statement_file", "prior_statement_row", "prior_statement_tag", "reported_value",
                "reported_tag", "value_evidence", "source_check", "quality_flag", "comparative_value",
                "comparative_accession", "comparative_filed", "comparative_url",
                "balance_file", "balance_report", "balance_layout", "balance_capitalization")
CONFIRMATION_FIELDS = ("ytd_tag", "confirmation_tag", "confirmation_accession", "confirmation_filed",
                       "confirmation_ytd_accession", "confirmation_ytd_filed")
POSTERIOR_FIELDS = ("posterior_value", "posterior_unit", "posterior_tag", "posterior_form",
                    "posterior_accession", "posterior_filed", "posterior_url", "posterior_reports")
RECOVERY_FIELDS = ("sales_proof", "prior_sales_proof", "sales_basis_start", "sales_basis_value",
                   "original_proof", "balance_corroboration", "quarter_sale") + POSTERIOR_FIELDS
CHECK_FIELDS = CHECK_FIELDS_V1 + CONFIRMATION_FIELDS + RECOVERY_FIELDS
FIELDS_V1 = PRE_CHECK_FIELDS + CHECK_FIELDS_V1
FIELDS_V3 = FIELDS_V1 + CONFIRMATION_FIELDS
ENTITY_FIELDS = ("entity_evidence",)
FIELDS = FIELDS_V3 + RECOVERY_FIELDS + ENTITY_FIELDS
CALCULATED = ("calculado_q4", "calculado_acumulados", "calculado_balance", "calculado_componentes")


def statement_filings(block, forms=FORMS):
    keys = ("accessionNumber", "form", "reportDate", "filingDate")
    for accession, form, end, filed in zip(*(block[k] for k in keys), strict=True):
        if form in forms and end and filed and accession:
            yield accession, form, end, filed


def annual_filings(block):
    return (row for row in statement_filings(block) if row[1] in ("10-K", "10-K/A"))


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
    period_evidence: str | None = None
    reported_fp: str | None = None
    transition_end: str | None = None
    starts: dict = field(default_factory=dict)
    excluded_amendments: tuple = ()
    reported_fy: int | None = None
    headlines: dict = field(default_factory=dict)
    original_filed: str | None = None
    original_end: str | None = None
    balance_line: object | None = None
    face_values: dict = field(default_factory=lambda: defaultdict(set))
    prior_amounts: dict = field(default_factory=lambda: defaultdict(set))
    earlier_versions: tuple = field(default=(), repr=False, compare=False)


def filing_url(cik, accession):
    folder = accession.replace("-", "")
    return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{folder}/{accession}-index.htm"


def confirm_amended_period(original, amendment, focus):
    """Use the original quarter only for an amendment with the same exact duration contexts."""
    original_keys = focus[original.accession]
    if len(original_keys) != 1 or amendment.form != "10-Q/A" or original.filed >= amendment.filed:
        return False
    year, quarter = next(iter(original_keys))
    if (quarter not in ("Q1", "Q2", "Q3") or focus[amendment.accession] != {(year, "FY")}
            or amendment.end != original.end):
        return False
    for account in ("net_income", "operating_income", "revenue"):
        def inputs(report):
            return {(tag, start) for tag, unit, start, _ in report.entries.get(account, ())
                    if unit == "USD" and start}

        contexts = inputs(original)
        if not contexts or contexts != inputs(amendment):
            continue
        lengths = {(date.fromisoformat(original.end) - date.fromisoformat(start)).days + 1
                   for _, start in contexts}
        required = {"Q1": ("Q1",), "Q2": ("Q2", "H1"), "Q3": ("Q3", "9M")}[quarter]
        if all(lengths & allowed_lengths(window) for window in required):
            amendment.reported_fp = "FY"
            amendment.period_evidence = (
                f"10-Q/A con fp=FY. El 10-Q {original.accession} indica {quarter} y tiene el mismo "
                f"cierre, ejercicio y periodos USD para {account}. Importes solo de la enmienda."
            )
            return True
    return False


def verify_fiscal_years(groups, errors, reports):
    """Check the fiscal label against the issuer's actual sequence of 10-K closes.

    A 10-Q can state the calendar year instead of the fiscal year. Move it only
    with two consecutive annual labels and an exact YTD context in that 10-Q.
    Resolve this before grouping duplicate period labels.
    """
    annual = {y: group[0] for (y, p), group in groups.items()
              if p == "FY" and len(group) == 1 and (y, p) not in errors}
    invalid = {y for y, report in annual.items() if abs(int(report.end[:4]) - y) > 1}
    ordered = sorted(set(annual) - invalid)
    invalid.update(y for i, left in enumerate(ordered) for right in ordered[i + 1:]
                   if annual[left].end >= annual[right].end for y in (left, right))
    for year in invalid:
        errors[year, "FY"] = "cronologia_incompatible"
        del annual[year]

    def consecutive(year):
        if year not in annual or year + 1 not in annual:
            return False
        days = date.fromisoformat(annual[year + 1].end) - date.fromisoformat(annual[year].end)
        return days.days in allowed_lengths("FY")

    last_close = max((r.end for r in reports if r.form == "10-K"), default=None)

    def checked_year(year, period, report):
        if report.form != "10-Q":
            return year
        prior = max((y for y, a in annual.items() if a.end < report.end), default=None)
        if prior is None or year == prior + 1:
            return year
        # An actual subsequent 10-K takes precedence over extrapolating an old
        # naming convention, including years when an issuer changes that convention.
        if consecutive(prior):
            neighbor = prior + 1
        elif annual[prior].end == last_close and year <= prior and consecutive(prior - 1):
            neighbor = prior - 1
        else:
            return year
        close = date.fromisoformat(annual[prior].end)
        days = (date.fromisoformat(report.end) - close).days
        window = {"Q1": "Q1", "Q2": "H1", "Q3": "9M"}[period]
        if not possible_length(window, days):
            return year
        start = (close + timedelta(days=1)).isoformat()
        if days not in allowed_lengths(window):
            supporting = {entry[0] for key in CALENDAR_FACTS for entry in report.entries.get(key, ())
                          if entry[1:3] == ("USD", start)}
            if len(supporting) < 2 or not consecutive(prior):
                return year
        for key in CALENDAR_FACTS:
            fact = select_value(report, key, start)
            if fact["status"] == "observado":
                report.period_evidence = (
                    f"10-Q con ejercicio declarado {year}. Ejercicio verificado {prior + 1} "
                    f"por cierres de {prior} ({annual[prior].accession}) y {neighbor} "
                    f"({annual[neighbor].accession}) y contexto {fact['tag']} en USD "
                    f"del {start} al {report.end} ({window})."
                )
                return prior + 1
        return year

    corrected = defaultdict(list)
    for (year, period), group in groups.items():
        for report in group:
            target = checked_year(year, period, report)
            corrected[target, period].append(report)
    return corrected


def conflicting_closes(calendar):
    """A quarter must lie between annual boundaries and follow earlier quarters."""
    annual = [(year, r.end) for (year, p), r in calendar.items() if p == "FY"]
    quarters = sorted(key for key in calendar if key[1] != "FY")
    conflicts = set()
    outside = defaultdict(set)

    def openings(key):
        report = calendar[key]
        close = date.fromisoformat(report.end)
        window = CUMULATIVE[QUARTERS.index(key[1])]
        return {start for k in CALENDAR_FACTS for _, unit, start, _ in report.entries.get(k, ())
                if unit == "USD" and start and possible_length(window, (close - date.fromisoformat(start)).days + 1)}

    for key in quarters:
        year, fp = key
        end = calendar[key].end
        if (abs(year - int(end[:4])) > 1 or
                any((end <= close if prior < year else end >= close) for prior, close in annual)):
            conflicts.add(key)
            continue
        prior = calendar.get((year - 1, "FY"))
        current = calendar.get((year, "FY"))
        if current and (date.fromisoformat(current.end) - date.fromisoformat(end)).days >= 364:
            conflicts.add(key)
            outside[year].update(openings(key))
            continue
        # A later 10-Q may still report on the old calendar. Its H1
        # or 9M start links it to the excluded quarter, even if the
        # individual quarter happens to end in the new fiscal year.
        if year in outside and openings(key).intersection(outside[year]):
            conflicts.add(key)
            continue
        if prior and current and not current.transition_end:
            previous = date.fromisoformat(prior.end)
            if not possible_length("FY", (date.fromisoformat(current.end) - previous).days):
                continue
            # A March balance marked Q3 in a December year remains unsafe
            # even if Q1 and Q2 are absent. Do not infer the replacement
            # period, or reject a genuinely atypical retail duration.
            days = (date.fromisoformat(end) - previous).days
            if any(q != fp and possible_length(window, days)
                   for q, window in (("Q1", "Q1"), ("Q2", "H1"), ("Q3", "9M"))):
                conflicts.add(key)
    # If the annual boundaries do not settle the conflict, don't choose a side.
    remaining = [k for k in quarters if k not in conflicts]
    for i, left in enumerate(remaining):
        for right in remaining[i + 1:]:
            if calendar[left].end >= calendar[right].end:
                conflicts.update((left, right))
    # Only surviving closes can establish the span of an open year.
    by_year = defaultdict(list)
    for key in remaining:
        if key not in conflicts:
            by_year[key[0]].append(key)
    for keys in by_year.values():
        first, last = (date.fromisoformat(calendar[k].end) for k in (keys[0], keys[-1]))
        if (last - first).days >= 364:
            conflicts.update((keys[0], keys[-1]))
    return conflicts


def transition_report(prior, bridge, current):
    """Use a short 10-KT only as an evidenced boundary between full annual reports."""
    if not prior.filed < bridge.filed < current.filed:
        return None
    first = date.fromisoformat(prior.end) + timedelta(days=1)
    new_start = date.fromisoformat(bridge.end) + timedelta(days=1)
    if not 0 < (new_start - first).days < 364:
        return None
    if (date.fromisoformat(current.end) - date.fromisoformat(bridge.end)).days not in allowed_lengths("FY"):
        return None
    # Both adjacent reports must supply the same monetary concept with the
    # precise start date. A change in reported fiscal labels alone is insufficient.
    for key in ("revenues_total", "contract_revenue", "net_sales", "operating_income", "net_income"):
        short = select_value(bridge, key, first.isoformat())
        full = select_value(current, key, new_start.isoformat())
        if short["status"] == full["status"] == "observado":
            break
    else:
        return None
    evidence = (f"Cambio de ejercicio. 10-KT {bridge.accession} del {first} al {bridge.end}. "
                f"Inicio del ejercicio completo {new_start} verificado en {current.accession}.")
    return bridge.end, evidence


def transition_boundaries(groups, transitions, errors, reports, taxonomy, anchors, rejected):
    """Keep a quarter from an old calendar out of the new full year."""
    for (year, period), annual in groups.items():
        if period != "FY" or len(annual) != 1 or (year, period) in errors:
            continue
        previous = groups.get((year - 1, "FY"), [])
        if len(previous) != 1 or (year - 1, "FY") in errors:
            continue
        prior, current = previous[0], annual[0]
        candidates = [r for r in transitions if prior.end < r.end < current.end]
        if not candidates:
            confirmed = comparative_boundary(groups, year, errors, prior, current, reports, taxonomy, anchors)
        elif len(candidates) == 1 and candidates[0].form == "10-KT":
            confirmed = transition_report(prior, candidates[0], current)
        else:
            continue
        if not confirmed:
            continue
        current.transition_end, evidence = confirmed
        boundary = date.fromisoformat(current.transition_end)
        new_start = boundary + timedelta(days=1)
        current.period_evidence = " ".join(filter(None, (current.period_evidence, evidence)))
        for quarter in QUARTERS[:3]:
            items = groups.get((year, quarter), [])
            window = {"Q1": "Q1", "Q2": "H1", "Q3": "9M"}[quarter]
            # A fiscal change can leave two 10-Qs carrying the same fiscal
            # label. A quarter of the old year cannot be a quarter of the new one.
            original_count = len(items)
            original = items[0] if original_count == 1 else None
            items[:] = [r for r in items if possible_length(
                window, (date.fromisoformat(r.end) - boundary).days)]
            if len(items) == 1 and (original_count > 1 or (not candidates and quarter == "Q1")):
                if not any(select_value(items[0], k, new_start.isoformat())["status"] == "observado"
                           for k in CALENDAR_FACTS):
                    items.clear()
            if original_count and not items:
                errors[year, quarter] = "fuera_ejercicio_transicion"
                if original:
                    original.period_evidence = evidence
                    rejected[year, quarter] = original
            for item in items:
                item.period_evidence = " ".join(filter(None, [item.period_evidence, evidence]))


def fiscal_reports(facts, filings, as_of, statement_index=None, *, accepted_at=None, controls=()):
    """Identify one filing per fiscal close, independently of the accounts requested."""
    reports = {a: Report(a, form, end, filed, defaultdict(list)) for a, form, end, filed in filings
               if form in FORMS and filed <= as_of and end <= filed}
    focus = defaultdict(set)
    anchors = {tag for k in CALENDAR_FACTS for tag in ACCOUNTS[k][2]}
    identities = filing_identities(facts, {a: (r.form, r.end, r.filed) for a, r in reports.items()},
                                   accepted_at, anchors, statement_index)
    # Isolate these records until the ordinary calendar is closed. They
    # cannot replace a selected report or make its fiscal label ambiguous.
    supplements = {a: Report(a, reports[a].form, reports[a].end, reports[a].filed, defaultdict(list))
                   for a in identities}
    for taxonomy, concepts in facts["facts"].items():
        for tag, concept in concepts.items():
            accounts = TAG_ACCOUNTS.get(tag, ()) if taxonomy == "us-gaap" else ()
            balance_tag = bool(statement_index) and taxonomy == "us-gaap" and tag in SOURCE_TAGS
            for unit, observations in concept["units"].items():
                for fact in observations:
                    report = reports.get(fact.get("accn"))
                    if not report or fact.get("end") != report.end or fact.get("filed") != report.filed:
                        continue
                    if fact.get("segment") or fact.get("scenario") or fact.get("val") is None:
                        continue
                    period = fact.get("fp")
                    if report.accession in identities:
                        identity = identities[report.accession]
                        if (fact.get("form"), str(fact.get("fy")), period) != (
                                identity.form, str(identity.year), identity.focus):
                            continue
                        report = supplements[report.accession]
                    else:
                        allowed = ("FY",) if report.form.startswith("10-K") else ("Q1", "Q2", "Q3", "FY")
                        if fact.get("form") != report.form or period not in allowed or fact.get("fy") is None:
                            continue
                        focus[report.accession].add((int(fact["fy"]), period))
                    if balance_tag and unit == "USD" and not fact.get("start"):
                        report.face_values[tag].add(Decimal(str(fact["val"])))
                    for account in accounts:
                        report.entries[account].append((tag, unit, fact.get("start"), fact["val"]))

    # A transition report is neither a calendar FY nor a duplicate 10-K.
    transitions = [r for r in reports.values() if r.form.startswith("10-KT")]
    quarterly_transitions = [r for r in reports.values() if r.form.startswith("10-QT")]
    for r in transitions + quarterly_transitions:
        del reports[r.accession]
    by_close = defaultdict(list)
    for report in reports.values():
        if not report.form.endswith("/A") or any(k in ORIGINAL_ACCOUNTS for k in report.entries):
            by_close[report.form[:4], report.end].append(report)

    by_period = defaultdict(list)
    disputed = defaultdict(list)
    amendments = []
    errors = {}
    for (form, end), group in by_close.items():
        originals = [r for r in group if r.form == form]
        if form == "10-K" and len(originals) == 1:
            # A Part III amendment can contain only historical compensation
            # performance (NetIncomeLoss), sometimes with a second scale.
            # It cannot replace a full financial statement for this period.
            original = originals[0]
            if "assets" in original.entries and any(k in original.entries for k in CALENDAR_FACTS):
                isolated = [r for r in group if r.form.endswith("/A")
                            and set(r.entries) <= {"net_income", "profit_loss", "income_common", "nci_income"}]
                if isolated:
                    group = [r for r in group if r not in isolated]
                    for r in group:
                        r.excluded_amendments = tuple(sorted(a.accession for a in isolated))
        if form == "10-Q" and len(originals) == 1 and len(group) > 1:
            for report in group:
                if confirm_amended_period(originals[0], report, focus):
                    focus[report.accession] = focus[originals[0].accession]
        keys = set().union(*(focus[r.accession] for r in group))
        # A 10-Q tagged FY is never an annual report. Keep it apart until the
        # neighboring filings establish the exact boundaries of the quarter.
        if form == "10-Q" and any(fp == "FY" for _, fp in keys):
            if len(keys) == 1 and len(group) == 1 and len(originals) == 1:
                disputed[next(iter(keys))[0]].append(originals[0])
            else:
                for key in keys:
                    if key[1] != "FY":
                        errors[key] = "ejercicio_ambiguo"
            continue
        if len(keys) > 1 and len(originals) == 1 and all(len(focus[r.accession]) == 1 for r in group):
            amendments.append((group, keys, originals[0]))
            continue
        if not originals or len(keys) != 1:
            for key in keys:
                errors[key] = "ejercicio_ambiguo"
            continue
        key = next(iter(keys))
        selected, proof = latest_submission([(r.accession, r.form, r.filed) for r in group], accepted_at)
        if not selected:
            errors[key] = "filing_ambiguo"
        else:
            report = reports[selected]
            report.reported_fy = key[0]
            report.original_filed = originals[0].filed
            if proof:
                report.period_evidence = " ".join(filter(None, (report.period_evidence, proof)))
            by_period[key].append(report)
    # Evaluate every disputed amendment against the same undisputed
    # calendar, independent of filing order or which page was loaded first.
    resolved = []
    for group, keys, original in amendments:
        acc, timing = latest_submission([(r.accession, r.form, r.filed) for r in group], accepted_at)
        key, proof = None, None
        if acc:
            selected = reports[acc]
            selected.original_filed = original.filed
            key, proof = amended_focus(group, focus, selected, by_period, errors, anchors, reports.values(), transitions)
        resolved.append((key, keys, acc, proof, timing))
    for key, keys, acc, proof, timing in resolved:
        if not key:
            for k in keys:
                errors[k] = "ejercicio_ambiguo"
            continue
        selected = reports[acc]
        selected.reported_fy, selected.reported_fp = next(iter(focus[acc]))
        selected.period_evidence = " ".join(filter(None, (proof, timing)))
        by_period[key].append(selected)
    by_period = confirm_annual_sequence(by_period, errors, anchors, transitions)
    by_period = reconcile_annual_labels(by_period, errors, anchors, reports.values(), transitions)
    rejected = missing_annual_context(by_period, errors, anchors, reports.values(), transitions, focus)
    by_period = verify_fiscal_years(by_period, errors, reports.values())
    by_period = confirm_quarter_sequence(by_period, errors, anchors, reports.values(), transitions)
    transition_boundaries(by_period, transitions, errors, reports.values(), facts["facts"].get("us-gaap", {}),
                          anchors, rejected)
    calendar = {}
    for key, group in by_period.items():
        if len(group) == 1 and key not in errors:
            calendar[key] = group[0]
        elif len(group) == 1 and errors.get(key) == "cronologia_incompatible":
            rejected[key] = group[0]
        else:
            errors.setdefault(key, "ejercicio_ambiguo")
    for year, candidates in disputed.items():
        key = (year, "Q1")
        if key in calendar or key in errors or len(candidates) != 1:
            continue
        candidate = candidates[0]
        if confirm_first_quarter(calendar, year, candidate, reports.values()):
            calendar[key] = candidate
    restore_quarter_closes(facts, reports, calendar, errors, focus, rejected)
    for key in conflicting_closes(calendar):
        errors[key] = "cronologia_incompatible"
        rejected[key] = calendar.pop(key)
    sequence = [*reports.values(), *transitions, *quarterly_transitions]
    events = {end for end, filed, _ in controls if filed <= as_of}
    taxonomy = facts["facts"].get("us-gaap", {})
    recover_quarters(calendar, errors, rejected, sequence, focus, taxonomy, anchors | {"GrossProfit"},
                     FLOW_TAGS, events, conflicting_closes)
    if supplements:
        recover_supplements(calendar, errors, rejected, sequence, focus, taxonomy, anchors,
                            events, conflicting_closes, identities, supplements)
    empty = {a: r for a, r in reports.items() if r.form == "10-K" and not focus[a] and not r.entries}
    dates = annual_dates(facts, empty, statement_index)
    if dates:
        proposed = {}
        for acc, (year, end) in dates.items():
            report = empty[acc]
            proposed[acc] = Report(acc, "10-K", end, report.filed, defaultdict(list), original_end=report.end,
                                   reported_fy=year, reported_fp="FY")
        for tag, concept in taxonomy.items():
            accounts = TAG_ACCOUNTS.get(tag, ())
            for unit, observations in concept.get("units", {}).items():
                for fact in observations:
                    report = proposed.get(fact.get("accn"))
                    if (not report or fact.get("end") != report.end or fact.get("val") is None
                            or fact.get("segment") or fact.get("scenario")):
                        continue
                    if statement_index and tag in SOURCE_TAGS and unit == "USD" and not fact.get("start"):
                        report.face_values[tag].add(Decimal(str(fact["val"])))
                    for account in accounts:
                        report.entries[account].append((tag, unit, fact.get("start"), fact["val"]))
        recover_annual_dates(calendar, errors, rejected, sequence, focus, taxonomy, anchors,
                             events, conflicting_closes, proposed)
    transitions_at = {r.end for r in (*transitions, *quarterly_transitions)}
    corroborate_periods(calendar, errors, facts, ACCOUNTS, CALENDAR_FACTS, QUARTERS, period_start,
                        events=events | transitions_at)
    # Earlier versions can veto a residual. They never supply a missing
    # fact to the selected filing. Check every submission at this close.
    for key, report in calendar.items():
        if not report.form.endswith("/A"):
            continue
        family = [r for r in reports.values() if r.end == report.end and r.form[:4] == report.form[:4]]
        last, _ = latest_submission([(r.accession, r.form, r.filed) for r in family], accepted_at)
        if last == report.accession and all(focus[r.accession] == {key} and
                                            r.reported_fp in (None, key[1]) for r in family):
            report.earlier_versions = tuple(sorted((r for r in family if r is not report),
                                                   key=lambda r: (r.filed, r.accession)))
    index_represented_periods(calendar, facts, CONCEPTS, period_start)
    if statement_index:
        for (year, fp), report in calendar.items():
            starts = {period: period_start(calendar, year, period, report.end)
                      for period, which in REPORT_PERIOD.items() if which == fp}
            for version in (report, *report.earlier_versions):
                attach_headlines(version, starts, statement_index, facts["cik"], focus[version.accession],
                                 resolved=(year, fp), facts=facts)
    return calendar, errors, rejected


def restore_quarter_closes(facts, reports, calendar, errors, focus, rejected):
    """Recover an incorrect Submissions close only from corroborated, same-accession XBRL contexts."""
    pending = {r.accession: r for r in reports.values() if r.form == "10-Q" and not r.entries}
    if not pending:
        return
    concepts = facts["facts"].get("us-gaap", {})
    candidates = defaultdict(list)
    unconfirmed = defaultdict(list)
    for item in concepts.get("Assets", {}).get("units", {}).get("USD", []):
        report = pending.get(item.get("accn"))
        end = item.get("end")
        period = item.get("fp")
        if (not report or not end or end == report.end or end > report.filed or item.get("start")
                or item.get("form") != report.form or item.get("filed") != report.filed
                or period not in ("Q1", "Q2", "Q3") or not str(item.get("fy")).isdigit()
                or item.get("segment") or item.get("scenario") or item.get("val") is None):
            continue
        year = int(item["fy"])
        key = (year, period)
        prior = calendar.get((year - 1, "FY"))
        # A cover-page DEI fact can reserve a fiscal key at the filing date.
        # Only reconsider that same empty report at its own undisputed key.
        if (key in errors or (key in calendar and calendar[key] is not report)
                or (focus[report.accession] and focus[report.accession] != {key})
                or any(r is report and k != key for k, r in calendar.items())
                or not prior or prior.form != "10-K"
                or not prior.end < end or not prior.filed < report.filed
                or any(r is not report and r.end in (report.end, end) for r in reports.values())):
            continue
        window = {"Q1": "Q1", "Q2": "H1", "Q3": "9M"}[period]
        start = period_start(calendar, year, period, end)
        annual_start = period_start(calendar, year, window, end)
        if not start or not annual_start:
            continue
        proposed = Report(report.accession, report.form, end, report.filed, defaultdict(list),
                          original_end=report.end)
        context = (report.accession, report.form, report.filed, end)
        labels = set()
        for tag, concept in concepts.items():
            keys = TAG_ACCOUNTS.get(tag, ())
            if not keys:
                continue
            for unit, observations in concept["units"].items():
                for fact in observations:
                    if ((fact.get("accn"), fact.get("form"), fact.get("filed"), fact.get("end")) != context
                            or fact.get("segment") or fact.get("scenario") or fact.get("val") is None):
                        continue
                    labels.add((str(fact.get("fy")), fact.get("fp")))
                    for account in keys:
                        proposed.entries[account].append((tag, unit, fact.get("start"), fact["val"]))
        if labels != {(str(year), period)}:
            continue
        assets = select_value(proposed, "assets", None)
        total = select_value(proposed, "_balance_total", None)
        if (assets["status"] != "observado" or total["status"] != "observado"
                or Decimal(assets["value"]) != Decimal(total["value"])):
            continue
        if period == "Q1":
            adjacent = calendar.get((year, "Q2"))
            if not adjacent or not report.filed < adjacent.filed:
                continue
            next_start = period_start({key: proposed}, year, "Q2", adjacent.end)
            if not next_start or period_start(calendar, year, "H1", adjacent.end) != annual_start:
                continue
            parts = ((proposed, start), (adjacent, next_start), (adjacent, annual_start))
        else:
            previous = "Q1" if period == "Q2" else "Q2"
            adjacent = calendar.get((year, previous))
            if not adjacent or not adjacent.filed < report.filed:
                continue
            if period_start(calendar, year, "Q1" if previous == "Q1" else "H1", adjacent.end) != annual_start:
                continue
            parts = ((adjacent, annual_start), (proposed, start), (proposed, annual_start))
        if adjacent.form != "10-Q":
            continue
        for account in CALENDAR_FACTS:
            inputs = [select_value(r, account, since) for r, since in parts]
            if (all(v["status"] == "observado" for v in inputs) and len({v["tag"] for v in inputs}) == 1
                    and any(Decimal(v["value"]) for v in inputs)
                    and Decimal(inputs[0]["value"]) + Decimal(inputs[1]["value"]) == Decimal(inputs[2]["value"])):
                proposed.period_evidence = (
                    f"Cierre de Submissions {report.end}. Cierre XBRL {end} verificado por balance, "
                    f"10-K {prior.accession} y acumulados de {inputs[0]['tag']} en USD "
                    f"de {report.accession} y {adjacent.accession}."
                )
                candidates[key].append(proposed)
                break
        else:
            unconfirmed[key].append((report, end))
    for key, group in candidates.items():
        if len(group) == 1 and sum(r.accession == group[0].accession for g in candidates.values() for r in g) == 1:
            calendar[key] = group[0]
            # The label above was checked against every mapped fact on the
            # restored close. Do not lose it just because the *old* date in
            # Submissions had no facts. The presentation still has to agree
            # with this issuer, accession, duration and exact USD amounts.
            focus[group[0].accession].add(key)
    for key, group in unconfirmed.items():
        if len(group) != 1 or key in candidates:
            continue
        report, end = group[0]
        if any(r.accession == report.accession for r in calendar.values() if r is not report):
            continue
        # Keep the filing discoverable, without using its disputed close
        # as the next quarter's opening or interpreting 0 + 0 as proof.
        calendar.pop(key, None)
        report.period_evidence = (f"Cierre de Submissions {report.end}. El balance XBRL del {end} "
                                  "no tiene una conciliación suficiente de los acumulados.")
        errors[key] = "cierre_sin_confirmar"
        rejected[key] = report


def confirm_first_quarter(calendar, year, candidate, reports):
    """Resolve an FY-coded 10-Q only with independent period evidence available by the cutoff."""
    previous = calendar.get((year - 1, "FY"))
    second = calendar.get((year, "Q2"))
    if not previous or not second or previous.form != "10-K" or second.form != "10-Q":
        return False
    if not (previous.end < candidate.end < second.end and previous.filed < candidate.filed < second.filed):
        return False
    if any(previous.end < r.end < second.end and r is not candidate for r in reports):
        return False
    start = period_start(calendar, year, "Q1", candidate.end)
    if not start or start != period_start(calendar, year, "H1", second.end):
        return False
    next_start = period_start({(year, "Q1"): candidate}, year, "Q2", second.end)
    if not next_start:
        return False
    # The same monetary concept must identify Q1, the standalone Q2 and
    # the first half in this issuer's own USD disclosures. No estimates.
    for key in CALENDAR_FACTS:
        first = select_value(candidate, key, start)
        quarter = select_value(second, key, next_start)
        half = select_value(second, key, start)
        if (all(v["status"] == "observado" for v in (first, quarter, half))
                and first["tag"] == quarter["tag"] == half["tag"]
                and Decimal(first["value"]) + Decimal(quarter["value"]) == Decimal(half["value"])):
            candidate.reported_fp = "FY"
            candidate.period_evidence = (
                f"10-Q con fp=FY verificado como T1 por fechas y T1 + T2 = semestre "
                f"({first['tag']}, USD). 10-K previo {previous.accession}, "
                f"10-Q T1 {candidate.accession}, 10-Q T2 {second.accession}"
            )
            return True
    return False


def period_start(calendar, year, period, end):
    # Require adjacent fiscal closings, not an inferred start based on duration alone.
    current = calendar.get((year, REPORT_PERIOD[period]))
    if current and current.end == end and period in current.starts:
        return current.starts[period][0]
    if period in CUMULATIVE:
        previous = calendar.get((year - 1, "FY"))
    else:
        previous = calendar.get((year, QUARTERS[QUARTERS.index(period) - 1]))
    if previous is None:
        return None
    annual = calendar.get((year, "FY"))
    boundary = annual.transition_end if annual and period in CUMULATIVE else None
    close = date.fromisoformat(boundary or previous.end)
    days = (date.fromisoformat(end) - close).days
    if days in allowed_lengths(period):
        return (close + timedelta(days=1)).isoformat()
    return None


def select_value(report, account, start):
    if account == "bank_income":
        return component_value(report, start, select_value)
    entries = report.entries.get(account, ())
    if account == "revenue":
        confirmed = {since: line.tag for since, line in report.headlines.items()}
        entries = [x for x in entries if x[0] not in PRESENTED_TOTALS or x[0] == confirmed.get(x[2])]
    matching = [x for x in entries if x[2] == start]
    if not matching:
        return {"status": "periodo_incompatible" if entries else "cuenta_ausente"}
    units = ", ".join(sorted({x[1] for x in matching}))
    usd = [x for x in matching if x[1] == "USD"]
    if not usd:
        return {"status": "unidad_incompatible", "reported_units": units}
    evidence = {}
    if account == "revenue":
        # The consolidated US GAAP total is a different economic concept
        # from contract income and net sales. Never rank amounts by size.
        # Keep all facts for the chosen tag so conflicting totals stay missing.
        totals = [x for x in usd if x[0] == "Revenues"]
        primary = [x for x in usd if x[0] != TAX_INCLUSIVE]
        bank = [x for x in usd if x[0] == BANK_TOTAL]
        # Fees from customer contracts can be only part of noninterest income.
        # Keep them in the explicit account, never promote them to bank-wide revenue.
        financial = all(
                any(x[1] == "USD" and x[2] == start for x in report.entries.get(k, ()))
                for k in ("net_interest", "noninterest_income"))
        if not totals and not bank and financial:
            return {"status": "solo_componente_bancario", "reported_units": units}
        line = report.headlines.get(start)
        verified_total = (line and line.layout and '"filing_focus"' in line.layout
                          and not financial and line.tag in SEPARATE_SERIES
                          and all(Decimal(str(x[3])) == Decimal(line.amount) for x in bank))
        if line and (line.tag in ("Revenues", BANK_TOTAL) or not (bank or financial) or verified_total):
            evidence = attribution(line)
            if line.tag in SALES:
                evidence.update(sales_proof=line.layout,
                                value_evidence=("Única partida de ingresos en el cálculo del emisor. Se cotejaron "
                                                "la línea de resultados, las deducciones y la utilidad neta."
                                                if "sole_source" in json.loads(line.layout) else
                                                "Ingreso principal conciliado con la relación de cálculo del emisor."
                                                if "calculation" in json.loads(line.layout) else
                                                "Ingreso principal conciliado con gastos y utilidad operativa."
                                                if "operating" in json.loads(line.layout) else
                                                "Ventas del estado principal conciliadas con costo y utilidad bruta."))
            if line.quarters == "1" and line.focus[1] == "FY":
                evidence["value_evidence"] = "Concepto del estado anual con un importe etiquetado para T4."
            if line.layout and '"filing_focus"' in line.layout:
                note = (evidence.get("value_evidence") or "Renglón del estado principal cotejado con el XBRL del emisor.")
                source = json.loads(line.layout)["filing_focus"]
                if source["rival"]:
                    note += f" Se conserva {source['rival']} en su serie propia."
                if line.focus != (line.fy, line.fp):
                    note += (f" La portada XBRL y Company Facts confirman {' '.join(line.focus)}."
                             f" El índice de presentación indicaba {line.fy} {line.fp}.")
                evidence["value_evidence"] = note
            if line.tag in SALES and (others := sorted({x[0] for x in usd if x[0] in SEPARATE_SERIES})):
                evidence["value_evidence"] += " Se conservan en series separadas " + ", ".join(others) + "."
            usd = [x for x in usd if x[0] == line.tag]
        else:
            # A regulated service can disclose both customer revenue and
            # operating revenue. Without a matching statement, even a single
            # eligible tag may cover only part of the issuer's activity.
            candidates = report.entries.get("revenue", ())
            if len({Decimal(str(x[3])) for x in candidates if x[1:3] == ("USD", start)}) > 1:
                evidence["quality_flag"] = "Varias bases de ingresos sin confirmación del renglón principal"
            usd = totals or bank or primary or usd
    if len({Decimal(str(x[3])) for x in usd}) > 1:
        return {"status": "valor_ambiguo", "reported_units": units}
    tags = tuple(REVENUE_LABELS) if account == "revenue" else CONCEPTS[account][2]
    tag, unit, _, value = min(usd, key=lambda x: tags.index(x[0]))
    if tag in ("Revenues", BANK_TOTAL) and account in ("revenue", "revenues_total", "bank_total"):
        # Some banks put a partial amount in a note under the general
        # Revenues tag. An explicit income-statement total takes priority.
        facing = report.headlines.get(start)
        if ((not facing or facing.tag != tag) and "net_interest" in report.entries
                and "noninterest_income" in report.entries):
            interest = select_value(report, "net_interest", start)
            other = select_value(report, "noninterest_income", start)
            if (interest["status"] == other["status"] == "observado" and
                    Decimal(str(value)) != Decimal(interest["value"]) + Decimal(other["value"])):
                evidence["quality_flag"] = " · ".join(filter(None, (evidence.get("quality_flag"), BANK_DIFFERENCE)))
    return {"status": "observado", "tag": tag, "taxonomy": "us-gaap", "value": str(value),
            "unit": unit, "reported_units": units, **evidence}


def verify_assets(row, report):
    """Accept the current subtotal only if it exhausts the entire reported balance."""
    if row["status"] != "cuenta_ausente" or "current_assets" not in report.entries:
        return
    current = select_value(report, "current_assets", None)
    total = select_value(report, "_balance_total", None)
    if current["status"] != "observado" or total["status"] != "observado":
        return
    if "_noncurrent_assets" in report.entries:
        other = select_value(report, "_noncurrent_assets", None)
        if other["status"] != "observado" or Decimal(other["value"]) != 0:
            return
    if Decimal(current["value"]) == Decimal(total["value"]) >= 0:
        row.update(current, asset_check_tag=total["tag"], asset_check_value=total["value"])


def verify_cash(row, report):
    """Use reported Cash only with independent evidence that equivalents add nothing."""
    if row["status"] != "cuenta_ausente" or "_cash_only" not in report.entries:
        return
    cash = select_value(report, "_cash_only", None)
    if cash["status"] != "observado" or Decimal(cash["value"]) < 0:
        return
    if "_equivalents" in report.entries:
        check = select_value(report, "_equivalents", None)
        if check["status"] != "observado" or Decimal(check["value"]) != 0:
            return
    else:
        # Cash <= unrestricted cash plus equivalents <= the wider cash-flow total.
        # Equality of both endpoints identifies the requested amount at filed precision.
        check = select_value(report, "_cash_including_restricted", None)
        if check["status"] != "observado" or Decimal(check["value"]) != Decimal(cash["value"]):
            return
        if "_restricted" in report.entries:
            restricted = select_value(report, "_restricted", None)
            if restricted["status"] != "observado" or Decimal(restricted["value"]) != 0:
                return
    row.update(cash, cash_check_tag=check["tag"], cash_check_value=check["value"])


def liability_total(row, amounts, taxonomy, unit):
    """Check the complete split against both sides of the same balance sheet.

    Equity is a cross-check only, never a substitute for reported liabilities.
    Use one declared noncurrent subtotal or one fixed set of line items. Never
    search combinations of tags to make the numbers fit.
    """
    if not unit or row["status"] not in ("observado", "observado_ifrs", "cuenta_ausente", "sin_concepto_ifrs"):
        return
    if "current" not in amounts or "noncurrent" not in amounts:
        return
    current, noncurrent = amounts["current"], amounts["noncurrent"]
    parts = [current, *noncurrent]
    if any(value < 0 for _, value in parts):
        return
    long_term = sum(value for _, value in noncurrent)
    candidate = current[1] + long_term
    if not all(k in amounts for k in ("assets", "total", "equity")):
        return
    assets, total, equity = (amounts[k] for k in ("assets", "total", "equity"))
    # Temporary equity is presented outside both liabilities and permanent equity.
    redeemable = amounts.get("redeemable")
    separate = redeemable[1] if redeemable else Decimal(0)
    if separate < 0 or assets[1] != total[1] or assets[1] != candidate + equity[1] + separate:
        return
    row.update(balance_formula=" + ".join(tag for tag, _ in parts),
               balance_inputs=json.dumps({tag: str(v) for tag, v in parts}, separators=(",", ":")),
               current_value=str(current[1]), noncurrent_value=str(long_term),
               balance_check_redeemable=str(separate) if redeemable else None,
               balance_check_assets_tag=assets[0], balance_check_tag=equity[0], balance_check_equity=str(equity[1]), balance_check_assets=str(assets[1]))
    if row["value"] is None:
        row.update(status="calculado_balance", unit=unit, reported_units=unit, value=str(candidate),
                   taxonomy=taxonomy, tag=None, balance_control="Calculado y conciliado")
    else:
        row["balance_control"] = ("Coincide" if Decimal(row["value"]) == candidate
                                  else "Diferencia con el desglose")


def face_liabilities(row, report):
    """Confirm all lines in an identified liability section, not a subset of them."""
    line = report.balance_line
    plan = json.loads(line.layout)
    entries = report.face_values
    tags = [CURRENT, *plan["parts"]]
    equity, redeemable = plan["equity"], plan["redeemable"]
    # Class amounts, where individually reported, only cross-check the
    # outside equity. Every liability line must still be an entity-wide fact.
    classes = "stock_classes" in plan
    required = set(plan["rows"])
    if classes:
        required.discard(redeemable)
        separate = stock_class_total(plan["stock_classes"])
        if separate is None:
            return
    else:
        separate = None
    if (not valid_layout(plan, tags, equity, separate if classes else redeemable) or
            not all(len(entries.get(k, ())) == 1 for k in required)
            or (equity not in (EQUITY, CONSOLIDATED_PARTNERS) and any(entries.get("MinorityInterest", ())))
            or not independent_equity(entries, redeemable, separate)):
        return

    def source(key):
        return key, next(iter(entries[key]))

    checks = {t: str(source(t)[1]) for t in sorted(TEMPORARY_EQUITY.intersection(entries) - {redeemable})}
    other = capital_tag(entries)
    if other != equity:
        # Keep the equity line actually presented. A supplemental consolidated
        # total must agree exactly and there must be no separate minority line.
        if not other or other != CONSOLIDATED.get(equity) or entries[other] != entries[equity]:
            return
        checks[other] = str(source(other)[1])
    if subtotal := corroborated_subtotal(plan, {k: source(k)[1] for k in tags}):
        # Equality of the detail and a final line alone is insufficient.
        # A true separate amount must remain an addend even if it happens
        # to equal the sum of the other lines.
        outside = separate if classes else (source(redeemable)[1] if redeemable else Decimal(0))
        check_total = sum(source(t)[1] for t in tags[:-1]) + source(equity)[1] + outside
        if check_total == source(TOTAL)[1] == source("Assets")[1]:
            checks[subtotal] = str(source(subtotal)[1])
            tags.pop()
    amounts = {"assets": source("Assets"), "total": source(TOTAL), "current": source(CURRENT),
               "noncurrent": [source(k) for k in tags[1:]], "equity": source(equity)}
    if redeemable:
        amounts["redeemable"] = (redeemable, separate) if classes else source(redeemable)
    if plan["capital"]:
        capital = source(CAPITALIZATION)[1]
        if capital != (amounts["equity"][1] + amounts["noncurrent"][0][1]
                       + (amounts["redeemable"][1] if redeemable else 0)):
            return
    liability_total(row, amounts, "us-gaap", "USD")
    if row.get("balance_inputs"):
        row.update(balance_file=attribution(line)["statement_file"], balance_report=line.report,
                   balance_layout=line.layout, balance_capitalization=str(capital) if plan["capital"] else None,
                   balance_corroboration=json.dumps(checks, separators=(",", ":")) if checks else None)


def us_liabilities(row, report):
    if row["status"] not in ("cuenta_ausente", "observado") or "current_liabilities" not in report.entries:
        return
    if report.balance_line:
        if '"filing_focus"' in report.balance_line.layout:
            from balance_focus import EXPLANATION, supported
            candidate = row.copy()
            face_liabilities(candidate, report)
            if candidate.get("balance_inputs") and supported(report.balance_line, candidate, report.face_values):
                row.update(candidate, value_evidence=EXPLANATION)
                return
        else:
            face_liabilities(row, report)
            if row.get("balance_inputs"):
                return
    entries = report.entries
    if "_noncurrent_liabilities" in entries:
        noncurrent = ["_noncurrent_liabilities"]
    elif "long_term_debt" in entries and "_other_noncurrent" in entries:
        if "_tax_and_other" in entries and "_other_only" in entries:
            # Two separate face lines. Lease detail may be included in them.
            noncurrent = ["long_term_debt", "_tax_and_other", "_other_only"]
        else:
            noncurrent = ["long_term_debt", "_other_noncurrent"]
            noncurrent.extend(k for k in ("_operating_lease", "_finance_lease") if k in entries)
    elif "long_term_debt" in entries and "_other_than_debt" in entries:
        # Only when the detailed lines are unavailable. The ex-debt tag can
        # repeat an individual line from the notes and omit lease obligations.
        noncurrent = ["long_term_debt", "_other_than_debt"]
    elif "_debt_with_leases" in entries and "_other_noncurrent" in entries:
        # Debt already includes leases. Never add the individual notes again.
        noncurrent = ["_debt_with_leases", "_other_noncurrent"]
        if "_other_only" in entries and "_deferred_tax" in entries:
            noncurrent.append("_deferred_tax")
    elif not any(k in entries for k in ("long_term_debt", "_debt_with_leases", "_operating_lease",
                                         "_finance_lease", "_other_than_debt", "_other_noncurrent", "_deferred_tax")):
        # A current subtotal may be the entire liability side. The independent
        # asset, equity and balance checks below must still tie to the dollar.
        noncurrent = []
    else:
        return
    amounts = {"noncurrent": []}
    roles = [("current", "current_liabilities"), ("assets", "assets"), ("total", "_balance_total"),
             ("equity", "total_equity" if "total_equity" in entries else "equity")]
    roles.extend(("noncurrent", k) for k in noncurrent)
    if "_redeemable" in entries:
        roles.append(("redeemable", "_redeemable"))
    for role, account in roles:
        value = select_value(report, account, None)
        if role == "assets":
            verify_assets(value, report)
        if value["status"] != "observado":
            return
        pair = (value["tag"], Decimal(value["value"]))
        if role == "noncurrent":
            amounts[role].append(pair)
        else:
            amounts[role] = pair
    liability_total(row, amounts, "us-gaap", "USD")


def preceding_amount(current, ytd):
    """Use a re-presented amount only with an exact same-filing context.

    For a bank, recompute the entire independently reconciled subtotal or
    reject the mix. Never combine individual operands from the two filings.
    """
    prior = current.prior_amounts
    if not prior:
        return ytd
    bank = ytd.get("component_inputs")
    inputs = json.loads(bank) if bank else {ytd["tag"]: ytd["value"]}
    if not any(t in prior and prior[t] != {Decimal(n)} for t, n in inputs.items()):
        return ytd
    updated = {}
    for tag, original in inputs.items():
        values = prior.get(tag, ())
        if len(values) != 1 or None in values:
            return None
        value, = values
        if different_scale(value, Decimal(original)):
            return None
        updated[tag] = str(value)
    if bank:
        amount = verified_bank_sum(updated)
        if amount is None:
            return None
        if amount == Decimal(ytd["value"]):
            return ytd
        return ytd | {"value": str(amount), "component_inputs": json.dumps(updated, separators=(",", ":"))}
    return ytd | {"value": updated[ytd["tag"]]}


def unchanged_accumulations(row, current, previous, first, total, ytd):
    """Require the same facts in every version before using an amended cumulative amount."""
    if previous.filed >= (current.original_filed or current.filed):
        return None
    account = row["account"]

    def parts(item):
        values = json.loads(item["component_inputs"]) if item.get("component_inputs") else {item["tag"]: item["value"]}
        return {k: Decimal(v) for k, v in values.items()}

    evidence = []
    for report, chosen in ((current, total), (previous, ytd)):
        if report.original_end or (report.form.endswith("/A") and not report.earlier_versions):
            return None
        if report is current:
            for version in (report, *report.earlier_versions):
                for tag, number in parts(ytd).items():
                    if tag in version.prior_amounts and version.prior_amounts[tag] != {number}:
                        return None
        for version in report.earlier_versions:
            known = select_value(version, account, first)
            if (known["status"] != chosen["status"] or known.get("quality_flag") or chosen.get("quality_flag")
                    or parts(known) != parts(chosen)):
                return None
            if report is current and any(unit == "USD" and since == row["start"]
                                         for _, unit, since, _ in version.entries.get(account, ())):
                return None
        if report.earlier_versions:
            evidence.append(", ".join(f"{r.form} {r.accession} ({r.filed})"
                                      for r in (*report.earlier_versions, report)))
    return "Acumulados sin cambios entre original y enmienda. " + " · ".join(evidence) if evidence else None


def confirm_revenue_basis(row, first, total, ytd, calendar, facts, filings):
    """Prove both original cumulative amounts on one basis, without substituting a later amount.

    A new revenue label is not evidence of equivalence. Require two distinct
    next-year originals to repeat the exact FY and nine-month amounts under
    one common tag for the original intervals. Reject any conflicting version.
    """
    tags = {total["tag"], ytd["tag"]}
    if (len(tags) != 2 or not tags <= REVENUE_COMPARISONS or total.get("quality_flag")
            or ytd.get("quality_flag") or not Decimal(total["value"]) > Decimal(ytd["value"]) > 0):
        return None
    year, cutoff = row["fiscal_year"], row["as_of"]
    sequence = [(y, p, calendar.get((y, p))) for y in (year, year+1) for p in ("Q3", "FY")]
    for y, fp, report in sequence:
        if (not report or report.form != ("10-K" if fp == "FY" else "10-Q")
                or report.reported_fy != y or report.reported_fp not in (None, fp)
                or report.original_end or report.transition_end
                or ("net_interest" in report.entries and "noninterest_income" in report.entries)):
            return None
    prior, closing, next_q, next_k = (r for _, _, r in sequence)
    if (not one_year(prior, next_q) or not one_year(closing, next_k)
            or not prior.end <= prior.filed < closing.end <= closing.filed < next_q.end
            or not next_q.end <= next_q.filed < next_k.end <= next_k.filed <= cutoff):
        return None
    submissions = {(a, form, filed): end for a, form, end, filed in filings
                   if form in FORMS and end <= filed <= cutoff}
    for _, _, report in sequence:
        if sum(end == report.end and form.startswith(report.form)
               for (_, form, _), end in submissions.items()) != 1:
            return None
    if any(form.startswith("10-KT") and first <= end <= next_k.end
           for (_, form, _), end in submissions.items()):
        return None

    amounts = {closing.end: Decimal(total["value"]), prior.end: Decimal(ytd["value"])}
    labels = defaultdict(set)
    concepts = facts["facts"].get("us-gaap", {})
    for tag in REVENUE_BASES:
        for item in concepts.get(tag, {}).get("units", {}).get("USD", ()):
            acc, form, day = item.get("accn"), item.get("form"), item.get("filed")
            end = item.get("end")
            if ((acc, form, day) not in submissions or item.get("segment") or item.get("scenario")
                    or item.get("val") is None):
                continue
            if item.get("start") == row["start"] and end == closing.end:
                return None  # a separate Q4 disclosure must not be displaced
            if item.get("start") != first or end not in amounts:
                continue
            if Decimal(str(item["val"])) != amounts[end]:
                return None
            if (acc, end) in ((next_k.accession, closing.end), (next_q.accession, prior.end)):
                if str(item.get("fy")) != str(year+1) or item.get("fp") != ("FY" if end == closing.end else "Q3"):
                    return None
                labels[end].add(tag)
    common = tags & labels[closing.end] & labels[prior.end]
    if len(common) != 1:
        return None
    concept, = common
    return dict(ytd_tag=ytd["tag"], confirmation_tag=concept,
                confirmation_accession=next_k.accession, confirmation_filed=next_k.filed,
                confirmation_ytd_accession=next_q.accession, confirmation_ytd_filed=next_q.filed,
                value_evidence=(f"Importes originales del anual y nueve meses confirmados bajo {concept} "
                                f"en 10-K {next_k.accession} y 10-Q {next_q.accession}."),
                quality_flag="Cambio de etiqueta verificado en dos comparativos posteriores")


def declared_sale(row, current, first, total, facts):
    """A separate quarter can use the *same* headline as its own filing's YTD.

    The entire arithmetic proof is for the cumulative amount. The individual
    quarter is a distinct, directly reported fact. Never overwrite it with
    the residual if the two disagree.
    """
    tag = total["tag"]
    units = (facts or {}).get("facts", {}).get("us-gaap", {}).get(tag, {}).get("units", {})
    direct = [(unit, f) for unit, items in units.items() for f in items
              if f.get("accn") == current.accession and f.get("start") == row.get("start")
              and f.get("end") == current.end and f.get("val") is not None
              and not f.get("segment") and not f.get("scenario")]
    if not direct:
        return False
    line = current.headlines.get(first)
    if line and line.layout and '"sole_source"' in line.layout:
        from statement_evidence import exclusive_controls
        if not exclusive_controls(line, row["start"], current.end, facts["facts"]["us-gaap"]):
            row["status"] = "ventas_individuales_sin_confirmar"
            return True
    values = {Decimal(str(i["val"])) for unit, i in direct}
    if (not line or line.tag != tag or first >= row["start"] or len(values) != 1
            or any((unit, i.get("form"), i.get("filed"), str(i.get("fy")), i.get("fp"))
                   != ("USD", line.form, line.filed, *line.focus) for unit, i in direct)
            or any(not v.is_finite() or v < 0 or v == Decimal(total["value"]) != 0 for v in values)):
        row["status"] = "ventas_individuales_sin_confirmar"
        return True
    row.update(total)
    row.update(value=str(values.pop()), sales_basis_start=first, sales_basis_value=total["value"],
               value_evidence="Trimestre reportado con la misma etiqueta del ingreso acumulado verificado en este informe.")
    return True


def derive_quarter(row, current, previous, first, *, calendar=None, facts=None, filings=()):
    """Residual only for additive monetary concepts with matching annual and YTD facts."""
    fourth = row["period"] == "Q4"
    if (not first or not previous or current.form.removesuffix("/A") != ("10-K" if fourth else "10-Q")
            or previous.form.removesuffix("/A") != "10-Q"):
        return
    amended = current.form.endswith("/A") or previous.form.endswith("/A")
    if amended:
        row["status"] = "acumulado_enmendado_sin_confirmar"
    if (current.accession == previous.accession or not (first < previous.end <= previous.filed <= current.filed)
            or previous.end >= current.end):
        return
    account = row["account"]
    total = select_value(current, account, first)
    ytd = select_value(previous, account, first)
    required = "calculado_componentes" if account == "bank_income" else "observado"
    if account == "revenue" and total.get("tag") in SALES:
        # A direct disclosure takes priority. Any residual across amendments
        # still needs identical facts in every version of both reports.
        if declared_sale(row, current, first, total, facts):
            return
    if total["status"] != required:
        if fourth:
            row.update(total)
        return
    if not amended and account == "revenue" and ytd["status"] == "observado" and total["tag"] != ytd["tag"]:
        if match_disclosure(row, current, previous, first, total, ytd, facts, filings):
            return
        # A duplicate tag can bridge the two reports only when it represents
        # exactly the selected headline amount at BOTH dates.
        for key in ("revenues_total", "bank_total", "contract_revenue", "net_sales", "contract_revenue_incl_tax"):
            a, b = select_value(current, key, first), select_value(previous, key, first)
            if (a["status"] == b["status"] == "observado"
                    and Decimal(a["value"]) == Decimal(total["value"])
                    and Decimal(b["value"]) == Decimal(ytd["value"])):
                # A bridge must use one and the same raw concept. Do not
                # carry another concept's statement proof into the result.
                if total["tag"] in SALES or ytd["tag"] in SALES:
                    total = {**a, "value_evidence": (
                        f"{a['tag']} coincide con el ingreso principal en ambos acumulados.")}
                    ytd = b
                else:
                    total.update(a)
                    ytd.update(b)
                break
    confirmation = None
    if (calendar and fourth and account == "revenue" and not amended and ytd["status"] == "observado"
            and ytd["tag"] != total["tag"]):
        confirmation = confirm_revenue_basis(row, first, total, ytd, calendar, facts, filings)
    if ytd["status"] != required or (ytd["tag"] != total["tag"] and not confirmation):
        row["status"] = "sin_base_q4_compatible" if fourth else "sin_acumulados_compatibles"
        return
    if amended:
        proof = unchanged_accumulations(row, current, previous, first, total, ytd)
        if not proof:
            return
        row["value_evidence"] = proof
        if previous.form.endswith("/A") and previous.period_evidence:
            row["period_evidence"] = " ".join(dict.fromkeys(filter(None, (
                row.get("period_evidence"), previous.period_evidence))))
    row.update(annual_value=total["value"] if fourth else None,
               cumulative_value=total["value"], ytd_value=ytd["value"], ytd_start=first,
               ytd_end=previous.end, ytd_accession=previous.accession, ytd_filed=previous.filed,
               ytd_submissions_end=previous.original_end,
               ytd_filing_url=filing_url(row["cik"], previous.accession))
    chosen = preceding_amount(current, ytd)
    if chosen is None:
        row["status"] = "acumulado_previo_ambiguo"
        return
    if chosen is not ytd:
        row.update(original_ytd_value=ytd["value"], original_ytd_accession=previous.accession,
                   original_ytd_filed=previous.filed, original_ytd_filing_url=row["ytd_filing_url"],
                   original_ytd_component_inputs=ytd.get("component_inputs"),
                   ytd_value=chosen["value"], ytd_accession=current.accession, ytd_filed=current.filed,
                   ytd_filing_url=filing_url(row["cik"], current.accession),
                   value_evidence="Se restó el acumulado anterior presentado en el mismo informe.")
    difference = Decimal(total["value"]) - Decimal(chosen["value"])
    if (account in ("revenue", "revenues_total", "contract_revenue", "net_sales", "goods_sales", "service_sales",
                    "contract_revenue_incl_tax", "bank_total", "bank_income") and difference < 0):
        row["status"] = "ingreso_t4_no_verificado" if fourth else "ingreso_trimestral_no_verificado"
        return
    row.update(total)
    if amended and proof not in (row.get("value_evidence") or ""):
        row["value_evidence"] = " ".join(filter(None, (proof, row.get("value_evidence"))))
    if confirmation:
        row.update(confirmation)
    if account == "bank_income":
        row["ytd_component_inputs"] = chosen["component_inputs"]
    if account == "revenue":
        for field in ("statement_tag", "statement_file", "statement_row", "sales_proof"):
            row[f"prior_{field}"] = ytd.get(field)
        if ytd.get("quality_flag"):
            row["quality_flag"] = " · ".join(dict.fromkeys(filter(
                None, (row.get("quality_flag"), ytd["quality_flag"]))))
    row.update(status="calculado_q4" if fourth else "calculado_acumulados", value=str(difference))


def check_repeated_annual(row, current, previous, first):
    """A 10-K may tag the full year again as the last three months.

    Use the exact annual residual only when the repeated amount is nonzero,
    the nine months are nonzero and the same concept spans both accumulated
    intervals. Never scale a number, infer a value from a trend or force a
    match to the sum of Q1/Q2/Q3. Preserve the standalone source as well.
    """
    if not Decimal(row["value"]) or current.form != "10-K" or previous.form != "10-Q":
        return
    result = {"account": row["account"], "cik": row["cik"], "period": "Q4"}
    derive_quarter(result, current, previous, first)
    if (result.get("status") != "calculado_q4" or not Decimal(result["ytd_value"])
            or Decimal(row["value"]) != Decimal(result["annual_value"])):
        return
    if result["tag"] != row["tag"] and (
            row["account"] != "revenue" or result.get("statement_tag") != result["tag"]):
        row["quality_flag"] = "T4 repite el importe anual con otra etiqueta"
        return
    original = row["value"], row["tag"]
    row.update(result, reported_value=original[0], reported_tag=original[1],
               value_evidence="El dato de T4 repite el importe anual. Se usó el anual menos nueve meses.")


def check_quarter_scales(rows, facts, filings, calendar, as_of):
    """Don't subtract cumulative amounts across a documented scale conflict.

    Inspect the inputs even for a standalone quarter request. A matching
    statement identifies the scale of the headline, not the scale of any
    other revenue concept. A later comparative is a veto only, never a
    replacement for the filed amount.
    """
    targets = defaultdict(list)
    reports = {r.accession: r for r in calendar.values()}
    for row in rows:
        if row["status"] not in ("calculado_q4", "calculado_acumulados"):
            continue
        for prefix, field in (("", "cumulative_value"), ("ytd_", "ytd_value")):
            acc, end = row[prefix + "accession"], row[prefix + "end"]
            report = reports[acc]
            start = row["ytd_start"]
            if row["account"] == "bank_income":
                inputs = json.loads(row[prefix + "component_inputs"])
            else:
                inputs = {row[prefix + "tag"] or row["tag"]: row[field]}
            for tag, amount in inputs.items():
                key = (tag, start, end)
                targets[key].append((row, report, Decimal(amount)))
    if not targets:
        return

    eligible = {(a, f, day): end for a, f, end, day in filings
                if f in ("10-K", "10-Q") and end <= day <= as_of}
    later = defaultdict(lambda: defaultdict(set))
    concepts = facts["facts"].get("us-gaap", {})
    for tag in {key[0] for key in targets}:
        for item in concepts.get(tag, {}).get("units", {}).get("USD", ()):
            start, end = item.get("start"), item.get("end")
            if (tag, start, end) not in targets:
                continue
            acc, form, day = item.get("accn"), item.get("form"), item.get("filed")
            if (end < eligible.get((acc, form, day), "") and item.get("val") is not None
                    and not item.get("segment") and not item.get("scenario")):
                later[tag, start, end, form][day, acc].add(Decimal(str(item["val"])))

    def discard(row, detail):
        row.update(dict.fromkeys(CONFIRMATION_FIELDS))
        row.update(status="escala_acumulados_incompatible", value=None, tag=None, unit=None,
                   sales_proof=None, prior_sales_proof=None, quality_flag=None,
                   value_evidence=f"Cálculo descartado. {detail}")

    for (tag, start, end), uses in targets.items():
        for row, report, amount in uses:
            if row["value"] is None:
                continue
            candidates = later.get((tag, start, end, report.form.split("/")[0]))
            if candidates:
                day, acc = max(candidates)
                amounts = candidates[day, acc]
                if (day > report.filed and len(amounts) == 1 and sum(d == day for d, _ in candidates) == 1
                        and different_scale(amount, next(iter(amounts)))):
                    discard(row, f"Escala de {tag} al {end} distinta en {report.accession} y {acc}.")
                    continue
            if tag not in REVENUE_BASES or report.end != end:
                continue
            line = report.headlines.get(start)
            if line and Decimal(line.amount) == amount:
                continue
            for other, unit, since, value in report.entries.get("revenue", ()):
                if (other != tag and unit == "USD" and since == start
                        and different_scale(amount, Decimal(str(value)))):
                    discard(row, f"Escalas de {tag} y {other} incompatibles en {report.accession}.")
                    break


def extract_statements(cik, facts, filings, years, accounts, as_of, periods=PERIODS, *,
                       statement_index=None, accepted_at=None, controls=()):
    if not facts.get("cik"):
        return missing_rows(cik, years, accounts, as_of, "cik_no_verificable", periods)
    if int(facts["cik"]) != int(cik):
        return missing_rows(cik, years, accounts, as_of, "cik_incompatible", periods)
    filings = tuple(filings)
    calendar, errors, rejected = fiscal_reports(facts, filings, as_of, statement_index,
                                               accepted_at=accepted_at, controls=controls)
    rows = []
    for year in years:
        for period in periods:
            key = (year, REPORT_PERIOD[period])
            report = calendar.get(key)
            if not report:
                default = "sin_10k_identificado" if key[1] == "FY" else "sin_10q_identificado"
                gaps = missing_rows(cik, [year], accounts, as_of, errors.get(key, default), [period])
                if key in rejected:
                    item = rejected[key]
                    for gap in gaps:
                        gap.update(form=item.form, filed=item.filed, accession=item.accession, end=item.end,
                                   filing_url=filing_url(cik, item.accession), reported_fp=item.reported_fp or key[1],
                                   period_evidence=item.period_evidence)
                rows.extend(gaps)
                continue
            start = period_start(calendar, year, period, report.end)
            url = filing_url(cik, report.accession)
            evidence = report.period_evidence
            if report.excluded_amendments:
                note = "Enmienda con resultados aislados, sin estados completos. " + ", ".join(report.excluded_amendments)
                evidence = " ".join(filter(None, (evidence, note)))
            prior = calendar.get((year, "Q1")) if period == "Q2" else None
            for account in accounts:
                row = empty_row(cik, year, account, as_of, "cuenta_ausente", period)
                row.update(end=report.end, form=report.form, filed=report.filed,
                           accession=report.accession, filing_url=url,
                           submissions_end=report.original_end,
                           reported_fp=report.reported_fp or key[1], reported_fy=str(report.reported_fy or year),
                           period_evidence=evidence)
                duration = ACCOUNTS[account][1] == "duration"
                if duration and prior and prior.period_evidence and not evidence:
                    row["period_evidence"] = prior.period_evidence
                if duration and period in report.starts:
                    row["period_evidence"] = " ".join(filter(None, (row["period_evidence"], report.starts[period][1])))
                if duration and not start:
                    row["status"] = "inicio_anual_no_verificado" if period == "FY" else "inicio_trimestral_no_verificado"
                else:
                    row["start"] = start if duration else None
                    row.update(select_value(report, account, row["start"]))
                    if account == "liabilities":
                        us_liabilities(row, report)
                    elif account == "cash":
                        verify_cash(row, report)
                    elif account == "assets":
                        verify_assets(row, report)
                    check_q4 = period == "Q4" and row["status"] == "observado"
                    if period in ("Q2", "Q3", "Q4") and duration and (row["status"] == "periodo_incompatible" or check_q4):
                        position = QUARTERS.index(period)
                        first = period_start(calendar, year, CUMULATIVE[position], report.end)
                        previous = calendar.get((year, QUARTERS[position-1]))
                        if previous and first and period_start(calendar, year, CUMULATIVE[position-1], previous.end) == first:
                            if check_q4:
                                check_repeated_annual(row, report, previous, first)
                            else:
                                derive_quarter(row, report, previous, first, calendar=calendar, facts=facts,
                                               filings=filings)
                                if row.get("ytd_start") and row["value"] is not None:
                                    for part, i in ((report, position), (previous, position - 1)):
                                        source = part.starts.get(CUMULATIVE[i])
                                        if (source and source[1].startswith(SHARED_START)
                                                and source[1] not in (row["period_evidence"] or "")):
                                            row["period_evidence"] = " ".join(filter(None, (
                                                row["period_evidence"], source[1])))
                rows.append(row)
    check_quarter_scales(rows, facts, filings, calendar, as_of)
    return rows


def extract_annual(cik, facts, filings, years, accounts, as_of):
    return extract_statements(cik, facts, filings, years, accounts, as_of, ("FY",))
