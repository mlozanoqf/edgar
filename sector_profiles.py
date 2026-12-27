"""Choose named, independent series for the entire selection, never per observation."""
from dataclasses import dataclass

from annual_data import ACCOUNTS, BASIC

# SEC SIC families determine which concepts can be offered first. No numerical
# rule in this module changes a fact, combines issuers or computes a total.
BANK = "Banca"
LENDING = "Crédito"
BROKER = "Intermediación financiera"
INSURANCE = "Seguros"
PROPERTY = "Inmobiliario"
INVESTMENT = "Fondos y otras inversiones"
UTILITIES = "Servicios públicos"
ENERGY = "Hidrocarburos"
MIXED = "Varios sectores"
GENERAL = "Empresas no financieras"
UNKNOWN = "Sin SIC"
LIFE = "Ciencias de la vida"
MINES = "Minería"
TECH = "Tecnología"
TRADE = "Comercio"
INDUSTRIAL = "Manufactura"
TRANSPORT = "Transporte"
CONSTRUCTION = "Construcción"
SERVICES = "Servicios"
MEDIA = "Comunicaciones"
HEALTH = "Servicios de salud"
AGRICULTURE = "Agricultura y pesca"
BLANK = "Sociedades de adquisición"


def industry(sic):
    code = str(sic).strip().zfill(4)
    if len(code) != 4 or not code.isdecimal() or code == "0000":
        return UNKNOWN
    if code == "6798" or code.startswith("65"):
        return PROPERTY
    if code.startswith(("283", "384")) or code == "8731":
        return LIFE
    if code.startswith(("737", "357", "367")):
        return TECH
    if code == "6770":
        return BLANK
    group = int(code[:2])
    for first, last, name in ((1, 9, AGRICULTURE), (15, 17, CONSTRUCTION), (20, 39, INDUSTRIAL),
                              (40, 47, TRANSPORT), (50, 59, TRADE), (70, 89, SERVICES)):
        if first <= group <= last:
            return HEALTH if group == 80 else name
    return {60: BANK, 61: LENDING, 62: BROKER, 63: INSURANCE, 64: INSURANCE, 48: MEDIA, 49: UTILITIES,
            13: ENERGY, 10: MINES, 12: MINES, 14: MINES, 67: INVESTMENT}.get(group, GENERAL)


def selection_profile(codes):
    families = {industry(c) for c in codes}
    return next(iter(families)) if len(families) == 1 else (MIXED if families else UNKNOWN)


PRIORITIES = {
    BANK: ("deposits", "bank_income", "credit_provision", "noninterest_expense", "interest_deposits", "pretax"),
    LENDING: ("net_interest", "credit_provision", "interest_revenue", "bank_income", "pretax"),
    BROKER: ("brokerage", "interest_dividends", "net_interest", "investment_income", "net_assets", "fund_income", "pretax"),
    INSURANCE: ("premiums", "claims", "investment_income", "pretax"),
    PROPERTY: ("real_estate_net", "real_estate_revenue", "lease_income", "operating_leases", "net_interest", "pretax"),
    INVESTMENT: ("net_assets", "investment_income", "fund_income", "investment_interest", "interest_dividends"),
    UTILITIES: ("utility_revenue", "regulated_revenue", "regulatory_assets", "regulatory_liabilities", "ppe"),
    ENERGY: ("exploration", "ppe", "partners_capital", "limited_partner_income"),
    MINES: ("exploration", "ppe", "inventory"),
    LIFE: ("research", "operating_expenses", "sga", "cash_investments"),
    TECH: ("research", "gross_profit", "operating_expenses", "sga"),
    TRADE: ("gross_profit", "inventory", "net_sales", "goods_cost", "sga"),
    INDUSTRIAL: ("gross_profit", "inventory", "ppe", "goods_cost", "sga"),
    TRANSPORT: ("ppe", "operating_costs", "long_term_debt"),
    CONSTRUCTION: ("inventory", "gross_profit", "receivables", "total_costs"),
    SERVICES: ("service_sales", "operating_expenses", "sga", "receivables"),
    MEDIA: ("ppe", "operating_expenses", "long_term_debt"),
    HEALTH: ("receivables", "operating_expenses", "total_costs"),
    AGRICULTURE: ("inventory", "ppe", "gross_profit", "goods_cost"),
    BLANK: ("operating_expenses", "sga", "investment_interest", "pretax"),
}
SOURCES = {
    INSURANCE: ("premiums",),
    PROPERTY: ("real_estate_revenue", "lease_income", "operating_leases"),
    UTILITIES: ("utility_revenue", "regulated_revenue"),
    INVESTMENT: ("investment_income", "fund_income", "investment_interest"),
    BROKER: ("brokerage", "interest_dividends"),
    LENDING: ("interest_revenue", "interest_dividends"),
}


# Offer an additional *named* series only in an otherwise vacant slot. In
# particular, interest earned on idle cash is never treated as sales.
SECONDARY = {
    BROKER: ("investment_income", "fund_income"),
    PROPERTY: ("net_interest", "interest_dividends"),
    UNKNOWN: ("fund_income",),
}


@dataclass(frozen=True)
class Selection:
    profile: str
    # Fixed size for comparisons. Even entirely unavailable slots count here.
    slots: tuple
    chosen: tuple
    priority: tuple


def choose_series(profile, amounts, issuers=None, *, coverage=None):
    """Pick once per query, using only counts from the requested companies and dates.

    A panel recommendation must retain every issuer represented by the
    original series, even if more companies report an alternative overall.
    """
    n = lambda k: int(amounts.get(k, 0))
    companies = lambda k: int((issuers or {}).get(k, 0))
    slots = list(BASIC)
    priorities = PRIORITIES.get(profile, ())

    def covers(key, candidate):
        return (companies(candidate) >= companies(key) and
                (coverage is None or coverage.get(key, set()) <= coverage.get(candidate, set())))

    def prefer(key, alternatives):
        possible = [a for a in alternatives if n(a) > n(key) and covers(key, a)]
        if possible:
            slots[BASIC.index(key)] = max(possible, key=lambda a: (companies(a), n(a)))

    if profile != MIXED:
        # Ownership and restrictions are distinct even when amounts happen to agree.
        equity_options = ["partners_capital", "members_equity", "total_equity", "partners_consolidated"]
        if profile == INVESTMENT:
            equity_options.append("net_assets")
        prefer("equity", equity_options)
        if not n(slots[2]):
            prefer("equity", ("net_assets",))
        prefer("net_income", ("profit_loss", "limited_partner_income") if n("partners_capital")
               else ("profit_loss",))
        if profile in (BANK, LENDING, BROKER):
            prefer("cash", ("bank_cash", "cash_federal_funds"))
        if not n(slots[3]):
            prefer("cash", ("bank_cash", "cash_only", "cash_with_restrictions", "cash_investments"))
        if not n(slots[3]):
            prefer("cash", ("cash_equivalents",))
        # These are two separate series, never a synthetic bank-wide revenue.
        bank = (profile in (BANK, LENDING, UNKNOWN) and n("net_interest") and n("noninterest_income")
                and n("net_interest") >= n("revenue") and n("noninterest_income") >= n("operating_income")
                and covers("revenue", "net_interest") and covers("operating_income", "noninterest_income"))
        if bank:
            slots[4:6] = ["net_interest", "noninterest_income"]
        else:
            # Use an issuer's actual revenue if present. A component is offered
            # by its own name only where no comparable revenue series exists.
            if not n("revenue"):
                prefer("revenue", SOURCES.get(profile, ()))
            if not n(slots[4]):
                prefer("revenue", SECONDARY.get(profile, ()))
            prefer("operating_income", ("pretax", "pretax_before_investments"))
    chosen = [k for k in slots if n(k)]
    if not chosen:
        chosen = [k for k in dict.fromkeys((*priorities, *ACCOUNTS)) if n(k)][:len(BASIC)]
    return Selection(profile, tuple(slots), tuple(chosen), priorities)


def plan_for(counts, codes):
    issuers = counts.issuers.to_dict() if "issuers" in counts else {}
    coverage = None
    if "issuer_ids" in counts:
        coverage = {key: set(ids.split(",")) for key, ids in counts.issuer_ids.dropna().items() if ids}
    return choose_series(selection_profile(codes), counts.available.to_dict(), issuers, coverage=coverage)
