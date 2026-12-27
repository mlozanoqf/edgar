"""Financial statement concepts that must retain their own economic definitions."""
from decimal import Decimal
import json

BANK_TOTAL = "RevenuesNetOfInterestExpense"
PRETAX = "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"
PRETAX_BEFORE_INVESTMENTS = "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments"
LOAN_PROVISION = "ProvisionForLoanLossesExpensed"
PROVISION = "ProvisionForLoanLeaseAndOtherLosses"
AFTER_PROVISION = "InterestIncomeExpenseAfterProvisionForLoanLoss"
BANK_DIFFERENCE = "Ingresos sin renglón principal confirmado, distintos del margen más otros ingresos"
CASH_TOTAL = "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"

# No ticker or industry lookup. An account is offered only if the actual filings support it.
SECTOR_ACCOUNTS = {
    "bank_cash": ("Caja y saldos en bancos", "instant", ("CashAndDueFromBanks",)),
    "interest_deposits": ("Depósitos en bancos que generan intereses", "instant", ("InterestBearingDepositsInBanks",)),
    "deposits": ("Depósitos recibidos", "instant", ("Deposits",)),
    "cash_only": ("Efectivo sin equivalentes", "instant", ("Cash",)),
    "restricted_total": ("Efectivo y equivalentes restringidos", "instant", ("RestrictedCashAndCashEquivalents",)),
    "cash_with_restrictions": ("Efectivo y equivalentes, incluidos los restringidos", "instant", (CASH_TOTAL,)),
    "nci_equity": ("Capital de participaciones no controladoras", "instant", ("MinorityInterest",)),
    "partners_capital": ("Capital de los socios", "instant", ("PartnersCapital",)),
    "members_equity": ("Capital de los miembros", "instant", ("MembersEquity",)),
    "real_estate_net": ("Inversión inmobiliaria neta", "instant", ("RealEstateInvestmentPropertyNet",)),
    "regulatory_assets": ("Activos regulatorios", "instant", ("RegulatoryAssets",)),
    "regulatory_liabilities": ("Pasivos regulatorios", "instant", ("RegulatoryLiabilities",)),
    "bank_total": ("Ingresos después de gastos por intereses", "duration", (BANK_TOTAL,)),
    "net_interest": ("Margen de intereses", "duration", ("InterestIncomeExpenseNet",)),
    "noninterest_income": ("Ingresos distintos de intereses", "duration", ("NoninterestIncome",)),
    "noninterest_expense": ("Gastos distintos de intereses", "duration", ("NoninterestExpense",)),
    "credit_provision": ("Provisión para pérdidas crediticias y otras", "duration", (PROVISION,)),
    "pretax": ("Resultado antes de impuestos de operaciones continuas", "duration", (PRETAX,)),
    "nci_income": ("Utilidad de participaciones no controladoras", "duration", ("NetIncomeLossAttributableToNoncontrollingInterest",)),
    "profit_loss": ("Utilidad neta consolidada", "duration", ("ProfitLoss",)),
    "premiums": ("Primas netas devengadas", "duration", ("PremiumsEarnedNet",)),
    "claims": ("Prestaciones y siniestros netos", "duration", ("PolicyholderBenefitsAndClaimsIncurredNet",)),
    "investment_income": ("Ingresos netos de inversiones", "duration", ("InvestmentIncomeNet",)),
    "lease_income": ("Ingresos por arrendamiento", "duration", ("LeaseIncome",)),
    "exploration": ("Gastos de exploración", "duration", ("ExplorationExpense",)),
    "income_common": ("Utilidad disponible para accionistas comunes", "duration", ("NetIncomeLossAvailableToCommonStockholdersBasic",)),
}
COMPONENT_FIELDS = ("component_formula", "component_inputs", "ytd_component_inputs")
COMPONENT_TAGS = {
    "_after_provision": ("", "duration", (AFTER_PROVISION,)),
    "_pretax_before_investments": ("", "duration", (PRETAX_BEFORE_INVESTMENTS,)),
    "_loan_provision": ("", "duration", (LOAN_PROVISION,)),
}
BANK_SUM = "InterestIncomeExpenseNet + NoninterestIncome"
SECTOR_ACCOUNTS["bank_income"] = (
    "Ingresos bancarios (margen + otros)", "duration", ("InterestIncomeExpenseNet", "NoninterestIncome")
)

# One definition, one series. These are independent of the filing calendar
# and remain available for any SIC with actual facts, including mixed panels.
ADDITIONAL = {
    "net_assets": ("Activos netos", "instant", ("AssetsNet",)),
    "partners_consolidated": ("Capital de socios con participación no controladora", "instant",
                              ("PartnersCapitalIncludingPortionAttributableToNoncontrollingInterest",)),
    "cash_investments": ("Efectivo, equivalentes e inversiones a corto plazo", "instant",
                         ("CashCashEquivalentsAndShortTermInvestments",)),
    "cash_federal_funds": ("Efectivo, equivalentes y fondos federales vendidos", "instant",
                           ("CashCashEquivalentsAndFederalFundsSold",)),
    "cash_equivalents": ("Equivalentes de efectivo", "instant", ("CashEquivalentsAtCarryingValue",)),
    "noncurrent_liabilities": ("Pasivos no circulantes", "instant", ("LiabilitiesNoncurrent",)),
    "goods_sales": ("Ventas netas de bienes", "duration", ("SalesRevenueGoodsNet",)),
    "service_sales": ("Ventas netas de servicios", "duration", ("SalesRevenueServicesNet",)),
    "goods_cost": ("Costo de bienes vendidos", "duration", ("CostOfGoodsSold",)),
    "goods_services_cost": ("Costo de bienes y servicios vendidos", "duration", ("CostOfGoodsAndServicesSold",)),
    "total_costs": ("Costos y gastos", "duration", ("CostsAndExpenses",)),
    "operating_costs": ("Costos y gastos operativos", "duration", ("OperatingCostsAndExpenses",)),
    "real_estate_revenue": ("Ingresos inmobiliarios netos", "duration", ("RealEstateRevenueNet",)),
    "operating_leases": ("Ingresos por arrendamientos operativos", "duration",
                         ("OperatingLeasesIncomeStatementLeaseRevenue",)),
    "regulated_revenue": ("Ingresos operativos regulados", "duration", ("RegulatedOperatingRevenue",)),
    "utility_revenue": ("Ingresos operativos regulados y no regulados", "duration",
                        ("RegulatedAndUnregulatedOperatingRevenue",)),
    "interest_revenue": ("Ingresos por intereses operativos", "duration", ("InterestIncomeOperating",)),
    "interest_dividends": ("Intereses y dividendos operativos", "duration", ("InterestAndDividendIncomeOperating",)),
    "investment_interest": ("Intereses de inversiones", "duration", ("InvestmentIncomeInterest",)),
    "fund_income": ("Resultado neto de inversiones", "duration", ("NetInvestmentIncome",)),
    "brokerage": ("Comisiones de intermediación", "duration", ("BrokerageCommissionsRevenue",)),
    "limited_partner_income": ("Resultado asignado a socios limitados", "duration",
                               ("NetIncomeLossAllocatedToLimitedPartners",)),
    "pretax_before_investments": ("Resultado antes de impuestos e inversiones por método de participación",
                                  "duration", (PRETAX_BEFORE_INVESTMENTS,)),
    "continuing_income": ("Resultado de operaciones continuas", "duration", ("IncomeLossFromContinuingOperations",)),
}
SECTOR_ACCOUNTS.update(ADDITIONAL)


def verified_bank_sum(inputs):
    """An explicitly labelled subtotal, not a substitute for an issuer's reported total."""
    controls = {PRETAX, PRETAX_BEFORE_INVESTMENTS}.intersection(inputs)
    charges = {PROVISION, LOAN_PROVISION}.intersection(inputs)
    if len(controls) != 1 or len(charges) > 1 or not charges and AFTER_PROVISION not in inputs:
        return None
    net = Decimal(inputs["InterestIncomeExpenseNet"])
    other = Decimal(inputs["NoninterestIncome"])
    expense = Decimal(inputs["NoninterestExpense"])
    before_tax = Decimal(inputs[controls.pop()])
    after = net - Decimal(inputs[charges.pop()]) if charges else Decimal(inputs[AFTER_PROVISION])
    if AFTER_PROVISION in inputs and Decimal(inputs[AFTER_PROVISION]) != after:
        return None
    if after + other - expense != before_tax:
        return None
    return net + other


def component_value(report, start, select):
    """Each component must be a unique USD fact from this exact filing and interval."""
    if not all(k in report.entries for k in ("net_interest", "noninterest_income")):
        return {"status": "cuenta_ausente"}
    controls = ("net_interest", "noninterest_income", "noninterest_expense", "pretax")
    missing = ("cuenta_ausente", "periodo_incompatible")

    def fallback(primary, alternative):
        # If the control is filed only on a cumulative basis, preserve that
        # evidence. An absent alternative must not suppress a verified
        # difference of two cumulative subtotals.
        if primary["status"] not in missing:
            return primary
        candidate = select(report, alternative, start)
        return primary if candidate["status"] == "cuenta_ausente" else candidate

    inputs = {}
    for key in controls:
        result = select(report, key, start)
        # Before equity-method earnings is a different pretax concept. It
        # can independently check this sum but never populate the pretax series.
        if key == "pretax":
            result = fallback(result, "_pretax_before_investments")
        if result["status"] != "observado":
            return result
        inputs[result["tag"]] = result["value"]
    check = select(report, "_after_provision", start)
    provision = select(report, "credit_provision", start)
    if check["status"] in missing:
        # Only an explicitly filed loan charge that closes the full identity.
        # An ambiguous or inconsistent broader provision stops the calculation.
        provision = fallback(provision, "_loan_provision")
        if provision["status"] != "cuenta_ausente":
            check = provision
    elif provision["status"] == "observado":
        inputs[provision["tag"]] = provision["value"]
    elif provision["status"] not in missing:
        return provision
    if check["status"] != "observado":
        return check
    inputs[check["tag"]] = check["value"]
    amount = verified_bank_sum(inputs)
    if amount is None:
        return {"status": "desglose_no_conciliado"}
    return {"value": str(amount), "status": "calculado_componentes", "tag": None, "unit": "USD",
            "taxonomy": "us-gaap", "reported_units": "USD", "component_formula": BANK_SUM,
            "component_inputs": json.dumps(inputs, separators=(",", ":"))}
