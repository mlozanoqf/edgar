"""Financial statement concepts that must retain their own economic definitions."""
from decimal import Decimal
import json

BANK_TOTAL = "RevenuesNetOfInterestExpense"
PRETAX = "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"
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
    "credit_provision": ("Provisión para pérdidas crediticias y otras", "duration", ("ProvisionForLoanLeaseAndOtherLosses",)),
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
    "_after_provision": ("", "duration", ("InterestIncomeExpenseAfterProvisionForLoanLoss",)),
}
BANK_SUM = "InterestIncomeExpenseNet + NoninterestIncome"
SECTOR_ACCOUNTS["bank_income"] = (
    "Ingresos bancarios (margen + otros)", "duration", ("InterestIncomeExpenseNet", "NoninterestIncome")
)


def verified_bank_sum(inputs):
    """An explicitly labelled subtotal, not a substitute for an issuer's reported total."""
    net = Decimal(inputs["InterestIncomeExpenseNet"])
    other = Decimal(inputs["NoninterestIncome"])
    expense = Decimal(inputs["NoninterestExpense"])
    before_tax = Decimal(inputs[PRETAX])
    if "InterestIncomeExpenseAfterProvisionForLoanLoss" in inputs:
        after = Decimal(inputs["InterestIncomeExpenseAfterProvisionForLoanLoss"])
        if ("ProvisionForLoanLeaseAndOtherLosses" in inputs
                and net - Decimal(inputs["ProvisionForLoanLeaseAndOtherLosses"]) != after):
            return None
    else:
        after = net - Decimal(inputs["ProvisionForLoanLeaseAndOtherLosses"])
    if after + other - expense != before_tax:
        return None
    return net + other


def component_value(report, start, select):
    """Each component must be a unique USD fact from this exact filing and interval."""
    if not all(k in report.entries for k in ("net_interest", "noninterest_income")):
        return {"status": "cuenta_ausente"}
    controls = ("net_interest", "noninterest_income", "noninterest_expense", "pretax")
    inputs = {}
    for key in controls:
        result = select(report, key, start)
        if result["status"] != "observado":
            return result
        inputs[result["tag"]] = result["value"]
    check = select(report, "_after_provision", start)
    provision = select(report, "credit_provision", start)
    if check["status"] in ("cuenta_ausente", "periodo_incompatible"):
        check = provision
    elif provision["status"] == "observado":
        inputs[provision["tag"]] = provision["value"]
    elif provision["status"] not in ("cuenta_ausente", "periodo_incompatible"):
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
