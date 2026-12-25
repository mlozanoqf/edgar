"""Identify a complete liability section on a consolidated SEC balance sheet.

Only standard, explicitly recognized monetary liabilities qualify. The order
comes from SEC presentation data, the numbers from Company Facts. No subset
search, estimates or assets-minus-equity residuals.
"""
from collections import Counter
from decimal import Decimal, InvalidOperation
import json
import re

CURRENT = "LiabilitiesCurrent"
TOTAL = "LiabilitiesAndStockholdersEquity"
PARENT = "StockholdersEquity"
EQUITY = "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"
REDEEMABLE = "RedeemableNoncontrollingInterestEquityCarryingAmount"
# Prefer a single outside-equity line. A preferred, common or other interest
# is never a liability, nor an extra component to add to its own aggregate.
CLASS_TAGS = frozenset((
    "RedeemableNoncontrollingInterestEquityPreferredCarryingAmount",
    "RedeemableNoncontrollingInterestEquityCommonCarryingAmount",
    "RedeemableNoncontrollingInterestEquityOtherCarryingAmount",
))
SEPARATE_EQUITY = CLASS_TAGS | {REDEEMABLE, "TemporaryEquityCarryingAmount"}
PARTNERS = "PartnersCapital"
CONSOLIDATED_PARTNERS = "PartnersCapitalIncludingPortionAttributableToNoncontrollingInterest"
CAPITAL_TAGS = frozenset((PARENT, EQUITY, PARTNERS, CONSOLIDATED_PARTNERS, "MembersEquity"))
CAPITALIZATION = "CapitalizationLongtermDebtAndEquity"
DEBT = frozenset(("LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations",
                  "LongTermDebtAndFinanceLease"))
LINES = DEBT | frozenset("""
    LongTermDebt OtherLongTermDebtNoncurrent SecuredLongTermDebt UnsecuredLongTermDebt
    LongTermLineOfCredit LongTermNotesPayable LongTermLoansPayable ConvertibleDebtNoncurrent
    OtherLongTermNotesPayable ConvertibleLongTermNotesPayable OperatingLeaseLiabilityNoncurrent
    FinanceLeaseLiabilityNoncurrent OtherLiabilitiesNoncurrent DeferredIncomeTaxLiabilitiesNet
    PensionAndOtherPostretirementDefinedBenefitPlansLiabilitiesNoncurrent
    PensionAndOtherPostretirementAndPostemploymentBenefitPlansLiabilitiesNoncurrent
    OtherPostretirementDefinedBenefitPlanLiabilitiesNoncurrent DefinedBenefitPensionPlanLiabilitiesNoncurrent
    DeferredCompensationLiabilityClassifiedNoncurrent ContractWithCustomerLiabilityNoncurrent
    DeferredRevenueNoncurrent DeferredTaxAndOtherLiabilitiesNoncurrent
    DeferredIncomeTaxesAndOtherLiabilitiesNoncurrent DeferredIncomeTaxesAndOtherTaxLiabilitiesNoncurrent
    AccruedIncomeTaxesNoncurrent LiabilityForUncertainTaxPositionsNoncurrent OtherAccruedLiabilitiesNoncurrent
    AssetRetirementObligationsNoncurrent RegulatoryLiabilityNoncurrent
    LiabilitiesOfDisposalGroupIncludingDiscontinuedOperationNoncurrent
    SelfInsuranceReserveNoncurrent BusinessCombinationContingentConsiderationLiabilityNoncurrent
    AccruedEnvironmentalLossContingenciesNoncurrent AccruedCappingClosurePostClosureAndEnvironmentalCostsNoncurrent
    DerivativeLiabilitiesNoncurrent LitigationReserveNoncurrent WorkersCompensationLiabilityNoncurrent
    OtherLiabilitiesAndDeferredRevenueNoncurrent DeferredCreditsAndOtherLiabilitiesNoncurrent
    JuniorSubordinatedDebentureOwedToUnconsolidatedSubsidiaryTrustNoncurrent
    LiabilitiesOtherThanLongtermDebtNoncurrent DeferredTaxLiabilitiesNoncurrent
    PostemploymentBenefitsLiabilityNoncurrent CapitalLeaseObligationsNoncurrent
    DerivativeInstrumentsAndHedgesLiabilitiesNoncurrent LossContingencyAccrualCarryingValueNoncurrent
    OtherSundryLiabilitiesNoncurrent ContractWithCustomerRefundLiabilityNoncurrent
    AccountsPayableAndAccruedLiabilitiesNoncurrent RestructuringReserveNoncurrent
    OtherPostretirementBenefitsPayableNoncurrent DueToRelatedPartiesNoncurrent DueToAffiliateNoncurrent
    ContributionsInAidOfConstruction AccumulatedDeferredInvestmentTaxCredit
    DeferredCreditsAndOtherLiabilities LongTermLoansFromBank OtherLongTermDebt
""".split())
SOURCE_TAGS = LINES | CAPITAL_TAGS | SEPARATE_EQUITY | {
    CURRENT, TOTAL, "Assets", CAPITALIZATION, "LiabilitiesNoncurrent", "MinorityInterest"}
BOUNDARY = ("CommonStock", "PreferredStock", "TreasuryStock", "AdditionalPaidIn",
            "RetainedEarnings", "StockholdersEquity", "AccumulatedOtherComprehensive",
            "PartnersCapital", "LimitedPartnersCapitalAccount", "GeneralPartnersCapitalAccount", "MembersEquity")


def stock_class_total(classes):
    """Outside-equity control only. Never include class data in the liability sum."""
    if not isinstance(classes, dict) or not classes:
        return None
    total = Decimal(0)
    for member, value in classes.items():
        if not re.fullmatch(r"ClassOfStock=(?:Series|Class)[A-Za-z0-9]+;", member):
            return None
        try:
            amount = Decimal(value)
        except (TypeError, InvalidOperation):
            return None
        if not amount.is_finite() or amount < 0:
            return None
        total += amount
    return total


def capital_tag(tags):
    """A single family of equity subtotals, preferring its consolidated total."""
    present = CAPITAL_TAGS.intersection(tags)
    if present <= {EQUITY, PARENT} and present:
        return EQUITY if EQUITY in present else PARENT
    if present <= {CONSOLIDATED_PARTNERS, PARTNERS} and present:
        return CONSOLIDATED_PARTNERS if CONSOLIDATED_PARTNERS in present else PARTNERS
    if present == {"MembersEquity"}:
        return "MembersEquity"
    return None


def layout(rows):
    """Consecutive noncurrent lines, or separately capitalized debt plus an explicit subtotal."""
    ordered = sorted(rows, key=lambda item: int(item[0]))
    tags = [tag for _, tag, _, _ in ordered]
    freq = Counter(tags)
    equity = capital_tag(tags)
    separate = SEPARATE_EQUITY.intersection(tags)
    if (not equity or any(freq[tag] != 1 for tag in ("Assets", TOTAL, CURRENT, equity))
            or len(separate) > 1
            or any(tag not in separate and tag.startswith(("TemporaryEquity", "RedeemablePreferred", "ConvertiblePreferred"))
                   for tag in tags)
            or len({r[0] for r in rows}) != len(rows)):
        return None
    positions = {tag: i for i, tag in enumerate(tags)}
    current, end = positions[CURRENT], positions[TOTAL]
    if not positions["Assets"] < current < end or positions[equity] >= end:
        return None
    if "MinorityInterest" in positions and equity not in (EQUITY, CONSOLIDATED_PARTNERS):
        return None
    redeemable = next(iter(separate), None)
    capital = CAPITALIZATION in positions
    if capital:
        # Utilities may put debt above current liabilities as part of
        # capitalization. Require the capitalization subtotal independently.
        section = tags[positions[equity]+1:positions[CAPITALIZATION]]
        if redeemable:
            if redeemable not in section:
                return None
            section = [t for t in section if t != redeemable]
        if (len(section) != 1 or section[0] not in DEBT or not positions[CAPITALIZATION] < current
                or "LiabilitiesNoncurrent" not in positions
                or not current < positions["LiabilitiesNoncurrent"] < end):
            return None
        parts = [section[0], "LiabilitiesNoncurrent"]
    else:
        if positions[equity] <= current or "LiabilitiesNoncurrent" in positions:
            return None
        parts = []
        for tag in tags[current+1:end]:
            if tag == "Liabilities" or tag in separate or tag.startswith(BOUNDARY):
                break
            if tag == "CommitmentsAndContingencies":
                break
            if tag not in LINES:
                return None
            parts.append(tag)
        if not parts:
            return None
    keys = ["Assets", TOTAL, CURRENT, *parts, equity]
    if redeemable:
        keys.append(redeemable)
    if capital:
        keys.append(CAPITALIZATION)
    if any(freq[t] != 1 or not ordered[positions[t]][2].startswith("us-gaap/") for t in keys):
        return None
    line_numbers = {t: ordered[positions[t]][0] for t in keys}
    name = ordered[current][3]
    return line_numbers[CURRENT], name, json.dumps(
        dict(parts=parts, equity=equity, redeemable=redeemable, capital=capital, rows=line_numbers),
        separators=(",", ":"))


def valid_layout(source, tags, equity, redeemable):
    """Check the recorded order and whitelist again on the publication path."""
    if (not source or not tags or tags[0] != CURRENT or len(tags) != len(set(tags))
            or tags[1:] != source["parts"] or equity != source["equity"]
            or bool(redeemable is not None) != bool(source["redeemable"])
            or (source["redeemable"] and source["redeemable"] not in SEPARATE_EQUITY)):
        return False
    expected = {"Assets", TOTAL, equity, *tags}
    if source["redeemable"]:
        expected.add(source["redeemable"])
    if "stock_classes" in source:
        if (source["redeemable"] not in CLASS_TAGS or source["capital"] or
                stock_class_total(source["stock_classes"]) != Decimal(redeemable)):
            return False
    if source["capital"]:
        expected.add(CAPITALIZATION)
        if len(tags) != 3 or tags[1] not in DEBT or tags[2] != "LiabilitiesNoncurrent":
            return False
    elif len(tags) < 2 or not set(tags[1:]) <= LINES:
        return False
    lines = source["rows"]
    if set(lines) != expected or equity not in CAPITAL_TAGS:
        return False
    if (any(not str(i).isdigit() for i in lines.values())
            or len({int(i) for i in lines.values()}) != len(lines)):
        return False
    sequence = (["Assets", equity, tags[1], CAPITALIZATION, CURRENT, tags[2], TOTAL]
                if source["capital"] else ["Assets", *tags, equity, TOTAL])
    order = {tag: int(n) for tag, n in lines.items()}
    if source["redeemable"]:
        separate = order[source["redeemable"]]
        if source["capital"]:
            if not order[equity] < separate < order[CAPITALIZATION]:
                return False
        elif not order[tags[-1]] < separate < order[equity]:
            return False
    return all(order[a] < order[b] for a, b in zip(sequence, sequence[1:]))
