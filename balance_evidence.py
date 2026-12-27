"""Identify a complete liability section on a consolidated SEC balance sheet.

Only standard, explicitly recognized monetary liabilities qualify. The order
comes from SEC presentation data, the numbers from Company Facts. No subset
search, estimates or assets-minus-equity residuals.
"""
from collections import Counter
from decimal import Decimal, InvalidOperation
import json
import re
from calculation_links import validate_link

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
TEMPORARY_TOTALS = frozenset(("TemporaryEquityCarryingAmount",
                              "TemporaryEquityCarryingAmountIncludingPortionAttributableToNoncontrollingInterests"))
TEMPORARY_EQUITY = TEMPORARY_TOTALS | {"TemporaryEquityCarryingAmountAttributableToParent"}
SEPARATE_EQUITY = CLASS_TAGS | TEMPORARY_EQUITY | {REDEEMABLE}
PARTNERS = "PartnersCapital"
CONSOLIDATED_PARTNERS = "PartnersCapitalIncludingPortionAttributableToNoncontrollingInterest"
CAPITAL_TAGS = frozenset((PARENT, EQUITY, PARTNERS, CONSOLIDATED_PARTNERS, "MembersEquity"))
CAPITALIZATION = "CapitalizationLongtermDebtAndEquity"
EX_DEBT = "LiabilitiesOtherThanLongtermDebtNoncurrent"
NONDEBT_TOTALS = frozenset((EX_DEBT, "DeferredCreditsAndOtherLiabilitiesNoncurrent",
                            "DeferredCreditsAndOtherLiabilities", "DeferredRevenueAndCreditsNoncurrent",
                            "OtherLiabilitiesNoncurrent"))
CONSOLIDATED = {PARENT: EQUITY, PARTNERS: CONSOLIDATED_PARTNERS}
DEBT = frozenset(("LongTermDebt", "LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations",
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
    DeferredRentCreditNoncurrent SeniorLongTermNotes DeferredTaxLiabilitiesGrossNoncurrent
    OtherDeferredCreditsNoncurrent NotesPayableRelatedPartiesNoncurrent
    ConvertibleSubordinatedDebtNoncurrent JuniorSubordinatedLongTermNotes
    DeferredRevenueAndCreditsNoncurrent DeferredLongTermLiabilityCharges
    CustomerAdvancesForConstruction DeferredTaxLiabilities DeferredRevenue OtherLiabilities
""".split())
# FASB classified balance sheets (stm-sfp-cls-cal, 2011-2026).
# Each additional tag is a credit-balance monetary instant, reachable on
# positive calculation arcs from LiabilitiesNoncurrent and absent under
# LiabilitiesCurrent in every listed edition. Names alone never qualify.
# The interval is the taxonomy edition, not the calendar or fiscal year.
NONCURRENT_EDITIONS = {
    "AccountsPayableInterestBearingNoncurrent": (2014, 2026),
    "AccountsPayableRelatedPartiesNoncurrent": (2014, 2022),
    "AccruedInsuranceNoncurrent": (2014, 2026),
    "AccruedRentNoncurrent": (2014, 2025),
    "BillingsInExcessOfCostNoncurrent": (2011, 2017),
    "CoalSupplyAgreementObligationNoncurrent": (2011, 2015),
    "CommercialPaperNoncurrent": (2011, 2026),
    "ConstructionLoanNoncurrent": (2011, 2026),
    "CustomerAdvancesNoncurrent": (2011, 2017),
    "CustomerAdvancesOrDepositsNoncurrent": (2011, 2017),
    "CustomerDepositsNoncurrent": (2011, 2017),
    "CustomerLoyaltyProgramLiabilityNoncurrent": (2012, 2017),
    "CustomerRefundLiabilityNoncurrent": (2011, 2026),
    "DecommissioningLiabilityNoncurrent": (2011, 2026),
    "DeferredCompensationCashbasedArrangementsLiabilityClassifiedNoncurrent": (2014, 2026),
    "DeferredCompensationSharebasedArrangementsLiabilityClassifiedNoncurrent": (2014, 2026),
    "DeferredGainOnSaleOfProperty": (2014, 2026),
    "DeferredIncomeNoncurrent": (2019, 2026),
    "DeferredRevenueLeasesGrossNoncurrent": (2014, 2020),
    "DeferredRevenueLeasesNetNoncurrent": (2014, 2020),
    "DisposalGroupIncludingDiscontinuedOperationAccruedIncomeTaxPayableNoncurrent": (2014, 2026),
    "DisposalGroupIncludingDiscontinuedOperationDeferredRevenueNoncurrent": (2014, 2026),
    "DisposalGroupIncludingDiscontinuedOperationDeferredTaxLiabilities": (2019, 2026),
    "DisposalGroupIncludingDiscontinuedOperationDeferredTaxLiabilitiesNoncurrent": (2014, 2018),
    "DisposalGroupIncludingDiscontinuedOperationOtherNoncurrentLiabilities": (2014, 2026),
    "DisposalGroupIncludingDiscontinuedOperationPensionPlanBenefitObligationNoncurrent": (2014, 2026),
    "DisposalGroupIncludingDiscontinuedOperationPostretirementPlanBenefitObligationNoncurrent": (2014, 2026),
    "DueToEmployeesNoncurrent": (2014, 2022),
    "DueToOfficersOrStockholdersNoncurrent": (2014, 2022),
    "DueToOtherRelatedPartiesNoncurrent": (2014, 2022),
    "EnergyMarketingContractLiabilitiesNoncurrent": (2012, 2026),
    "ExtendedProductWarrantyAccrualNoncurrent": (2014, 2026),
    "GovernmentAssistanceLiabilityNoncurrent": (2024, 2026),
    "HedgingLiabilitiesNoncurrent": (2012, 2026),
    "IncentiveFromLessor": (2011, 2017),
    "LeaseDepositLiability": (2019, 2026),
    "LiabilitiesOfBusinessTransferredUnderContractualArrangementNoncurrent": (2011, 2026),
    "LongTermNotesAndLoans": (2011, 2026),
    "LongTermPollutionControlBond": (2011, 2026),
    "LongTermTransitionBond": (2011, 2026),
    "LongtermFederalHomeLoanBankAdvancesNoncurrent": (2011, 2026),
    "MediumtermNotesNoncurrent": (2011, 2026),
    "MineReclamationAndClosingLiabilityNoncurrent": (2011, 2026),
    "NotesPayableToBankNoncurrent": (2011, 2026),
    "OffMarketLeaseUnfavorable": (2011, 2026),
    "OilAndGasReclamationLiabilityNoncurrent": (2011, 2026),
    "OtherDeferredCompensationArrangementsLiabilityClassifiedNoncurrent": (2014, 2026),
    "OtherLoansPayableLongTerm": (2011, 2026),
    "ProductWarrantyAccrualNoncurrent": (2014, 2026),
    "ProgramRightsObligationsNoncurrent": (2012, 2026),
    "QualifiedAffordableHousingProjectInvestmentsCommitment": (2015, 2026),
    "RetentionPayableDueAfterOneYear": (2014, 2017),
    "SharesSubjectToMandatoryRedemptionSettlementTermsAmountNoncurrent": (2011, 2026),
    "SpecialAssessmentBondNoncurrent": (2011, 2026),
    "SpentNuclearFuelObligationNoncurrent": (2011, 2026),
    "StandardProductWarrantyAccrualNoncurrent": (2014, 2026),
    "SubordinatedLongTermDebt": (2011, 2026),
    "TaxCutsAndJobsActOf2017IncompleteAccountingTransitionTaxForAccumulatedForeignEarningsProvisionalLiabilityNoncurrent": (2019, 2019),
    "TaxCutsAndJobsActOf2017TransitionTaxForAccumulatedForeignEarningsLiabilityNoncurrent": (2019, 2026),
}
SOURCE_TAGS = LINES | frozenset(NONCURRENT_EDITIONS) | CAPITAL_TAGS | SEPARATE_EQUITY | {
    CURRENT, TOTAL, "Assets", CAPITALIZATION, "LiabilitiesNoncurrent", "MinorityInterest"}
BOUNDARY = ("CommonStock", "PreferredStock", "TreasuryStock", "AdditionalPaidIn",
            "RetainedEarnings", "StockholdersEquity", "AccumulatedOtherComprehensive",
            "PartnersCapital", "LimitedPartnersCapitalAccount", "GeneralPartnersCapitalAccount", "MembersEquity")


def independent_equity(entries, redeemable, class_total):
    """Allow a corroborating aggregate only if the entire outside section reconciles.

    A single line on the balance sheet can also be disclosed as the temporary
    equity total in the notes. Treat the extra fact as a check, never an addend.
    """
    present = SEPARATE_EQUITY.intersection(entries)
    if not redeemable:
        # The issuer can report a zero for the current close in a note on
        # prior-year temporary equity. Require an explicit, unique zero for
        # each such fact. A class or redeemable interest still blocks the sum.
        return present <= TEMPORARY_EQUITY and all(entries[t] == {Decimal(0)} for t in present)
    if class_total is not None and redeemable in present:
        return False
    if class_total is None:
        amounts = entries.get(redeemable, ())
        if len(amounts) != 1:
            return False
        class_total = next(iter(amounts))
    return (class_total >= 0 and present - {redeemable} <= TEMPORARY_TOTALS
            and all(entries[t] == {class_total} for t in present))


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


def corroborated_subtotal(plan, values):
    """Check the one possible non-debt subtotal in filing order. Never fit a subset."""
    parts = plan["parts"]
    if (plan["capital"] or "calculation" in plan or len(parts) < 3
            or parts[0] not in DEBT or DEBT.intersection(parts[1:]) or parts[-1] not in NONDEBT_TOTALS
            or not set(parts) <= values.keys()):
        return None
    subtotal = parts[-1]
    detail = [Decimal(values[t]) for t in parts[1:-1]]
    # A generic line of other liabilities could be an individual amount.
    # Require at least two positive, independently reported components in
    # addition to exact agreement with both sides of the balance sheet.
    if subtotal != EX_DEBT and sum(v > 0 for v in detail) < 2:
        return None
    if min(detail) >= 0 and Decimal(values[subtotal]) == sum(detail):
        return subtotal
    return None


def supported_layout(plan, parts, equity, capital, redeemable, controls=None):
    """Rebuild the complete face, including controls deliberately excluded from the sum."""
    if not plan or not parts:
        return False
    tags = list(parts)
    pairs = json.loads(controls, object_pairs_hook=list) if controls else []
    checks = dict(pairs)
    if (len(checks) != len(pairs) or (controls and not checks) or set(checks).intersection(parts)
            or any(not Decimal(amount).is_finite() for amount in checks.values())):
        return False
    if extra := NONDEBT_TOTALS.intersection(checks):
        if len(extra) != 1:
            return False
        subtotal, = extra
        if corroborated_subtotal(plan, {**parts, subtotal: checks.pop(subtotal)}) != subtotal:
            return False
        tags.append(subtotal)
    for tag, validated in checks.items():
        if tag == CONSOLIDATED.get(equity):
            if Decimal(validated) != Decimal(capital):
                return False
        elif not plan["redeemable"] and tag in TEMPORARY_EQUITY:
            if redeemable is not None or Decimal(validated) != 0:
                return False
        elif (tag not in TEMPORARY_TOTALS or tag == plan["redeemable"] or redeemable is None
              or Decimal(validated) != Decimal(redeemable)):
            return False
    return valid_layout(plan, tags, equity, redeemable)


def capitalization_order(order, debt, equity, outside):
    """Only move the whole capital block. No current or noncurrent subtotal inside it."""
    block = [order[debt], order[equity]]
    if outside:
        block.append(order[outside])
    before, after = min(block), order[CAPITALIZATION]
    current, noncurrent = order[CURRENT], order["LiabilitiesNoncurrent"]
    return (order["Assets"] < before and max(block) < after < order[TOTAL]
            and order["Assets"] < current < noncurrent < order[TOTAL]
            and (after < current or noncurrent < before or current < before < after < noncurrent))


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
        # A utility may place the capitalization section above, between
        # or below the two liability subtotals. Both identities must tie.
        section = DEBT.intersection(tags)
        if len(section) != 1 or "LiabilitiesNoncurrent" not in positions:
            return None
        debt, = section
        if not capitalization_order(positions, debt, equity, redeemable):
            return None
        parts = [debt, "LiabilitiesNoncurrent"]
    else:
        if positions[equity] <= current:
            return None
        parts = []
        base = current
        if "LiabilitiesNoncurrent" in positions:
            # A subtotal supersedes the preceding detail. This also supports
            # partners' capital and temporary equity on a classified sheet.
            base = positions["LiabilitiesNoncurrent"]
            if not current < base < positions[equity] or "Liabilities" in positions:
                return None
            parts.append("LiabilitiesNoncurrent")
        for tag in tags[base+1:end]:
            if tag == "Liabilities" or tag in separate or tag.startswith(BOUNDARY):
                break
            if tag == "CommitmentsAndContingencies":
                break
            if tag not in LINES or base != current:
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


def supported_liability_lines(parts, link):
    """Only a complete issuer calculation can activate taxonomy-based addends."""
    extra = set(parts) - LINES - {"LiabilitiesNoncurrent"}
    if not extra:
        return True
    if not isinstance(link, dict) or not re.fullmatch(r"us-gaap/[0-9]{4}", str(link.get("taxonomy", ""))):
        return False
    edition = int(link["taxonomy"][-4:])
    return all(tag in NONCURRENT_EDITIONS and NONCURRENT_EDITIONS[tag][0] <= edition <= NONCURRENT_EDITIONS[tag][1]
               for tag in extra)


def linked_layout(rows, link, filed, presented=None):
    """A complete, issuer-declared positive roll-up, independently presented on the balance sheet."""
    if not link:
        return None
    tags = set(link["weights"])
    equity = capital_tag(tags)
    outside = tags & SEPARATE_EQUITY
    if (not equity or CURRENT not in tags or len(outside) > 1 or len(tags & CAPITAL_TAGS) != 1
            or not validate_link(link, TOTAL, dict.fromkeys(tags, 1), filed)):
        return None
    parts = tags - {equity, CURRENT} - outside
    if not supported_liability_lines(parts, link):
        return None
    if parts & NONCURRENT_EDITIONS.keys() and (presented or outside & CLASS_TAGS):
        # This path can fill a gap. It cannot revise a previously usable
        # section or rely on a dimensioned class of stock as an addend.
        return None
    if presented:
        # Some CAL groups are stale, particularly after a change of lease
        # standard. They cannot remove any item of a complete face section.
        face = json.loads(presented[2])
        if (face["capital"] or not set(face["parts"]) <= parts
                or face["equity"] != equity or set(filter(None, [face["redeemable"]])) != outside):
            return None
    required = tags | {"Assets", TOTAL}
    used = [(n, tag, version, label) for n, tag, version, label in rows if tag in required]
    if len(used) != len(required) or any(v != link["taxonomy"] for _, _, v, _ in used):
        return None
    positions = {t: n for n, t, _, _ in used}
    if required != set(positions):
        return None
    ordered = sorted(parts, key=lambda k: int(positions[k]))
    separate = next(iter(outside), None)
    plan = dict(calculation=link, rows=positions, parts=ordered, equity=equity,
                redeemable=separate, capital=False)
    if not valid_layout(plan, [CURRENT, *ordered], equity, separate):
        return None
    return (positions[CURRENT], next(r[3] for r in used if r[1] == CURRENT),
            json.dumps(plan, separators=(",", ":"), sort_keys=True))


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
    if "calculation" in source:
        if (source["capital"] or "stock_classes" in source
                or not supported_liability_lines(tags[1:], source["calculation"])
                or (NONCURRENT_EDITIONS.keys() & set(tags[1:]) and source["redeemable"] in CLASS_TAGS)
                or not validate_link(source["calculation"], TOTAL, dict.fromkeys(expected - {TOTAL, "Assets"}, 1))):
            return False
    elif source["capital"]:
        expected.add(CAPITALIZATION)
        if len(tags) != 3 or tags[1] not in DEBT or tags[2] != "LiabilitiesNoncurrent":
            return False
    elif len(tags) < 2 or (tags[1:] != ["LiabilitiesNoncurrent"] and not set(tags[1:]) <= LINES):
        return False
    lines = source["rows"]
    if set(lines) != expected or equity not in CAPITAL_TAGS:
        return False
    if (any(not str(i).isdigit() for i in lines.values())
            or len({int(i) for i in lines.values()}) != len(lines)):
        return False
    order = {tag: int(n) for tag, n in lines.items()}
    if source["capital"]:
        return capitalization_order(order, tags[1], equity, source["redeemable"])
    sequence = ["Assets", *tags, equity, TOTAL]
    if source["redeemable"] and not order[tags[-1]] < order[source["redeemable"]] < order[equity]:
        return False
    return all(order[a] < order[b] for a, b in zip(sequence, sequence[1:]))
