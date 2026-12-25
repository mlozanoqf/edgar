"""Recheck published amounts against the original Company Facts before serialization.

No use of Report, the extraction calendar, select_value or its intermediate
indexes. The check proves transcription and arithmetic, not audit assurance.
"""
from collections import Counter, defaultdict
from datetime import date, timedelta
from decimal import Decimal
import json
import re

from annual_data import ACCOUNTS, CALCULATED, REPORT_PERIOD, REVENUE_BASES, filing_url
from ifrs_data import IFRS_ACCOUNTS
from sector_data import (PRETAX, PRETAX_BEFORE_INVESTMENTS, PROVISION, LOAN_PROVISION,
                         AFTER_PROVISION, BANK_SUM)
from statement_evidence import attribution, quarter_id, rounded_end, INTERVALS
from balance_evidence import CAPITALIZATION, REDEEMABLE, valid_layout
from period_evidence import different_scale

VERIFICATION_POLICY = 1
DIRECT = "Importe cotejado con SEC"
DERIVED = "Insumos cotejados con SEC"
DIRECT_STATUSES = ("observado", "observado_ifrs")
NONNEGATIVE = {"assets", "liabilities", "cash", "current_assets", "current_liabilities",
               "Assets", "Liabilities", "CashAndCashEquivalents", "CurrentAssets", "CurrentLiabilities"}
REVENUE_CONCEPTS = frozenset(("revenues_total", "contract_revenue", "net_sales",
                              "contract_revenue_incl_tax", "bank_total", "revenue"))


def warn(row, message):
    row["quality_flag"] = " · ".join(filter(None, (row.get("quality_flag"), message)))


def verify_sources(cik, rows, facts, filings, as_of, *, statement_index=None):
    """Validate every displayed number, including every component of a derived value."""
    counts = Counter()
    cache = {}
    reports = {(a, form, filed): end for a, form, end, filed in filings if end <= filed <= as_of}
    code = str(cik).zfill(10)

    def require(condition):
        if not condition:
            raise ValueError(f"Importe sin respaldo SEC inequívoco en CIK {code}, "
                             f"{row['accession']}, {row['period']}, {row['account']}.")

    def inputs(tag):
        key = (tax, unit, tag)
        if key not in cache:
            amounts = defaultdict(set)
            later = defaultdict(dict)
            raw = facts["facts"].get(tax, {}).get(tag, {}).get("units", {}).get(unit, ())
            for item in raw:
                if item.get("val") is None or item.get("segment") or item.get("scenario"):
                    continue
                a, form, filed = item.get("accn"), item.get("form"), item.get("filed")
                report_end = reports.get((a, form, filed))
                if not report_end:
                    continue
                start, end = item.get("start"), item.get("end")
                if not end or end > filed:
                    continue
                value = Decimal(str(item["val"]))
                context = (a, form, filed, start, end)
                amounts[context].add(value)
                # A comparative in a later original report can differ for many
                # reasons. Record it separately. Never overwrite the original.
                if end < report_end and form in ("10-K", "10-Q", "20-F", "40-F"):
                    later[form, start, end][filed, a] = amounts[context]
            cache[key] = amounts, later
        return cache[key]

    def check(tag, value, context):
        require(tag and value is not None and Decimal(value).is_finite())
        require(inputs(tag)[0].get(context) == {Decimal(value)})
        counts["inputs"] += 1

    def validate_close(context, original):
        a, form, filed, _, close = context
        require(reports.get((a, form, filed)) == (original or close))
        if original:
            require(form == "10-Q" and original != close and tax == "us-gaap")
            key = a, form, filed, None, close
            assets = inputs("Assets")[0].get(key, set())
            require(len(assets) == 1 and inputs("LiabilitiesAndStockholdersEquity")[0].get(key) == assets)
            counts["inputs"] += 2

    def bank(payload, amount, context):
        data = json.loads(payload)
        for tag, number in data.items():
            check(tag, number, context)
        net = Decimal(data["InterestIncomeExpenseNet"])
        other = Decimal(data["NoninterestIncome"])
        before = {PRETAX, PRETAX_BEFORE_INVESTMENTS}.intersection(data)
        charges = {PROVISION, LOAN_PROVISION}.intersection(data)
        require(len(before) == 1 and len(charges) <= 1 and (charges or AFTER_PROVISION in data))
        # The independent check reconstructs the intermediate margin backwards.
        after = Decimal(data[before.pop()]) - other + Decimal(data["NoninterestExpense"])
        if charges:
            require(net - Decimal(data[charges.pop()]) == after)
        if AFTER_PROVISION in data:
            require(Decimal(data[AFTER_PROVISION]) == after)
        if PRETAX_BEFORE_INVESTMENTS in data:
            require(not inputs(PRETAX)[0].get(context))
        if LOAN_PROVISION in data:
            require(not inputs(PROVISION)[0].get(context) and not inputs(AFTER_PROVISION)[0].get(context))
        require(net + other == Decimal(amount) and account == "bank_income"
                and row["component_formula"] == BANK_SUM and not row["tag"])

    def fiscal_focus(line):
        expected = (str(row["fiscal_year"]), REPORT_PERIOD[row["period"]])
        declared = (row["reported_fy"], row["reported_fp"])
        require((declared == expected or row["period_evidence"])
                and (line.fy, line.fp) in (declared, expected))

    def statement(prefix, context, period, value):
        if not row.get(prefix + "statement_file"):
            return
        a, form, filed, _, end = context
        line = (statement_index or {}).get(a, {}).get(INTERVALS[period])
        require(account == "revenue" and line and line.cik == code and line.accession == a
                and line.filed == filed and line.form == form and line.period == rounded_end(end)
                and line.archive == quarter_id(filed)
                and line.quarters == INTERVALS[period] and Decimal(line.amount) == Decimal(value))
        if not prefix:
            fiscal_focus(line)
        for key, text in attribution(line).items():
            if prefix and key == "statement_caption":
                continue
            require(row.get(prefix + key) == text)
        check(line.tag, value, context)
        counts["presentation_inputs"] += 1

    def comparative(concept):
        form = row["form"].split("/")[0]
        subsequent = inputs(concept)[1].get((form, row["start"], row["end"]))
        if not subsequent:
            return
        day, accession = max(subsequent)
        values = subsequent[day, accession]
        if (day <= row["filed"] or len(values) != 1
                or sum(1 for d, _ in subsequent if d == day) != 1):
            return
        comparable, = values
        counts["later_checks"] += 1
        if comparable != amount:
            row.update(comparative_value=str(comparable), comparative_accession=accession,
                       comparative_filed=day, comparative_url=filing_url(code, accession))
            if different_scale(comparable, amount):
                warn(row, "Posible diferencia de escala en el comparativo posterior")
            counts["later_differences"] += 1

    for row in rows:
        status, account = row["status"], row["account"]
        if row["value"] is None:
            require(status not in DIRECT_STATUSES and status not in CALCULATED)
            continue
        tax, unit, tag = row["taxonomy"], row["unit"], row["tag"]
        amount = Decimal(row["value"])
        period = row["period"]
        a, form, filed, start, end = (row[k] for k in ("accession", "form", "filed", "start", "end"))
        direct = (a, form, filed, start, end)
        foreign = tax == "ifrs-full"
        require(row["cik"] == code and int(facts["cik"]) == int(cik)
                and amount.is_finite() and row["as_of"] == as_of and end <= filed <= as_of
                and (a, form, filed) in reports and row["filing_url"] == filing_url(code, a))
        require((foreign and period == "FY" and account in IFRS_ACCOUNTS and re.fullmatch("[A-Z]{3}", unit))
                or (tax == "us-gaap" and unit == "USD" and account in ACCOUNTS))
        validate_close(direct, row.get("submissions_end"))
        require((form.startswith("10-K") and period in ("FY", "Q4")) or
                (form.startswith("10-Q") and period in ("Q1", "Q2", "Q3", "H1", "9M")) or
                (form.split("/")[0] in ("20-F", "40-F") and period == "FY"))
        duration = (IFRS_ACCOUNTS if foreign else ACCOUNTS)[account][1] == "duration"
        require((duration and start and start < end) or (not duration and start is None))
        allowed = (account,) if foreign else ACCOUNTS[account][2]
        if status in DIRECT_STATUSES:
            require(foreign == (status == "observado_ifrs"))
            require(tag in allowed or (account == "cash" and tag == "Cash" and row["cash_check_tag"])
                    or (account == "assets" and tag == "AssetsCurrent" and row["asset_check_tag"]))
            check(tag, row["value"], direct)
            statement("", direct, period, row["value"])
            if account in REVENUE_CONCEPTS and not row.get("statement_file") and amount:
                for other in REVENUE_BASES:
                    if other == tag:
                        continue
                    if any(different_scale(amount, n) for n in inputs(other)[0].get(direct, ())):
                        warn(row, f"Posible diferencia de escala frente a {other}")
                        counts["scale_alerts"] += 1
                        break
        elif status == "calculado_balance":
            require(account in ("liabilities", "Liabilities") and row["balance_inputs"] and not tag
                    and not inputs("Liabilities")[0].get(direct))
        elif status == "calculado_componentes":
            bank(row["component_inputs"], amount, direct)
        else:
            fourth = period == "Q4"
            require(duration and not foreign and
                    ((fourth and status == "calculado_q4" and form == "10-K"
                      and row["annual_value"] == row["cumulative_value"]) or
                     (period in ("Q2", "Q3") and status == "calculado_acumulados"
                      and form == "10-Q" and row["annual_value"] is None)))
            first, prior = row["ytd_start"], row["ytd_end"]
            recast = row.get("original_ytd_value") is not None
            source = "original_ytd_" if recast else "ytd_"
            previous = (row[source + "accession"], "10-Q", row[source + "filed"], first, prior)
            validate_close(previous, row.get("ytd_submissions_end"))
            cumulative = (a, form, filed, first, end)
            require(first < prior < end and prior <= previous[2] <= filed and previous[0] != a
                    and row[source + "filing_url"] == filing_url(code, previous[0])
                    and date.fromisoformat(prior) + timedelta(days=1) == date.fromisoformat(start)
                    and not (row.get("control_report_date") and prior < row["control_report_date"] <= end))
            total, ytd = row["cumulative_value"], row["ytd_value"]
            require(Decimal(total) - Decimal(ytd) == amount)
            restated_context = (a, form, filed, first, prior)
            original = row[source + "value"]
            if recast:
                require(row["ytd_accession"] == a and row["ytd_filed"] == filed
                        and row["ytd_filing_url"] == row["filing_url"]
                        and Decimal(original) != Decimal(ytd) and row["value_evidence"])
                counts["revised_inputs"] += 1
            if account == "bank_income":
                bank(row["component_inputs"], total, cumulative)
                bank(row[source + "component_inputs"], original, previous)
                if recast:
                    bank(row["ytd_component_inputs"], ytd, restated_context)
                # The two accumulated margins can both reconcile while a
                # separately disclosed quarterly component differs, e.g.
                # because the issuer rounded each reported period.
                upper = json.loads(row["component_inputs"])
                lower = json.loads(row["ytd_component_inputs"])
                for component in ("InterestIncomeExpenseNet", "NoninterestIncome"):
                    standalone = inputs(component)[0].get(direct)
                    if standalone and standalone != {Decimal(upper[component]) - Decimal(lower[component])}:
                        warn(row, f"El importe trimestral de {component} difiere de la resta de acumulados")
            else:
                require(tag in allowed)
                check(tag, total, cumulative)
                check(tag, original, previous)
                if recast:
                    require(not different_scale(Decimal(original), Decimal(ytd)))
                    check(tag, ytd, restated_context)
                else:
                    alternative = inputs(tag)[0].get(restated_context)
                    require(not alternative or alternative == {Decimal(ytd)})
                if row.get("reported_value") is not None:
                    require(fourth and row["reported_tag"] in allowed and row["value_evidence"]
                            and Decimal(ytd) and Decimal(total) == Decimal(row["reported_value"]) != 0)
                    check(row["reported_tag"], row["reported_value"], direct)
                    counts["repeated_annual"] += 1
                else:
                    require(not inputs(tag)[0].get(direct))
            windows = {"Q2": ("H1", "Q1"), "Q3": ("9M", "H1"), "Q4": ("FY", "9M")}
            current_window, previous_window = windows[period]
            statement("", cumulative, current_window, total)
            statement("prior_", previous, previous_window, original)

        if tag:
            comparative(tag)
        elif status == "calculado_balance":
            comparative("Liabilities")
        if row["cash_check_tag"]:
            key, number = row["cash_check_tag"], row["cash_check_value"]
            check(key, number, direct)
            require(tag == "Cash" and Decimal(number) == (0 if key == "CashEquivalentsAtCarryingValue" else amount))
        if row["asset_check_tag"]:
            check(row["asset_check_tag"], row["asset_check_value"], direct)
            require(tag == "AssetsCurrent" and Decimal(row["asset_check_value"]) == amount)
        if row["balance_inputs"]:
            parts = json.loads(row["balance_inputs"])
            assets, equity = row["balance_check_assets"], row["balance_check_equity"]
            redeemable = row["balance_check_redeemable"]
            for key, number in parts.items():
                check(key, number, direct)
            check(row["balance_check_assets_tag"] or "Assets", assets, direct)
            check("EquityAndLiabilities" if foreign else "LiabilitiesAndStockholdersEquity", assets, direct)
            check(row["balance_check_tag"], equity, direct)
            plan = json.loads(row["balance_layout"]) if row.get("balance_layout") else None
            if plan and "stock_classes" in plan:
                require(not inputs(plan["redeemable"])[0].get(direct))
                series = plan["stock_classes"]
                require(redeemable is not None and series and sum(map(Decimal, series.values())) == Decimal(redeemable))
                counts["stock_class_controls"] += 1
            elif redeemable is not None:
                check(plan["redeemable"] if plan else REDEEMABLE, redeemable, direct)
            subtotal = sum(Decimal(v) for v in parts.values())
            require(subtotal + Decimal(equity) + Decimal(redeemable or 0) == Decimal(assets))
            if row.get("balance_layout"):
                sheet = (statement_index or {}).get(a, {}).get("0")
                require(sheet and sheet.cik == code and sheet.accession == a and sheet.form == form
                        and sheet.filed == filed and sheet.period == rounded_end(end)
                        and sheet.archive == quarter_id(filed) and sheet.quarters == "0"
                        and sheet.layout == row["balance_layout"] and sheet.report == row["balance_report"]
                        and attribution(sheet)["statement_file"] == row["balance_file"])
                fiscal_focus(sheet)
                require(valid_layout(plan, list(parts), row["balance_check_tag"], redeemable))
                if plan["capital"]:
                    check(CAPITALIZATION, row["balance_capitalization"], direct)
                    require(Decimal(row["balance_capitalization"]) ==
                            Decimal(equity) + Decimal(parts[plan["parts"][0]]) + Decimal(redeemable or 0))
                counts["balance_presentations"] += 1
            if status == "calculado_balance":
                require(subtotal == amount)
        if account in NONNEGATIVE and amount < 0:
            warn(row, "Saldo negativo en el informe")
        if account in ("cash", "current_assets", "CashAndCashEquivalents", "CurrentAssets"):
            assets = inputs("Assets")[0].get(direct, set())
            if len(assets) == 1 and amount > next(iter(assets)):
                warn(row, "Saldo superior al activo total")
        if account in ("assets", "Assets"):
            other = "EquityAndLiabilities" if foreign else "LiabilitiesAndStockholdersEquity"
            total = inputs(other)[0].get(direct, set())
            if len(total) == 1 and amount not in total:
                warn(row, "Los dos lados del balance difieren")
        row["source_check"] = DIRECT if status in DIRECT_STATUSES else DERIVED
        counts["amounts"] += 1
        counts["direct" if status in DIRECT_STATUSES else "calculated"] += 1
    return counts
