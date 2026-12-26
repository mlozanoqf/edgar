"""Recheck published amounts against the original Company Facts before serialization.

No use of Report, the extraction calendar, select_value or its intermediate
indexes. The check proves transcription and arithmetic, not audit assurance.
"""
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from decimal import Decimal
import json
import re

from annual_data import (ACCOUNTS, CALCULATED, CALENDAR_FACTS, CONFIRMATION_FIELDS, FLOW_TAGS, FORMS, REPORT_PERIOD,
                         REVENUE_BASES, REVENUE_COMPARISONS, filing_url)
from filing_identity import ANNUAL_CLOSE, FOURTH, filing_identities
from ifrs_data import IFRS_ACCOUNTS
from sector_data import (PRETAX, PRETAX_BEFORE_INVESTMENTS, PROVISION, LOAN_PROVISION,
                         AFTER_PROVISION, BANK_SUM)
from statement_evidence import attribution, quarter_id, rounded_end, INTERVALS
from balance_evidence import CAPITALIZATION, REDEEMABLE, valid_layout
from period_evidence import different_scale
from quarter_evidence import ANNUAL_PROOF, PROOF

VERIFICATION_POLICY = 3
DIRECT = "Importe cotejado con SEC"
DERIVED = "Insumos cotejados con SEC"
DIRECT_STATUSES = ("observado", "observado_ifrs")
NONNEGATIVE = {"assets", "liabilities", "cash", "current_assets", "current_liabilities",
               "Assets", "Liabilities", "CashAndCashEquivalents", "CurrentAssets", "CurrentLiabilities"}
REVENUE_CONCEPTS = frozenset(("revenues_total", "contract_revenue", "net_sales",
                              "contract_revenue_incl_tax", "bank_total", "revenue"))


def warn(row, message):
    flags = row.get("quality_flag") or ""
    if message not in flags.split(" · "):
        row["quality_flag"] = " · ".join(filter(None, (flags, message)))


def verify_sources(cik, rows, facts, filings, as_of, *, statement_index=None, accepted_at=None):
    """Validate every displayed number, including every component of a derived value."""
    counts = Counter()
    cache = {}
    declared_focus = defaultdict(set)
    checked_quarters = set()
    checked_years = set()
    sequence_starts = {}
    reports = {(a, form, filed): end for a, form, end, filed in filings if end <= filed <= as_of}
    identities = filing_identities(facts, {a: (form, end, filed) for (a, form, filed), end in reports.items()},
                                   accepted_at, {t for key in CALENDAR_FACTS for t in ACCOUNTS[key][2]},
                                   statement_index)
    same_day = defaultdict(list)
    for (acc, form, filed), end in reports.items():
        same_day[form.split("/")[0], end, filed].append(acc)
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
                identity = identities.get(a)
                if identity and identity.proof and identity.form == form and tax == "us-gaap":
                    form += "/A"
                report_end = reports.get((a, form, filed))
                if not report_end:
                    continue
                start, end = item.get("start"), item.get("end")
                if not end or end > filed:
                    continue
                value = Decimal(str(item["val"]))
                context = (a, form, filed, start, end)
                amounts[context].add(value)
                if item.get("fy") is not None and item.get("fp"):
                    declared_focus[tax, unit, tag, context].add((str(item["fy"]), item["fp"]))
                # A comparative in a later original report can differ for many
                # reasons. Record it separately. Never overwrite the original.
                if end < report_end and form in ("10-K", "10-Q", "20-F", "40-F"):
                    later[form, start, end][filed, a] = amounts[context]
            cache[key] = amounts, later
        return cache[key]

    def check(tag, value, context):
        require(tag and value is not None and Decimal(value).is_finite())
        require(inputs(tag)[0].get(context) == {Decimal(value)})
        if context[0] == row["accession"] and context[4] == row["end"]:
            require((row["reported_fy"], row["reported_fp"]) in declared_focus[tax, unit, tag, context])
        counts["inputs"] += 1

    def verify_quarter(acc, close, target, *, sequence=False):
        if (acc, target, sequence) in checked_quarters:
            return
        # Independent of the extraction calendar. Locate the physical
        # original 10-Q inside the five filings named in its evidence.
        years = [d for (_, family, _), d in reports.items() if family == "10-K"]
        before = max((d for d in years if d < close), default=None)
        after = min((d for d in years if d > close), default=None)
        require(before and after and (date.fromisoformat(after) - date.fromisoformat(before)).days
                in (364, 365, 366, 371))
        within = sorted((d, name) for (name, family, _), d in reports.items()
                        if family == "10-Q" and before < d < after)
        require(len(within) == 3 and within[int(target[1]) - 1][0] == close)
        require(all(day in row["period_evidence"] for day in [before, after, *(d for d, _ in within)]))
        require(not any(before < d <= after and family.startswith("10-KT")
                        for (_, family, _), d in reports.items()))
        if sequence:
            # Read original SEC dates again. Neither a second filing at a close
            # nor an untagged amendment can be hidden by the fiscal mapping.
            window = sorted((day, family, name, published)
                            for (name, family, published), day in reports.items()
                            if family.startswith("10-") and before <= day <= after)
            require([x[1] for x in window] == ["10-K", "10-Q", "10-Q", "10-Q", "10-K"])
            number = int(target[1])
            require(window[number][2] == acc and
                    all(84 <= (date.fromisoformat(y[0]) - date.fromisoformat(x[0])).days <= 119
                        and x[3] < y[3] for x, y in zip(window, window[1:])))
            require(all(f"{d} ({name})" in row["period_evidence"] for d, _, name, _ in window))
            # Check both date ranges against the SEC sequence, even if the
            # first account encountered in this 10-Q is a stock.
            for label, prior in ((target, window[number - 1][0]), ({"Q2": "H1", "Q3": "9M"}.get(target, target), before)):
                sequence_starts[acc, label] = (date.fromisoformat(prior) + timedelta(days=1)).isoformat()
            balances = []
            for d, family, name, published in (window[number], window[-1]):
                focus = ((str(row["fiscal_year"]), "FY") if family == "10-K"
                         else (row["reported_fy"], row["reported_fp"]))
                for day in (before, d):
                    key = name, family, published, None, day
                    assets = inputs("Assets")[0].get(key, set())
                    require(len(assets) == 1 and inputs("LiabilitiesAndStockholdersEquity")[0].get(key) == assets)
                    for tag in ("Assets", "LiabilitiesAndStockholdersEquity"):
                        require(focus in declared_focus[tax, unit, tag, key])
                    if day == before:
                        balances.append(assets)
            require(balances[0] == balances[1] and next(iter(balances[0])) > 0)
            counts["verified_quarter_sequences"] += 1
        checked_quarters.add((acc, target, sequence))

    def verify_annual_block(acc, close, year, declared, evidence, fourth=False, original=None):
        identity = acc, year, declared, evidence, close, original
        if identity in checked_years:
            return
        # Re-read submission order and original balance sheets without
        # consulting the corrected calendar or the selected account.
        if original:
            require(not fourth and original != close and declared == str(year))
            require(not any(a != acc and d in (original, close)
                            for (a, family, _), d in reports.items() if family.startswith("10-")))
            require(f"Submissions {original}. Cierre XBRL {close}." in evidence)
            # Neither side of the balance sheet may attest to the original
            # Submissions date. The immediate next 10-Q must repeat the
            # proposed balance and its income statement must open the next day.
            for tag in ("Assets", "LiabilitiesAndStockholdersEquity"):
                dates = {d for (a, form, _, start, d) in inputs(tag)[0]
                         if a == acc and form == "10-K" and start is None}
                require(dates and max(dates) == close and original not in dates)
        order = sorted((close if original and a == acc else d, family, a, f)
                       for (a, family, f), d in reports.items() if family.startswith("10-"))
        i = next(n for n, item in enumerate(order) if item[2] == acc)
        stop = i + (1 if fourth else 2)
        require(i >= 4 and stop <= len(order))
        block = order[i-4:stop]
        forms = ["10-K", "10-Q", "10-Q", "10-Q", "10-K"] + ([] if fourth else ["10-Q"])
        require([x[1] for x in block] == forms)
        before, following = block[0][0], None if fourth else block[-1][0]
        require((i == 4 or order[i-5][0] < before) and (stop == len(order) or block[-1][0] < order[stop][0])
                and (date.fromisoformat(close) - date.fromisoformat(before)).days in (364, 365, 366, 371)
                and all(84 <= (date.fromisoformat(b[0]) - date.fromisoformat(a[0])).days <= 119 and a[3] < b[3]
                        for a, b in zip(block, block[1:])))
        require(all(f"{d} ({a})" in evidence for d, _, a, _ in block))
        fp = "Q4" if fourth else "FY"
        require(f"Declarado {declared} {fp}, asignado {year} FY." in evidence)
        balances = {}
        expected = [(str(year), p) for p in ("Q1", "Q2", "Q3")] + [(declared, fp)]
        if not fourth:
            expected.append((str(year+1), "Q1"))
        for (day, family, a, f), focus in zip(block[1:], expected, strict=True):
            for end in (close if day == following else before, day):
                key = a, family, f, None, end
                asset = inputs("Assets")[0].get(key, set())
                require(len(asset) == 1 and inputs("LiabilitiesAndStockholdersEquity")[0].get(key) == asset)
                require(balances.setdefault(end, asset) == asset)
                for tag in ("Assets", "LiabilitiesAndStockholdersEquity"):
                    require(declared_focus[tax, unit, tag, key] == {focus})
        require(all(next(iter(balances[d])) > 0 for d in (before, close)))
        def amount(tag, position, base):
            d, family, a, f = block[position]
            start = (date.fromisoformat(block[base][0]) + timedelta(days=1)).isoformat()
            values = inputs(tag)[0].get((a, family, f, start, d), set())
            return next(iter(values)) if len(values) == 1 else None
        def reconciles(tag):
            q1, q2, q3, half, nine, full = (amount(tag, x, y) for x, y in
                                            ((1, 0), (2, 1), (3, 2), (2, 0), (3, 0), (4, 0)))
            return (None not in (q1, q2, q3, half, nine, full) and (q1 or q2)
                    and (half or q3) and q1+q2 == half and half+q3 == nine)
        require(any(reconciles(tag) for tag in FLOW_TAGS))
        if fourth or original:
            sequence_starts[acc, "FY"] = (date.fromisoformat(before) + timedelta(days=1)).isoformat()
            sequence_starts[acc, "Q4"] = (date.fromisoformat(block[3][0]) + timedelta(days=1)).isoformat()
        if not fourth:
            require(any(amount(tag, 5, 4) is not None for tag in FLOW_TAGS))
        checked_years.add(identity)
        counter = "verified_annual_q4" if fourth else "verified_repeated_years"
        counts["verified_annual_dates" if original else counter] += 1

    def validate_close(context, original):
        a, form, filed, _, close = context
        require(reports.get((a, form, filed)) == (original or close))
        if original:
            require(original != close and tax == "us-gaap")
            if form == "10-K":
                require(context == direct and period in ("FY", "Q4") and row["reported_fp"] == "FY"
                        and (row.get("period_evidence") or "").startswith(f"{ANNUAL_CLOSE} para {a}."))
                verify_annual_block(a, close, row["fiscal_year"], row["reported_fy"],
                                    row["period_evidence"], original=original)
                if context[3]:
                    require(context[3] == sequence_starts[a, period])
            else:
                require(form == "10-Q")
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

    def verify_scale(concept, value, context, window):
        """Recheck a subtraction against raw facts without the extractor's calendar."""
        acc, form, filed, start, end = context
        amount = Decimal(value)
        later = inputs(concept)[1].get((form.split("/")[0], start, end))
        if later:
            day, other_acc = max(later)
            amounts = later[day, other_acc]
            if day > filed and len(amounts) == 1 and sum(d == day for d, _ in later) == 1:
                require(not different_scale(amount, next(iter(amounts))))
        if concept not in REVENUE_BASES or context[:3] not in reports or reports[context[:3]] != end:
            return
        for other in REVENUE_BASES:
            if other == concept:
                continue
            candidates = inputs(other)[0].get(context, ())
            if any(different_scale(amount, v) for v in candidates) and declared_focus[tax, unit, other, context]:
                line = (statement_index or {}).get(acc, {}).get(INTERVALS[window])
                require(line and line.cik == code and line.accession == acc and line.form == form
                        and line.filed == filed and line.period == rounded_end(end)
                        and line.quarters == INTERVALS[window] and line.archive == quarter_id(filed)
                        and Decimal(line.amount) == amount and amount in inputs(line.tag)[0].get(context, ()))

    def verify_amendment(acc, form, filed, close):
        candidates = same_day[form[:-2], close, filed]
        originals = {other for other in candidates if (other, form[:-2], filed) in reports}
        if not originals and acc not in (row["period_evidence"] or ""):
            return
        # Read Submissions independently. The trace has to name the actual
        # original, and end with the amendment used by this row.
        evidence = row["period_evidence"] or ""
        if not originals and "Recepción SEC" not in evidence:
            return
        stamps = [(other, (accepted_at or {}).get(other)) for other in candidates if f"{other} (" in evidence]
        require(len(stamps) >= 2 and len(originals) <= 1 and all(a in evidence for a in originals))
        require(all(t and t.endswith("Z") and f"{a} ({t})" in evidence for a, t in stamps))
        ordered = sorted((datetime.fromisoformat(t), a) for a, t in stamps)
        require(len({t for t, _ in ordered}) == len(stamps) and ordered[-1][1] == acc
                and (not originals or ordered[0][1] in originals))
        counts["same_day_amendments"] += 1

    def verify_exhibit_dates(acc, form, close, focus, original_filed, evidence):
        """Check the physical, original SEC closes before accepting a base-form exhibit."""
        if (acc, focus, evidence) in checked_years:
            return
        prior = [(d, a, f) for (a, kind, f), d in reports.items() if kind == "10-K" and d < close]
        require(prior)
        initial = max(prior)
        quarters = sorted((d, a, f) for (a, kind, f), d in reports.items()
                          if kind == "10-Q" and initial[0] < d <= close)
        count = 3 if form == "10-K/A" else int(focus[1])
        require(len(quarters) == count and (quarters[-1][2] < original_filed if form == "10-K/A"
                                           else quarters[-1][0] == close))
        order = [initial, *quarters]
        require(initial[2] < original_filed and all(f"{d} ({a})" in evidence for d, a, _ in order))
        require(all(a[2] < b[2] and 84 <= (date.fromisoformat(b[0])-date.fromisoformat(a[0])).days <= 119
                    for a, b in zip(order, order[1:])))
        first = (date.fromisoformat(initial[0]) + timedelta(days=1)).isoformat()
        require(f"Inicio fiscal {first} " in evidence)
        sequence_starts[acc, {"Q2": "H1", "Q3": "9M"}.get(focus, focus)] = first
        single = "Q4" if focus == "FY" else focus
        boundary = order[int(single[1])-1][0]
        sequence_starts[acc, single] = (date.fromisoformat(boundary) + timedelta(days=1)).isoformat()
        checked_years.add((acc, focus, evidence))

    def check_versions(context, values, prior_values=None):
        """Rebuild the amendment chain from Submissions, independently of Report."""
        selected, form, day, first, close = context
        if not form.endswith("/A"):
            return day
        family = form[:-2]
        versions = [(x, f, d) for (x, f, d), e in reports.items()
                    if e == close and f in (family, form)]
        dates = [d for x, f, d in versions if f == family]
        require(len(dates) == 1 and day == max(d for _, _, d in versions))
        proof = row.get("value_evidence") or ""
        for x, f, d in versions:
            require(dates[0] <= d and f"{f} {x} ({d})" in proof)
            source = (x, f, d, first, close)
            for concept, number in values.items():
                if x != selected:
                    check(concept, number, source)
                require(declared_focus[tax, unit, concept, source] ==
                        declared_focus[tax, unit, concept, context])
            if prior_values:
                for concept, number in prior_values.items():
                    comparison = inputs(concept)[0].get((x, f, d, first, row["ytd_end"]))
                    require(not comparison or comparison == {Decimal(number)})
                if x != selected:
                    require(not any(inputs(t)[0].get((x, f, d, row["start"], close)) for t in allowed))
        return dates[0]

    def verify_revenue_confirmation(annual, prior, total, earlier):
        """Rebuild both subsequent comparative contexts from Submissions and unfiltered facts."""
        original = {tag, row["ytd_tag"]}
        common = row["confirmation_tag"]
        year = int(row["fiscal_year"])
        require(account == "revenue" and period == "Q4" and annual[1] == "10-K" and prior[1] == "10-Q"
                and len(original) == 2 and original <= REVENUE_COMPARISONS and common in original
                and Decimal(total) > Decimal(earlier) > 0 and not row.get("reported_value")
                and not row.get("original_ytd_value") and row.get("quality_flag") and row.get("value_evidence")
                and common in row["value_evidence"] and prior[2] < annual[4])
        day = annual[2]
        shared = set(original)
        for prefix, source, number, fp, label in (
                ("confirmation_ytd_", prior, earlier, "Q3", row["ytd_tag"]),
                ("confirmation_", annual, total, "FY", tag)):
            other, filed = row[prefix+"accession"], row[prefix+"filed"]
            end = reports.get((other, source[1], filed))
            require(end and other in row["value_evidence"] and day < end <= filed <= as_of
                    and (date.fromisoformat(end) - date.fromisoformat(source[4])).days in (364, 365, 366, 371))
            for close in (source[4], end):
                require(sum(d == close and form.startswith(source[1])
                            for (_, form, _), d in reports.items()) == 1)
            day = filed
            context = other, source[1], filed, source[3], source[4]
            check(common, number, context)
            require(declared_focus[tax, unit, common, context] == {(str(year+1), fp)}
                    and declared_focus[tax, unit, label, source] == {(str(year), fp)})
            for concept in REVENUE_BASES:
                raw = inputs(concept)[0]
                if context not in raw:
                    shared.discard(concept)
                for key, values in raw.items():
                    if key[1] not in FORMS:
                        continue
                    require(key[3:] != (row["start"], annual[4]))
                    if key[3:] == source[3:]:
                        require(values == {Decimal(number)})
        require(shared == {common} and not any(form.startswith("10-KT") and annual[3] <= d <= end
                                               for (_, form, _), d in reports.items()))
        counts["confirmed_revenue_quarters"] += 1

    for row in rows:
        status, account = row["status"], row["account"]
        if row["value"] is None:
            require(status not in DIRECT_STATUSES and status not in CALCULATED and not row.get("confirmation_tag"))
            if status == "escala_acumulados_incompatible":
                require(row["value_evidence"] and row["cumulative_value"] is not None
                        and row["ytd_value"] is not None and row["ytd_accession"])
                counts["withheld_scale"] += 1
            continue
        confirmation = any(row.get(k) is not None for k in CONFIRMATION_FIELDS)
        if confirmation:
            require(status == "calculado_q4" and all(row.get(k) for k in CONFIRMATION_FIELDS))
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
        if form.endswith("/A"):
            verify_amendment(a, form, filed, end)
        identity = identities.get(a)
        if identity and identity.proof:
            require(form == identity.form + "/A" and (row.get("period_evidence") or "").startswith(identity.proof))
            require((str(identity.year), identity.focus) == (row["reported_fy"], row["reported_fp"])
                    == (str(row["fiscal_year"]), REPORT_PERIOD[period]))
            verify_exhibit_dates(a, form, end, identity.focus, identity.original_date, row["period_evidence"])
            if start:
                require(start == sequence_starts[a, period])
            counts["verified_amendment_labels"] += 1
        elif form == "10-K" and row["reported_fp"] == "Q4":
            require(identity and identity.focus == "Q4" and identity.year == row["fiscal_year"]
                    and period in ("FY", "Q4") and row["reported_fy"] == str(row["fiscal_year"])
                    and (row.get("period_evidence") or "").startswith(f"{FOURTH} para {a}."))
            verify_annual_block(a, end, row["fiscal_year"], row["reported_fy"], row["period_evidence"], fourth=True)
            if start:
                require(start == sequence_starts[a, period])
        elif (row.get("period_evidence") or "").startswith(f"{ANNUAL_PROOF} para {a}."):
            require(form == "10-K" and period in ("FY", "Q4") and row["reported_fp"] == "FY")
            verify_annual_block(a, end, row["fiscal_year"], row["reported_fy"], row["period_evidence"])
        elif (row.get("period_evidence") or "").startswith(f"{PROOF} para {a}."):
            require(form == "10-Q" and period in ("Q1", "Q2", "Q3", "H1", "9M"))
            verify_quarter(a, end, REPORT_PERIOD[period], sequence=True)
            require(f"asignado {row['fiscal_year']} {REPORT_PERIOD[period]}." in row["period_evidence"])
            if start:
                require(start == sequence_starts[a, period])
        elif form == "10-Q" and row["reported_fp"] == "FY":
            require(period == "Q1")
        if (row["reported_fy"], row["reported_fp"]) != (str(row["fiscal_year"]), REPORT_PERIOD[period]):
            require(row["period_evidence"])
            if form.startswith("10-Q") and row["reported_fp"] not in ("FY", REPORT_PERIOD[period]):
                verify_quarter(a, end, REPORT_PERIOD[period])
            counts["corroborated_labels"] += 1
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
                    ((fourth and status == "calculado_q4" and form in ("10-K", "10-K/A")
                      and row["annual_value"] == row["cumulative_value"]) or
                     (period in ("Q2", "Q3") and status == "calculado_acumulados"
                      and form in ("10-Q", "10-Q/A") and row["annual_value"] is None)))
            first, prior = row["ytd_start"], row["ytd_end"]
            recast = row.get("original_ytd_value") is not None
            source = "original_ytd_" if recast else "ytd_"
            prev_acc, prev_day = row[source + "accession"], row[source + "filed"]
            prior_form = "10-Q/A" if (prev_acc, "10-Q/A", prev_day) in reports else "10-Q"
            previous = (prev_acc, prior_form, prev_day, first, prior)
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
                check(row["ytd_tag"] if confirmation else tag, original, previous)
                if confirmation:
                    verify_revenue_confirmation(cumulative, previous, total, original)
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
            if form.endswith("/A") or prior_form.endswith("/A"):
                require(not recast and row.get("reported_value") is None and not row.get("ytd_submissions_end"))
                if prior_form.endswith("/A"):
                    verify_amendment(prev_acc, prior_form, prev_day, prior)
                upper = json.loads(row["component_inputs"]) if account == "bank_income" else {tag: total}
                lower = json.loads(row["ytd_component_inputs"]) if account == "bank_income" else {tag: ytd}
                require(prev_day < check_versions(cumulative, upper, lower))
                check_versions(previous, lower)
                counts["amended_residuals"] += 1
            windows = {"Q2": ("H1", "Q1"), "Q3": ("9M", "H1"), "Q4": ("FY", "9M")}
            current_window, previous_window = windows[period]
            statement("", cumulative, current_window, total)
            statement("prior_", previous, previous_window, original)
            upper = json.loads(row["component_inputs"]) if account == "bank_income" else {tag: total}
            lower = (json.loads(row["ytd_component_inputs"]) if account == "bank_income"
                     else {row.get("ytd_tag") or tag: ytd})
            for concept, value in upper.items():
                verify_scale(concept, value, cumulative, current_window)
            for concept, value in lower.items():
                verify_scale(concept, value, restated_context if recast else previous, previous_window)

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
        if unit == "USD" and amount.as_tuple().exponent < -2:
            cents = amount.scaleb(2)
            if cents != cents.to_integral_value():
                warn(row, "El importe en USD incluye fracciones de centavo")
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
