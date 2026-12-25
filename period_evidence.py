"""Fiscal dates evidenced by the issuer's own statements, independent of the requested series."""
from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal


def index_represented_periods(calendar, facts, concepts, opening):
    """Index only the immediately preceding cumulative period in the closing filing.

    A 10-K can include updated nine-month amounts after a reclassification.
    Using the old 10-Q would attribute earlier changes to the fourth quarter.
    The same concern applies to Q2 and Q3. Keep these facts out of the
    original quarter series and never use an approximate or annualized date.
    """
    windows = {"Q2": ("H1", "Q1", "Q1"), "Q3": ("9M", "Q2", "H1"), "FY": ("FY", "Q3", "9M")}
    target = {}
    for (year, fp), report in calendar.items():
        if fp not in windows or report.form not in ("10-Q", "10-K"):
            continue
        window, prior_fp, prior_window = windows[fp]
        prior = calendar.get((year, prior_fp))
        if not prior or prior.form != "10-Q":
            continue
        first = opening(calendar, year, window, report.end)
        if first and opening(calendar, year, prior_window, prior.end) == first:
            target[report.accession] = (report, first, prior.end, str(report.reported_fy or year),
                                        report.reported_fp or fp)
    if not target:
        return
    tags = {tag for _, kind, family in concepts.values() if kind == "duration" for tag in family}
    for tag, concept in facts["facts"].get("us-gaap", {}).items():
        if tag not in tags:
            continue
        for item in concept.get("units", {}).get("USD", ()):
            selected = target.get(item.get("accn"))
            if not selected:
                continue
            report, start, end, fiscal, focus = selected
            if ((item.get("start"), item.get("end"), item.get("form"), item.get("filed"))
                    != (start, end, report.form, report.filed) or item.get("val") is None
                    or item.get("segment") or item.get("scenario")):
                continue
            valid = str(item.get("fy")) == fiscal and item.get("fp") == focus
            report.prior_amounts[tag].add(Decimal(str(item["val"])) if valid else None)


def different_scale(a, b):
    """An exact unit factor warrants inspection. Never rescale a reported fact."""
    if not a or not b or (a < 0) != (b < 0):
        return False
    small, large = sorted((abs(a), abs(b)))
    return any(small.scaleb(n) == large for n in (3, 6, 9, 12))


def allowed_lengths(period):
    # Conventional quarters, Gregorian years and 52/53-week fiscal years.
    return {"FY": {364, 365, 366, 371}, "H1": {181, 182, 183, 184, 189},
            "9M": {273, 274, 275, 276, 280}}.get(period, {89, 90, 91, 92, 98})


def possible_length(period, days):
    # An envelope for corroboration, never sufficient on its own. Retailers
    # can have a 12/12/12/16 or 16/12/12/12 calendar and an extra week.
    if period == "FY":
        return days in allowed_lengths("FY")
    lo, hi = {"H1": (168, 203), "9M": (252, 287)}.get(period, (84, 119))
    return lo <= days <= hi


def matching_balances(concepts, accession, form, filed, unit, total, dates, focus):
    """Both sides of both balance sheets, from the same filing and fiscal focus."""
    for tag in ("Assets", total):
        values = defaultdict(set)
        for item in concepts.get(tag, {}).get("units", {}).get(unit, ()):
            if (item.get("accn") == accession and item.get("filed") == filed and item.get("form") == form
                    and item.get("end") in dates and not item.get("start") and item.get("val") is not None
                    and not item.get("segment") and not item.get("scenario")
                    and (str(item.get("fy")), item.get("fp")) == focus):
                values[item["end"]].add(Decimal(str(item["val"])))
        if any(len(values[d]) != 1 or next(iter(values[d])) < 0 for d in dates):
            return False
        if tag == "Assets":
            assets = values
        elif assets != values:
            return False
    return True


def duration_groups(entries, end, anchors, keys):
    """Count distinct concepts, never aliases, repeated facts or duplicate contexts."""
    values = defaultdict(lambda: defaultdict(set))
    for key in keys:
        for tag, unit, start, amount in entries.get(key, ()):
            if start and unit == "USD" and start <= end:
                values[start][tag].add(Decimal(str(amount)))
    return {start: {tag for tag, nums in tags.items() if len(nums) == 1}
            for start, tags in values.items() if anchors.intersection(tags)}


def corroborate_periods(calendar, errors, facts, concepts, anchors, periods, opening):
    """Supplement the calendar only with direct, mutually consistent XBRL evidence.

    Never manufacture a date by subtracting an average quarter length. For a
    first annual or YTD filing the prior balance must be in this same filing.
    For a missing intermediate quarter, require the standalone interval and
    its cumulative counterpart for the same two concepts.
    """
    anchor_tags = {tag for k in anchors for tag in concepts[k][2]}
    duration_keys = [k for k, (_, kind, _) in concepts.items() if kind == "duration"]
    taxonomy = facts["facts"].get("us-gaap", {})
    firsts = defaultdict(set)
    cumulative = {"FY": "FY", "Q1": "Q1", "Q2": "H1", "Q3": "9M"}
    needs = []
    for (year, fp), report in calendar.items():
        window = cumulative[fp]
        if opening(calendar, year, window, report.end):
            continue
        prior_key = (year - 1, "FY")
        if prior_key in errors or (year, "FY") in errors:
            continue
        prior = calendar.get(prior_key)
        annual = calendar.get((year, "FY"))
        boundary = annual.transition_end if annual else None
        if not prior and any(k < year and r.end >= report.end for (k, _), r in calendar.items()):
            continue
        if prior and not possible_length(window, (date.fromisoformat(report.end) - date.fromisoformat(boundary or prior.end)).days):
            continue
        groups = duration_groups(report.entries, report.end, anchor_tags, duration_keys)
        finish = date.fromisoformat(report.end)
        choices = [d for d in groups if possible_length(window, (finish - date.fromisoformat(d)).days + 1)]
        if len(choices) != 1:
            continue
        start, = choices
        tags = groups[start]
        if len(tags) < 2 or not anchor_tags.intersection(tags):
            continue
        before = (date.fromisoformat(start) - timedelta(days=1)).isoformat()
        if prior:
            if (boundary or prior.end) != before:
                continue
            evidence = annual.period_evidence if boundary else f"Cierre fiscal previo {prior.end} en {prior.accession}"
        else:
            if (report.reported_fp or report.period_evidence
                    or any(k < year and r.end > before for (k, _), r in calendar.items())
                    or not matching_balances(taxonomy, report.accession, report.form, report.filed, "USD",
                                             "LiabilitiesAndStockholdersEquity", (before, report.end),
                                             (str(year), fp))):
                continue
            evidence = f"Balances comparativos conciliados del {before} y {report.end} en {report.accession}"
        firsts[year].add(start)
        needs.append((year, window, report, start, evidence, tags))

    for year, window, report, start, evidence, tags in needs:
        if len(firsts[year]) == 1:
            report.starts[window] = (start, f"{evidence}. Inicio {start} ({window}) en {', '.join(sorted(tags))}.")

    for (year, fp), report in calendar.items():
        if fp == "Q1":
            continue
        p = "Q4" if fp == "FY" else fp
        if opening(calendar, year, p, report.end):
            continue
        prior_key = (year, periods[periods.index(p) - 1])
        # A confirmed change of year may leave an old 10-Q outside the
        # window. Its dates cannot be used, but a later, standalone quarter
        # can still be corroborated independently in the new fiscal year.
        if prior_key in errors and errors[prior_key] != "fuera_ejercicio_transicion":
            continue
        prev = calendar.get(prior_key)
        window = cumulative[fp]
        first = opening(calendar, year, window, report.end)
        if not first:
            continue
        if prev:
            start = (date.fromisoformat(prev.end) + timedelta(days=1)).isoformat()
            if not possible_length(p, (date.fromisoformat(report.end) - date.fromisoformat(prev.end)).days):
                continue
            if opening(calendar, year, cumulative[prior_key[1]], prev.end) != first:
                continue
            # Nonstandard quarters are bounded by two actual filings and by
            # corroborated cumulative periods, including a 16/17-week Q4.
            if p == "Q4":
                report.starts[p] = (start, f"Cierre {prev.end} en {prev.accession}. Año y nueve meses desde {first}.")
                continue
        groups = duration_groups(report.entries, report.end, anchor_tags, duration_keys)
        finish = date.fromisoformat(report.end)
        choices = [d for d in groups if possible_length(p, (finish - date.fromisoformat(d)).days + 1)]
        if len(choices) != 1 or (prev and choices[0] != start):
            continue
        start, = choices
        overlap = groups[start] & groups.get(first, set())
        if (len(overlap) < 2 or not anchor_tags.intersection(overlap)
                or not possible_length(cumulative[prior_key[1]], (date.fromisoformat(start) - date.fromisoformat(first)).days)
                or any(first <= r.end < report.end and r.end >= start for r in calendar.values())):
            continue
        report.starts[p] = (start, f"Trimestre desde {start} y acumulado desde {first} en {report.accession}. "
                                    + ", ".join(sorted(overlap)) + ".")


def confirm_annual_sequence(groups, errors, anchor_tags, transitions=()):
    """Resolve a skipped FY followed by a duplicate (or the reverse).

    The two endpoint years must agree with the number of complete fiscal
    intervals. Every intervening 10-K, including the last, must share an
    exact opening date and monetary concept with all three labelled 10-Qs.
    A permanent switch of reporting convention is never extrapolated.
    """
    annual = sorted(((y, r) for (y, p), items in groups.items() if p == "FY"
                     for r in items), key=lambda pair: pair[1].end)
    jumps = [(i, annual[i + 1][0] - annual[i][0]) for i in range(len(annual) - 1)
             if annual[i + 1][0] != annual[i][0] + 1]
    moves = {}

    def common_concepts(report, start):
        amounts = defaultdict(set)
        for entries in report.entries.values():
            for tag, unit, since, value in entries:
                if tag in anchor_tags and since == start and unit == "USD":
                    amounts[tag].add(Decimal(str(value)))
        return {k for k, nums in amounts.items() if len(nums) == 1}

    def confirm(prior, report, year):
        if (prior.form not in ("10-K", "10-K/A") or report.form != "10-K" or (year, "FY") in errors
                or any(prior.end < t.end <= report.end for t in transitions)):
            return False
        opening = date.fromisoformat(prior.end) + timedelta(days=1)
        close = date.fromisoformat(report.end)
        if (close - opening).days + 1 not in allowed_lengths("FY"):
            return False
        shared = common_concepts(report, opening.isoformat())
        previous = prior
        for quarter, cumulative in (("Q1", "Q1"), ("Q2", "H1"), ("Q3", "9M")):
            key = (year, quarter)
            if key in errors or len(groups.get(key, ())) != 1:
                return False
            item = groups[key][0]
            end = date.fromisoformat(item.end)
            if (item.form != "10-Q" or not (previous.original_filed or previous.filed) < item.filed < report.filed
                    or not possible_length(quarter, (end - date.fromisoformat(previous.end)).days)
                    or not possible_length(cumulative, (end - opening).days + 1)):
                return False
            shared &= common_concepts(item, opening.isoformat())
            previous = item
        return bool(shared) and possible_length("Q4", (close - date.fromisoformat(previous.end)).days)

    for (left, a), (right, b) in zip(jumps, jumps[1:]):
        if {a, b} != {0, 2}:
            continue
        start, first = annual[left]
        last, final = annual[right + 1]
        if ((start, "FY") in errors or last - start != right + 1 - left
                or any(annual[i][1].accession in moves for i in range(left, right + 2))):
            continue
        if not all(confirm(annual[i-1][1], annual[i][1], start+i-left)
                   for i in range(left+1, right+2)):
            continue
        for i in range(left+1, right+1):
            declared, item = annual[i]
            target = start+i-left
            item.period_evidence = (
                f"10-K con ejercicio declarado {declared}. Ejercicio {target} confirmado por cierres "
                f"{first.accession} y {final.accession} y acumulados con el mismo inicio en los tres 10-Q "
                + ", ".join(groups[target, p][0].accession for p in ("Q1", "Q2", "Q3")) + "."
            )
            moves[item.accession] = target
    if not moves:
        return groups
    corrected = defaultdict(list)
    for (year, period), reports in groups.items():
        for r in reports:
            corrected[moves.get(r.accession, year), period].append(r)
    return corrected
