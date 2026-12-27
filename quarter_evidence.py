"""Place disputed 10-Q filings using complete, dated SEC reporting intervals.

A later filing can corroborate a period but never contributes an amount to it.
Work on the issuer's whole filing history, before any account or year filter.
"""
from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal

from filing_identity import ANNUAL_CLOSE, FOURTH
from period_evidence import amounts_at, matching_balances, one_year, possible_length, quarter_chain


PROOF = "Secuencia fiscal verificada"
ADJACENT = "Año contiguo confirmado por"
ANNUAL_PROOF = "Ejercicio repetido verificado"
QUARTERS = ("Q1", "Q2", "Q3")
YTD = ("Q1", "H1", "9M")


def next_day(day):
    return (date.fromisoformat(day) + timedelta(days=1)).isoformat()


def consecutive(a, b):
    return (a.filed < b.filed and
            possible_length("Q1", (date.fromisoformat(b.end) - date.fromisoformat(a.end)).days))


def sequences(reports):
    """Exactly five originals. An amendment, a transition or an extra close vetoes the interval."""
    ordered = sorted(reports, key=lambda r: r.end)
    for i in range(len(ordered) - 4):
        group = ordered[i:i+5]
        if [r.form for r in group] != ["10-K", "10-Q", "10-Q", "10-Q", "10-K"]:
            continue
        if ((i and ordered[i-1].end == group[0].end)
                or (i+5 < len(ordered) and ordered[i+5].end == group[-1].end)
                or not one_year(group[0], group[-1])):
            continue
        if all(consecutive(a, b) for a, b in zip(group, group[1:])):
            yield group


def confirmed_values(taxonomy, later, label, start, end, amounts):
    """Recheck a comparative at the original dates, including currency and stated focus."""
    confirmed = set()
    for tag, expected in amounts.items():
        values = set()
        for item in taxonomy.get(tag, {}).get("units", {}).get("USD", ()):
            if (item.get("accn") != later.accession or item.get("form") != later.form
                    or item.get("filed") != later.filed or item.get("start") != start
                    or item.get("end") != end or item.get("val") is None
                    or item.get("segment") or item.get("scenario")):
                continue
            if (str(item.get("fy")), item.get("fp")) != (str(label[0]), label[1]):
                return set()
            values.add(Decimal(str(item["val"])))
        if values and values != {expected}:
            return set()
        if expected and values:
            confirmed.add(tag)
    return confirmed


def comparative_proof(year, pos, group, calendar, reports, focus, taxonomy, anchors, duration_tags):
    """Require a matching standalone and cumulative disclosure in the next year's same 10-Q."""
    quarter = QUARTERS[pos]
    current = group[pos+1]
    key = (year + 1, quarter)
    later = calendar.get(key)
    if (not later or later.form != "10-Q" or later.original_end
            or focus[later.accession] != {key} or not one_year(current, later)
            or later.filed <= group[-1].filed
            or any(r is not later and r.form.startswith("10-Q") and r.end == later.end for r in reports)
            or any(group[-1].end < r.end <= later.end and r.form.startswith(("10-K", "10-QT"))
                   for r in reports)):
        return None
    # The confirmation is itself in the stated position after the annual close.
    following = sorted((r for r in reports if group[-1].end < r.end <= later.end), key=lambda r: r.end)
    if (len(following) != pos+1 or following[-1] is not later
            or any(r.form != "10-Q" for r in following)
            or not all(consecutive(a, b) for a, b in zip([group[-1], *following], following))):
        return None
    first = next_day(group[0].end)
    single = next_day(group[pos].end)
    common = set(duration_tags)
    for start in sorted({first, single}):
        originals = {k: v for k, v in amounts_at(current, start).items() if k in duration_tags}
        common &= confirmed_values(taxonomy, later, key, start, current.end, originals)
    matched = common & anchors & amounts_at(group[-1], first).keys()
    if len(common) < 2 or not matched:
        return None
    primary = min(matched)
    return (f"Comparativo del 10-Q {later.accession} ({later.filed}), {year+1} {quarter}. "
            f"Trimestre desde {single} y acumulado desde {first} hasta {current.end} "
            f"confirmados en USD por {primary} y {min(common - {primary})}.")


def confirm_numbering(year, before, annual, calendar, reports, focus, taxonomy, anchors):
    """A convention switch may skip a fiscal label, even with consecutive annual closes.

    Require a following 10-K which repeats an original full-year amount and
    continues the new numbering. Do not infer the next year from a date alone.
    """
    previous = calendar.get((year-2, "FY"))
    key = year+1, "FY"
    after = calendar.get(key)
    if (previous is not before or (year-1, "FY") in calendar or not after
            or after.form != "10-K" or after.filed <= annual.filed or not one_year(annual, after)
            or focus[after.accession] != {key} or focus[before.accession] != {(year-2, "FY")}
            or any(annual.end < r.end <= after.end and r is not after and
                   r.form.startswith(("10-K", "10-QT")) for r in reports)):
        return None
    first = next_day(before.end)
    originals = {t: v for t, v in amounts_at(annual, first).items() if t in anchors}
    matches = confirmed_values(taxonomy, after, key, first, annual.end, originals)
    if matches:
        return (f"Cambio de numeración fiscal. El 10-K {after.accession} ({after.filed}) "
                f"confirma {min(matches)} en USD del {first} al {annual.end}.")


def paired_balances(report, prior, taxonomy, focus):
    labels = focus[report.accession]
    if len(labels) != 1:
        return {}
    y, p = next(iter(labels))
    return matching_balances(taxonomy, report.accession, report.form, report.filed, "USD",
                             "LiabilitiesAndStockholdersEquity", (prior.end, report.end), (str(y), p))


def annual_support(y, group, reports, calendar, focus, taxonomy, anchors, control_dates):
    """Independently labelled three quarters and the next Q1 must support the 10-K."""
    prior, annual = group[0], group[-1]
    qs = group[1:-1]
    if any(focus[r.accession] != {(y, p)} or calendar.get((y, p)) is not r
           for r, p in zip(qs, QUARTERS)):
        return None
    following = sorted((r for r in reports if r.end > annual.end), key=lambda r: r.end)
    next_key = y+1, "Q1"
    after = calendar.get(next_key)
    if (not following or after is not following[0] or after.form != "10-Q" or after.original_end
            or not consecutive(annual, after) or focus[after.accession] != {next_key}
            or (len(following) > 1 and following[1].end == after.end)
            or any(prior.end < d <= after.end for d in control_dates)):
        return None
    chain = quarter_chain(prior, qs, annual, anchors)
    basis = paired_balances(annual, prior, taxonomy, focus)
    if (not chain or not basis or not all(basis.values())
            or any(paired_balances(r, prior, taxonomy, focus).get(prior.end) != basis[prior.end] for r in qs)
            or paired_balances(after, annual, taxonomy, focus).get(annual.end) != basis[annual.end]
            or not (amounts_at(after, next_day(annual.end)).keys() & anchors)):
        return None
    return chain, after


def recover_annual_dates(calendar, errors, rejected, reports, focus, taxonomy, anchors,
                         control_dates, conflicting_closes, proposed):
    """A discrepant annual close needs five other original filings with undisputed dates."""
    pending = defaultdict(list)
    for report in proposed.values():
        pending[report.reported_fy, "FY"].append(report)
    used = {r.accession for r in (*calendar.values(), *rejected.values())}
    additions = {}
    for key, candidates in pending.items():
        if len(candidates) != 1 or key in calendar or key in errors or key in rejected:
            continue
        annual = candidates[0]
        a = annual.accession
        y = annual.reported_fy
        if (a in used or any(r.accession != a and r.end in (annual.end, annual.original_end) for r in reports)):
            continue
        # Never let a second proposed correction validate the first.
        trial = [annual if r.accession == a else r for r in reports]
        group = next((g for g in sequences(trial) if g[-1] is annual), None)
        if (not group or group[0] is not calendar.get((y-1, "FY"))
                or focus[group[0].accession] != {(y-1, "FY")}
                or any(r.original_end or r.transition_end for r in group[:-1])):
            continue
        support = annual_support(y, group, trial, calendar, focus | {a: {key}}, taxonomy, anchors, control_dates)
        if not support:
            continue
        chain, after = support
        annual.period_evidence = (
            f"{ANNUAL_CLOSE} para {a}. Submissions {annual.original_end}. Cierre XBRL {annual.end}. "
            f"Declarado {y} FY, asignado {y} FY. {chain} "
            f"Saldo e inicio del siguiente ejercicio confirmados en {after.end} ({after.accession}), {y+1} Q1."
        )
        annual.starts["FY"] = next_day(group[0].end), ""
        annual.starts["Q4"] = next_day(group[3].end), ""
        additions[key] = annual
    result = calendar | additions
    closes = [result[k].end for k in sorted(result) if k[1] == "FY"]
    if conflicting_closes(result) or closes != sorted(set(closes)):
        return
    for key, report in additions.items():
        focus[report.accession] = {key}
        calendar[key] = report


def recover_annual_blocks(calendar, errors, rejected, reports, focus, taxonomy, anchors,
                          control_dates, conflicting_closes):
    """Only a complete chain of independently labelled quarters can separate repeated FYs.

    The last 10-K must also be confirmed by the next 10-Q. A repeated
    quarterly label, late amendment, transition or control change blocks
    the entire chain. Never assign a year from the closing date alone.
    """
    repeated = defaultdict(list)
    for r in reports:
        if r.form != "10-K" or len(focus[r.accession]) != 1:
            continue
        key = next(iter(focus[r.accession]))
        repeated[key].append(r)
    collisions = [(k[0], items) for k, items in repeated.items()
                  if len(items) > 1 and errors.get(k) == "ejercicio_ambiguo"]
    if not collisions:
        return
    windows = {group[-1].accession: group for group in sequences(reports)}
    used = {r.accession for r in (*calendar.values(), *rejected.values())}
    plans = []
    for first, items in collisions:
        prior = calendar.get((first-1, "FY"))
        if not prior or focus[prior.accession] != {(first-1, "FY")}:
            continue
        block = {}
        for i, annual in enumerate(sorted(items, key=lambda r: r.end)):
            y = first + i
            key = y, "FY"
            group = windows.get(annual.accession)
            if (not group or prior is not group[0] or annual.accession in used
                    or key in calendar or key in rejected or (i and key in errors)
                    or abs(y - int(annual.end[:4])) > 1
                    or any(r.original_end or r.transition_end for r in group)):
                break
            support = annual_support(y, group, reports, calendar, focus, taxonomy, anchors, control_dates)
            if not support:
                break
            chain, after = support
            note = (f"{ANNUAL_PROOF} para {annual.accession}. Declarado {first} FY, asignado {y} FY. "
                    f"{chain} Tres 10-Q de {y} y saldo confirmado en {after.end} ({after.accession}), {y+1} Q1.")
            block[key] = annual, note
            prior = annual
        else:
            plans.append(block)
    for plan in plans:
        if any(k in calendar or any(k in other for other in plans if other is not plan) for k in plan):
            continue
        proposed = calendar | {k: r for k, (r, _) in plan.items()}
        closes = [proposed[k].end for k in sorted(proposed) if k[1] == "FY"]
        if conflicting_closes(proposed) or closes != sorted(set(closes)):
            continue
        for key, (annual, note) in plan.items():
            annual.reported_fy, annual.reported_fp = next(iter(focus[annual.accession]))
            annual.period_evidence = note
            errors.pop(key, None)
        calendar.update(proposed)


def adjacent_proof(group, year, original, targets, labels, previous, focus, taxonomy, anchors):
    """Check a stray prior-year label without ever displacing a quarter.

    Both annual labels must already be settled. All four subsequent
    disclosures must repeat the opening balance and one main income item
    must reconcile at every interim close in the same currency.
    """
    before, q1, q2, q3, annual = group
    if (previous is not before or focus[before.accession] != {(year - 1, "FY")}
            or before.reported_fy != year - 1 or annual.reported_fy != year
            or any(r.original_end or r.transition_end for r in group)
            or not any(original) or any(old and old != target for old, target in zip(original, targets))
            or not all(label and label[0] in (year - 1, year) for label in labels)
            or not any(label[0] == year - 1 and not old for label, old in zip(labels, original))):
        return
    initial = matching_balances(taxonomy, before.accession, before.form, before.filed, "USD",
                                "LiabilitiesAndStockholdersEquity", (before.end,), (str(year - 1), "FY"))
    if (not initial or not initial[before.end]
            or any(paired_balances(item, before, taxonomy, focus).get(before.end) != initial[before.end]
                   for item in group[1:])):
        return
    start = next_day(before.end)
    first, half, nine, total = [amounts_at(r, start) for r in group[1:]]
    second = amounts_at(q2, next_day(q1.end))
    third = amounts_at(q3, next_day(q2.end))
    for tag in sorted(anchors & first.keys() & second.keys() & third.keys() & total.keys()):
        if (first[tag] and second[tag] and third[tag] and first[tag] + second[tag] == half.get(tag)
                and half[tag] + third[tag] == nine.get(tag)):
            return f"{ADJACENT} {tag} en USD y los cinco balances."


def recover_quarters(calendar, errors, rejected, reports, focus, taxonomy, anchors, duration_tags,
                     control_dates, conflicting_closes):
    """Reconcile the physical sequence with labels after the normal calendar has been built.

    Never let one candidate supply evidence for another, displace an unrelated
    filing, or move a partial set of previously assigned quarters across years.
    """
    years = {r.accession: y for (y, p), r in calendar.items() if p == "FY" and r.form == "10-K"}
    positions = {r.accession: k for k, r in calendar.items()}
    blocked = {r.accession for r in rejected.values()}
    plans = []
    for group in sequences(reports):
        before, *quarters, annual = group
        year = years.get(annual.accession)
        if (not year or annual.transition_end or focus[annual.accession] != {(year, "FY")}
                or any(r.original_end for r in group)):
            continue
        targets = [(year, q) for q in QUARTERS]
        original = [positions.get(r.accession) for r in quarters]
        if original == targets:
            continue
        if (any(k in rejected or errors.get(k) not in (None, "ejercicio_ambiguo") for k in targets)
                or any(r.accession in blocked for r in quarters)
                or any(k in calendar and calendar[k].accession not in {r.accession for r in quarters}
                       for k in targets)):
            continue
        previous = calendar.get((year-1, "FY"))
        if previous and previous is not before:
            continue
        # The prior 10-K may predate structured filing. Check the two
        # balanced dates in the current 10-K and again in each disputed 10-Q.
        basis = paired_balances(annual, before, taxonomy, focus)
        if not basis or not basis[before.end]:
            continue
        supported = [paired_balances(r, before, taxonomy, focus).get(before.end) == basis[before.end]
                     for r in quarters]
        if not any(supported):
            continue
        labels = [next(iter(focus[r.accession])) if len(focus[r.accession]) == 1 else None
                  for r in quarters]
        changed_year = any(k and k[0] != year for k in original)
        switch = None
        if changed_year:
            switch = confirm_numbering(year, before, annual, calendar, reports, focus, taxonomy, anchors)
            if not switch or any(k and k[0] not in (year-1, year) for k in original):
                continue
        chain = adjacent = None
        if all(supported) and not any(before.end < d <= annual.end for d in control_dates):
            if all(k and k[0] in ((year-1, year) if switch else (year,)) for k in labels):
                chain = quarter_chain(before, quarters, annual, anchors)
            elif not switch and not any(k in errors for k in targets):
                adjacent = adjacent_proof(group, year, original, targets, labels, previous, focus, taxonomy, anchors)
                if adjacent:
                    chain = quarter_chain(before, quarters, annual, anchors)
        if changed_year and not chain:
            continue
        actions = {}
        for pos, (r, key, old, label) in enumerate(zip(quarters, targets, original, labels)):
            if key == old or not supported[pos] or not label:
                continue
            if not chain and (old or label[0] != year):
                continue
            proof = chain or comparative_proof(year, pos, group, calendar, reports, focus, taxonomy,
                                               anchors, duration_tags)
            if not proof:
                continue
            sequence = ", ".join(f"{v.end} ({v.accession})" for v in group)
            note = (f"{PROOF} para {r.accession}. Declarado {label[0]} {label[1]}, asignado {year} {key[1]}. "
                    f"Balances comparativos en USD. {sequence}. {proof}")
            actions[key] = r, label, " ".join(filter(None, (note, switch, adjacent if chain else None)))
        if not actions or any(old and old != k and k not in actions for k, old in zip(targets, original)):
            continue
        if any(old and old[0] != year and old[1] != k[1] for k, old in zip(targets, original)):
            continue
        plans.append((group, targets, original, actions))

    for group, targets, original, actions in plans:
        proposed = dict(calendar)
        for key, old in zip(targets, original):
            if old and old != key:
                proposed.pop(old, None)
        proposed.update({k: step[0] for k, step in actions.items()})
        if conflicting_closes(proposed) or len({r.accession for r in proposed.values()}) != len(proposed):
            continue
        for pos, key in enumerate(targets):
            if key not in actions:
                continue
            r, declared, note = actions[key]
            r.reported_fy, r.reported_fp = declared
            r.original_filed = r.filed
            r.period_evidence = note
            r.starts[QUARTERS[pos]] = next_day(group[pos].end), ""
            r.starts[YTD[pos]] = next_day(group[0].end), ""
            errors.pop(key, None)
        calendar.clear()
        calendar.update(proposed)
    recover_annual_blocks(calendar, errors, rejected, reports, focus, taxonomy, anchors, control_dates,
                          conflicting_closes)


def verify_fourth_label(group, annual, calendar, focus, taxonomy, anchors, events):
    """A Q4 label on a 10-K does not make its annual duration a discrete quarter."""
    if not group or any(r.original_end or r.transition_end for r in group):
        return False
    before, *quarters, _ = group
    year = annual.reported_fy
    if (calendar.get((year-1, "FY"), before) is not before
            or any(before.end < d <= annual.end for d in events)
            or any(focus[r.accession] != {(year, fp)} or calendar.get((year, fp)) is not r
                   for fp, r in zip(QUARTERS, quarters))):
        return False
    chain = quarter_chain(before, quarters, annual, anchors)
    prior = paired_balances(annual, before, taxonomy, focus)
    if (not chain or not prior or not all(prior.values()) or
            any(paired_balances(r, before, taxonomy, focus).get(before.end) != prior[before.end]
                for r in quarters)):
        return False
    annual.starts["FY"] = next_day(before.end), ""
    annual.starts["Q4"] = next_day(quarters[-1].end), ""
    annual.period_evidence = (f"{FOURTH} para {annual.accession}. Declarado {year} Q4, asignado {year} FY. "
                              f"10-K con tres 10-Q y balances comparativos coincidentes. {chain}")
    return True


def verify_supplement_dates(report, calendar, reports, anchors, events):
    """An untagged original cannot establish a fiscal duration by itself.

    Look up the actual predecessor filings, including those without XBRL,
    and require the amendment's USD contexts to start at those boundaries.
    """
    year, fp = report.reported_fy, report.reported_fp
    duration = {"Q1": "Q1", "Q2": "H1", "Q3": "9M", "FY": "FY"}[fp]
    prior = [r for r in reports if r.form == "10-K" and r.end < report.end]
    if not prior:
        return False
    first = max(prior, key=lambda r: r.end)
    actual = calendar.get((year-1, "FY"))
    if ((actual and actual.end != first.end)
            or sum(r.end == first.end for r in prior) != 1
            or first.filed >= report.original_filed or any(first.end < d <= report.end for d in events)
            or any(first.end < r.end <= report.end and r.form.startswith(("10-KT", "10-QT"))
                   for r in reports)):
        return False
    parts = sorted((r for r in reports if r.form == "10-Q" and first.end < r.end <= report.end),
                   key=lambda r: r.end)
    count = 3 if fp == "FY" else int(fp[1])
    if (len(parts) != count or (fp != "FY" and parts[-1].end != report.end)
            or any(not consecutive(a, b) for a, b in zip([first, *parts], parts))
            or (fp == "FY" and (not consecutive(parts[-1], report)
                                or parts[-1].filed >= report.original_filed))):
        return False
    for key, part in zip(QUARTERS, parts):
        assigned = calendar.get((year, key))
        if assigned and assigned.end != part.end:
            return False
    start = next_day(first.end)
    length = (date.fromisoformat(report.end) - date.fromisoformat(first.end)).days
    common = amounts_at(report, start).keys() & anchors
    if not possible_length(duration, length) or not common:
        return False
    report.starts[duration] = start, ""
    if fp in ("Q2", "Q3"):
        single = next_day(parts[-2].end)
        common &= amounts_at(report, single).keys()
        if not common:
            return False
        report.starts[fp] = single, ""
    closes = ", ".join(f"{r.end} ({r.accession})" for r in [first, *parts])
    report.period_evidence += f" Inicio fiscal {start} en {min(common)}. Cierres {closes}."
    return True


def recover_supplements(calendar, errors, rejected, reports, focus, taxonomy, anchors,
                        events, conflicting_closes, identities, candidates):
    """Fill empty positions only. Never let two new filings certify one another."""
    windows = {group[-1].accession: group for group in sequences(reports)}
    pending = defaultdict(list)
    for acc, report in candidates.items():
        identity = identities[acc]
        fp = "FY" if identity.focus == "Q4" else identity.focus
        pending[identity.year, fp].append(report)
    accepted = {}
    for key, group in pending.items():
        if len(group) != 1 or key in calendar or key in errors or key in rejected:
            continue
        report = group[0]
        acc = report.accession
        identity = identities[acc]
        report.reported_fy, report.reported_fp = identity.year, identity.focus
        report.original_filed = identity.original_date
        report.period_evidence = identity.proof
        if identity.focus == "Q4":
            label = {acc: {(identity.year, "Q4")}}
            if not verify_fourth_label(windows.get(acc), report, calendar, focus | label, taxonomy, anchors, events):
                continue
        elif not verify_supplement_dates(report, calendar, reports, anchors, events):
            continue
        accepted[key] = report
    proposed = calendar | accepted
    closes = [proposed[key].end for key in sorted(proposed) if key[1] == "FY"]
    if conflicting_closes(proposed) or closes != sorted(set(closes)):
        return
    for key, report in accepted.items():
        focus[report.accession] = {(report.reported_fy, report.reported_fp)}
        calendar[key] = report
