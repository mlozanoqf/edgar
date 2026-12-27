"""Fiscal dates evidenced by the issuer's own statements, independent of the requested series."""
from collections import defaultdict
from datetime import date, datetime, timedelta
from decimal import Decimal
import re

FISCAL_POLICY = 7


def latest_submission(candidates, accepted_at):
    """Order one original and its financial amendments at the same close.

    Accession numbers and position in Submissions are not timestamps. EDGAR
    can accept a document on the evening before the next filing day, even
    across a weekend. Require distinct SEC UTC timestamps for a tied day.
    """
    originals = [(a, f, d) for a, f, d in candidates if not f.endswith("/A")]
    if len(originals) != 1:
        return None, None
    original, form, filed = originals[0]
    if any(a != original and (f != form + "/A" or d < filed) for a, f, d in candidates):
        return None, None
    latest = max(d for _, _, d in candidates)
    tied = [a for a, _, d in candidates if d == latest]
    if len(tied) == 1:
        return tied[0], None
    order = {}
    for acc in tied:
        stamp = (accepted_at or {}).get(acc)
        if not isinstance(stamp, str) or not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?Z", stamp):
            return None, None
        try:
            instant = datetime.fromisoformat(stamp)
        except ValueError:
            return None, None
        if instant in order or not 0 <= (date.fromisoformat(latest) - instant.date()).days <= 7:
            return None, None
        order[instant] = acc
    if filed == latest and order[min(order)] != original:
        return None, None
    sequence = [order[ts] for ts in sorted(order)]
    proof = ", ".join(f"{a} ({accepted_at[a]})" for a in sequence)
    return sequence[-1], f"Recepción SEC en orden UTC para la fecha de presentación {latest} — {proof}."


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
        if fp not in windows or report.form.removesuffix("/A") not in ("10-Q", "10-K"):
            continue
        window, prior_fp, prior_window = windows[fp]
        prior = calendar.get((year, prior_fp))
        if not prior or prior.form.removesuffix("/A") != "10-Q":
            continue
        first = opening(calendar, year, window, report.end)
        if first and opening(calendar, year, prior_window, prior.end) == first:
            for version in (report, *report.earlier_versions):
                target[version.accession] = (version, first, prior.end, str(report.reported_fy or year),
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
    """Return the totals only when both sides agree at both closes in this filing."""
    for tag in ("Assets", total):
        values = defaultdict(set)
        for item in concepts.get(tag, {}).get("units", {}).get(unit, ()):
            if (item.get("accn") == accession and item.get("filed") == filed and item.get("form") == form
                    and item.get("end") in dates and not item.get("start") and item.get("val") is not None
                    and not item.get("segment") and not item.get("scenario")
                    and (str(item.get("fy")), item.get("fp")) == focus):
                values[item["end"]].add(Decimal(str(item["val"])))
        if any(len(values[d]) != 1 or next(iter(values[d])) < 0 for d in dates):
            return {}
        if tag == "Assets":
            assets = values
        elif assets != values:
            return {}
    return {day: next(iter(values[day])) for day in dates}


def duration_groups(entries, end, anchors, keys):
    """Count distinct concepts, never aliases, repeated facts or duplicate contexts."""
    values = defaultdict(lambda: defaultdict(set))
    for key in keys:
        for tag, unit, start, amount in entries.get(key, ()):
            if start and unit == "USD" and start <= end:
                values[start][tag].add(Decimal(str(amount)))
    return {start: {tag for tag, nums in tags.items() if len(nums) == 1}
            for start, tags in values.items() if anchors.intersection(tags)}


def amounts_at(report, start):
    """Unique reporting-currency facts, ignoring repeated aliases."""
    values = defaultdict(set)
    for entries in report.entries.values():
        for tag, unit, since, value in entries:
            if unit == "USD" and since == start:
                values[tag].add(Decimal(str(value)))
    return {tag: next(iter(nums)) for tag, nums in values.items() if len(nums) == 1}


def quarter_chain(prior, quarters, annual, anchors):
    """Prove the three quarterly closes independently of their stated FY and FP.

    Require an exact annual context, both quarter and YTD intervals, and
    both additions in an unambiguous consolidated USD concept. A primary
    concept must attest to all intervals. When the primary figures do not
    add exactly (e.g. rounding), require two other exact reconciliations.
    Do not change any value to force agreement.
    """
    if len(quarters) != 3:
        return None
    first = date.fromisoformat(prior.end) + timedelta(days=1)
    if not possible_length("FY", (date.fromisoformat(annual.end) - first).days + 1):
        return None

    previous = prior
    start = first.isoformat()
    aligned = set(amounts_at(annual, start))
    common = aligned.copy()
    last = None
    for p, window, report in zip(("Q1", "Q2", "Q3"), ("Q1", "H1", "9M"), quarters):
        close = date.fromisoformat(report.end)
        boundary = date.fromisoformat(previous.end)
        if (not (previous.original_filed or previous.filed) < (report.original_filed or report.filed)
                or not possible_length(p, (close - boundary).days)
                or not possible_length(window, (close - first).days + 1)):
            return None
        ytd = amounts_at(report, start)
        aligned.intersection_update(ytd)
        common.intersection_update(ytd)
        if last is not None:
            single = amounts_at(report, (boundary + timedelta(days=1)).isoformat())
            aligned.intersection_update(single)
            common = {t for t in common.intersection(single)
                      if last[t] + single[t] == ytd[t] and (last[t] or single[t])}
        previous, last = report, ytd
    primary = aligned.intersection(anchors | {"GrossProfit"})
    exact = common.intersection(primary)
    if (not primary or (not exact and len(common) < 2)
            or (previous.original_filed or previous.filed) >= (annual.original_filed or annual.filed)
            or not possible_length("Q4", (date.fromisoformat(annual.end) - date.fromisoformat(previous.end)).days)):
        return None
    proof = min(exact) if exact else " y ".join(sorted(common)[:2])
    return (f"Cierres anuales {prior.end} ({prior.accession}) y {annual.end} ({annual.accession}). "
            f"Trimestres {', '.join(r.end + ' (' + r.accession + ')' for r in quarters)}. "
            f"Periodos de {min(primary)} en USD desde {start}, con semestre y nueve meses conciliados en {proof}.")


def sequence_proof(prior, items, current, anchors, originals, transitions):
    if any(prior.end < t.end <= current.end for t in transitions):
        return None
    # Include originals with no tagged data and look for extra 10-Qs,
    # duplicate reports and unrecognized annual boundaries.
    inside = sorted((form, day) for form, day in originals if prior.end <= day <= current.end)
    if inside != [("10-K", prior.end), ("10-K", current.end), *(("10-Q", r.end) for r in items)]:
        return None
    return quarter_chain(prior, items, current, anchors)


def one_year(before, after):
    return (date.fromisoformat(after.end) - date.fromisoformat(before.end)).days in allowed_lengths("FY")


def record_start(prior, quarters, current, proof):
    """A physical 10-K can establish a date even if its own values cannot be used."""
    first = (date.fromisoformat(prior.end) + timedelta(days=1)).isoformat()
    for r, window in zip((*quarters, current), ("Q1", "H1", "9M", "FY")):
        r.starts[window] = first, f"Inicio {first} tras el cierre de {prior.accession}."
        r.period_evidence = " ".join(filter(None, (r.period_evidence, proof)))


def missing_annual_context(groups, errors, anchors, reports, transitions, focus):
    """A missing tagged 10-K must not shift the next year one column back.

    Two full years since the prior label contradict a one-year step.
    Require a fourth 10-K and three reconciled quarters to identify the
    intervening year. Never fill the untagged report from its successor.
    """
    annual = {y: v[0] for (y, p), v in groups.items()
              if p == "FY" and len(v) == 1 and (y, p) not in errors}
    rejected = {}
    for y, current in annual.items():
        key, target = (y, "FY"), (y + 1, "FY")
        if (target in groups or target in errors or y - 1 not in annual
                or current.reported_fy != y or current.form != "10-K"):
            continue
        left, right = annual[y - 1], annual.get(y + 2)
        if left.reported_fy != y - 1 or one_year(left, current):
            continue
        between = [r for r in reports if r.form == "10-K" and left.end < r.end < current.end]
        if len(between) != 1 or any(left.end < r.end <= current.end for r in transitions):
            continue
        missing, = between
        if (missing.entries or focus[missing.accession]
                or any(r.form == "10-K/A" and r.end == missing.end and r.entries for r in reports)
                or not (left.original_filed or left.filed) < missing.filed < current.filed
                or not (one_year(left, missing) and one_year(missing, current))):
            continue
        keys = [(y + 1, p) for p in ("Q1", "Q2", "Q3")]
        proof = None
        if (right and right.reported_fy == y + 2 and current.filed < (right.original_filed or right.filed)
                and one_year(current, right) and not any(current.end < r.end <= right.end for r in transitions)
                and not any(r.form == "10-K" and current.end < r.end < right.end for r in reports)
                and all(k not in errors and len(groups.get(k, ())) == 1 for k in keys)):
            quarters = [groups[k][0] for k in keys]
            if all(r.form == "10-Q" and focus[r.accession] == {k} for k, r in zip(keys, quarters)):
                originals = [(r.form, r.end) for r in reports if r.form in {"10-Q", "10-K"}]
                proof = sequence_proof(missing, quarters, current, anchors, originals, transitions)
        if not proof:
            # The conflict exists even at a cutoff before the fourth 10-K.
            groups.pop(key)
            current.period_evidence = (
                f"El 10-K {missing.accession} sin contexto está entre {left.accession} y "
                f"{current.accession}. No se pudo conciliar el ejercicio declarado {y}."
            )
            rejected[key] = current
            errors[key] = errors[target] = "ejercicio_ambiguo"
            continue
        note = (f"Ejercicio declarado {y} en {current.accession}. Ejercicio {y + 1} verificado "
                f"entre {left.accession} y {right.accession}. {proof}")
        groups[target] = groups.pop(key)
        record_start(missing, quarters, current, note)
        rejected[key] = missing
        errors[key] = "sin_contexto_anual"
    return rejected


def amended_focus(group, focus, selected, groups, errors, anchors, reports, transitions):
    """A different FY/FP in an amendment is not evidence of a second report.

    Test the original and the selected amendment *separately* against the
    other filings. Both must independently establish the same position in
    a reconciled year. Never borrow financial facts across accessions.
    """
    originals = [(r.form, r.end) for r in reports if r.form in {"10-Q", "10-K"}]
    base = next(r for r in group if not r.form.endswith("/A"))

    def single(key):
        rows = groups.get(key, ())
        return rows[0] if len(rows) == 1 and key not in errors else None

    answers = []
    for key in set().union(*(focus[r.accession] for r in group)):
        year, fp = key
        prior = single((year - 1, "FY"))
        if not prior or key in errors or key in groups:
            continue
        if fp == "FY":
            after = single((year + 1, "FY"))
            if not after or not possible_length("FY", (date.fromisoformat(after.end) -
                                                        date.fromisoformat(selected.end)).days):
                continue
        for candidate in (base, selected):
            closing = candidate if fp == "FY" else single((year, "FY"))
            quarters = [candidate if p == fp else single((year, p)) for p in ("Q1", "Q2", "Q3")]
            if not closing or not all(quarters):
                break
            proof = sequence_proof(prior, quarters, closing, anchors, originals, transitions)
            if not proof:
                break
        else:
            evidence = (f"El original {base.accession} y la enmienda {selected.accession} confirman "
                        f"{year} {fp} por separado. Importes solo de la enmienda. {proof}")
            if fp == "FY":
                evidence += f" Cierre posterior {after.end} ({after.accession})."
            answers.append((key, evidence))
    return answers[0] if len(answers) == 1 else (None, None)


def confirm_quarter_sequence(groups, errors, anchors, reports, transitions=()):
    """Resolve erroneous or repeated quarter labels only inside proven fiscal years."""
    annual = {y: v[0] for (y, p), v in groups.items() if p == "FY" and len(v) == 1 and (y, p) not in errors}
    labels = {r.accession: key for key, items in groups.items() for r in items}
    quarters = sorted((r for (y, p), items in groups.items() if p != "FY" for r in items),
                      key=lambda r: r.end)
    originals = [(r.form, r.end) for r in reports if r.form in {"10-Q", "10-K"}]
    proposed = {}
    boundaries = []
    for year, current in annual.items():
        prior = annual.get(year - 1)
        duplicate = groups.get((year - 1, "FY"), ())
        if not prior:
            # With a permanent change in FY numbering, two physical
            # 10-Ks may share a label. Use only the date of the unique
            # preceding 10-K. Its own fiscal assignment remains disputed.
            after = annual.get(year + 1)
            if (len(duplicate) != 2 or not after or not one_year(current, after)
                    or any(current.end < t.end <= after.end for t in transitions)
                    or any(r.form == "10-K" and current.end < r.end < after.end for r in reports)
                    or (year - 1, "FY") in errors or current.reported_fy != year
                    or after.reported_fy != year + 1):
                continue
            ordered = sorted(duplicate, key=lambda r: r.end)
            if (any(r.form != "10-K" or r.reported_fy != year - 1 for r in ordered)
                    or not ordered[0].filed < ordered[1].filed < current.original_filed < after.original_filed
                    or not one_year(*ordered) or not one_year(ordered[-1], current)):
                continue
            prior = ordered[-1]
        items = [r for r in quarters if prior.end < r.end < current.end]
        keys = [(year, p) for p in ("Q1", "Q2", "Q3")]
        if len(items) != 3 or any(k in errors for k in keys) or any(labels[r.accession] in errors for r in items):
            continue
        if len(duplicate) == 1 and all(labels[r.accession] == k and len(groups[k]) == 1 for k, r in zip(keys, items)):
            continue
        proof = sequence_proof(prior, items, current, anchors, originals, transitions)
        if proof:
            if len(duplicate) > 1:
                note = f"Fecha del 10-K previo con ejercicio duplicado. Cierre posterior {after.end} ({after.accession})."
                boundaries.append((prior, items, current, note + " " + proof))
            for key, report in zip(keys, items):
                proposed[report.accession] = (key, proof)

    if not proposed:
        return groups
    # Each proven year includes *all* its originals. Another claimant
    # outside those boundaries cannot invalidate the verified quarter.
    # Conversely a lone, unverified remainder of a collision cannot win
    # merely because another report has been placed in a different year.
    proven = {target for target, _ in proposed.values()}
    if len(proven) != len(proposed):
        return groups
    for boundary in boundaries:
        record_start(*boundary)
    excluded = {k: sorted(r.accession for r in rows if r.accession not in proposed)
                for k, rows in groups.items() if k in proven}
    corrected = defaultdict(list)
    for key, rows in groups.items():
        if len(rows) > 1 and key not in proven and any(r.accession not in proposed for r in rows):
            errors.setdefault(key, "ejercicio_ambiguo")
        for r in rows:
            if r.accession not in proposed and key in proven:
                continue
            target, proof = proposed.get(r.accession, (key, None))
            if target != key or (proof and len(rows) > 1):
                r.reported_fp = r.reported_fp or key[1]
                note = (f"Periodo declarado {r.reported_fy} {r.reported_fp}. "
                        f"Periodo verificado {target[0]} {target[1]}.")
                if proof not in (r.period_evidence or ""):
                    note += " " + proof
                if excluded.get(target):
                    note += " Fuera de esos cierres quedó " + ", ".join(excluded[target]) + "."
                r.period_evidence = " ".join(filter(None, (r.period_evidence, note)))
            corrected[target].append(r)
    return corrected


def reconcile_annual_labels(groups, errors, anchors, reports, transitions=()):
    """Resolve multiple year collisions when the quarter labels are also in dispute.

    Require independent dates and reconciled quarter disclosures in *each*
    interval between two agreeing annual endpoints. Only one sequence may
    explain an accession. A permanent convention change has no return
    endpoint, so cannot be bridged this way.
    """
    annual = sorted(((y, r) for (y, p), items in groups.items() if p == "FY" for r in items),
                    key=lambda pair: pair[1].end)
    jumps = [i for i in range(len(annual) - 1) if annual[i + 1][0] != annual[i][0] + 1]
    if len(jumps) < 2:
        return groups
    originals = [(r.form, r.end) for r in reports if r.form in {"10-Q", "10-K"}]
    quarters = sorted((r for k, items in groups.items() if k[1] != "FY" and k not in errors
                       for r in items), key=lambda r: r.end)
    candidates = []
    for j, left in enumerate(jumps):
        start, first = annual[left]
        right = next((i + 1 for i in jumps[j + 1:] if annual[i + 1][0] - start == i + 1 - left), None)
        if not right:
            continue
        last, final = annual[right]
        if (any((y, "FY") in errors for y in range(start, last + 1))
                or any(start <= y <= last for y, _ in annual[:left] + annual[right + 1:])):
            continue
        path = {}
        for index in range(left, right + 1):
            declared, item = annual[index]
            year = start + index - left
            if ((declared, "FY") in errors or abs(int(item.end[:4]) - year) > 1
                    or item.reported_fy != declared):
                break
            proof = None
            if index > left:
                prior = annual[index - 1][1]
                items = [r for r in quarters if prior.end < r.end < item.end]
                if not any(r.reported_fy == year for r in items):
                    break
                proof = sequence_proof(prior, items, item, anchors, originals, transitions)
                if not proof:
                    break
            path[item.accession] = (year, proof, first.accession, final.accession)
        else:
            candidates.append(path)
    targets = defaultdict(set)
    for path in candidates:
        for acc, (year, *_) in path.items():
            targets[acc].add(year)
    moves = {a: v for path in candidates if all(len(targets[x]) == 1 for x in path) for a, v in path.items()}
    if not moves:
        return groups
    corrected = defaultdict(list)
    for key, items in groups.items():
        for r in items:
            if r.accession in moves:
                year, proof, first, final = moves[r.accession]
                if year != key[0]:
                    note = (f"Ejercicio declarado {key[0]}. Ejercicio {year} entre {first} y {final}. {proof}")
                    r.period_evidence = " ".join(filter(None, (r.period_evidence, note)))
                corrected[year, "FY"].append(r)
            else:
                corrected[key].append(r)
    return corrected


def comparative_boundary(groups, year, errors, prior, current, reports, taxonomy, anchors):
    """Prove a new fiscal opening after a short gap without a separate 10-KT.

    Require three independent pairs of balanced statements, all showing
    exactly the same opening balance, plus common duration contexts and
    an exact reconciliation of the half year and third quarter.
    """
    close = date.fromisoformat(current.end)
    if (not 371 < (close - date.fromisoformat(prior.end)).days < 730
            or any(r.form == "10-K" and prior.end < r.end < current.end for r in reports)):
        return None
    keys = [(year, fp) for fp in ("Q2", "Q3", "FY")]
    if any(k in errors or len(groups.get(k, ())) != 1 for k in keys):
        return None
    selected = [groups[k][0] for k in keys]
    second, third, _ = selected
    if (any(r.reported_fy != year or r.reported_fp for r in selected)
            or not (prior.original_filed or prior.filed) < second.original_filed < third.original_filed < current.original_filed
            or not possible_length("Q3", (date.fromisoformat(third.end) - date.fromisoformat(second.end)).days)
            or not possible_length("Q4", (close - date.fromisoformat(third.end)).days)):
        return None
    starts = {since for rows in current.entries.values() for tag, unit, since, _ in rows
              if tag in anchors and unit == "USD" and since
              and possible_length("FY", (close - date.fromisoformat(since)).days + 1)}
    if len(starts) != 1:
        return None
    start, = starts
    boundary = date.fromisoformat(start) - timedelta(days=1)
    day = boundary.isoformat()
    if (day <= prior.end or not possible_length("H1", (date.fromisoformat(second.end) - boundary).days)
            or not possible_length("9M", (date.fromisoformat(third.end) - boundary).days)
            or sorted(r.end for r in reports if r.form == "10-Q" and second.end <= r.end <= current.end)
            != [second.end, third.end]):
        return None
    part = (date.fromisoformat(second.end) + timedelta(days=1)).isoformat()
    half, nine, full = [amounts_at(r, start) for r in selected]
    quarter = amounts_at(third, part)
    shared = set(half).intersection(nine, full, quarter)
    exact = {t for t in shared if half[t] + quarter[t] == nine[t] and (half[t] or quarter[t])}
    if len(shared) < 2 or not exact.intersection(anchors):
        return None
    totals = set()
    for (_, fp), item in zip(keys, selected):
        for report in reports:
            if report.end != item.end or report.form[:4] != item.form[:4]:
                continue
            if report.form.endswith("/A") and not report.entries:
                continue
            balances = matching_balances(taxonomy, report.accession, report.form, report.filed, "USD",
                                         "LiabilitiesAndStockholdersEquity", (day, report.end), (str(year), fp))
            if not balances.get(day) or not shared.intersection(anchors, amounts_at(report, start)):
                return None
            totals.add(balances[day])
    if len(totals) != 1:
        return None
    proof = (f"Inicio fiscal {start}. Balance comparativo al {day} conciliado en "
             f"{', '.join(r.accession for r in selected)}. Semestre más T3 igual a nueve meses "
             f"en {min(exact.intersection(anchors))} (USD).")
    return day, proof


SHARED_START = "Inicio declarado en ambos informes"
OPENING_LABEL = {"Q1": "Q1", "H1": "Q2", "9M": "Q3", "FY": "FY"}


def corroborating_contexts(taxonomy, year, start, report, witness, duration_tags, anchors):
    """A second filing can certify a stated opening date, never supply a value.

    Recheck the actual focus, dates, units and unsegmented concepts of both
    SEC reports. A contradicting balance or second plausible start is a veto.
    """
    before = (date.fromisoformat(start) - timedelta(days=1)).isoformat()
    if report[0] == witness[0] or report[-1] == witness[-1]:
        return None
    ordered = sorted((report, witness), key=lambda x: list(OPENING_LABEL).index(x[-1]))
    if not (ordered[0][2] < ordered[1][2] and ordered[0][3] < ordered[1][3]):
        return None
    total = "LiabilitiesAndStockholdersEquity"
    acc, form, end, filed, window = witness
    balances = matching_balances(taxonomy, acc, form, filed, "USD", total, (before, end),
                                 (str(year), OPENING_LABEL[window]))
    if not balances or min(balances.values()) <= 0:
        return None
    shared = []
    for acc, form, end, filed, window in (report, witness):
        finish = date.fromisoformat(end)
        if (form != ("10-K" if window == "FY" else "10-Q") or end > filed
                or (finish - date.fromisoformat(start)).days + 1 not in allowed_lengths(window)):
            return None
        values, sides = defaultdict(set), defaultdict(set)
        for tag in duration_tags | {"Assets", total}:
            for unit, items in taxonomy.get(tag, {}).get("units", {}).items():
                for f in items:
                    if (f.get("accn") != acc or f.get("segment") or f.get("scenario")
                            or f.get("val") is None or f.get("end") not in (end, before)):
                        continue
                    if tag in ("Assets", total):
                        if f.get("start"):
                            return None
                        sides[f["end"]].add(Decimal(str(f["val"])))
                    elif (f["end"] != end or not f.get("start") or not possible_length(
                            window, (finish - date.fromisoformat(f["start"])).days + 1)):
                        continue
                    elif f["start"] != start:
                        return None
                    else:
                        values[tag].add(Decimal(str(f["val"])))
                    if (unit != "USD" or (f.get("form"), f.get("filed"), str(f.get("fy")), f.get("fp")) != (
                            form, filed, str(year), OPENING_LABEL[window])):
                        return None
        if (any(len(v) != 1 or not next(iter(v)).is_finite() for v in (*values.values(), *sides.values()))
                or (before in sides and sides[before] != {balances[before]})
                or (end in sides and next(iter(sides[end])) <= 0)):
            return None
        shared.append({k: next(iter(v)) for k, v in values.items() if next(iter(v)) != 0})
    terms = shared[0].keys() & shared[1].keys()
    if (not terms.intersection(anchors) or any(len({v[t] for t in terms}) < 2 for v in shared)):
        return None
    return (f"{SHARED_START} {start}. {report[0]} ({report[-1]}) y {witness[0]} ({witness[-1]}). "
            f"Balance comparativo del {before} en {witness[0]}. Conceptos USD comunes " + ", ".join(sorted(terms)) + ".")


def corroborate_periods(calendar, errors, facts, concepts, anchors, periods, opening, *, events=()):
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
    needs, incomplete = [], []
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
                    or any(k < year and r.end > before for (k, _), r in calendar.items())):
                continue
            if not matching_balances(taxonomy, report.accession, report.form, report.filed, "USD",
                                     "LiabilitiesAndStockholdersEquity", (before, report.end), (str(year), fp)):
                incomplete.append((year, window, report, start))
                continue
            evidence = f"Balances comparativos conciliados del {before} y {report.end} en {report.accession}"
        firsts[year].add(start)
        needs.append((year, window, report, start, evidence, tags))

    for year, window, report, start, evidence, tags in needs:
        if len(firsts[year]) == 1:
            report.starts[window] = (start, f"{evidence}. Inicio {start} ({window}) en {', '.join(sorted(tags))}.")

    # During the first tagged year a filing can lack its comparative balance.
    # Its start MUST still be present in its own durations, and independently
    # confirmed by an original filing with both balanced comparative closes.
    # Do not chain a recovery into the proof for another one.
    if incomplete:
        duration_tags = {t for k in duration_keys for t in concepts[k][2]}
        for year, window, report, start in incomplete:
            group = [r for (y, _), r in calendar.items() if y == year]
            if (firsts[year] != {start} or any(y == year for y, _ in errors)
                    or any(start <= d <= max(r.end for r in group) for d in events)
                    or any(r.form.endswith("/A") or r.original_end or r.transition_end or r.period_evidence
                           or r.reported_fp or r.reported_fy not in (None, year) for r in group)):
                continue
            for y, span, peer, since, _, _ in sorted(needs, key=lambda item: item[2].filed):
                if y != year or since != start or span == window or span not in peer.starts:
                    continue
                proof = corroborating_contexts(
                    taxonomy, year, start, (report.accession, report.form, report.end, report.filed, window),
                    (peer.accession, peer.form, peer.end, peer.filed, span), duration_tags, anchor_tags)
                if proof:
                    report.starts[window] = (start, proof)
                    break

    for (year, fp), report in calendar.items():
        if fp == "Q1":
            continue
        p = "Q4" if fp == "FY" else fp
        if opening(calendar, year, p, report.end):
            continue
        prior_key = (year, periods[periods.index(p) - 1])
        # A disputed close or a pre-transition report cannot supply a
        # boundary. The next filing can still establish its own standalone
        # quarter with matching quarter and YTD contexts in multiple tags.
        if prior_key in errors and errors[prior_key] not in ("fuera_ejercicio_transicion", "cierre_sin_confirmar"):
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
        proof = (f"Trimestre desde {start} y acumulado desde {first} en {report.accession}. "
                 + ", ".join(sorted(overlap)) + ".")
        # The amount is a standalone disclosure. Its fiscal anchor may still
        # depend on a second filing when there is no previous quarter on file.
        source = report.starts.get(window)
        if source and source[1].startswith(SHARED_START):
            proof += " " + source[1]
        report.starts[p] = (start, proof)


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
