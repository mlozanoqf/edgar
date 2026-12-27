"""Cross-check legacy form labels against the exact filing in SEC Submissions.

The accession, company, publication date and actual closing date must match.
Only an otherwise unrepresented filing may be considered. This lookup supplies
no amounts, alternate dates, or inferred fiscal years.
"""
from collections import defaultdict
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import NamedTuple
import json

from period_evidence import latest_submission, possible_length
from statement_evidence import quarter_id, rounded_end
from face_review import LEADS


AMENDMENT = "Enmienda verificada"
FOURTH = "Cierre anual verificado"
ANNUAL_CLOSE = "Fecha anual corroborada"
WINDOWS = {"FY": ("FY",), "Q1": ("Q1",), "Q2": ("Q2", "H1"), "Q3": ("Q3", "9M")}


class Identity(NamedTuple):
    form: str
    year: int
    focus: str
    original_date: str
    proof: str


def annual_dates(facts, empty, index):
    """Propose a date only for an otherwise empty original 10-K.

    A candidate is just a starting point for a separate six-filing test.
    No distance threshold or date substitution can authorize it alone.
    """
    if not empty:
        return {}
    assets = facts["facts"].get("us-gaap", {}).get("Assets", {}).get("units", {}).get("USD", ())
    ends = defaultdict(set)
    for item in assets:
        acc = item.get("accn")
        if (acc in empty and item.get("val") is not None and item.get("end")
                and not (item.get("start") or item.get("segment") or item.get("scenario"))):
            ends[acc].add(item["end"])
    if not ends:
        return {}
    totals = defaultdict(set)
    balances = facts["facts"]["us-gaap"].get("LiabilitiesAndStockholdersEquity", {})
    for item in balances.get("units", {}).get("USD", ()):
        acc = item.get("accn")
        if (acc in ends and item.get("val") is not None and item.get("end")
                and not (item.get("start") or item.get("segment") or item.get("scenario"))):
            totals[acc].add(item["end"])
    conflict = set()
    labels = defaultdict(set)
    for concepts in facts["facts"].values():
        for concept in concepts.values():
            for entries in concept.get("units", {}).values():
                for item in entries:
                    a = item.get("accn")
                    if (a not in ends or item.get("val") is None or item.get("segment") or item.get("scenario")):
                        continue
                    if item.get("end") == empty[a].end:
                        conflict.add(a)
                    labels[a].add((item.get("form"), item.get("filed"), str(item.get("fy")), item.get("fp")))
    result = {}
    for a, dates in ends.items():
        if (a in conflict or len(labels[a]) != 1 or len(dates) < 2
                or not totals[a] or max(totals[a]) != max(dates)):
            continue
        form, filed, year, fp = next(iter(labels[a]))
        end = max(dates)
        if ((form, filed, fp) != ("10-K", empty[a].filed, "FY") or not year.isdigit()
                or end > filed or abs(int(year) - int(end[:4])) > 1):
            continue
        expected = str(facts.get("cik", "")).zfill(10), a, form, filed, rounded_end(end), year, fp
        if any((v.cik, v.accession, v.form, v.filed, v.period, v.fy, v.fp) != expected
               for v in (index or {}).get(a, {}).values() if v.quarters.isdigit()):
            continue
        result[a] = int(year), end
    return result


def independent_exhibit(lines, expected, values, support):
    """A balance *layout* need not supply the year of an already reported 10-K/A.

    The amendment must have its own complete balance equation and a
    matching annual result in both feeds. Only the secondary FY label
    may disagree. No line from the disagreeing layout supplies an amount.
    verify_supplement_dates still requires the predecessor and three 10-Qs.
    """
    code, acc, form, filed, close, year, fp = expected
    if (form != "10-K/A" or fp != "FY" or set(lines) != {"0", LEADS}
            or {x.quarters for x in lines.values()} != {"0", LEADS}):
        return False
    sheet, face = lines["0"], lines[LEADS]
    if (sheet.tag != "LiabilitiesCurrent" or not sheet.layout or not face.layout
            or not year.isdigit() or not sheet.fy.isdigit() or int(sheet.fy) + 1 != int(year)
            or any((v.cik, v.accession, v.form, v.filed, v.period, v.fp, v.fy, v.archive) !=
                   (code, acc, form, filed, close, fp, sheet.fy, quarter_id(filed)) for v in (sheet, face))):
        return False
    totals = ("Assets", "Liabilities", "StockholdersEquity")
    if any(len(values.get((tag, None), ())) != 1 for tag in totals):
        return False
    assets, liabilities, equity = (next(iter(values[tag, None])) for tag in totals)
    if not all(n.is_finite() for n in (assets, liabilities, equity)) or liabilities < 0 or assets != liabilities + equity:
        return False
    points = defaultdict(list)
    try:
        for span, tag, amount, statement, position in json.loads(face.layout):
            if not statement or not isinstance(position, int) or position <= 0:
                return False
            points[span, tag].append((Decimal(amount), statement))
    except (ValueError, TypeError, InvalidOperation):
        return False
    if any(points["0", tag] != [(next(iter(values[tag, None])), sheet.report)] for tag in totals):
        return False
    return any(len(points["4", tag]) == 1 and points["4", tag][0][0] == amount
               for tag, amount in support.items() if tag in ("NetIncomeLoss", "OperatingIncomeLoss"))


def filing_identities(facts, submissions, accepted_at, anchors, index):
    """Isolate form disagreements before resolving any calendar position.

    1. A 10-K tagged Q4 requires separate validation of the entire fiscal sequence.
    2. In old data the XBRL exhibit of an /A filing sometimes carries the
       base form in Company Facts. Never let it replace an original amount.
    """
    taxonomy = facts.get("facts", {}).get("us-gaap", {})
    candidates = {}
    for item in taxonomy.get("Assets", {}).get("units", {}).get("USD", ()):
        acc = item.get("accn")
        if acc not in submissions or item.get("start") or item.get("val") is None:
            continue
        form, end, filed = submissions[acc]
        if item.get("end") != end or item.get("filed") != filed:
            continue
        if ((form == "10-K" and item.get("form") == form and item.get("fp") == "Q4")
                or (form in ("10-K/A", "10-Q/A") and item.get("form") == form[:-2])):
            candidates[acc] = (form, end, filed)
    if not candidates:
        return {}
    groups = defaultdict(list)
    for acc, (form, end, filed) in submissions.items():
        groups[form[:4], end].append((acc, form, filed))
    originals, timing = {}, {}
    for acc, (form, end, filed) in candidates.items():
        group = groups[form[:4], end]
        if form == "10-K" and len(group) == 1:
            originals[acc] = (acc, filed)
        elif form.endswith("/A") and len(group) == 2:
            latest, receipt = latest_submission(group, accepted_at)
            if latest == acc:
                originals[acc] = next((a, day) for a, f, day in group if f == form[:-2])
                timing[acc] = receipt
    if not originals:
        return {}

    labels = defaultdict(set)
    amounts = defaultdict(lambda: defaultdict(set))
    relevant = set(originals) | {a for a, _ in originals.values()}
    for namespace, concepts in facts["facts"].items():
        for tag, concept in concepts.items():
            for unit, entries in concept.get("units", {}).items():
                for item in entries:
                    acc = item.get("accn")
                    if (acc not in relevant or item.get("val") is None or item.get("segment")
                            or item.get("scenario")):
                        continue
                    labels[acc].add((item.get("form"), item.get("filed"), str(item.get("fy")), item.get("fp")))
                    if (acc in originals and namespace == "us-gaap" and unit == "USD"
                            and item.get("end") == submissions[acc][1]):
                        amounts[acc][tag, item.get("start")].add(Decimal(str(item["val"])))

    result = {}
    for acc, (original, day) in originals.items():
        form, end, filed = candidates[acc]
        if len(labels[acc]) != 1 or (original != acc and labels[original]):
            continue
        raw, published, year, fp = next(iter(labels[acc]))
        annual = form == "10-K"
        allowed = ("Q4",) if annual else ("FY",) if form == "10-K/A" else ("Q1", "Q2", "Q3")
        if ((raw, published) != (form[:4], filed) or fp not in allowed or not year.isdigit()
                or abs(int(year) - int(end[:4])) > 1):
            continue
        # A presentation cannot assign the actual close. The exceptional
        # case below checks two independent, complete statements.
        target = "FY" if annual else fp
        expected = str(facts.get("cik", "")).zfill(10), acc, form, filed, rounded_end(end), year, target
        lines = (index or {}).get(acc, {})
        conflict = any((v.cik, v.accession, v.form, v.filed, v.period, v.fy, v.fp) != expected
                       for v in lines.values() if v.quarters.isdigit())
        values = amounts[acc]
        assets = values["Assets", None]
        if (len(assets) != 1 or assets != values["LiabilitiesAndStockholdersEquity", None]
                or next(iter(assets)) <= 0):
            continue
        windows = WINDOWS[target]
        lengths = defaultdict(lambda: defaultdict(set))
        for (tag, start), figures in values.items():
            if tag not in anchors or not start:
                continue
            days = (date.fromisoformat(end) - date.fromisoformat(start)).days + 1
            for window in windows:
                if possible_length(window, days):
                    lengths[tag][window].update((start, v) for v in figures)
        support = sorted(tag for tag, parts in lengths.items() if all(len(parts[w]) == 1 for w in windows))
        if not support:
            continue
        proof = ""
        if conflict:
            if form != "10-K/A":
                continue
            totals = {tag: next(iter(lengths[tag]["FY"]))[1] for tag in support}
            if not independent_exhibit(lines, expected, values, totals):
                continue
            # Confirm that the disputed year actually belongs to the immediately
            # preceding 10-K. A difference of one year alone proves nothing.
            previous = max(((e, a, d) for a, (f, e, d) in submissions.items()
                            if f == "10-K" and e < end), default=None)
            if not previous:
                continue
            closed, previous_acc, previous_day = previous
            years = {(item.get("form"), item.get("filed"), str(item.get("fy")), item.get("fp"))
                     for item in taxonomy["Assets"]["units"]["USD"]
                     if item.get("accn") == previous_acc and item.get("end") == closed
                     and not item.get("start") and item.get("val") is not None
                     and not item.get("segment") and not item.get("scenario")}
            if years != {("10-K", previous_day, lines["0"].fy, "FY")}:
                continue
        if not annual:
            proof = (f"{AMENDMENT} para {acc}. Submissions {form}, Company Facts {raw}. "
                     f"Original {original} ({day}) sin cifras XBRL en Company Facts. "
                     f"Balance y periodos de {support[0]} en USD al {end}.")
            if conflict:
                proof += (f" La tabla SEC indica {lines['0'].fy}. Se conservan el ejercicio {year} y los"
                          " importes directos de Company Facts, conciliados con el balance y el resultado anual.")
            if timing[acc]:
                proof += " " + timing[acc]
        result[acc] = Identity(raw, int(year), fp, day, proof)
    return result
