"""Resolve contradictory SUB labels using the issuer's XBRL cover and all its inputs.

The presentation may identify a total, never assign a fiscal year or supply a value.
Discovery runs in the snapshot build. A live query only reuses the published proof.
"""
from collections import defaultdict
from decimal import Decimal, DecimalException
import json
import re
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

import requests

from annual_data import BANK_TOTAL, REPORT_PERIOD
from sales_concepts import SEPARATE_SERIES
from face_review import BANK, SALES, compact, sales_controls
from instance_evidence import SALE, arithmetic, issuer_namespace
from statement_evidence import HEADINGS, INTERVALS, TAGS, attribution, quarter_id, rounded_end


def separate_interest(line):
    """Only an explicit operating income link can separate an off-face interest fact."""
    layout = json.loads(line.layout)
    proof = layout.get("filing_focus") or {}
    return (bool(proof.get("rival")) and "InterestIncomeExpenseNet" in proof.get("api_values", {})
            and layout.get("no_other_total") is True
            and layout.get("calculation", {}).get("parent") == "OperatingIncomeLoss"
            and "InterestIncomeExpenseNet" not in layout["calculation"]["weights"]
            and " ".join(line.label.lower().split()).startswith("total "))


def supported(line, start, end):
    """Validate an embedded proof against a specific duration, also on readback."""
    data = json.loads(line.layout)
    if "filing_focus" not in data:
        return True
    proof = data["filing_focus"]
    values = {k: Decimal(v) for k, v in proof["api_values"].items()}
    rival = proof.get("rival")
    if (line.tag not in SALES and line.tag not in SEPARATE_SERIES
            or " ".join(line.label.lower().split()).rstrip(" :;.") not in HEADINGS
            or not proof.get("context") or Decimal(line.amount) != values.get(line.tag)):
        return False
    if rival:
        if (rival == line.tag or rival not in SEPARATE_SERIES or rival not in values
                or values[rival] == values[line.tag] or values[line.tag] < 0):
            return False
    if line.tag in SALES:
        controls = sales_controls(line)
        if not controls or (rival and data.get("no_other_total") is not True):
            return False
        controls = dict(controls)
        if rival:
            controls[rival] = values[rival]
        if separate_interest(line):
            controls["InterestIncomeExpenseNet"] = values["InterestIncomeExpenseNet"]
        if controls != values:
            return False
    elif (not rival or not values.keys() & ANCHORS
          or values.keys() - ANCHORS - {rival, line.tag, BANK_TOTAL}
          or values.get(BANK_TOTAL, values[line.tag]) != values[line.tag]):
        return False
    return bool((rival or line.focus != (line.fy, line.fp))
                and proof["fsds"] == [line.fy, line.fp] and proof["basis"] == SALE
                and (proof["cik"], proof["accession"], proof["form"], proof["filed"], proof["tag"]) ==
                    (line.cik, line.accession, line.form, line.filed, line.tag)
                and (proof["start"], proof["end"]) == (start, end) and start < end <= line.filed
                and line.period == rounded_end(end) and line.archive == quarter_id(line.filed)
                and proof["quarters"] == line.quarters and proof["taxonomy"] == "us-gaap" and proof["unit"] == "USD"
                and proof["fp"] in {"1": ("Q1", "Q2", "Q3"), "2": ("Q2",), "3": ("Q3",), "4": ("FY",)}[line.quarters]
                and (proof["form"] == "10-K") == (proof["fp"] == "FY")
                and proof["files"] and re.fullmatch("[0-9a-f]{64}", proof["sha256"])
                and all(re.fullmatch("[0-9a-f]{64}", h) for h in proof["files"].values())
                and proof["identity"]["DocumentFiscalYearFocus"] == proof["fy"]
                and proof["instance_inputs"][line.tag]["value"] == proof["value"] and arithmetic(proof))


def supported_costs(line, layout, controls):
    """Validate the XML bridge for custom costs. No custom figure is exported as an account."""
    proof = layout["cost_instance"]
    detail = layout["expense_detail"]
    own = detail["calculation"]["extensions"]
    extra = proof.get("extension_inputs", {})
    if (not extra or extra.keys() != own.keys() or own.keys() & controls.keys()
            or proof.get("extension_values") != {k: detail["values"][k] for k in own}
            or any(x["context"] != proof["context"] or not issuer_namespace(x["namespace"])
                   or Decimal(x["value"]) != Decimal(detail["values"][k]) for k, x in extra.items())
            or len({x["namespace"] for x in extra.values()}) != 1):
        return False
    return bool(proof["basis"] == SALE and proof["unit"] == "USD" and proof["taxonomy"] == "us-gaap"
                and (proof["cik"], proof["accession"], proof["form"], proof["filed"], proof["tag"]) ==
                    (line.cik, line.accession, line.form, line.filed, line.tag)
                and (proof["fy"], proof["fp"]) == (line.fy, line.fp)
                and proof["start"] < proof["end"] <= line.filed
                and line.period == rounded_end(proof["end"]) and line.archive == quarter_id(line.filed)
                and proof["quarters"] == line.quarters
                and line.fp in {"1": ("Q1", "Q2", "Q3"), "2": ("Q2",), "3": ("Q3",), "4": ("FY",)}[line.quarters]
                and (line.form == "10-K") == (line.fp == "FY")
                and proof["files"] and re.fullmatch("[0-9a-f]{64}", proof["sha256"])
                and all(re.fullmatch("[0-9a-f]{64}", h) for h in proof["files"].values())
                and controls == {k: Decimal(v) for k, v in proof["api_values"].items()}
                and proof["instance_inputs"][line.tag]["value"] == proof["value"] and arithmetic(proof))


def request_costs(row, line, concepts):
    """Require the exact annual or quarterly period and every standard input in Company Facts."""
    if (row["status"] != "cuenta_ausente" or row["value"] is not None or row["period"] == "Q4"
            or row.get("submissions_end") or not row["start"] or row["form"] not in ("10-K", "10-Q")
            or (row["cik"], row["accession"], row["form"], row["filed"]) !=
               (line.cik, line.accession, line.form, line.filed)
            or (row["reported_fy"], row["reported_fp"]) != (line.fy, line.fp)
            or (str(row["fiscal_year"]), REPORT_PERIOD[row["period"]]) != (line.fy, line.fp)
            or line.archive != quarter_id(row["filed"]) or rounded_end(row["end"]) != line.period
            or line.quarters != INTERVALS[row["period"]]):
        return None
    required = sales_controls(line, proposal=True)
    if not required:
        return None
    detail = json.loads(line.layout)["expense_detail"]
    extensions = detail["calculation"]["extensions"]
    values = {}
    for tag in required.keys() | TAGS | SALES.keys() | BANK | extensions.keys():
        for unit, occurrences in concepts.get(tag, {}).get("units", {}).items():
            for f in occurrences:
                if (f.get("accn") != line.accession or f.get("segment") or f.get("scenario")
                        or f.get("val") is None or (f.get("start"), f.get("end")) != (row["start"], row["end"])):
                    continue
                number = Decimal(str(f["val"]))
                if (unit != "USD" or not number.is_finite() or number != required.get(tag)
                        or (f.get("form"), f.get("filed"), str(f.get("fy")), f.get("fp")) !=
                           (line.form, line.filed, line.fy, line.fp)):
                    return None
                values[tag] = str(f["val"])
    if required.keys() != values.keys():
        return None
    return dict(basis=SALE, cik=line.cik, form=line.form, filed=line.filed, accession=line.accession,
                tag=line.tag, fy=line.fy, fp=line.fp, start=row["start"], end=row["end"],
                unit="USD", taxonomy="us-gaap", api_values=values, quarters=line.quarters,
                extension_values={k: detail["values"][k] for k in extensions})


ANCHORS = {"GrossProfit", "OperatingIncomeLoss", "NetIncomeLoss"}


def request(row, line, concepts, *, other=None):
    """Require issuer, accession, submission day, form and a unique set of USD facts."""
    declared = row["reported_fy"], row["reported_fp"]
    competing = row if other is None else other
    rival = competing["tag"] if competing["value"] is not None else None
    if (not line or not line.amount or not all((line.fy, line.fp, *declared))
            or line.layout and ('"filing_focus"' in line.layout or '"sole_source"' in line.layout)
            or row["period"] == "Q4" or row.get("submissions_end") or not row["start"]
            or row["form"] not in ("10-K", "10-Q") or row["filed"] != line.filed
            or (row["cik"], row["accession"], row["form"]) != (line.cik, line.accession, line.form)
            or line.archive != quarter_id(row["filed"]) or rounded_end(row["end"]) != line.period
            or line.quarters != INTERVALS[row["period"]]
            or " ".join(line.label.lower().split()).rstrip(" :;.") not in HEADINGS):
        return None
    if rival:
        if (competing["status"] != "observado" or rival not in SEPARATE_SERIES or rival == line.tag
                or competing["unit"] != "USD" or competing["reported_units"] != "USD"
                or Decimal(competing["value"]) == Decimal(line.amount) or Decimal(line.amount) < 0):
            return None
        if other is not None and (row["tag"] != line.tag or Decimal(row["value"]) != Decimal(line.amount)
                                  or row["unit"] != "USD" or row["reported_units"] != "USD"
                                  or (line.fy, line.fp) == declared
                                  or any(row[k] != other[k] for k in ("cik", "accession", "form", "filed",
                                                                     "reported_fy", "reported_fp", "start", "end"))):
            return None
    elif (row["status"] != "cuenta_ausente" or row.get("reported_units") or row.get("quality_flag")
          or (line.fy, line.fp) == declared):
        return None
    assigned = str(row["fiscal_year"]), REPORT_PERIOD[row["period"]]
    if declared != assigned and (not row["period_evidence"] or assigned != (line.fy, line.fp)):
        return None
    if line.tag in SALES and line.layout:
        controls = sales_controls(line)
        if not controls or "NoninterestIncome" in controls:
            return None
        required = dict(controls)
        optional = set()
        if rival:
            layout = json.loads(line.layout)
            if layout.get("no_other_total") is not True:
                return None
            if (layout.get("calculation", {}).get("parent") == "OperatingIncomeLoss"
                    and " ".join(line.label.lower().split()).startswith("total ")):
                optional.add("InterestIncomeExpenseNet")
    elif rival and line.tag in SEPARATE_SERIES:
        # These are already eligible primary totals. The issuer's statement
        # determines which one is primary. The other stays available by tag.
        required = {line.tag: Decimal(line.amount)}
        optional = ANCHORS | {BANK_TOTAL}
    else:
        return None
    if rival:
        required[rival] = Decimal(competing["value"])
    values = {}
    for tag in sorted(required.keys() | TAGS | BANK | optional):
        for unit, occurrences in concepts.get(tag, {}).get("units", {}).items():
            for f in occurrences:
                if (f.get("accn") != line.accession or f.get("segment") or f.get("scenario")
                        or f.get("val") is None or (f.get("start"), f.get("end")) != (row["start"], row["end"])):
                    continue
                number = Decimal(str(f["val"]))
                if (unit != "USD" or not number.is_finite()
                        or (tag not in optional and number != required.get(tag))
                        or (tag == BANK_TOTAL and number != required[line.tag])
                        or (tag in values and Decimal(values[tag]) != number)
                        or (f.get("form"), f.get("filed"), str(f.get("fy")), f.get("fp")) !=
                           (line.form, line.filed, *declared)):
                    return None
                values[tag] = str(f["val"])
    if not required.keys() <= values.keys() or len(values) < 3:
        return None
    return dict(basis=SALE, rival=rival, cik=row["cik"], form=line.form, filed=line.filed, accession=line.accession,
                tag=line.tag, fy=declared[0], fp=declared[1], start=row["start"], end=row["end"],
                unit="USD", taxonomy="us-gaap", api_values=values, quarters=line.quarters, fsds=[line.fy, line.fp])


def confirmed_residual(old, new, panel, index):
    """A disputed Q4 can move only with two verified primary statements.

    Keep the original residual intact in its exact series. If the new annual
    amount is below nine months, do not attribute the old residual to that
    different basis. Show the same explicit gap as that raw series instead.
    """
    year, tag = old["fiscal_year"], old["tag"]
    if (old["period"] != "Q4" or old["status"] != "calculado_q4" or tag not in SEPARATE_SERIES
            or old["form"] != "10-K" or old.get("ytd_tag") or old["original_ytd_value"] is not None
            or "Varias bases de ingresos" not in (old["quality_flag"] or "")
            or new["status"] not in ("calculado_q4", "ingreso_t4_no_verificado")):
        return False
    annual, nine = (panel.get((year, k, "revenue")) for k in ("FY", "9M"))
    if not annual or not nine or annual["tag"] not in SEPARATE_SERIES or annual["tag"] == tag:
        return False
    current = annual["tag"]
    shared = ("cik", "accession", "filed", "form", "start", "end", "period", "fiscal_year",
              "reported_fy", "reported_fp", "ytd_accession", "ytd_filed", "ytd_start", "ytd_end")
    fields = (*shared, "tag", "unit", "taxonomy", "status", "value", "annual_value", "cumulative_value",
              "ytd_tag", "ytd_value", "original_ytd_value", "original_ytd_accession")
    if any(old[k] != new[k] for k in shared):
        return False
    for ref, key in ((old, tag), (new, current)):
        held = panel.get((year, "Q4", SEPARATE_SERIES[key]))
        if not held or any(ref[k] != held[k] for k in fields):
            return False
        difference = Decimal(ref["cumulative_value"]) - Decimal(ref["ytd_value"])
        if ref["value"] is None:
            if difference >= 0 or ref["status"] != "ingreso_t4_no_verificado":
                return False
        elif (ref["status"] != "calculado_q4" or ref["tag"] != key or ref["unit"] != "USD"
              or difference < 0 or Decimal(ref["value"]) != difference):
            return False
    for row, window, prefix, amount, form in ((annual, "4", "", "cumulative_value", "10-K"),
                                               (nine, "3", "ytd_", "ytd_value", "10-Q")):
        acc = new[prefix + "accession"]
        line = index.get(acc, {}).get(window)
        if (not line or line.cik != new["cik"] or line.accession != acc or line.form != form
                or line.filed != new[prefix + "filed"] or line.tag != current or line.quarters != window
                or row["status"] != "observado" or row["unit"] != "USD" or row["taxonomy"] != "us-gaap"
                or row["tag"] != current or row["accession"] != acc or row["form"] != form
                or row["filed"] != line.filed or row["end"] != new[prefix + "end"] or row["start"] != new["ytd_start"]
                or row["value"] != new[amount] or Decimal(line.amount) != Decimal(row["value"])
                or any(row[k] != v for k, v in attribution(line).items())
                or line.period != rounded_end(row["end"]) or line.archive != quarter_id(line.filed)
                or " ".join(line.label.lower().split()).rstrip(" :;.") not in HEADINGS):
            return False
        if line.layout and '"filing_focus"' in line.layout:
            proof = json.loads(line.layout)["filing_focus"]
            if (not supported(line, row["start"], row["end"]) or proof["rival"] != tag
                    or Decimal(proof["api_values"][tag]) != Decimal(old[amount])):
                return False
        elif window == "4" or Decimal(old[amount]) != Decimal(new[amount]):
            return False
    return True


def reconcile(rows, facts, filings, index, reader, replay, counts, excluded=()):
    """Replay the normal extractor. Retain any displaced amount under its own exact tag."""
    if not index or not reader:
        return rows, set()
    eligible = defaultdict(set)
    for acc, form, end, day in filings:
        if form.startswith(("10-K", "10-Q")):
            eligible[end].add((acc, form, day))
    wanted = defaultdict(list)
    alternatives = None
    for row in rows:
        if row["account"] != "revenue" or row["status"] not in ("cuenta_ausente", "observado"):
            continue
        a = row["accession"]
        if (a in excluded or eligible.get(row["end"]) != {(a, row["form"], row["filed"])}
                or int(row["cik"]) != int(facts["cik"])):
            continue
        line = index.get(a, {}).get(INTERVALS[row["period"]])
        if not line:
            continue
        other = None
        if line.tag == row["tag"]:
            # A correct original amount can still lack a citation if the SUB
            # label disagreed with Company Facts. Never clear that warning
            # unless the issuer confirms the competing series as well.
            if (line.tag not in SEPARATE_SERIES or row["status"] != "observado"
                    or "Varias bases de ingresos" not in (row["quality_flag"] or "")):
                continue
            if alternatives is None:
                alternatives = defaultdict(list)
                for r in rows:
                    if (r["account"] == SEPARATE_SERIES.get(r["tag"]) and r["status"] == "observado"
                            and r["value"] is not None):
                        alternatives[r["accession"], r["period"]].append(r)
            rivals = [r for r in alternatives[a, row["period"]] if r["tag"] != line.tag]
            if len(rivals) != 1:
                continue
            other = rivals[0]
        concepts = facts.get("facts", {}).get("us-gaap", {})
        if line.layout and '"extensions"' in line.layout:
            item = request_costs(row, line, concepts)
        else:
            item = request(row, line, concepts, other=other)
        if item:
            wanted[a].append(item)
    updates = {}
    for a, targets in wanted.items():
        counts["sales_filings_read"] += 1
        try:
            evidence = reader(targets[0]["cik"], a, targets)
        except requests.HTTPError as err:
            if err.response is None or err.response.status_code not in (404, 410):
                raise
            continue
        except (KeyError, ValueError, BadZipFile, ParseError, UnicodeError, DecimalException):
            continue
        for item in targets:
            hits = [p for p in evidence if all(p.get(k) == v for k, v in item.items())]
            if len(hits) != 1:
                continue
            line = index[a][item["quarters"]]
            layout = json.loads(line.layout) if line.layout else {}
            if "extension_values" in item:
                confirmed = line._replace(layout=compact({**layout, "cost_instance": hits[0]}))
                if sales_controls(confirmed):
                    updates.setdefault(a, dict(index[a]))[line.quarters] = confirmed
                continue
            confirmed = line._replace(layout=compact({**layout, "filing_focus": hits[0]}))
            if supported(confirmed, item["start"], item["end"]):
                updates.setdefault(a, dict(index[a]))[line.quarters] = confirmed
    if not updates:
        return rows, set()
    current = {a: updates.get(a, index[a]) for a, *_ in filings if a in index}
    checked = replay(current)
    raw = {(r["fiscal_year"], r["period"], r["account"]): r for r in checked}
    gained = replaced = confirmed = redirected = withheld = 0
    for before, after in zip(rows, checked, strict=True):
        if before == after:
            continue
        if (before["account"] != "revenue"
                or any(before[k] != after[k] for k in ("cik", "account", "period", "fiscal_year", "start", "end",
                                                      "form", "filed", "accession", "reported_fy", "reported_fp"))):
            counts["sales_replay_conflict"] += 1
            return rows, set()
        if before["value"] is None:
            gained += after["value"] is not None
            continue
        if (before["value"], before["tag"], before["status"]) == (after["value"], after["tag"], after["status"]):
            confirmed += bool(not before["statement_file"] and after["statement_file"]
                              and "Varias bases de ingresos" in (before["quality_flag"] or "")
                              and not after["quality_flag"])
            continue
        if confirmed_residual(before, after, raw, current):
            redirected += after["value"] is not None
            withheld += after["value"] is None
            continue
        held = raw.get((before["fiscal_year"], before["period"], SEPARATE_SERIES.get(before["tag"])))
        if (not held or not after["value"] or after["status"] != "observado"
                or before["status"] != "observado" or not after.get("statement_file")
                or any(held[k] != before[k] for k in ("tag", "form", "filed", "accession", "start", "end",
                                                    "unit", "value", "status", "taxonomy"))):
            counts["sales_replay_conflict"] += 1
            return rows, set()
        replaced += 1
    if not (gained or replaced or confirmed or redirected or withheld):
        return rows, set()
    index.update(updates)
    counts["sales_replay_gained"] += gained
    counts["sales_replay_reclassified"] += replaced
    counts["sales_replay_confirmed"] += confirmed
    counts["sales_residuals_redirected"] += redirected
    counts["sales_residuals_withheld"] += withheld
    return checked, set(updates)
