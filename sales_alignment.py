"""Verify a separate quarter when the cumulative revenue label changes.

Never infer a quarter from the change of label. The issuer must explicitly
report both the quarter and gross profit, and both must reconcile exactly.
"""
from datetime import date, timedelta
from decimal import Decimal
import json

from face_review import BANK, COST, compact, sales_controls
from sales_concepts import SALES, SEPARATE_SERIES
from statement_evidence import HEADINGS, TAGS, quarter_id, rounded_end

WINDOWS = {"Q2": ("Q2", "Q1"), "Q3": ("Q3", "Q2"), "Q4": ("FY", "Q3")}


def match_disclosure(row, current, previous, first, total, ytd, facts, filings):
    """Use a common cost / gross-profit identity to corroborate a reported sale."""
    tag, headline = ytd["tag"], total["tag"]
    if (tag not in SALES or headline not in SEPARATE_SERIES or not facts or not row.get("start")
            or not ytd.get("sales_proof") or ytd.get("quality_flag") or total.get("quality_flag")
            or any(r.original_end or r.transition_end or r.form.endswith("/A") for r in (current, previous))):
        return False
    prior = previous.headlines.get(first)
    controls = sales_controls(prior)
    if not controls or len(controls.keys() & COST) != 1 or prior.focus != (prior.fy, prior.fp):
        return False
    cost, = controls.keys() & COST
    focus, earlier = WINDOWS[row["period"]]
    year = row["fiscal_year"]
    if ((current.reported_fy, current.reported_fp or focus, previous.reported_fy, previous.reported_fp or earlier)
            != (year, focus, year, earlier) or prior.tag != tag or prior.layout != ytd["sales_proof"]
            or controls[tag] != Decimal(ytd["value"]) or controls.keys() != {cost, tag, "GrossProfit"}):
        return False
    for report in (current, previous):
        candidates = [(a, f, d) for a, f, e, d in filings
                      if e == report.end and f.startswith(("10-K", "10-Q")) and d <= row["as_of"]]
        if candidates != [(report.accession, report.form, report.filed)]:
            return False

    concepts = facts["facts"].get("us-gaap", {})
    # A second possible total or a re-presented YTD amount is a veto.
    expected = {first: {tag, headline, "GrossProfit", cost}, row["start"]: {tag, "GrossProfit"}}
    current_values = {k: {} for k in expected}
    for key in {tag, "GrossProfit", cost, *TAGS, *BANK}:
        for unit, items in concepts.get(key, {}).get("units", {}).items():
            for item in items:
                if (item.get("accn") != current.accession or item.get("val") is None
                        or item.get("scenario") or item.get("segment")):
                    continue
                b, e = item.get("start"), item.get("end")
                if (b, e) == (first, previous.end):
                    return False
                if b not in expected or e != current.end or (key == cost and b != first):
                    continue
                if (key not in expected[b] or unit != "USD" or
                        (item.get("form"), item.get("filed"), str(item.get("fy")), item.get("fp")) !=
                        (current.form, current.filed, str(year), focus)):
                    return False
                value = str(item["val"])
                if Decimal(current_values[b].setdefault(key, value)) != Decimal(value):
                    return False
    if any(current_values[k].keys() != expected[k] for k in expected):
        return False
    quarter = current_values[row["start"]]
    if Decimal(current_values[first][headline]) != Decimal(total["value"]):
        return False
    proof = compact(dict(first=first, headline=headline, total=current_values[first],
                         gross=quarter["GrossProfit"], accession=previous.accession,
                         filed=previous.filed, end=previous.end, previous=prior.layout))
    result = dict(tag=tag, value=quarter[tag], unit="USD", reported_units="USD", taxonomy="us-gaap",
                  status="observado", quarter_sale=proof,
                  value_evidence="Trimestre reportado. Las ventas y la utilidad bruta concilian con ambos acumulados.")
    if not reconcile({**row, **result}, prior):
        return False
    row.update(result)
    return True


def reconcile(row, line):
    """Check both independent identities and the earlier primary statement."""
    if (not line or row["status"] != "observado" or row["account"] != "revenue"
            or row["period"] not in WINDOWS or row["unit"] != "USD" or row["taxonomy"] != "us-gaap"
            or row["tag"] not in SALES or row["tag"] != line.tag or not row["value"]
            or any(row.get(k) is not None for k in ("sales_proof", "prior_sales_proof", "sales_basis_start",
                                                    "sales_basis_value", "cumulative_value", "original_proof",
                                                    "statement_file", "submissions_end", "ytd_accession"))):
        return False
    focus, earlier = WINDOWS[row["period"]]
    data = json.loads(row["quarter_sale"])
    tag, headline = row["tag"], data["headline"]
    controls = sales_controls(line)
    amounts = {key: Decimal(v) for key, v in data["total"].items()}
    if (not controls or len(controls.keys() & COST) != 1 or line.layout != data["previous"]
            or json.loads(line.layout).get("no_other_total") is not True
            or " ".join(line.label.lower().split()).rstrip(" :;.") not in HEADINGS):
        return False
    cost, = controls.keys() & COST
    amount, gross = Decimal(row["value"]), Decimal(data["gross"])
    return (headline in SEPARATE_SERIES and set(controls) == {tag, cost, "GrossProfit"}
            and set(amounts) == {tag, headline, cost, "GrossProfit"}
            and line.cik == row["cik"] and line.accession == data["accession"] != row["accession"]
            and line.filed == data["filed"] and line.form == "10-Q" and line.archive == quarter_id(line.filed)
            and row["form"] == ("10-K" if focus == "FY" else "10-Q")
            and line.fy == str(row["fiscal_year"]) == row["reported_fy"]
            and row["reported_fp"] == focus and line.fp == earlier and line.quarters == earlier[1]
            and line.period == rounded_end(data["end"])
            and data["first"] < data["end"] <= line.filed < row["end"] <= row["filed"] <= row["as_of"]
            and (date.fromisoformat(data["end"]) + timedelta(days=1)).isoformat() == row["start"]
            and all(v.is_finite() for v in (*amounts.values(), amount, gross))
            and amount >= 0 and controls[tag] > 0 and amounts[cost] >= controls[cost] >= 0
            and amount + controls[tag] == amounts[tag] == amounts[headline]
            and gross + controls["GrossProfit"] == amounts["GrossProfit"] == amounts[headline] - amounts[cost])

