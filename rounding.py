"""Test whether disclosed XBRL precision can reconcile a complete fiscal year.

This is a cross-period check. It never substitutes the midpoint of an
interval for an observation or invents a precision for a derived quarter.
"""
from datetime import date, timedelta
from decimal import Decimal
import re

import pandas as pd

from annual_data import PERIODS, REPORT_PERIOD
from precision_index import ARCHIVE, DECIMALS, joint_precision
from source_checks import DIRECT, DERIVED
from sec_notes import NAME

COMPATIBLE = "Compatible con redondeo declarado"
PROOF = "precision_serie"
GROUP = ["cik", "fiscal_year", "account"]
FLAGS = ["quality_flag", "comparative_value", "original_ytd_value", "reported_value"]
FIELDS = ["period", "form", "filed", "accession", "start", "end", "value", "status", "tag", "unit",
          "taxonomy", "reported_fy", "reported_fp", "source_check", "control_report_date",
          "ytd_accession", "ytd_start", "ytd_end", "ytd_value", "ytd_tag", *FLAGS, DECIMALS, ARCHIVE]


def interval(value, digits):
    if digits != "INF" and not re.fullmatch(r"0|-(?:[1-9]|1[0-2])", digits or ""):
        return None
    amount = Decimal(value)
    step = Decimal(0) if digits == "INF" else Decimal(1).scaleb(-int(digits))
    if not amount.is_finite() or (step and amount % step):
        return None
    return amount - step / 2, amount + step / 2


def reconcile_intervals(bounds):
    """Carry a *single* feasible cumulative range through all comparisons.

    Independent pairwise checks can pass even when no common half-year
    amount works. An exact value can sit inside a rounding interval, but
    touching an uncertain endpoint is insufficient. An FY minus 9M
    residual is not a fourth witness.
    """
    low, high = bounds["Q1"]
    for single, total in (("Q2", "H1"), ("Q3", "9M"), ("Q4", "FY")):
        if single == "Q4" and single not in bounds:
            break
        low, high = low + bounds[single][0], high + bounds[single][1]
        a, b = bounds[total]
        if low == high:
            if not (a < low < b or a == low == b):
                return False
            continue
        if a == b:
            if not low < a < high:
                return False
            low = high = a
            continue
        low, high = max(low, a), min(high, b)
        if low >= high:
            return False
    return True


def corroborate(rows):
    """Require seven aligned observations with no conflicting evidence."""
    series = {r.period: r for r in rows}
    if len(rows) != 7 or set(series) != set(PERIODS):
        return None
    quarters = [series[p] for p in ("Q1", "Q2", "Q3", "Q4")]
    first, last = quarters[0], quarters[-1]
    if (not first.tag or len({r.accession for r in quarters}) != 4
            or len({r.control_report_date for r in rows}) != 1
            or any(not r.start or not r.end or not r.filed or not r.accession or not r.value
                   or not r.start < r.end <= r.filed
                   or r.tag != first.tag or r.unit != "USD" or r.taxonomy != "us-gaap"
                   or r.reported_fy != str(r.fiscal_year) or r.reported_fp != REPORT_PERIOD[r.period]
                   or r.form != ("10-K" if r.period in ("Q4", "FY") else "10-Q")
                   or any(getattr(r, k) is not None for k in FLAGS) for r in rows)):
        return None
    if first.control_report_date and first.start <= first.control_report_date <= last.end:
        return None
    for a, b in zip(quarters, quarters[1:]):
        if not a.filed < b.filed or date.fromisoformat(a.end) + timedelta(days=1) != date.fromisoformat(b.start):
            return None
    for part, quarter in zip(("H1", "9M", "FY"), quarters[1:]):
        total = series[part]
        if (total.start, total.end, total.accession, total.filed) != (
                first.start, quarter.end, quarter.accession, quarter.filed):
            return None
    bounds = {}
    proof = []
    for p in ("Q1", "Q2", "H1", "Q3", "9M", "Q4", "FY"):
        r = series[p]
        if p == "Q4" and r.status == "calculado_q4":
            nine = series["9M"]
            if (r.source_check != DERIVED or r.ytd_accession != nine.accession
                    or (r.ytd_start, r.ytd_end) != (nine.start, nine.end)
                    or (r.ytd_tag and r.ytd_tag != nine.tag) or r.ytd_value is None
                    or Decimal(r.ytd_value) != Decimal(nine.value)
                    or Decimal(r.value) + Decimal(nine.value) != Decimal(series["FY"].value)):
                return None
            proof.append("Q4=FY−9M")
            continue
        joint = getattr(r, "entity_evidence", None)
        certified = (joint_precision(r) == (r.decimales_xbrl, r.archivo_precision_sec)
                     if joint else NAME.fullmatch(r.archivo_precision_sec or ""))
        if r.status != "observado" or r.source_check != DIRECT or not certified:
            return None
        bounds[p] = interval(r.value, r.decimales_xbrl)
        if bounds[p] is None:
            return None
        proof.append(f"{p}={r.decimales_xbrl} ({r.accession}, {r.archivo_precision_sec})")
    if reconcile_intervals(bounds):
        return " | ".join(proof)
    return None


def classify(frame, checks):
    if not set(FIELDS).issubset(frame):
        return checks
    mismatch = (checks.control.eq("Diferencia") |
                (checks.diferencia_acumulado_usd.notna() & checks.diferencia_acumulado_usd.ne("0")))
    checks[PROOF] = pd.Series(pd.NA, index=checks.index, dtype="string")
    if not mismatch.any():
        return checks
    keys = checks.loc[mismatch, GROUP].drop_duplicates()
    additional = ["entity_evidence"] if "entity_evidence" in frame else []
    selected = frame[GROUP + FIELDS + additional].merge(keys, on=GROUP, validate="many_to_one")
    # Preserve the original Decimal strings. Convert missing fields to None for
    # deterministic comparisons across Arrow-backed and ordinary data frames.
    selected = selected.astype(object).where(selected.notna(), None)
    groups = {}
    for r in selected.itertuples(index=False):
        groups.setdefault((r.cik, r.fiscal_year, r.account), []).append(r)
    proofs = {key: proof for key, rows in groups.items() if (proof := corroborate(rows))}
    if proofs:
        checks[PROOF] = pd.array([proofs.get(key) for key in checks[GROUP].itertuples(index=False, name=None)],
                                 dtype="string")
        checks.loc[mismatch & checks[PROOF].notna(), "control"] = COMPATIBLE
    return checks
