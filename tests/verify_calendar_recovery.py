"""Offline stress test of fiscal assignment with deliberately corrupted SEC labels.

Build the expected sequence from the unmodified originals. The extraction
code only receives the perturbed facts, never the answer key. All edits are
in memory. A missing answer and an incorrect assignment are counted separately.
"""
import argparse
from collections import Counter, defaultdict
from datetime import date, timedelta
import json
from pathlib import Path
from zipfile import ZipFile

from annual_data import ACCOUNTS, fiscal_reports
from annual_sources import history


BALANCE = {"Assets", "LiabilitiesAndStockholdersEquity"}
TAGS = {tag for _, _, family in ACCOUNTS.values() for tag in family} | BALANCE


def windows(facts, filings):
    """Independent labels from agreed USD facts and five consecutive dated filings."""
    labels = defaultdict(set)
    entries = defaultdict(list)
    for tag, data in facts["facts"].get("us-gaap", {}).items():
        if tag not in TAGS:
            continue
        for row in data["units"].get("USD", ()):
            acc = row.get("accn")
            if (acc not in filings or filings[acc][0] != row.get("form") or filings[acc][2] != row.get("filed")
                    or row.get("val") is None or row.get("scenario") or row.get("segment")
                    or not row.get("fy") or not row.get("fp")):
                continue
            if filings[acc][1] != row.get("end"):
                # Keep only genuine prior balances, never use them in the answer key.
                if tag in BALANCE and not row.get("start") and (row.get("end") or "") < filings[acc][1]:
                    entries[acc].append((tag, row))
                continue
            labels[acc].add((int(row["fy"]), row["fp"]))
            entries[acc].append((tag, row))
    # Exclude even untagged amendments, transitions or extra filings in the interval.
    ordered = sorted(filings, key=lambda a: filings[a][1])
    sequences = {}
    for i in range(len(ordered) - 4):
        group = ordered[i:i + 5]
        forms, ends, dates = zip(*(filings[a] for a in group))
        if forms != ("10-K", "10-Q", "10-Q", "10-Q", "10-K") or any(len(labels[a]) != 1 for a in group):
            continue
        if ((i and filings[ordered[i - 1]][1] == ends[0])
                or (i + 5 < len(ordered) and filings[ordered[i + 5]][1] == ends[-1])
                or not all(left < right for items in (ends, dates) for left, right in zip(items, items[1:]))):
            continue
        if (date.fromisoformat(ends[-1]) - date.fromisoformat(ends[0])).days not in (364, 365, 366, 371):
            continue
        original = [next(iter(labels[a])) for a in group]
        y = original[-1][0]
        if original == [(y - 1, "FY"), (y, "Q1"), (y, "Q2"), (y, "Q3"), (y, "FY")]:
            sequences[y] = dict(zip(original, group))
    return sequences, entries


def trial(expected, entries, filings, changes, cutoff, withhold=None, untagged=None, exhibit=None,
          wrong_close=None):
    facts = {}
    reports = []
    for key, acc in expected.items():
        if key == wrong_close:
            form, end, filed = filings[acc]
            # A filing date in place of the period end is a real SEC failure mode.
            shifted = filed if filed != end else (date.fromisoformat(end) - timedelta(days=1)).isoformat()
            reports.append((acc, form, shifted, filed))
        elif key == exhibit:
            form, end, filed = filings[acc]
            earlier = (date.fromisoformat(filed) - timedelta(days=1)).isoformat()
            reports.extend([("untagged-" + acc, form, end, earlier), (acc, form + "/A", end, filed)])
        else:
            reports.append((acc, *filings[acc]))
        if key == untagged:
            continue  # Keep the original 10-K in Submissions, remove its facts.
        for tag, original in entries[acc]:
            if key == withhold and original.get("start"):
                continue
            data = facts.setdefault(tag, {"units": {"USD": []}})
            year, period = changes.get(key, key)
            data["units"]["USD"].append(dict(original, fy=year, fp=period))
    result, _, _ = fiscal_reports({"facts": {"us-gaap": facts}}, reports, cutoff)
    for key, report in result.items():
        if expected.get(key) != report.accession:
            raise AssertionError(f"{report.accession} en {key}, se esperaba {expected.get(key)}")
        if report.end != filings[report.accession][1]:
            raise AssertionError(f"Cierre alterado en {report.accession}, {key}")
    return set(result)


def challenge_annual_labels(y, expected, run, totals):
    """Use three consecutive fiscal years with a separate, unaltered answer key."""
    if run({}, expected) != expected.keys():
        return
    targets = {(y, p) for p in ("Q1", "Q2", "Q3", "FY")}
    missing = (y - 1, "FY")
    shifted = {(y, "FY"): missing}
    restored = run(shifted, expected, untagged=missing)
    if missing in restored:
        raise AssertionError("Se rellenó un informe del que se retiraron todos los datos.")
    totals["salto_recuperado" if targets <= restored else "salto_retenido"] += 1
    # A disputed annual balance is still observable, but its year is not.
    incomplete = run(shifted, expected, withhold=(y, "Q3"), untagged=missing)
    if {(y, "FY"), missing} & incomplete:
        raise AssertionError("Se decidió el año sin los acumulados necesarios.")
    prior_to_next = {k: a for k, a in expected.items() if k[0] <= y}
    if {(y, "FY"), missing} & run(shifted, prior_to_next, untagged=missing):
        raise AssertionError("Se decidió el año antes del cierre que lo confirma.")
    totals["salto_sin_evidencia_retenido"] += 1

    # The last two 10-Ks share a year, with no subsequent 10-K in scope.
    # Keep only the next opening 10-Q to independently confirm the last balance.
    truncated = prior_to_next | {(y + 1, "Q1"): expected[y + 1, "Q1"]}
    annual_pair = {(y, "FY"), missing}
    result = run(shifted, truncated)
    if annual_pair & result and not annual_pair <= result:
        raise AssertionError("Se aceptó un solo ejercicio de un par ambiguo.")
    totals["par_recuperado" if annual_pair <= result else "par_retenido"] += 1
    if annual_pair & run(shifted, truncated, withhold=(y+1, "Q1")):
        raise AssertionError("Se usó un trimestre de confirmación sin datos de duración.")
    totals["par_sin_evidencia_retenido"] += 1

    # The next exercise is complete but the two previous 10-Ks now
    # share a label. Shift all three quarter labels one year ahead.
    duplicate = {(y - 2, "FY"): missing}
    duplicate.update({(y, p): (y + 1, p) for p in ("Q1", "Q2", "Q3")})
    restored = run(duplicate, expected)
    totals["duplicado_recuperado" if targets <= restored else "duplicado_retenido"] += 1
    if targets <= run(duplicate, expected, withhold=(y, "Q2")):
        raise AssertionError("Se completó un ejercicio duplicado sin el semestre.")
    totals["duplicado_sin_evidencia_retenido"] += 1


def exercise(code, facts, filings, cutoff):
    years, entries = windows(facts, filings)
    totals = Counter()
    for y, original in years.items():
        def run(changes, answer=original, withhold=None, untagged=None):
            return trial(answer, entries, filings, changes, cutoff, withhold, untagged)

        if run({}) != original.keys():
            totals["base_incompleta"] += 1
            continue
        totals["ejercicios"] += 1
        # Rotate both the hidden quarter and the direction of the collision across the panel.
        slot = (int(code) + y) % 3
        other = (slot + 1 + (int(code) + y) % 2) % 3
        key = (y, f"Q{1 + slot}")
        changes = {key: (y, f"Q{1 + other}")}
        restored = run(changes)
        totals["trimestre_recuperado" if key in restored else "trimestre_retenido"] += 1
        # Hide the prior 10-K facts and label a second or third quarter as
        # annual. There is no following filing to rescue a failed reconciliation.
        disputed = y, f"Q{2 + (int(code) + y) % 2}"
        annual_label = {disputed: (y, "FY")}
        recovered = run(annual_label, untagged=(y - 1, "FY"))
        totals["etiqueta_FY_recuperada" if disputed in recovered else "etiqueta_FY_retenida"] += 1
        if disputed in run(annual_label, withhold=disputed, untagged=(y - 1, "FY")):
            raise AssertionError(f"{code} {disputed} se recuperó sin los flujos requeridos")
        totals["etiqueta_FY_sin_evidencia_retenida"] += 1
        # Reverse the mismatch. The duration belongs to the 10-K, even
        # when the metadata declares Q4. Withholding it must block the FY.
        annual = y, "FY"
        quarterly_label = {annual: (y, "Q4")}
        full = annual in run(quarterly_label)
        totals["anual_Q4_recuperado" if full else "anual_Q4_retenido"] += 1
        if annual in run(quarterly_label, withhold=annual):
            raise AssertionError(f"{code} {annual} se asignó sin contexto anual")
        totals["anual_Q4_sin_evidencia_retenido"] += 1
        # Keep Company Facts unmodified and hide the form suffix in the
        # exhibit of a later amendment. Rotate through all four positions.
        exhibit = y, ("FY", "Q1", "Q2", "Q3")[(int(code) + y) % 4]
        selected = trial(original, entries, filings, {}, cutoff, exhibit=exhibit)
        totals["enmienda_recuperada" if exhibit in selected else "enmienda_retenida"] += 1
        if exhibit in trial(original, entries, filings, {}, cutoff, withhold=exhibit, exhibit=exhibit):
            raise AssertionError(f"{code} {exhibit} se asignó sin prueba de la enmienda")
        totals["enmienda_sin_evidencia_retenida"] += 1
        # Keep the closing balance but deny the duration evidence needed to resolve a tie.
        if any(not r.get("start") for _, r in entries[original[key]]):
            if key in run(changes, withhold=key):
                raise AssertionError(f"{code} {key} se recuperó sin prueba de duración")
            totals["sin_evidencia_retenido"] += 1
        if y + 1 in years and years[y + 1][y, "FY"] == original[y, "FY"]:
            both = original | years[y + 1]
            following = y + 1, "Q1"
            six = original | {following: both[following]}
            restored = trial(six, entries, filings, {}, cutoff, wrong_close=annual)
            totals["fecha_anual_recuperada" if annual in restored else "fecha_anual_retenida"] += 1
            if annual in trial(six, entries, filings, {}, cutoff, withhold=following, wrong_close=annual):
                raise AssertionError(f"{code} {annual} se aceptó sin apertura del siguiente ejercicio.")
            totals["fecha_sin_apertura_retenida"] += 1
            altered = {(y, "FY"): (y - 1, "FY"), (y, "Q3"): (y, "Q2")}
            completed = run(altered, both) == both.keys()
            totals["doble_recuperado" if completed else "doble_retenido"] += 1
            if y - 1 in years and years[y - 1][y - 1, "FY"] == original[y - 1, "FY"]:
                challenge_annual_labels(y, years[y - 1] | both, run, totals)
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, help="Carpeta con companyfacts.zip, submissions.zip y tickers.json")
    parser.add_argument("--as-of", type=date.fromisoformat, required=True)
    args = parser.parse_args()
    cutoff = args.as_of.isoformat()
    tickers = json.loads((args.archives / "tickers.json").read_bytes())
    codes = sorted({str(t["cik_str"]).zfill(10) for t in tickers.values()})
    totals, sics = Counter(), set()
    with ZipFile(args.archives / "submissions.zip") as sub, ZipFile(args.archives / "companyfacts.zip") as raw:
        for i, code in enumerate(codes, 1):
            if i % 500 == 0:
                print(i, len(codes), totals, flush=True)
            name = f"CIK{code}.json"
            if name not in sub.NameToInfo or name not in raw.NameToInfo:
                continue
            issuer = json.loads(sub.read(name))
            facts = json.loads(raw.read(name), parse_float=str)
            if not facts.get("cik"):
                totals["sin_identidad"] += 1
                continue
            if not facts.get("facts", {}).get("us-gaap"):
                continue
            if int(facts["cik"]) != int(code) or int(issuer["cik"]) != int(code):
                raise ValueError(f"CIK incompatible con {name}")
            reports = history(issuer["filings"], 2009, lambda path: json.loads(sub.read(path)))
            filings = {a: (f, e, d) for a, f, e, d in reports if e <= d <= cutoff}
            result = exercise(code, facts, filings, cutoff)
            totals.update(result)
            if result["ejercicios"]:
                totals["emisores"] += 1
                if issuer.get("sic"):
                    sics.add(issuer["sic"])
    if not all(totals[k] for k in ("trimestre_recuperado", "sin_evidencia_retenido", "doble_recuperado",
                                   "etiqueta_FY_recuperada", "anual_Q4_recuperado", "enmienda_recuperada")):
        raise ValueError("Muestra insuficiente para comprobar todos los escenarios.")
    print(totals, "SIC", len(sics))


if __name__ == "__main__":
    main()
