"""Recheck the serialized evidence before releasing a snapshot.

The build has already replayed the raw Company Facts for every issuer. This
second pass compares persisted recoveries to the packaged SEC evidence, and
checks that separate subsequent disclosures cannot enter the numeric panel.
"""
from collections import Counter
from datetime import date, timedelta
from decimal import Decimal
import json
import re

from annual_data import ACCOUNTS, POSTERIOR_FIELDS, RECOVERY_FIELDS, filing_url
from annual_sources import snapshot_database
from balance_evidence import supported_layout
from calculation_links import BASE, NAMES, quarter, validate_link
from comparative_evidence import REPORTS, TAGS
from face_review import SALES, sales_controls
import fund_totals
from sales_concepts import SEPARATE_SERIES
from sales_alignment import reconcile, WINDOWS as SALES_WINDOWS
from filing_recovery import XML_INPUT, validate_original, xml_reference
from statement_evidence import INDEX_FILE, INTERVALS, admissible_income_line, attribution, quarter_id, read_index, rounded_end

COUNTS = ("original_facts", "verified_sales", "sales_links", "balance_links", "posterior_facts",
          "declared_sales_quarters", "balance_corroborations", "aligned_quarters", "xml_accumulations",
          "sales_focus_inputs", "verified_standard_inputs", "sole_source_inputs", "balance_focus_inputs")
WINDOWS = {"Q2": ("H1", "Q1"), "Q3": ("9M", "H1"), "Q4": ("FY", "9M")}
SOURCE = r"\d{10}-\d{2}-\d{6}"


def disclosure(row, *, verified_close=False):
    """A later comparison is permitted exclusively on an otherwise empty basic cell."""
    if any(not row.get(k) for k in POSTERIOR_FIELDS):
        return False
    acc = row["posterior_accession"]
    form = row["posterior_form"]
    return (row["value"] is None and row["status"] == "cuenta_ausente"
            and row["accession"] and row["account"] == TAGS.get(row["posterior_tag"])
            and row["posterior_unit"] == "USD" and Decimal(row["posterior_value"]).is_finite()
            and re.fullmatch(SOURCE, acc) and acc != row["accession"] and form in REPORTS
            and (not row["submissions_end"] or verified_close) and row["form"].split("/")[0] in REPORTS
            and (row["start"] is None) == (ACCOUNTS[row["account"]][1] == "instant")
            and (not row["start"] or row["start"] < row["end"] and form == row["form"].split("/")[0])
            and row["end"] <= row["filed"] < row["posterior_filed"] <= row["as_of"]
            and row["posterior_url"] == filing_url(row["cik"], acc)
            and re.fullmatch(r"[1-9]\d*", row["posterior_reports"]))


def check_link(proof, line, hashes):
    name = proof["file"].removeprefix(BASE)
    if (hashes.get(name) != proof["sha256"] or quarter(name) != line.archive
            or not validate_link(proof, proof["parent"], proof["weights"], line.filed)):
        raise ValueError(f"Relación CAL sin respaldo en {line.accession}.")


def sales(row, index, hashes, counts):
    if row.get("quarter_sale") is not None:
        if not row["quarter_sale"] or row["period"] not in SALES_WINDOWS:
            return False
        prior = json.loads(row["quarter_sale"])
        line = index.get(prior["accession"], {}).get(SALES_WINDOWS[row["period"]][1][1])
        if not reconcile(row, line):
            return False
        proof = json.loads(line.layout)
        if "calculation" in proof:
            check_link(proof["calculation"], line, hashes)
        counts["aligned_quarters"] += 1
        return True
    if (row["account"] != "revenue" or row["tag"] not in SALES or not row["sales_proof"]
            or row["unit"] != "USD" or row["taxonomy"] != "us-gaap" or row["value"] is None):
        return False
    period = row["period"]
    derived = row["status"] in ("calculado_q4", "calculado_acumulados")
    if derived != bool(row["prior_sales_proof"]):
        return False
    if row.get("sales_basis_start") is not None or row.get("sales_basis_value") is not None:
        if (row["status"] != "observado" or period not in WINDOWS or not row.get("sales_basis_value")
                or not row.get("sales_basis_start") or row["sales_basis_start"] >= row["start"]
                or Decimal(row["value"]) == Decimal(row["sales_basis_value"]) != 0):
            return False
        citations = [("", "", WINDOWS[period][0], row["end"], row["sales_basis_value"])]
        counts["declared_sales_quarters"] += 1
    elif derived:
        current, prior = WINDOWS[period]
        previous = "original_ytd_" if row["original_ytd_value"] is not None else "ytd_"
        citations = [("", "", current, row["end"], row["cumulative_value"]),
                     ("prior_", previous, prior, row["ytd_end"], row[previous + "value"])]
    elif row["status"] == "observado":
        citations = [("", "", period, row["end"], row["value"])]
    else:
        return False
    for prefix, source, window, end, value in citations:
        acc, day = row[source + "accession"], row[source + "filed"]
        line = index.get(acc, {}).get(INTERVALS[window])
        if (not line or line.cik != row["cik"] or line.accession != acc or line.filed != day
                or (not prefix and line.form != row["form"]) or (prefix and line.form not in ("10-Q", "10-Q/A"))
                or line.period != rounded_end(end) or line.archive != quarter_id(day)
                or line.layout != row[prefix + "sales_proof"] or line.tag != row["tag"]
                or not sales_controls(line) or not admissible_income_line(line) or Decimal(value) != Decimal(line.amount)
                or any(row[prefix + k] != v for k, v in attribution(line).items()
                       if not prefix or k != "statement_caption")):
            return False
        if '"filing_focus"' in line.layout:
            from sales_focus import supported
            start = row["ytd_start"] if derived else row.get("sales_basis_start") or row["start"]
            if not supported(line, start, end):
                return False
            counts["sales_focus_inputs"] += 1
        if '"sole_source"' in line.layout:
            counts["sole_source_inputs"] += 1
        layout = json.loads(line.layout)
        if "expense_detail" in layout:
            check_link(layout["expense_detail"]["calculation"], line, hashes)
        link = layout.get("calculation")
        if link:
            check_link(link, line, hashes)
            counts["sales_links"] += 1
        counts["verified_sales"] += 1
    return True


def audit_xml_pair(row, originals):
    """Rejoin recovered cumulative inputs after serialization, without any date tolerance."""
    period = row["period"]
    if (period not in WINDOWS or row["status"] != ("calculado_q4" if period == "Q4" else "calculado_acumulados")
            or row["unit"] != "USD" or row["taxonomy"] != "us-gaap" or row["original_ytd_value"] is not None
            or date.fromisoformat(row["ytd_end"]) + timedelta(days=1) != date.fromisoformat(row["start"])
            or Decimal(row["cumulative_value"]) - Decimal(row["ytd_value"]) != Decimal(row["value"])):
        raise ValueError("Resta de acumulados XBRL incompatible.")
    links = []
    for window, prefix, field in zip(WINDOWS[period], ("", "ytd_"), ("cumulative_value", "ytd_value"), strict=True):
        source = originals.get((row["cik"], row["fiscal_year"], window, row["account"]))
        if not source:
            continue
        if (source["status"] != "observado" or source["tag"] != row["tag"] or source["unit"] != row["unit"]
                or source["taxonomy"] != row["taxonomy"] or source["start"] != row["ytd_start"]
                or Decimal(source["value"]) != Decimal(row[field])
                or any(source[k] != row[prefix + k] for k in ("accession", "end", "filed"))):
            raise ValueError("El documento XBRL y el acumulado divergen.")
        links.append(xml_reference(source))
    if not links or row["value_evidence"].count(XML_INPUT) != len(links) or not row["value_evidence"].endswith(" ".join(links)):
        raise ValueError("Falta la referencia al contexto del acumulado XBRL.")
    return len(links)


def audit_reclassifications(db, folder):
    """Check both raw standard series and every reference to a disputed headline.

    Unlike sector totals, a standard revenue tag needs no computation. Its
    cover proof lives in the presentation index, not in sales_proof. Verify
    references from annual, individual and accumulated periods separately.
    """
    from sales_focus import supported
    index_file = folder / INDEX_FILE
    if not index_file.is_file():
        return 0
    ids = [a for a, in db.execute("""
        SELECT DISTINCT accession FROM read_parquet(?)
        WHERE tag IN (SELECT unnest(?)) AND contains(layout, '"filing_focus"')
    """, [str(index_file), list(SEPARATE_SERIES)]).fetchall()]
    if not ids:
        return 0
    index = read_index(index_file, accessions=ids)
    rows = db.execute("""
        SELECT cik, accession, form, filed, period, account, tag, taxonomy, unit, status,
               "start", "end", value, cumulative_value, statement_file, statement_tag, statement_caption,
               statement_row, prior_statement_file, prior_statement_tag, prior_statement_row,
               ytd_accession, ytd_filed, ytd_start, ytd_end, ytd_value,
               original_ytd_accession, original_ytd_filed, original_ytd_value
        FROM read_parquet(?) WHERE value IS NOT NULL AND account IN (SELECT unnest(?))
          AND (accession IN (SELECT unnest(?)) OR ytd_accession IN (SELECT unnest(?))
               OR original_ytd_accession IN (SELECT unnest(?)))
    """, [str(folder / "annual.parquet"), ["revenue", *SEPARATE_SERIES.values()], ids, ids, ids]
    ).to_arrow_table().to_pylist()
    raw = {(r["cik"], r["accession"], r["form"], r["filed"], r["start"], r["end"], r["tag"], Decimal(r["value"]))
           for r in rows if r["account"] == SEPARATE_SERIES.get(r["tag"]) and r["taxonomy"] == "us-gaap"
           and r["unit"] == "USD" and r["status"] == "observado"}
    count = 0
    for row in rows:
        if row["account"] != "revenue" or not (row["statement_file"] or row["prior_statement_file"]):
            continue
        if row["status"] in ("calculado_q4", "calculado_acumulados"):
            current, prior = WINDOWS[row["period"]]
            previous = "original_ytd_" if row["original_ytd_value"] is not None else "ytd_"
            refs = [("", "", current, row["ytd_start"], row["end"], row["cumulative_value"]),
                    ("prior_", previous, prior, row["ytd_start"], row["ytd_end"], row[previous + "value"])]
        else:
            refs = [("", "", row["period"], row["start"], row["end"], row["value"])]
        for prefix, field, window, start, end, amount in refs:
            acc = row[field + "accession"]
            line = index.get(acc, {}).get(INTERVALS[window])
            if not (line and line.tag in SEPARATE_SERIES and line.layout and '"filing_focus"' in line.layout
                    and row[prefix + "statement_file"]):
                continue
            proof = json.loads(line.layout)["filing_focus"]
            if (not supported(line, start, end) or line.cik != row["cik"] or line.filed != row[field + "filed"]
                    or line.form != ("10-Q" if prefix else row["form"]) or Decimal(line.amount) != Decimal(amount)
                    or row["unit"] != "USD" or row["taxonomy"] != "us-gaap"
                    or any(row[prefix + k] != v for k, v in attribution(line).items()
                           if not prefix or k != "statement_caption")
                    or any((line.cik, acc, line.form, line.filed, start, end, tag, Decimal(proof["api_values"][tag]))
                           not in raw for tag in (line.tag, proof["rival"]))):
                raise ValueError(f"Reclasificación sin ambas series originales en {acc}.")
            count += 1
    return count


def audit_recoveries(folder, info):
    counts = Counter()
    evidence = info.get("presentation") or {}
    hashes = evidence.get("calculations", {})
    for name, sha in hashes.items():
        if (not NAMES.fullmatch(name) or quarter(name) not in evidence["archives"]
                or not re.fullmatch("[a-f0-9]{64}", sha)):
            raise ValueError("Origen de los cálculos XBRL incompatible con la versión.")
    # Predicates are pushed into Parquet. No materialization of the full history.
    recovery = "coalesce(" + ", ".join(RECOVERY_FIELDS) + ") IS NOT NULL"
    with snapshot_database("512MB") as db:
        if evidence:
            counts["verified_standard_inputs"] = audit_reclassifications(db, folder)
        if db.execute(f"SELECT count(*) FROM read_parquet(?) WHERE {recovery}",
                      [str(folder / "ifrs.parquet")]).fetchone()[0]:
            raise ValueError("Una recuperación US GAAP se mezcló con el historial NIIF.")
        rows = db.execute(f"""
            SELECT cik, fiscal_year, account, period, status, unit, taxonomy, value, tag, context_ref,
                   accession, form, filed, "start", "end", as_of, reported_fy, reported_fp, submissions_end,
                   value_evidence, period_evidence, statement_tag, statement_caption, statement_file, statement_row,
                   prior_statement_file, prior_statement_row, prior_statement_tag, cumulative_value,
                   ytd_value, ytd_accession, ytd_filed, ytd_end, ytd_start, original_ytd_value, original_ytd_accession,
                   original_ytd_filed, balance_layout, balance_inputs, balance_check_tag, balance_check_redeemable, balance_check_equity,
                   balance_check_assets, balance_capitalization,
                   {', '.join(RECOVERY_FIELDS)}
            FROM read_parquet(?)
            WHERE {recovery} OR contains(balance_layout, '"calculation"') OR contains(balance_layout, '"filing_focus"')
               OR contains(value_evidence, ?)
               OR (account='revenue' AND tag IN (SELECT unnest(?)) AND value IS NOT NULL)
               OR (tag IN (SELECT unnest(?)) AND value IS NOT NULL)
        """, [str(folder / "annual.parquet"), XML_INPUT, list(SALES), list(fund_totals.TITLES)]).to_arrow_table()
    accessions = {a for k in ("accession", "ytd_accession", "original_ytd_accession")
                  for a in rows[k].to_pylist() if a}
    accessions.update(json.loads(p)["accession"] for p in rows["quarter_sale"].to_pylist() if p)
    index = read_index(folder / INDEX_FILE, accessions=accessions) if evidence and accessions else {}
    verified = set()
    if info.get("registrants"):
        import registrant_index
        from registrant_scope import DETAILS
        requested = {a for a, original in zip(rows["accession"].to_pylist(), rows["submissions_end"].to_pylist())
                     if a and original}
        for a, _, payload in registrant_index.rows(folder / registrant_index.FILE, requested):
            record = json.loads(payload)
            if "verified_end" in record:
                registrant_index.validate_record(record, {k: record[k] for k in DETAILS})
                verified.add((a, record["primary"], record["form"], record["filed"], record["end"], record["verified_end"]))
    originals, derived = {}, []
    for batch in rows.to_batches(max_chunksize=4096):
        for row in batch.to_pylist():
            a = row["accession"]
            if any(row[k] is not None for k in POSTERIOR_FIELDS):
                key = a, row["cik"], row["form"], row["filed"], row["submissions_end"], row["end"]
                if not disclosure(row, verified_close=key in verified):
                    raise ValueError(f"Comparativo posterior incompatible en {a}.")
                counts["posterior_facts"] += 1
            if row["tag"] in fund_totals.TITLES and row["original_proof"] is None:
                raise ValueError(f"Total de valor razonable sin comprobación del estado en {a}.")
            if row["original_proof"] is not None:
                if json.loads(row["original_proof"]).get("basis") == fund_totals.BASIS:
                    sheet = index.get(a, {}).get(fund_totals.BASIS)
                    if not sheet:
                        raise ValueError(f"Falta el balance de activos netos de {a}.")
                    check_link(json.loads(sheet.layout)["calculation"], sheet, hashes)
                if not validate_original(row, index):
                    raise ValueError(f"Contexto original sin prueba en {a}.")
                counts["original_facts"] += 1
                key = row["cik"], row["fiscal_year"], row["period"], row["account"]
                if key in originals:
                    raise ValueError("Dos importes del XML para una misma observación.")
                originals[key] = row
            if XML_INPUT in (row["value_evidence"] or ""):
                derived.append(row)
            if (row["sales_proof"] is not None or row["prior_sales_proof"] is not None or row["quarter_sale"] is not None
                    or row["sales_basis_start"] is not None or row["sales_basis_value"] is not None
                    or row["account"] == "revenue" and row["tag"] in SALES):
                if not sales(row, index, hashes, counts):
                    raise ValueError(f"Ingreso sin conciliación en {a}.")
            if row["balance_corroboration"] or row["balance_layout"] and (
                    '"calculation"' in row["balance_layout"] or '"filing_focus"' in row["balance_layout"]):
                plan = json.loads(row["balance_layout"])
                sheet = index.get(a, {}).get("0")
                if (not sheet or sheet.cik != row["cik"] or sheet.filed != row["filed"]
                        or sheet.period != rounded_end(row["end"]) or sheet.form != row["form"]
                        or row["account"] != "liabilities" or sheet.layout != row["balance_layout"]
                        or not supported_layout(plan, json.loads(row["balance_inputs"]), row["balance_check_tag"],
                                                row["balance_check_equity"], row["balance_check_redeemable"],
                                                row["balance_corroboration"])):
                    raise ValueError(f"Desglose de pasivos sin relación de cálculo en {a}.")
                if "filing_focus" in plan:
                    from balance_focus import EXPLANATION, supported as supported_balance
                    if row["value_evidence"] != EXPLANATION or not supported_balance(sheet, row):
                        raise ValueError(f"Periodo del balance sin confirmar en {a}.")
                    counts["balance_focus_inputs"] += 1
                if "calculation" in plan:
                    check_link(plan["calculation"], sheet, hashes)
                    counts["balance_links"] += 1
                if row["balance_corroboration"]:
                    counts["balance_corroborations"] += 1
    for row in derived:
        counts["xml_accumulations"] += audit_xml_pair(row, originals)
    if any(counts[k] != info["verified"].get(k, 0) for k in COUNTS):
        raise ValueError("Las cifras documentadas no coinciden con los controles previos a la publicación.")
    return dict(counts)
