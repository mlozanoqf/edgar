"""Check the serialized evidence for each filing signed by several issuers."""
from collections import Counter, defaultdict
from itertools import groupby
import json
from decimal import Decimal

import pyarrow.parquet as pq

import registrant_index
from registrant_scope import DETAILS, REFERENCES, annotate, contexts_for, lookup, provenance
from source_facts import document_inputs


def validated_records(folder, info):
    """Check the identities inside the evidence, independently of file hashes."""
    listed = set(pq.read_table(folder / "issuers.parquet", columns=["cik"]).column(0).to_pylist())
    members = set()
    records = {}
    role_count = 0
    for acc, filers, data in registrant_index.rows(folder / registrant_index.FILE):
        record = json.loads(data)
        if (acc in records or acc != record["accession"] or filers != record["filers"]
                or record["filed"] > info["as_of"]):
            raise ValueError(f"Datos incompatibles del informe conjunto {acc}.")
        registrant_index.validate_record(record, {k: record[k] for k in DETAILS})
        role_count += len(record["roles"])
        records[acc] = record
        members.update(listed.intersection(filers))
    meta = info["registrants"]
    if (len(records) != meta["rows"] or sorted(members) != meta["participants"]
            or sum(len(r["filers"]) == 1 for r in records.values()) != meta.get("solo", 0)
            or records.keys() & meta.get("skipped", {}).keys()
            or role_count != meta["roles"] or role_count - len(records) != meta["secondary"]
            or not 0 <= meta["retained"] <= len(records)):
        raise ValueError("No coinciden los declarantes del índice de informes conjuntos.")
    return records


def audit_registrants(folder, info):
    """Replay each XML link after writing Parquet, including separate co-filers."""
    from annual_sources import snapshot_database
    from joint_history import JOINT_FILE
    records = validated_records(folder, info) if info.get("registrants") else {}
    by_issuer = defaultdict(dict)
    for a, entry in records.items():
        for code in entry["filers"]:
            by_issuer[code][a] = entry
    fields = ("scoped_rows", "scoped_values", "member_values")
    counts = Counter()
    paths = ["annual.parquet", "ifrs.parquet"]
    if info.get("cofilers"):
        paths.append(JOINT_FILE)
    with snapshot_database("640MB", threads=1) as db:
        db.execute("CREATE TABLE joint_ids AS SELECT unnest(?::VARCHAR[]) AS acc", [list(records)])
        for name in paths:
            path = str(folder / name)
            if not records:
                if db.execute("SELECT count(entity_evidence) FROM read_parquet(?)", [path]).fetchone()[0]:
                    raise ValueError("Falta el índice de declarantes conjuntos.")
                continue
            # This search also finds appending a filing to a CIK outside
            # the index, or deleting the evidence from just one CSV row.
            condition = " OR ".join(f"{field} IN (SELECT acc FROM joint_ids)" for field in REFERENCES)
            batch = db.execute(f"""
                SELECT * FROM read_parquet(?) WHERE entity_evidence IS NOT NULL OR
                  ((value IS NOT NULL OR posterior_value IS NOT NULL) AND
                    ({condition} OR json_extract_string(quarter_sale, '$.accession') IN (SELECT acc FROM joint_ids)))
            """, [path]).to_arrow_reader(1024)
            stream = (r for page in batch for r in page.to_pylist())
            for cik, rows in groupby(stream, key=lambda x: x["cik"]):
                linked = by_issuer.get(cik)
                if not linked:
                    raise ValueError(f"Informe conjunto ajeno al CIK {cik}.")

                def checked():
                    for row in rows:
                        ids = {row[k] for k in REFERENCES}
                        if row["quarter_sale"]:
                            ids.add(json.loads(row["quarter_sale"])["accession"])
                        if any(a in records and a not in linked for a in ids):
                            raise ValueError(f"Declarante incorrecto en un insumo de {cik}.")
                        yield row

                verified = annotate(cik, checked(), linked, recheck=True)
                if name != JOINT_FILE:
                    counts.update(verified)
    if any(counts[key] != info["verified"].get(key, 0) for key in fields):
        raise ValueError("El conteo de los importes por declarante conjunto es incompatible.")
    return counts


def corrected_entities(db, records, args, changed):
    """Allow removal only with affirmative XML proof that the old inputs belong elsewhere."""
    if not records:
        return 0, 0
    first, last = args[1:3]
    affected = {a for a, rec in records.items()
                if any(first <= c <= last and c != rec["primary"] for c in rec["filers"])}
    if not affected:
        return 0, 0
    prior = "SELECT * FROM read_parquet(?) WHERE value IS NOT NULL AND cik BETWEEN ? AND ?"
    current = "SELECT * FROM read_parquet(?) WHERE cik BETWEEN ? AND ?"
    pairs = db.execute(f"""
        SELECT a AS old_row, b AS new_row FROM ({prior}) a
        JOIN ({current}) b USING (cik, fiscal_year, period, account)
        WHERE (a.accession IN (SELECT unnest(?)) OR a.ytd_accession IN (SELECT unnest(?)))
          AND ({changed})
    """, [*args, sorted(affected), sorted(affected)]).to_arrow_table().to_pylist()
    indexes = defaultdict(dict)

    def amounts(acc, owner):
        if acc not in indexes[owner]:
            indexes[owner].update(lookup({acc: records[acc]}, owner))
        return indexes[owner].get(acc, {})

    replaced = withdrawn = 0
    for pair in pairs:
        old, new = pair["old_row"], pair["new_row"]
        code = old["cik"]
        wrong = set()
        for (acc, _), items in document_inputs([old]).items():
            if acc not in affected:
                continue
            record = records[acc]
            owner = record["primary"]
            if code == owner:
                continue
            if code not in record["filers"]:
                raise ValueError(f"El CIK {code} no pertenece al informe conjunto {acc}.")
            # Every prior source fact must exist in the primary's own
            # default contexts. A resemblance between totals is not evidence.
            contexts_for(record, owner, items, amounts(acc, owner))
            own = amounts(acc, code)
            for item in items:
                key = tuple(item[k] for k in ("taxonomy", "tag", "unit", "start", "end"))
                if Decimal(item["value"]) not in {n for n, *_ in own.get(key, ())}:
                    wrong.add(acc)
        if not wrong:
            continue
        if new["value"] is not None:
            if any(old[k] != new[k] for k in ("form", "accession", "filed", "unit", "taxonomy", "start", "end")):
                raise ValueError(f"El reemplazo corresponde a otro informe o periodo de {code}.")
            for (acc, _) in document_inputs([new]):
                if acc in records:
                    amounts(acc, code)
            if not new["entity_evidence"] or provenance(new, records, indexes[code]) != new["entity_evidence"]:
                raise ValueError(f"El reemplazo carece de pruebas para {code}.")
            replaced += 1
        else:
            # Even an erroneous old amount must not be an excuse to drop
            # a unique direct amount that is available for this legal entity.
            if old["status"] in ("observado", "observado_ifrs"):
                key = tuple(old[k] for k in ("taxonomy", "tag", "unit", "start", "end"))
                own = amounts(old["accession"], code)
                if len({v for v, *_ in own.get(key, ())}) == 1:
                    raise ValueError(f"Se descartó una cifra propia de {code} en {old['accession']}.")
            withdrawn += 1
    return replaced, withdrawn


def amended_amounts(db, records, args):
    """Prove later amendments absent from the old Company Facts response.

    Keep this separate from reassignment of joint filings. Even a confirmed
    amendment cannot displace an unrelated concept, unit or fiscal interval.
    """
    first, last = args[1:3]
    ids = [a for a, r in records.items() if r["confirmed"] and r["form"].endswith("/A")
           and first <= r["primary"] <= last and r["filers"] == [r["primary"]]]
    if not ids:
        return 0, 0, 0
    pairs = db.execute("""
        WITH before_rows AS (SELECT * FROM read_parquet(?) WHERE cik BETWEEN ? AND ? AND value IS NOT NULL),
             after_rows AS (SELECT * FROM read_parquet(?) WHERE cik BETWEEN ? AND ?)
        SELECT a AS old_row, b AS new_row FROM before_rows a
          JOIN after_rows b USING (cik, fiscal_year, period, account)
        WHERE b.accession IN (SELECT unnest(?)) AND a.accession <> b.accession
    """, [*args, ids]).to_arrow_table().to_pylist()
    indexes = {}
    changed = blocked = 0
    for pair in pairs:
        old, new = pair["old_row"], pair["new_row"]
        acc, code = new["accession"], new["cik"]
        r = records[acc]
        header = r["identity"]
        if (code != r["primary"] or not new["filed"] > old["filed"]
                or new["form"] != old["form"].removesuffix("/A") + "/A"
                or any(new[k] != r[k] for k in ("form", "filed", "end"))
                or any(old[k] != new[k] for k in ("start", "end", "reported_fy", "reported_fp"))
                or (new["reported_fy"], new["reported_fp"]) !=
                (header["DocumentFiscalYearFocus"], header["DocumentFiscalPeriodFocus"])):
            raise ValueError(f"La enmienda {acc} no corresponde al informe de {code}.")
        if code not in indexes:
            indexes[code] = lookup({a: rec for a, rec in records.items() if code in rec["roles"]}, code)
        index = indexes[code]
        if new["value"] is None:
            # Restated FY minus unconfirmed old 9M is not a valid Q4. We
            # require affirmative evidence of a change in the annual amount.
            key = old["taxonomy"], old["tag"], old["unit"], old["ytd_start"], old["end"]
            totals = {v for v, *_ in index[acc].get(key, ())}
            if (old["status"] != "calculado_q4" or old["period"] != "Q4"
                    or new["status"] != "acumulado_enmendado_sin_confirmar"
                    or new["form"] != "10-K/A" or not old["ytd_accession"]
                    or len(totals) != 1 or Decimal(old["cumulative_value"]) in totals
                    or Decimal(old["cumulative_value"]) - Decimal(old["ytd_value"]) != Decimal(old["value"])):
                raise ValueError(f"La enmienda {acc} no justifica eliminar el importe de {code}.")
            blocked += 1
            continue
        if (any(old[k] != new[k] for k in ("tag", "unit", "taxonomy", "status"))
                or old["status"] not in ("observado", "observado_ifrs", "calculado_q4")
                or not new["entity_evidence"] or provenance(new, records, index) != new["entity_evidence"]
                or (acc, new["unit"]) not in document_inputs([new])):
            raise ValueError(f"Importe de {code} sin prueba de la enmienda {acc}.")
        if old["status"] == "calculado_q4":
            if (any(old[k] != new[k] for k in ("ytd_start", "ytd_end", "ytd_accession", "ytd_value"))
                    or Decimal(new["cumulative_value"]) - Decimal(new["ytd_value"]) != Decimal(new["value"])):
                raise ValueError(f"El trimestre de {code} no se concilia con la enmienda {acc}.")
        changed += int(Decimal(new["value"]) != Decimal(old["value"]))
    return len(pairs) - blocked, changed, blocked

