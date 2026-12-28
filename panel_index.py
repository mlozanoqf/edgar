"""Versioned eligibility for balanced panels, calculated by the ordinary CSV checks.

One row per issuer and fiscal period, one bit per account. No amounts, alternative
tags or imputations are stored here. Only the verified release supplies amounts.
"""
from contextlib import nullcontext
import hashlib
import json

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from annual_data import ACCOUNTS, CALCULATED, CONFIRMATION_FIELDS, PERIODS, QUARTERS
from financial_query import KEYS, export_periods, reconciliations
from precision_index import attach_precision
import history_index

FILE = "series-us-v1.parquet"
WINDOWS = ("FY", *QUARTERS)
SLOT = ["cik", "fiscal_year", "period"]
SCHEMA = pa.schema([
    ("cik", pa.string()), ("fiscal_year", pa.int32()), ("period", pa.string()),
    ("accession", pa.string()), ("start", pa.string()), ("end", pa.string()),
    ("control_report_date", pa.string()), *[(k, pa.bool_()) for k in ACCOUNTS],
])
FIELDS = [
    *KEYS, "value", "unit", "status", "start", "end", "tag", "form", "filed", "accession",
    "source_check", "taxonomy", "reported_fy", "reported_fp", "entity_evidence", "as_of",
    "control_report_date", "quality_flag", "comparative_value", "reported_value", "balance_control",
    "annual_value", "ytd_value", "cumulative_value", "ytd_start", "ytd_end", "ytd_filed", "ytd_accession",
    "original_ytd_value", "original_ytd_accession", "original_ytd_filed", "value_evidence", *CONFIRMATION_FIELDS,
]


def metadata(info):
    source = {key: info[key] for key in ("version", "as_of", "first_year", "last_year", "issuers",
                                         "verification_policy", "file_hashes", "unassigned_xbrl")}
    source["precision"] = (info.get("precision") or {}).get("sha256")
    source["accounts"] = ACCOUNTS
    raw = json.dumps(source, sort_keys=True, separators=(",", ":")).encode()
    return {b"edgar.panel.v1": hashlib.sha256(raw).hexdigest().encode()}


def check_index(path, info):
    with pq.ParquetFile(path) as index:
        schema = index.schema_arrow
        if not schema.equals(SCHEMA) or schema.metadata != metadata(info):
            raise ValueError("El índice de series corresponde a otra carga o definición de cuentas.")


def eligibility(data):
    """Pivot only usable cells. The export path has already validated periods and source links."""
    valid = data.estado_dato.isin(("Reportado", "Calculado"))
    if (not valid.eq(data.value.notna() & data.revision.isna()).all()
            or not data.loc[valid, "unit"].eq("USD").fillna(False).all()
            or not data.loc[valid, "status"].isin(("observado", *CALCULATED)).all()):
        raise ValueError("El estado de una cifra difiere de la descarga verificada.")
    eligible = data.loc[valid, KEYS]
    if eligible.empty:
        return None
    available = eligible.assign(clean=True).set_index(KEYS).clean.unstack(fill_value=False)
    available = available.reindex(columns=list(ACCOUNTS), fill_value=False)
    dates = data.loc[data.value.notna(), SLOT + ["accession", "start", "end", "control_report_date"]]
    grid = dates.groupby(SLOT, sort=False).first()
    if (int(available.sum().sum()) != len(eligible) or not available.index.isin(grid.index).all()
            or grid[["accession", "end"]].isna().any().any()):
        raise ValueError("No se pudo asociar cada importe a un cierre fiscal.")
    return grid.loc[available.index].join(available, validate="one_to_one").reset_index()


def build_index(folder, info, destination, *, history=None, page_size=48, progress=None):
    """Keep complete CIK grids in bounded batches, including YTD and year-end witnesses.

    The annual writer emits the full grid per issuer. A row with no amount cannot
    be a usable value. Retain one calendar row per assigned period even when an
    issuer has no amounts there, so a control change is never lost.
    """
    cat = pd.read_parquet(folder / "issuers.parquet", columns=["cik", "ticker"])
    if len(cat) != info["issuers"] or cat.cik.duplicated().any() or cat.cik.isna().any():
        raise ValueError("Catálogo de empresas incompleto.")
    size = (info["last_year"] - info["first_year"] + 1) * len(PERIODS) * len(ACCOUNTS)
    seen, count, clean = set(), 0, 0
    schema = SCHEMA.with_metadata(metadata(info))
    target = history_index.schema(info)
    columns = list(dict.fromkeys(FIELDS + history_index.EXTRA)) if history else FIELDS
    with (pq.ParquetFile(folder / "annual.parquet") as src,
          pq.ParquetWriter(destination, schema, compression="zstd") as writer,
          (pq.ParquetWriter(history, target, compression="zstd") if history else nullcontext()) as records):
        for page in src.iter_batches(batch_size=page_size * size, columns=columns, use_threads=False):
            counts = pc.value_counts(page["cik"]).to_pylist()
            codes = {v["values"] for v in counts}
            if seen & codes or any(v["counts"] != size for v in counts):
                raise ValueError("La carga separa o duplica periodos de una empresa.")
            seen.update(codes)
            calendar = pc.and_(pc.equal(page["account"], "assets"), pc.is_valid(page["end"]))
            actual = page.filter(pc.or_(pc.is_valid(page["value"]), calendar))
            if actual.num_rows:
                frame = attach_precision(actual.to_pandas(types_mapper=pd.ArrowDtype), folder)
                frame = frame.merge(cat, on="cik", validate="many_to_one")
                result = export_periods(frame, WINDOWS, reconciliations(frame))
                if records is not None:
                    history_index.write_page(records, result, target)
                index = eligibility(result)
                count += int(result.value.notna().sum())
                if index is not None:
                    clean += int(index[list(ACCOUNTS)].sum().sum())
                    table = pa.Table.from_pandas(index, schema=schema, preserve_index=False)
                    writer.write_table(table.replace_schema_metadata(schema.metadata))
            if progress:
                progress(len(seen), count, clean)
    if seen != set(cat.cik):
        raise ValueError("El índice no cubre todo el catálogo.")
    check_index(destination, info)
    if history:
        history_index.check_history(history, info)
        if pq.read_metadata(history).num_rows != count:
            raise ValueError("El historial no contiene todos los importes de la carga.")
    return count, clean
