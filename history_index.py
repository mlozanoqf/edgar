"""Project verified observations once per release for history, table, charts and bulk downloads."""
import pyarrow as pa
import pyarrow.parquet as pq

FILE = "history-us-v1.parquet"
COLUMNS = (
    "cik", "fiscal_year", "period", "account", "value", "unit", "estado_dato", "revision",
    "status", "start", "end", "accession", "form", "filed", "tag", "taxonomy", "source_check",
    "context_ref", "control_report_date", "name_at_close", "period_evidence", "value_evidence",
    "balance_formula", "balance_inputs", "component_formula", "component_inputs",
    "annual_value", "cumulative_value", "ytd_value", "ytd_accession", "ytd_tag",
    "ytd_start", "ytd_end", "ytd_filed", "ytd_component_inputs", "control_filing_url",
    "statement_file", "statement_row", "original_proof", "entity_evidence",
)
EXTRA = [key for key in COLUMNS if key not in ("revision", "estado_dato")]
SCHEMA = pa.schema([(k, pa.int32() if k == "fiscal_year" else pa.string()) for k in COLUMNS])


def schema(info):
    from panel_index import metadata
    return SCHEMA.with_metadata(metadata(info))


def check_history(path, info):
    with pq.ParquetFile(path) as src:
        if not src.schema_arrow.equals(schema(info), check_metadata=True):
            raise ValueError("La historia no corresponde al catálogo ni al corte de la consulta.")


def write_page(writer, frame, target):
    # Keep observations under review. A range must not silently shrink past an alert.
    data = frame.loc[frame.value.notna(), list(COLUMNS)]
    clean = data.estado_dato.isin(["Reportado", "Calculado"])
    if (not data.unit.eq("USD").fillna(False).all() or not data.taxonomy.eq("us-gaap").fillna(False).all()
            or not data.estado_dato.isin(["Reportado", "Calculado", "Revisar"]).all()
            or not clean.eq(data.revision.isna()).all()
            or data.duplicated(["cik", "fiscal_year", "period", "account"]).any()):
        raise ValueError("La proyección del historial difiere del CSV verificado.")
    table = pa.Table.from_pandas(data, schema=target, preserve_index=False)
    writer.write_table(table.replace_schema_metadata(target.metadata))
