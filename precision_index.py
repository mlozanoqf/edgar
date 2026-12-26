"""Corroborate the declared USD precision. Never supply an amount or a fiscal boundary.

The SEC Financial Statement and Notes NUM table carries the XBRL 'decimals'
attribute that is absent from Company Facts. Requiring the same amount,
company, filing, concept and exact dates makes rounded dates insufficient.
"""
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from functools import lru_cache
import hashlib
from io import BufferedReader
import re
from struct import pack, unpack
from zipfile import BadZipFile

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from annual_data import FLOW_TAGS
from period_evidence import possible_length
from sec_notes import LISTING, MEMBERS, archives, request, tables
from statement_evidence import rounded_end

FILE = "precision.parquet"
POLICY = 1
KEY = ["cik", "form", "filed", "accession", "tag", "start", "end"]
DECIMALS = "decimales_xbrl"
ARCHIVE = "archivo_precision_sec"
COLUMNS = [*KEY, "amount", DECIMALS, ARCHIVE]
SCHEMA = pa.schema([(col, pa.string()) for col in COLUMNS])
TAGS = {k.encode("ascii") for k in FLOW_TAGS}
NUM_FIELDS = "adsh tag version ddate qtrs uom dimh iprx value footnote footlen dimn coreg durp datp dcml".split()


def float32(value):
    return unpack("!f", pack("!f", value))[0]


def duration_codes():
    """Allow only exact encodings of a whole number of elapsed days.

    SEC NUM uses REAL (single precision) for the residual. Reproduce
    qtrs minus the elapsed day count in quarters, truncated to six places.
    Never use it to create or shift dates in the statement engine.
    """
    codes = {}
    for quarters, label in enumerate(("Q1", "H1", "9M", "FY"), 1):
        for days in range(84, 372):
            if not possible_length(label, days):
                continue
            elapsed = (days-1)*4_000_000//365
            code = str(quarters), float32(quarters - float32(elapsed / 1_000_000))
            if code in codes:
                raise ValueError("Dos duraciones comparten el mismo código SEC.")
            codes[code] = days-1
    return codes


DURATIONS = duration_codes()


@lru_cache(maxsize=32768)
def context_dates(ddate, qtrs, durp, datp):
    elapsed = DURATIONS.get((qtrs, float32(float(durp))))
    offset = Decimal(datp)
    if elapsed is None or not offset.is_finite() or abs(offset) > 16 or offset != int(offset):
        return None
    end = date.fromisoformat(ddate) - timedelta(days=int(offset))
    if rounded_end(end.isoformat()) != ddate:
        return None
    return (end - timedelta(days=elapsed)).isoformat(), end.isoformat()


def compile_precision(observations, name):
    """Allow identical duplicates, veto conflicting values, dates or precision.

    Group even an unusable observation with its peers so a malformed
    duplicate cannot turn into affirmative evidence.
    """
    facts = {}
    for cik, form, filed, acc, tag, ddate, qtrs, value, durp, datp, dcml in observations:
        slot = cik, form, filed, acc, tag, ddate, qtrs
        result = None
        try:
            dates = context_dates(ddate, qtrs, durp, datp)
            number = Decimal(value)
            digits = "INF" if dcml == "32767" else dcml
            if (dates and dates[1] <= filed and number.is_finite() and number == number.to_integral_value()
                    and (digits == "INF" or (re.fullmatch(r"0|-(?:[1-9]|1[0-2])", digits)
                                             and number % (10 ** -int(digits)) == 0))):
                result = *dates, str(int(number)), digits
        except (InvalidOperation, ValueError, OverflowError):
            pass
        if facts.setdefault(slot, result) != result:
            facts[slot] = None
    return pa.Table.from_pylist([dict(zip(COLUMNS, (*key[:5], *value, name), strict=True))
                                 for key, value in facts.items() if value], schema=SCHEMA)


def read_archive(bundle, name):
    digests = {}

    def lines(member):
        digest = hashlib.sha256()
        with bundle.open(member) as raw, BufferedReader(raw, buffer_size=2**20) as f:
            for line in f:
                digest.update(line)
                yield line
        digests[member] = digest.hexdigest()

    source = lines(MEMBERS[0])
    header = next(source).decode("utf-8-sig").strip().split("\t")
    columns = [header.index(k) for k in ("adsh", "cik", "form", "filed", "period")]
    submissions = {}
    for raw in source:
        row = raw.rstrip(b"\r\n").split(b"\t")
        if len(row) != len(header):
            continue
        acc, code, form, filed, period = (row[i] for i in columns)
        if form not in (b"10-K", b"10-Q") or not re.fullmatch(rb"[0-9]{1,10}", code):
            continue
        if acc in submissions:
            raise ValueError("Presentación repetida en SUB.")
        submissions[acc] = (code.decode().zfill(10), form.decode(), date.fromisoformat(filed.decode()).isoformat(),
                            period, acc.decode())

    def observations():
        source = lines(MEMBERS[1])
        if next(source).decode("utf-8-sig").strip().split("\t") != NUM_FIELDS:
            raise ValueError("La estructura de NUM cambió.")
        for raw in source:
            # Most of NUM covers notes, dimensions and unrelated forms.
            # Check accession and tag before splitting or decoding those rows.
            if raw[:20] not in submissions or raw[21:raw.find(b"\t", 21)] not in TAGS:
                continue
            fields = raw.rstrip(b"\r\n").split(b"\t")
            if (len(fields) != len(NUM_FIELDS) or fields[0] != raw[:20] or fields[1] not in TAGS
                    or not fields[2].startswith(b"us-gaap/") or fields[5] != b"USD"
                    or fields[6] != b"0x00000000" or fields[11] != b"0" or fields[12]):
                continue
            cik, form, filed, period, acc = submissions[fields[0]]
            if fields[3] == period:
                yield (cik, form, filed, acc, *(fields[i].decode("ascii") for i in (1, 3, 4, 8, 13, 14, 15)))

    table = compile_precision(observations(), name)
    return table, {"rows": len(table), **digests}


def save_index(path, chunks, sources):
    if not chunks:
        return None
    data = pa.concat_tables(chunks)
    if len(data) != sum(s["rows"] for s in sources.values()):
        raise ValueError("El índice de precisión no coincide con las tablas SEC.")
    data = data.sort_by([("cik", "ascending"), ("accession", "ascending"), ("tag", "ascending")])
    pq.write_table(data, path, compression="zstd", row_group_size=8192)
    with path.open("rb") as stream:
        return {"policy": POLICY, "archives": sources, "rows": len(data),
                "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def prepare_precision(path, cutoff, contact, previous=None):
    """Reuse the validated immutable index. Unavailable evidence never clears an alert."""
    chunks, sources = [], {}
    old = previous[1].get("precision") if previous else None
    try:
        with request(LISTING, contact) as response:
            names = archives(response.text, cutoff)
    except (requests.RequestException, ValueError) as exc:
        print(f"Lista SEC no disponible ({type(exc).__name__}). Se conserva la precisión ya verificada.", flush=True)
        names = None
    if old and old["policy"] == POLICY:
        # A reissued SEC file can change its name and even remove a fact.
        # Discard obsolete evidence before trying to download its replacement.
        prior = old["archives"]
        if names is not None:
            sources = {name: prior[name] for name in names if name in prior}
        elif previous[1].get("as_of", "") <= cutoff.isoformat():
            sources = dict(prior)
        if sources:
            filters = None if len(sources) == len(prior) else [(ARCHIVE, "in", list(sources))]
            chunks.append(pq.read_table(previous[0] / FILE, filters=filters))
    try:
        for name in reversed(names or ()):
            if name in sources:
                continue
            try:
                with tables(name, contact, path.parent) as bundle:
                    chunk, proof = read_archive(bundle, name)
                if not len(chunk) and not name.startswith("2009q1"):
                    raise ValueError("Archivo de precisión vacío.")
            except requests.HTTPError as exc:
                if exc.response is None or exc.response.status_code != 404:
                    raise
                print(f"Precisión XBRL pendiente · {name} · archivo no disponible", flush=True)
                continue
            except (BadZipFile, ValueError, StopIteration) as exc:
                print(f"Precisión XBRL pendiente · {name} · {type(exc).__name__}", flush=True)
                continue
            chunks.append(chunk)
            sources[name] = proof
            print(f"Precisión XBRL · {name} · {len(chunk):,} contextos", flush=True)
    except (requests.RequestException, ValueError) as exc:
        # Company Facts remains the source. The precision check is optional,
        # never guess decimals or fall back to a tolerance based on magnitude.
        print(f"Precisión SEC parcial ({type(exc).__name__}). Se mantienen las alertas sin evidencia.", flush=True)
    return save_index(path, chunks, sources)


def attach_precision(frame, folder):
    """Join a bounded page of already selected facts. No amounts are taken from the index."""
    path = folder / FILE if folder else None
    if not path or not path.is_file():
        return frame
    for field in (DECIMALS, ARCHIVE):
        frame[field] = pd.Series(pd.NA, index=frame.index, dtype="string")
    mask = (frame.status.eq("observado") & frame.value.notna() & frame.start.notna()
            & frame.form.isin(("10-K", "10-Q")) & frame.taxonomy.eq("us-gaap")
            & frame.unit.eq("USD") & frame.tag.isin(FLOW_TAGS))
    if not mask.any():
        return frame
    selected = frame.loc[mask, KEY + ["value"]].copy()
    selected["position"] = mask.fillna(False).to_numpy(dtype=bool).nonzero()[0]
    evidence = pq.read_table(path, filters=[("cik", "in", list(selected.cik.unique()))],
                             use_threads=False).to_pandas(types_mapper=pd.ArrowDtype)
    evidence = evidence.loc[~evidence.duplicated(KEY, keep=False)]
    match = selected.merge(evidence, on=KEY, validate="many_to_one")
    exact = [Decimal(a) == Decimal(b) for a, b in zip(match.value, match.amount)]
    for field in (DECIMALS, ARCHIVE):
        frame.iloc[match.loc[exact, "position"].to_numpy(dtype=int), frame.columns.get_loc(field)] = (
            match.loc[exact, field].to_numpy())
    return frame
