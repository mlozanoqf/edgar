"""Replay both frequencies offline through Streamlit, including the contents of each download.

Run from the repository with PYTHONPATH=. and an installed snapshot.
An interrupted verification can resume from versioned, code-specific receipts.
"""

import argparse
from collections import Counter
from functools import lru_cache, wraps
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import time
import traceback
from unittest.mock import patch
from zipfile import ZipFile

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import streamlit as st
from streamlit.delta_generator import DeltaGenerator
from streamlit.testing.v1 import AppTest

import annual_sources as sources
from annual_data import ACCOUNTS
from ifrs_data import IFRS_ACCOUNTS
import snapshot_release as release

APP = Path(sources.__file__).resolve().with_name("app.py")
FIELDS = ["cik", "fiscal_year", "period", "account", "value", "unit", "accession",
          "tag", "start", "end", "form", "filed", "filing_url"]
PERIODS = {"Anual": ("FY",), "Trimestral": ("Q1", "Q2", "Q3", "Q4")}


def code_hash():
    files = sorted(APP.parent.glob("*.py")) + [Path(__file__), APP.parent / "requirements.txt"]
    return hashlib.sha256(b"".join(hashlib.sha256(p.read_bytes()).digest() for p in files)).hexdigest()


def button(controls, label):
    matches = [w for w in controls if w.label == label]
    assert len(matches) == 1, (label, len(matches))
    return matches[0]


def read_csv(blob):
    opts = dict(encoding="utf-8-sig", keep_default_na=False, dtype=str,
                usecols=[*FIELDS, "source_version", "as_of", "estado_dato", "revision"])
    if not blob.startswith(b"PK"):
        return "csv", pd.read_csv(io.BytesIO(blob), **opts)
    with ZipFile(io.BytesIO(blob)) as archive:
        name, = archive.namelist()
        with archive.open(name) as csv:
            return "zip", pd.read_csv(csv, **opts)


class Reference:
    """Use the physical files independently of all app selection/query functions."""

    def __init__(self, folder, info):
        self.info = info
        self.db = duckdb.connect(config={"threads": 1, "memory_limit": "770MB",
                                         "preserve_insertion_order": False})
        self.db.execute("set enable_progress_bar=false")
        self.available = {}
        self.files = {}
        self.ranges = {}
        for name in ("annual", "ifrs"):
            file = folder / (name + ".parquet")
            self.db.read_parquet(str(file)).create_view(name)
            for freq, periods in PERIODS.items():
                if name == "ifrs" and freq == "Trimestral":
                    continue
                have = self.db.execute(f"SELECT DISTINCT cik FROM {name} WHERE value IS NOT NULL "
                                       "AND period IN (SELECT unnest(?))", [periods]).fetchall()
                self.available[name, freq] = {c for c, in have}
            data = pq.ParquetFile(file)
            self.files[name] = data
            idx = data.schema.names.index("cik")
            self.ranges[name] = []
            for n in range(data.num_row_groups):
                stats = data.metadata.row_group(n).column(idx).statistics
                assert stats.has_min_max
                self.ranges[name].append((stats.min, stats.max))

    @lru_cache(maxsize=2)
    def page(self, name, n):
        return self.files[name].read_row_group(n, columns=FIELDS, use_threads=False)

    def single(self, name, code):
        rows = [self.page(name, n) for n, (lo, hi) in enumerate(self.ranges[name]) if lo <= code <= hi]
        assert rows, (name, code)
        data = pa.concat_tables(rows)
        data = data.filter(pc.equal(data.column("cik"), code))
        assert data.num_rows and data.column("cik").unique().to_pylist() == [code]
        return data

    def compare(self, codes, name, freq, blob, individual):
        physical, df = read_csv(blob)
        periods = PERIODS[freq]
        years = range(self.info["first_year"], self.info["last_year"] + 1)
        choices = sorted(df.account.unique())
        assert set(choices) <= (ACCOUNTS if name == "annual" else IFRS_ACCOUNTS).keys()
        assert codes == set(df.cik), (len(codes), len(set(df.cik)))
        assert len(df) == len(codes) * len(years) * len(periods) * len(choices)
        assert set(df.period) == set(periods) and set(df.fiscal_year) == set(map(str, years))
        assert not df.duplicated(FIELDS[:4]).any()
        assert df.source_version.eq(self.info["version"]).all() and df.as_of.eq(self.info["as_of"]).all()
        assert df.value.eq("").eq(df.estado_dato.eq("Faltante")).all()
        assert df.estado_dato.eq("Revisar").eq(df.revision.ne("")).all()
        assert set(df.estado_dato) <= {"Faltante", "Revisar", "Reportado", "Calculado"}
        if name == "annual":
            assert df.unit.eq("USD").eq(df.value.ne("")).all()
        else:
            assert df.loc[df.value.ne(""), "unit"].str.fullmatch("[A-Z]{3}").all()
        db = self.db
        db.register("actual", df)
        db.register("included", pd.DataFrame({"cik": sorted(codes)}))
        db.register("choices", pd.DataFrame({"account": choices}))
        db.register("spans", pd.DataFrame({"period": list(periods)}))
        source = name
        if individual:
            code, = codes
            source = "cached"
            db.register(source, self.single(name, code))
        differs = " OR ".join(f"""a."{k}" IS DISTINCT FROM coalesce(b."{k}", '')""" for k in FIELDS[4:])
        fields = ", ".join(f'"{k}"' for k in FIELDS)
        try:
            # A 20-F may contain US GAAP alone. It can have an explicit empty IFRS row
            # in a multi-company panel even when that issuer has no IFRS parquet rows.
            bad, = db.execute(f"""
                WITH src AS (SELECT {fields} FROM {source}
                    SEMI JOIN included USING(cik) SEMI JOIN choices USING(account) SEMI JOIN spans USING(period))
                SELECT count(*) FILTER (WHERE a.cik IS NULL OR (b.cik IS NULL AND '{name}'='annual')
                    OR {differs})
                FROM actual a FULL JOIN src b ON a.cik=b.cik AND a.account=b.account
                    AND a.fiscal_year::int=b.fiscal_year AND a.period=b.period
            """).fetchone()
        finally:
            for handle in ("actual", "included", "choices", "spans"):
                db.unregister(handle)
            if individual:
                db.unregister(source)
        assert not bad, (name, freq, bad)
        return dict(companies=len(codes), rows=len(df), amounts=int(df.value.ne("").sum()),
                    accounts=choices, status=df.estado_dato.value_counts().to_dict(),
                    format=physical, sha=hashlib.sha256(blob).hexdigest())


class Interface:
    def __init__(self, catalog, ref):
        self.ref = ref
        self.info = ref.info
        self.tickers = {r.cik: r.ticker.split(" / ")[0] for r in catalog.itertuples()}
        self.foreign = set(catalog[catalog.foreign_forms.notna()].cik)
        sic = catalog.sic.fillna("0").replace({"": "0", "0000": "0"})
        self.sic_by_cik = dict(zip(catalog.cik, sic, strict=True))
        self.groups = {s: set(catalog[sic == s].cik) for s in sic.unique() if s != "0"}
        missing = sorted(catalog[sic == "0"].cik)
        for j in range(0, len(missing), 75):
            self.groups[f"?{j // 75}"] = set(missing[j:j + 75])
        assert sum(map(len, self.groups.values())) == len(self.tickers) == len(catalog) == self.info["issuers"]
        assert set.union(*self.groups.values()) == set(self.tickers)
        self.blobs = {}

    def capture(self, original, bound=False):
        @wraps(original)
        def wrapped(*args, **kwargs):
            parts = args if bound else args[1:]
            label = parts[0] if parts else kwargs["label"]
            blob = parts[1] if len(parts) > 1 else kwargs["data"]
            name = "ifrs" if "IFRS" in label else "annual"
            assert name not in self.blobs, (name, label)
            self.blobs[name] = (label, blob)
            return original(*args, **kwargs)
        return wrapped

    def execute(self, control):
        self.blobs.clear()
        control.run()
        assert not self.app.exception and not self.app.error, (
            [v.message for v in self.app.exception], [v.value for v in self.app.error])

    def start(self, industry):
        self.app = AppTest.from_file(str(APP), default_timeout=900)
        self.app.query_params.update(ticker="EMPTYSELECTION", vista="detalle", desde=str(self.info["first_year"]),
                                     hasta=str(self.info["last_year"]), frecuencia="trimestral")
        self.execute(self.app)
        if industry:
            self.execute(button(self.app.radio, "Seleccionar por").set_value("Industria SIC"))

    def check(self, requested, freq, individual):
        assert self.app.radio(key="frequency").value == freq
        codes = {self.sic_by_cik[c] for c in requested}
        labels = [c.value for c in self.app.caption if " · SIC actual " in c.value]
        if len(codes) == 1 and "0" not in codes:
            code, = codes
            heading, = labels
            assert heading.split(" · SIC actual ", 1)[1].split()[0] == code, (code, heading)
        else:
            assert not labels, (codes, labels)
        for selector, year in (("first_fy", "first_year"), ("last_fy", "last_year")):
            assert self.app.selectbox(key=selector).value == self.info[year]
        assert not any("Fuera del catálogo" in x.value for x in self.app.warning)
        if any(b.label == "Preparar CSV completo" for b in self.app.button):
            assert not individual
            # A fragment may rerun without recreating the IFRS download above it.
            foreign = self.blobs.get("ifrs")
            self.execute(button(self.app.button, "Preparar CSV completo").click())
            if foreign and "ifrs" not in self.blobs:
                assert any(x.label == foreign[0] for x in self.app.get("download_button"))
                self.blobs["ifrs"] = foreign
            assert self.blobs["annual"][1].startswith(b"PK")
        result = {}
        for name in ("annual", "ifrs"):
            has = requested & self.ref.available.get((name, freq), set())
            if name not in self.blobs:
                assert not has, (name, freq, "sin descarga", len(has), [x.value for x in self.app.info])
                continue
            assert name == "annual" or freq == "Anual"
            label, blob = self.blobs.pop(name)
            assert ("USD" if name == "annual" else "IFRS") in label
            codes = requested if name == "annual" else requested & self.foreign
            item = self.ref.compare(codes, name, freq, blob, individual)
            if individual:
                assert has and item["amounts"]
                if name == "annual":
                    chosen = {a.key[5:] for a in self.app.checkbox if a.value and a.key and a.key.startswith("pick_")}
                    assert chosen == set(item["accounts"])
            assert item["amounts"] or not has
            result[name] = item
        return result

    def run(self, key, individual):
        members = {key} if individual else self.groups[key]
        if individual or key.startswith("?"):
            text = " ".join(self.tickers[c] for c in sorted(members))
            control = self.app.text_area(key="pasted_tickers")
            assert control.value != text
            self.execute(control.set_value(text))
            assert self.app.text_area(key="pasted_tickers").value == text
        else:
            control = button(self.app.selectbox, "Industria")
            if control.value != key:
                self.execute(control.set_value(key))
        first = self.app.radio(key="frequency").value
        second, = [freq for freq in PERIODS if freq != first]
        checks = {first: self.check(members, first, individual)}
        self.execute(self.app.radio(key="frequency").set_value(second))
        checks[second] = self.check(members, second, individual)
        version = self.info["version"]
        if individual:
            return dict(version=version, cik=key, ticker=self.tickers[key], selection=checks)
        return [dict(version=version, sic=key, frequency=freq, codes=sorted(members), **item)
                for freq, item in checks.items()]


def run_part(ui, folder, individual, part, total, signature):
    keys = sorted(ui.tickers) if individual else sorted(
        ui.groups, key=lambda k: (k.startswith("?"), -len(ui.groups[k]), k))
    keys = keys[part - 1::total]
    if not keys:
        raise ValueError("La parte seleccionada no tiene casos.")
    destination = folder / ("empresas" if individual else "grupos")
    destination.mkdir(parents=True, exist_ok=True)
    failed = []
    last = None
    stats = Counter()
    start = time.monotonic()
    print("Inicio", destination.name, len(keys), part, total, flush=True)
    for j, key in enumerate(keys, 1):
        dest = destination / (key.replace("?", "missing") + ".json")
        industry = not individual and not key.startswith("?")
        try:
            if dest.exists():
                saved = json.loads(dest.read_bytes())
                assert saved["code"] == signature and saved["version"] == ui.info["version"]
                record = saved["result"]
                if individual:
                    assert record["cik"] == key and set(record["selection"]) == set(PERIODS)
                else:
                    assert {x["frequency"] for x in record} == set(PERIODS)
                    assert all(r["sic"] == key and set(r["codes"]) == ui.groups[key] for r in record)
                stats["cache"] += 1
            else:
                if last is None or industry != last or j % (80 if individual else 32) == 0:
                    ui.start(industry)
                last = industry
                record = ui.run(key, individual)
                data = dict(code=signature, version=ui.info["version"], result=record)
                tmp = dest.with_suffix(".tmp")
                tmp.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
                tmp.replace(dest)
            for freq, report in (record["selection"].items() if individual else
                                 ((row["frequency"], row) for row in record)):
                stats[freq] += 1
                for name in ("annual", "ifrs"):
                    if name in report:
                        stats[name] += report[name]["rows"]
                        stats["amounts"] += report[name]["amounts"]
        except Exception:
            traceback.print_exc(limit=6)
            print("Fallo", key, flush=True)
            failed.append(key)
            last = None
            if len(failed) >= 10:
                break
        if j % (50 if individual else 5) == 0 or j == len(keys):
            print(j, len(keys), int(time.monotonic() - start), stats, flush=True)
        if not individual or j % 10 == 0:
            gc.collect()
    if failed:
        raise RuntimeError(f"Fallaron {len(failed)} comprobaciones. Primeras referencias {failed[:10]}")
    assert stats["Anual"] == stats["Trimestral"] == len(keys)
    print("Verificado", destination.name, len(keys), signature, flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Ejecuta esta verificación sin la opción -O.")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("snapshot", type=Path)
    cli.add_argument("receipts", type=Path)
    cli.add_argument("--mode", choices=["all", "companies", "groups"], default="all")
    cli.add_argument("--part", type=int, default=1)
    cli.add_argument("--of", type=int, default=1)
    args = cli.parse_args()
    if not 1 <= args.part <= args.of:
        cli.error("La parte debe estar entre 1 y el total de partes.")
    root = args.snapshot.resolve()
    folder, info = sources.current_snapshot(root)
    release.validate(folder, info)
    signature = code_hash()
    receipts = args.receipts / info["version"] / signature
    ui = Interface(pd.read_parquet(folder / "issuers.parquet"), Reference(folder, info))

    def offline(path):
        assert path == root

    with (patch.object(sources, "DEFAULT_ROOT", root), patch.object(release, "refresh", offline),
          patch.object(DeltaGenerator, "download_button", ui.capture(DeltaGenerator.download_button)),
          patch.object(st, "download_button", ui.capture(st.download_button, bound=True))):
        if args.mode in ("all", "companies"):
            run_part(ui, receipts, True, args.part, args.of, signature)
        if args.mode in ("all", "groups"):
            run_part(ui, receipts, False, args.part, args.of, signature)
    assert code_hash() == signature
    release.validate(folder, info)


if __name__ == "__main__":
    main()
