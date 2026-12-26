"""A numerical difference remains in the download even with compatible SEC precision."""
from datetime import date
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED

import pandas as pd
import pyarrow.parquet as pq

from annual_data import PERIODS, QUARTERS, extract_statements
from financial_query import csv_for, export_periods, reconciliations
from precision_index import (ARCHIVE, DECIMALS, FILE, NUM_FIELDS, attach_precision, compile_precision,
                             context_dates, prepare_precision, read_archive, save_index)
from rounding import COMPATIBLE, PROOF, interval, reconcile_intervals
from sec_notes import BASE, archives, copy_part, fetch_tables
from source_checks import verify_sources

ARCH = "2024q3_notes.zip"
ACC = "0001234567-24-001234"


def make_archive():
    stream = BytesIO()
    with ZipFile(stream, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("sub.tsv", f"adsh\tcik\tform\tfiled\tperiod\n{ACC}\t1\t10-Q\t20240814\t20240630\n")
        archive.writestr("unneeded.tsv", os.urandom(155000))
        raw = [ACC, "NetIncomeLoss", "us-gaap/2024", "20240630", "2", "USD", "0x00000000", "0",
               "4000.0000", "", "0", "0", "", "0.016438961", "0.0", "-3"]
        lines = [NUM_FIELDS, raw]
        for field, other in [(5, "EUR"), (6, "0x00000001"), (11, "1"), (12, "OTHER"), (2, "custom")]:
            test = raw.copy()
            test[field], test[-1] = other, "0"
            lines.append(test)
        archive.writestr("num.tsv", "\n".join("\t".join(r) for r in lines))
        archive.writestr("notes.tsv", os.urandom(140000))
    return stream.getvalue()


class Response:
    def __init__(self, content, interval=None):
        size = len(content)
        self.text = content if isinstance(content, str) else None
        self.status_code = 200
        if interval:
            start, end = interval.split("-")
            if not start:
                start, end = max(0, size-int(end)), size-1
            self.status_code = 206
            self.headers = {"Content-Range": f"bytes {start}-{end}/{size}"}
            content = content[int(start):int(end)+1]
        self.data = content

    def iter_content(self, limit):
        yield self.data

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class IndexTests(unittest.TestCase):
    def test_only_sec_paths_and_files_from_the_requested_cutoff(self):
        html = " ".join(f'<a href="{url}">' for url in (
            BASE+ARCH, BASE+"2010q2_notes_0.zip", BASE+"2027_05_notes.zip",
            "https://example.org/"+ARCH, BASE+"../../"+ARCH, BASE+"2025_09_notes.zip"))
        self.assertEqual(archives(html, date(2025, 1, 1)), ["2010q2_notes_0.zip", ARCH])
        with self.assertRaises(ValueError):
            archives(html+f'<a href="{BASE}2024q3_notes_1.zip">', date(2025, 1, 1))

    def test_partial_zip_crc_context_and_original_scale(self):
        data = make_archive()
        transferred = []
        def get(url, contact, interval):
            r = Response(data, interval)
            transferred.append(len(r.data))
            return r
        with TemporaryDirectory() as tmp, patch("sec_notes.request", side_effect=get):
            target = Path(tmp) / "sec.zip"
            fetch_tables(ARCH, None, target)
            with ZipFile(target) as z:
                table, meta = read_archive(z, ARCH)
            self.assertLess(sum(transferred), len(data)//2)
            self.assertEqual(meta["rows"], 1)
            row = table.to_pylist()[0]
            self.assertEqual((row["start"], row["end"], row["amount"], row[DECIMALS]),
                             ("2024-01-01", "2024-06-30", "4000", "-3"))
            prior = save_index(Path(tmp)/FILE, [table], {ARCH: meta})
            with patch("precision_index.request", return_value=Response(f'href="{BASE}{ARCH}"')):
                fresh = prepare_precision(Path(tmp)/"fresh.parquet", date(2025, 1, 1), None,
                                          (Path(tmp), {"precision": prior}))
            self.assertEqual(fresh["archives"], prior["archives"])
            self.assertEqual(len(transferred), 3)

    def test_server_ignores_range_or_returns_wrong_bytes(self):
        raw = make_archive()
        with patch("sec_notes.request", return_value=Response(raw)):
            out = BytesIO()
            self.assertEqual(copy_part(BASE+ARCH, None, out), (len(raw), True))
            self.assertEqual(out.getvalue(), raw)
        with patch("sec_notes.request", return_value=Response(raw, "12-38")):
            with self.assertRaises(ValueError):
                copy_part(BASE+ARCH, None, BytesIO(), 13, 39, len(raw))

    def test_release_round_trip_checks_optional_index_and_manifest(self):
        from test_ifrs import make_snapshot
        from annual_sources import current_snapshot
        from snapshot_release import BUNDLE, install, package, validate
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with ZipFile(BytesIO(make_archive())) as z:
                table, meta = read_archive(z, ARCH)
            index = root / FILE
            summary = save_index(index, [table], {ARCH: meta})
            make_snapshot(root, precision=(index, summary))
            package(root, root)
            pointer = json.loads((root / "current.json").read_text())
            install(root / "app", root / BUNDLE, pointer)
            folder, info = current_snapshot(root / "app")
            self.assertEqual(info["precision"], summary)
            self.assertTrue(pq.read_table(folder / FILE).equals(table))
            with self.assertRaises(ValueError):
                validate(folder, info | {"precision": None})
            with self.assertRaises(ValueError):
                validate(folder, info | {"precision": summary | {"rows": 0}})
            (folder / FILE).write_bytes(b"broken")
            with self.assertRaises((ValueError, OSError)):
                validate(folder, info)

    def test_missing_listing_retains_old_evidence_and_never_invents_new_precision(self):
        with TemporaryDirectory() as tmp, patch("precision_index.request", return_value=Response("unavailable")):
            root = Path(tmp)
            self.assertIsNone(prepare_precision(root / FILE, date(2025, 1, 1), None))
            with ZipFile(BytesIO(make_archive())) as z:
                table, meta = read_archive(z, ARCH)
            summary = save_index(root / FILE, [table], {ARCH: meta})
            reused = prepare_precision(root / "new.parquet", date(2025, 1, 1), None,
                                       (root, {"precision": summary}))
            self.assertEqual(summary["archives"], reused["archives"])
            self.assertTrue(pq.read_table(root / "new.parquet").equals(table))

    def test_reissued_file_replaces_the_old_proof_even_when_the_new_download_fails(self):
        newer = "2024q3_notes_1.zip"
        retained = "2024q2_notes.zip"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with ZipFile(BytesIO(make_archive())) as bundle:
                original, meta = read_archive(bundle, ARCH)
                keep, other = read_archive(bundle, retained)
            prior = save_index(root / FILE, [original, keep], {ARCH: meta, retained: other})
            previous = root, {"precision": prior, "as_of": "2024-12-10"}
            listing = Response(f'href="{BASE}{retained}" href="{BASE}{newer}"')
            target = root / "fresh.parquet"
            with patch("precision_index.request", return_value=listing):
                with patch("precision_index.tables", side_effect=ValueError("inválido")) as fetch:
                    result = prepare_precision(target, date(2025, 1, 1), None, previous)
                    fetch.assert_called_once_with(newer, None, root)
                    self.assertEqual(result["archives"], {retained: other})
                    self.assertTrue(pq.read_table(target).equals(keep))
                with patch("precision_index.tables", return_value=ZipFile(BytesIO(make_archive()))):
                    result = prepare_precision(target, date(2025, 1, 1), None, previous)
                    self.assertEqual(set(result["archives"]), {newer, retained})
                    self.assertCountEqual(pq.read_table(target).column(ARCHIVE).to_pylist(), [newer, retained])
            with patch("precision_index.request", return_value=Response("unavailable")):
                self.assertIsNone(prepare_precision(root / "older.parquet", date(2023, 1, 1), None, previous))

    def test_duration_requires_exact_encoding_including_retail_closes(self):
        self.assertEqual(context_dates("20240131", "4", "-0.054793835", "-3.0"),
                         ("2023-01-29", "2024-02-03"))
        self.assertIsNone(context_dates("20240131", "4", "-0.05478", "-3.0"))
        self.assertIsNone(context_dates("20240131", "4", "-0.054793835", "-2.5"))
        self.assertIsNone(context_dates("20240131", "4", "-0.054793835", "20"))

    def test_ambiguous_or_malformed_precision_never_takes_precedence(self):
        original = ("0000000001", "10-Q", "2024-08-14", ACC, "NetIncomeLoss", "20240630",
                    "2", "4000", "0.016438961", "0.0", "-3")
        self.assertEqual(len(compile_precision([original, original], ARCH)), 1)
        for pos, value in [(-1, "-32768"), (-1, "128"), (-1, "0"), (-1, "32767"),
                           (-4, "4001"), (-4, ""), (-4, "5000"), (-3, "bad"), (-2, "1.0")]:
            other = list(original)
            other[pos] = value
            self.assertEqual(len(compile_precision([original, tuple(other)], ARCH)), 0)

    def test_join_checks_exact_amount_company_dates_and_requires_unique_line(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with ZipFile(BytesIO(make_archive())) as z:
                table, meta = read_archive(z, ARCH)
            table0 = table.to_pylist()[0]
            source = {k: v for k, v in table0.items() if k not in (ARCHIVE, DECIMALS, "amount")}
            source.update(status="observado", value="4000.00", unit="USD", taxonomy="us-gaap")
            rows = [source] + [source | {k: v} for k, v in dict(
                cik="0000000002", start="2024-01-02", end="2024-06-29", value="4001", unit="EUR",
                status="calculado_q4", tag="Revenues", form="10-Q/A", accession="x").items()]
            frame = pd.DataFrame(rows, index=[0]*len(rows))
            save_index(root/FILE, [table], {ARCH: meta})
            output = attach_precision(frame.copy(), root)
            self.assertEqual(output[DECIMALS].notna().sum(), 1)
            self.assertEqual(output[DECIMALS].iloc[0], "-3")
            self.assertTrue(frame.value.equals(output.value))
            pq.write_table(table.take([0, 0]), root/FILE)
            self.assertFalse(attach_precision(frame, root)[DECIMALS].notna().any())


class RoundingTests(unittest.TestCase):
    def setUp(self):
        filings, facts = [], []
        for a, focus, end, filed, revenue, start, single in [
            ("old", "FY", "2023-12-31", "2024-02-01", 9000, "2023-01-01", None),
            ("q1", "Q1", "2024-03-31", "2024-05-01", 1000, "2024-01-01", None),
            ("q2", "Q2", "2024-06-30", "2024-08-01", 4000, "2024-01-01", ("2024-04-01", 2000)),
            ("q3", "Q3", "2024-09-30", "2024-11-01", 7000, "2024-01-01", ("2024-07-01", 3000)),
            ("full", "FY", "2024-12-31", "2025-02-01", 10000, "2024-01-01", None),
        ]:
            form = "10-K" if focus == "FY" else "10-Q"
            filings.append((a, form, end, filed))
            fact = dict(accn=a, fp=focus, fy=int(end[:4]), form=form, start=start, end=end, filed=filed, val=revenue)
            facts.append(fact)
            if single:
                facts.append(fact | dict(start=single[0], val=single[1]))
        payload = {"cik": 1, "facts": {"us-gaap": {"NetIncomeLoss": {"units": {"USD": facts}}}}}
        rows = extract_statements(1, payload, filings, [2024], ["net_income"], "2025-03-01", PERIODS)
        verify_sources(1, rows, payload, filings, "2025-03-01")
        self.frame = pd.DataFrame(rows)
        self.frame["ticker"] = "TEST"
        self.frame[DECIMALS] = self.frame.period.map(lambda p: "-3" if p != "Q4" else None)
        self.frame[ARCHIVE] = self.frame.period.map(lambda p: ARCH if p != "Q4" else None)

    def test_intervals_allow_only_joint_solution(self):
        self.assertIsNone(interval("1001", "-3"))
        self.assertEqual(interval("1000", "INF"), (1000, 1000))
        # Each equation separately admits rounding, but the permitted H1
        # ranges intersect only at a boundary when combined.
        bounds = {k: interval(v, "-3") for k, v in
                  {"Q1":"1000", "Q2":"2000", "H1":"4000", "Q3":"3000", "9M":"8000"}.items()}
        self.assertFalse(reconcile_intervals(bounds))
        bounds["9M"] = interval("7000", "-3")
        self.assertTrue(reconcile_intervals(bounds))
        bounds.update(Q4=interval("2000", "-3"), FY=interval("13000", "-3"))
        self.assertFalse(reconcile_intervals(bounds))

    def test_exact_disclosures_must_be_inside_every_uncertain_interval(self):
        # A reported zero can be exact. Its zero-width interval is never
        # widened or treated as a rounding allowance for the next sum.
        bounds = {"Q1": interval("-1000", "INF"), "Q2": interval("1000", "INF"),
                  "H1": interval("0", "-3"), "Q3": interval("2000", "-3"),
                  "9M": interval("2100", "INF")}
        self.assertTrue(reconcile_intervals(bounds))
        bounds["9M"] = interval("2500", "INF")
        self.assertFalse(reconcile_intervals(bounds))
        bounds["H1"] = interval("0", "INF")
        bounds["9M"] = interval("2000", "INF")
        self.assertTrue(reconcile_intervals(bounds))
        bounds["Q2"] = interval("1001", "INF")
        self.assertFalse(reconcile_intervals(bounds))

    def test_compatible_differences_and_unchanged_originals_in_both_downloads(self):
        f = self.frame
        strict = reconciliations(f.drop(columns=[DECIMALS]))
        self.assertTrue(strict.control.eq("Diferencia").all())
        checks = reconciliations(f)
        self.assertTrue(checks.control.eq(COMPATIBLE).all(), checks.to_dict("records"))
        self.assertTrue(checks.diferencia_usd.eq("-1000").all())
        for periods in (("FY",), QUARTERS):
            before = export_periods(f, periods, strict)
            data = export_periods(f, periods, checks)
            self.assertTrue(before.revision.notna().all())
            self.assertTrue(data.revision.isna().all())
            self.assertTrue(data.redondeo_compatible.all())
            self.assertTrue(data[PROOF].str.contains("Q4=FY−9M").all())
            self.assertTrue(data.diferencia_anual_usd.eq("-1000").all())
            for field in ["value", "unit", "status", "accession", "tag", "start", "end"]:
                self.assertTrue(data[field].equals(before[field]), field)

    def test_missing_metadata_and_other_conflicts_keep_alerts(self):
        for period, key, value in [
            ("9M", DECIMALS, None), ("Q2", DECIMALS, "INF"), ("Q1", "reported_fp", "FY"),
            ("FY", "tag", "Revenues"), ("Q2", "quality_flag", "Revisar escala"),
            ("H1", "start", "2024-01-02"), ("Q4", "ytd_value", "8000"),
            ("FY", "comparative_value", "20000"), ("Q1", "unit", "CAD"),
            ("Q2", "form", "10-Q/A"), ("9M", "source_check", None),
        ]:
            with self.subTest(period=period, key=key):
                f = self.frame.copy()
                f.loc[f.period.eq(period), key] = value
                self.assertNotIn(COMPATIBLE, reconciliations(f).control.tolist())
        self.assertNotIn(COMPATIBLE, reconciliations(self.frame[self.frame.period.ne("H1")]).control.tolist())

    def test_zero_decimals_has_half_a_dollar_of_precision(self):
        self.assertEqual(interval("2000", "0"), (1999.5, 2000.5))
        self.frame.loc[self.frame.period.eq("Q2"), DECIMALS] = "0"
        self.assertTrue(reconciliations(self.frame).control.eq(COMPATIBLE).all())

    def test_csv_columns_stable_when_precision_is_unavailable(self):
        available = self.frame.assign(company="Issuer")
        original = available.drop(columns=[DECIMALS, ARCHIVE])
        def download(frame):
            rows = export_periods(frame, QUARTERS, reconciliations(frame))
            return pd.read_csv(BytesIO(csv_for(rows)), dtype=str, keep_default_na=False)
        strict = download(original)
        checked = download(available)
        self.assertListEqual(list(strict), list(checked))
        self.assertTrue(strict[PROOF].eq("").all() and strict[DECIMALS].eq("").all())
        self.assertTrue(strict.revision.ne("").all() and strict.redondeo_compatible.eq("False").all())
        self.assertTrue(checked.redondeo_compatible.eq("True").all())
        self.assertTrue(checked.value.equals(strict.value))
