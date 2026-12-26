"""Coverage changes refer only to comparable CIKs, not ticker additions or renames."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from annual_data import BASIC, FIELDS, PERIODS, QUARTERS, missing_rows
from build_annual_snapshot import SCHEMA
from coverage_reports import basic_quality, reports


class CoverageReportTests(unittest.TestCase):
    def test_quality_preserves_zeroes_empty_issuers_and_review_flags_in_both_frequencies(self):
        first, second = "0000000001", "0000000002"
        info = dict(as_of="2026-03-30", issuers=2)
        years = [2025]
        rows = [item for code in (first, second)
                for item in missing_rows(code, years, BASIC, info["as_of"], "cuenta_ausente", PERIODS)]
        ends = {"Q1": "03-31", "Q2": "06-30", "Q3": "09-30", "Q4": "12-31", "FY": "12-31"}
        starts = {"Q1": "01-01", "Q2": "04-01", "Q3": "07-01", "Q4": "10-01", "FY": "01-01"}
        for row in rows:
            p, key = row["period"], row["account"]
            if row["cik"] != first or p not in ends:
                continue
            if key == "revenue":
                # The four quarters sum to 40, while the original annual states 41.
                row.update(value="41" if p == "FY" else "10", tag="Revenues", start="2025-" + starts[p])
            elif p in ("FY", "Q4") and key == "cash":
                row.update(value="0", tag="CashAndCashEquivalentsAtCarryingValue")
            elif p in ("FY", "Q4") and key == "liabilities":
                row.update(value="20", tag="LiabilitiesCurrent")
            else:
                continue
            row.update(status="calculado_balance" if key == "liabilities" else "observado",
                       accession="filing-" + ends[p], end="2025-" + ends[p], unit="USD")
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            pd.DataFrame({"cik": [first, second], "ticker": ["TEST", "EMPTY"], "sic": ["6021", None],
                          "company": ["=Synthetic", "Empty"], "first_sec_filing": [None, None]}).to_parquet(
                folder / "issuers.parquet")
            pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), folder / "annual.parquet")
            quality = basic_quality(folder, info, years).set_index(["cik", "frecuencia"])
            self.assertEqual(len(quality), 4)
            for frequency, n in (("Anual", 1), ("Trimestral", 4)):
                active = quality.loc[first, frequency]
                absent = quality.loc[second, frequency]
                self.assertEqual(active.company, "'=Synthetic")
                self.assertEqual((active.reportados, active.calculados, active.revisar), (1, 1, n))
                self.assertEqual((active.sin_alertas, active.disponibles), (2, 2+n))
                self.assertEqual((active.ingresos_sin_alertas, active.efectivo_sin_alertas), (0, 1))
                self.assertEqual(active.faltantes, len(BASIC)*n - (2+n))
                self.assertEqual((absent.faltantes, absent.sin_alertas), (len(BASIC)*n, 0))
            pq.write_table(pa.Table.from_pylist(rows[:-1], schema=SCHEMA), folder / "annual.parquet")
            with self.assertRaises(ValueError):
                basic_quality(folder, info, years)

    def test_compare_exact_quarters_and_keep_new_company_separate(self):
        def snapshot(folder, symbols, cutoff):
            folder.mkdir()
            codes = [str(x).zfill(10) for x in range(1, len(symbols)+1)]
            pd.DataFrame({"cik": codes, "ticker": symbols}).to_parquet(folder / "issuers.parquet")
            rows = []
            for code in codes:
                for year in range(2020, 2026):
                    for quarter in QUARTERS:
                        for account in BASIC:
                            value = None
                            if year == 2025 and quarter == "Q1":
                                data = ({"revenue": "10", "cash": "0"} if len(symbols) == 1
                                        else {"revenue": "11", "assets": "0"})
                                value = data.get(account)
                            rows.append(dict(cik=code, fiscal_year=year, account=account, period=quarter,
                                             value=value, status="observado" if value is not None else "cuenta_ausente",
                                             accession="a", tag="Assets" if value is not None else None))
            pd.DataFrame(rows, columns=FIELDS).to_parquet(folder / "annual.parquet")
            return folder, dict(as_of=cutoff, first_year=2020, last_year=2025, issuers=len(codes))

        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            old = snapshot(base / "prev", ["OLD"], "2026-11-30")
            new = snapshot(base / "current", ["NEW", "ADDED"], "2026-12-20")
            reports(old, new, base)
            totals = pd.read_csv(base / "cobertura-trimestral-US-GAAP-2020-2025.csv").set_index("ticker")
            changes = pd.read_csv(base / "cambios-trimestrales-US-GAAP-2020-2025.csv")
            self.assertTrue(pd.isna(totals.at["ADDED", "disponibles_antes_de_168"]))
            self.assertEqual(totals.at["NEW", "disponibles_ahora_de_168"], 2)
            self.assertEqual(set(changes.ticker), {"NEW"})
            self.assertCountEqual(changes.cambio, ["Recuperado", "Retirado", "Modificado"])
            self.assertEqual(changes.loc[changes.cambio.eq("Recuperado"), "actual_usd"].item(), 0)
