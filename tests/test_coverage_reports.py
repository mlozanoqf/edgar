"""Coverage changes refer only to comparable CIKs, not ticker additions or renames."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from annual_data import BASIC, FIELDS, QUARTERS
from coverage_reports import reports


class CoverageReportTests(unittest.TestCase):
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
