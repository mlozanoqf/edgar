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
from historical_coverage import continuous_benchmark, historical_changes, historical_table, history_page


class CoverageReportTests(unittest.TestCase):
    def test_history_is_per_issuer_and_keeps_internal_gaps_and_pending_closes(self):
        codes = ["0000000001", "0000000002", "0000000003"]
        first, second, third = codes
        rows = []
        for cik in codes:
            for i, date in enumerate(pd.date_range("2011-03-31", periods=38, freq="QE")):
                q = "Q" + str(date.quarter)
                active = (cik == first and 1 <= i <= 35 and i != 5) or (cik == third and i == 3)
                for key in BASIC:
                    available = active and (i != 1 or key != "cash")
                    start = date.to_period("Q").start_time.date().isoformat() if key in BASIC[4:] else None
                    rows.append(dict(cik=cik, account=key, fiscal_year=date.year, period=q,
                                     accession=str(i) if active or i == 5 else None,
                                     reported_fy=str(date.year) if active else None,
                                     end=date.date().isoformat() if active else None, start=start if active else None,
                                     form="10-K" if q == "Q4" else "10-Q", value="0" if available else None,
                                     control_report_date="2013-12-04" if i >= 12 else None,
                                     estado_dato="Reportado" if available else "Faltante", revision=None))
        meta = dict(issuers=3, as_of="2026-11-01",
                    unassigned_xbrl={first: [["10-Q", "2011-03-31"], ["10-Q", "2012-06-30"]]})
        data = pd.DataFrame(rows).sample(frac=1, random_state=5)
        by_code = {r["cik"]: r for r in history_page(data, "Trimestral", meta)}
        main = by_code[first]
        self.assertEqual((main["primer_periodo"], main["ultimo_periodo"]), ("2011 Q2", "2019 Q4"))
        self.assertEqual((main["periodos_por_cuenta"], main["periodos_con_informe"]), (35, 34))
        self.assertEqual((main["huecos_internos"], main["faltantes"], main["cierres_xbrl_sin_asignar"]), (1, 8, 2))
        self.assertEqual((main["efectivo_sin_alertas"], main["activos_sin_alertas"]), (33, 34))
        self.assertEqual((main["mayor_serie_sin_alertas"], main["serie_desde"]), (24, "2014 Q1"))
        self.assertEqual(by_code[second]["esperados"], 0)
        self.assertEqual(by_code[second]["historial"], "Sin informes asignados")
        self.assertEqual(by_code[third]["historial"], "Solo cierres anuales")
        self.assertFalse(any(row["historial_continuo_sin_alertas"] for row in by_code.values()))
        self.assertEqual(main["periodos_completos_sin_alertas"], 33)
        part = data.loc[data.cik.eq(first) & data.fiscal_year.between(2014, 2018)]
        self.assertFalse(next(history_page(part, "Trimestral", meta))["historial_continuo_sin_alertas"])
        self.assertTrue(next(history_page(part, "Trimestral", meta | {"unassigned_xbrl": {}}))
                        ["historial_continuo_sin_alertas"])
        totals = pd.DataFrame([dict(esperados=140, sin_alertas=140)], index=[first])
        # Pending dates before the benchmark do not invalidate that window.
        self.assertTrue(continuous_benchmark(part, "Trimestral", meta, totals, 20).at[first])
        self.assertTrue(continuous_benchmark(part, "Trimestral", {}, totals, 20).isna().all())
        inside = meta | {"unassigned_xbrl": {first: [["10-K", "2014-01-31"]]}}
        self.assertFalse(continuous_benchmark(part, "Trimestral", inside, totals, 20).at[first])
        changed = next(history_page(part, "Trimestral", inside))
        self.assertEqual((changed["mayor_serie_sin_alertas"], changed["serie_desde"]), (19, "2014 Q2"))
        # A control change inside the very first period must also split the series.
        crossed = part.assign(control_report_date="2014-02-04")
        self.assertEqual(next(history_page(crossed, "Trimestral", meta))["mayor_serie_sin_alertas"], 19)
        self.assertFalse(continuous_benchmark(crossed, "Trimestral", meta, totals, 20).at[first])
        starting = part.assign(control_report_date="2014-01-01")
        self.assertTrue(continuous_benchmark(starting, "Trimestral", meta, totals, 20).at[first])
        # Do not join semesters if the dates are discontinuous even with no missing fiscal label.
        data.loc[data.start.eq("2017-01-01"), "start"] = "2017-01-03"
        changed = next(history_page(data, "Trimestral", meta))
        self.assertEqual((changed["mayor_serie_sin_alertas"], changed["serie_desde"]), (12, "2017 Q1"))
        with self.assertRaises(ValueError):
            historical_table(list(by_code.values()), pd.DataFrame(), meta)

    def test_historical_changes_pair_same_filing_before_same_slot_and_preserve_exact_usd(self):
        code, other = "0000000001", "0000000002"

        def make(folder, new):
            folder.mkdir()
            symbols = ["=SYMBOL", "NEW"] if new else ["OLD"]
            pd.DataFrame({"cik": [code, other][:len(symbols)], "ticker": symbols}).to_parquet(
                folder / "issuers.parquet")
            rows = []

            def item(acc, year, amount, end, period="Q2", cik=code):
                rows.append(dict(cik=cik, fiscal_year=year, period=period, account="assets", value=amount,
                                 unit="USD", accession=acc, status="observado", tag="Assets", end=end,
                                 form="10-K" if period in ("FY", "Q4") else "10-Q"))

            item("a", 2013 if new else 2012, "9007199254740993.25", "2013-02-01")
            item("b", 2014 if new else 2013, "0", "2014-02-01")
            item("c", 2014, "9007199254740993" if new else "9007199254740992", "2014-12-31", "FY")
            item("c", 2014, "9007199254740993", "2014-12-31", "Q4")
            if new:
                item("d", 2015, "125", "2015-06-30")
                item("e", 2014, "100", "2014-06-30", cik=other)
            else:
                item("f", 2016, "47", "2016-06-30")
            pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), folder / "annual.parquet")
            return folder, dict(as_of="2026-11-30", first_year=2009, last_year=2027)

        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            changes = historical_changes(make(base / "prior", False), make(base / "latest", True))
            self.assertCountEqual(changes.cambio, ["Reasignado", "Reasignado", "Modificado",
                                                  "Incorporado", "Retirado"])
            self.assertEqual(set(changes.ticker), {"'=SYMBOL"})
            self.assertEqual(changes.loc[changes.informe_actual.eq("a"), "importe_usd_actual"].item(),
                             "9007199254740993.25")
            self.assertEqual(changes.loc[changes.informe_actual.eq("b"), "importe_usd_actual"].item(), "0")
            self.assertEqual(changes.loc[changes.informe_actual.eq("c"), "periodo_actual"].item(), "FY")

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
