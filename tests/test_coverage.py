from contextlib import contextmanager
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from annual_sources import current_snapshot
from coverage_audit import availability_notes, by_issuer, coverage_index, summary
from tests.test_ifrs import CIK, make_snapshot


@contextmanager
def installed():
    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"EDGAR_SNAPSHOT_ROOT": tmp}):
        for k in ("SEC_USER_AGENT", "SEC_CONTACT_EMAIL"):
            os.environ.pop(k, None)
        make_snapshot(Path(tmp))
        yield current_snapshot(Path(tmp))


def query(symbol):
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=30)
    app.query_params.update(ticker=symbol, desde="2024", hasta="2025", frecuencia="trimestral")
    app.run()
    return app


class CoverageTests(unittest.TestCase):
    def test_tags_depend_on_fiscal_interval_and_do_not_drop_empty_issuers(self):
        with installed() as (folder, info):
            index = coverage_index(folder)
            totals = by_issuer(index, [CIK, "0000320193", "0000000001"], [2024, 2025])
            self.assertEqual(availability_notes(totals, True)[CIK], "Solo anual IFRS")
            self.assertEqual(availability_notes(totals, False)[CIK], "Anual IFRS")
            self.assertEqual(availability_notes(totals, True)["0000000001"], "Sin datos en el intervalo")
            self.assertEqual(totals.loc[CIK, "ifrs_revenue"], 1)
            earlier = by_issuer(index, [CIK], [2024])
            self.assertEqual(availability_notes(earlier, True)[CIK], "Sin datos en el intervalo")
            self.assertIn("2 emisores comunes", summary(folder, info, (folder, info)))
            with tempfile.TemporaryDirectory() as tmp:
                other = Path(tmp)
                for source in folder.glob("*.parquet"):
                    if source.name == "ifrs.parquet":
                        data = pd.read_parquet(source)
                        data.iloc[:0].to_parquet(other / source.name)
                    else:
                        (other / source.name).write_bytes(source.read_bytes())
                with patch("builtins.print"), self.assertRaisesRegex(ValueError, "IFRS"):
                    summary(other, info, (folder, info))

    def test_foreign_quarterly_query_and_switch_to_annual(self):
        with installed():
            a = query("RYAAY")
            self.assertFalse(a.exception)
            self.assertIn("Solo anual IFRS", a.multiselect[0].options[-1])
            self.assertEqual(a.subheader[0].value, "Sin serie trimestral compatible")
            self.assertFalse(a.checkbox)
            self.assertFalse(a.get("download_button"))
            next(b for b in a.button if b.label == "Ver datos anuales IFRS").click().run()
            self.assertFalse(a.exception)
            self.assertEqual(a.sidebar.radio[-1].value, "Anual")
            self.assertEqual(a.dataframe[0].value.Ingresos.tolist(), ["—", "13,948.5"])
            self.assertEqual(a.dataframe[0].value.Moneda.tolist(), ["—", "EUR"])
            self.assertEqual([b.label for b in a.get("download_button")], ["Descargar CSV anual IFRS · EUR"])
            a.text_area[0].input("RYAAY, AAPL").run()
            self.assertFalse(a.exception)
            self.assertEqual(len(a.get("download_button")), 2)
            self.assertEqual(a.dataframe[-1].value.query("Empresa == 'RYAAY'").Ingresos.tolist(), ["—", "—"])
