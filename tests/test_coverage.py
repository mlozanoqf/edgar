from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import pandas as pd
from streamlit.testing.v1 import AppTest

import financial_query
from annual_sources import current_snapshot, snapshot_ifrs
from build_annual_snapshot import build, coverage_gap
from coverage_audit import (audit_exports, audit_suggestions, audit_unchanged_issuers, availability_notes,
                            by_issuer, coverage_index, export_sample, live_index, lost_observations, other_periods, summary)
from tests.test_ifrs import CIK, fixture, make_snapshot
from snapshot_release import digest


def update_fixture_hashes(folder):
    """Only for fixtures intentionally edited to simulate a different issuer or report."""
    path = folder / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["file_hashes"] = {name: digest(folder / name) for name in manifest["file_hashes"]}
    path.write_text(json.dumps(manifest))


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
    def test_same_revenue_requires_a_verified_statement_and_each_operand_of_q4(self):
        from coverage_audit import equivalent_headline
        from statement_evidence import Line, attribution

        fy = Line(CIK, "0000000001-22-000001", "10-K", "2022-02-01", "20211231", "2021", "FY",
                  "2", "1", "SalesRevenueNet", "Net sales", "4", "1000", "2022q1")
        q3 = fy._replace(accession="0000000001-21-000010", form="10-Q", filed="2021-11-01",
                         period="20210930", fp="Q3", quarters="3", amount="600", archive="2021q4")
        identities = {fy.accession: dict(cik=CIK, submissions_end="2021-12-31", verified_end="2021-12-30",
                                         member="")}
        index = {fy.accession: {"4": fy}, q3.accession: {"3": q3}}
        row = dict(cik=CIK, tag=fy.tag, status="observado", form=fy.form, period="FY", value="1000",
                   old_value="1000", entity_evidence=json.dumps(identities), accession=fy.accession,
                   end="2021-12-30", submissions_end="2021-12-31", filed=fy.filed, **attribution(fy))
        self.assertTrue(equivalent_headline(row, index))
        for bad in (dict(old_value="999"), dict(end="2021-12-29"), dict(submissions_end=None),
                    dict(tag="Revenues"), dict(statement_caption="Other"), dict(entity_evidence="{}")):
            self.assertFalse(equivalent_headline(row | bad, index))
        row.update(period="Q4", status="calculado_q4", cumulative_value="1000", value="400", old_value="400",
                   ytd_value="600", ytd_accession=q3.accession, ytd_filed=q3.filed, ytd_end="2021-09-30",
                   ytd_submissions_end=None, **{"prior_" + k: v for k, v in attribution(q3).items()})
        self.assertTrue(equivalent_headline(row, index))
        self.assertFalse(equivalent_headline(row, {fy.accession: {"4": fy}}))
        for bad in (dict(quarters="1"), dict(archive="2022q1"), dict(tag="Revenues"), dict(cik="9999999999"),
                    dict(amount=None), dict(amount="601"), dict(period="20210831"), dict(label="Other sales")):
            broken = {**index, q3.accession: {"3": q3._replace(**bad)}}
            self.assertFalse(equivalent_headline(row, broken))

    def test_vacated_slots_only_count_as_moves_with_matching_source_dates_and_amount(self):
        with tempfile.TemporaryDirectory() as tmp:
            before, after = Path(tmp) / "before", Path(tmp) / "after"
            base = dict(fiscal_year=2023, period="Q2", account="assets", value="0", unit="USD",
                        tag="Assets", form="10-Q", start=None, end="2023-06-30", accession="same")
            cases = [{}, {"value": "1"}, {"accession": "other"}, {"unit": "CAD"}, {"tag": "Other"},
                     {"start": "2023-01-01"}, {"end": "2023-06-29"}, {"period": "FY"}, {"period": "H1"},
                     {"form": "10-Q/A"}]
            old = [base | {"cik": str(i)} for i in range(len(cases))]
            new = [row | {"period": "Q1"} | change for row, change in zip(old, cases, strict=True)]
            for folder, rows in ((before, old), (after, new)):
                folder.mkdir()
                frame = pd.DataFrame(rows)
                frame[["cik"]].to_parquet(folder / "issuers.parquet")
                frame.to_parquet(folder / "annual.parquet")
                frame.iloc[:0].to_parquet(folder / "ifrs.parquet")
            self.assertEqual(list(lost_observations(after, before)), [("US GAAP", "assets", 10, 10, 1)])

    def test_ifrs_grid_rejects_partial_unknown_duplicate_or_mixed_sources(self):
        with installed() as (folder, info):
            firms = pd.read_parquet(folder / "issuers.parquet").query("cik == @CIK")
            years = (2024, 2025)
            rows = snapshot_ifrs(folder, [CIK], years)
            cutoff = info["as_of"]
            panel = financial_query.ifrs_panel
            self.assertEqual(len(panel(rows, firms, years, cutoff)), len(years) * len(financial_query.IFRS_ACCOUNTS))
            for invalid in (rows.iloc[:-1], rows.iloc[0:0], pd.concat([rows.iloc[1:], rows.iloc[[1]]]),
                            rows.assign(as_of="2020-01-01"), rows.assign(taxonomy="us-gaap")):
                with self.assertRaises(ValueError):
                    panel(invalid, firms, years, cutoff)
            for reason in ("error_consulta_red", "sin_importes_verificados", None):
                with self.assertRaises(ValueError):
                    panel(rows.iloc[:0], firms.assign(coverage_gap=reason), years, cutoff)

    def test_foreign_filers_without_facts_stay_in_download_and_release_audit(self):
        with installed() as (folder, _):
            root = folder.parent
            tickers = json.loads((root / "tickers.json").read_text())
            with zipfile.ZipFile(root / "subs.zip", "a") as subs:
                for number, symbol in ((3, "NOFACTS"), (4, "NOID")):
                    report = fixture()[0]["filings"]["recent"]
                    recent = {k: [v[-1]] for k, v in report.items()}
                    recent["accessionNumber"] = [f"{number:010}-25-000001"]
                    sub = {"cik": number, "filings": {"recent": recent, "files": []}}
                    subs.writestr(f"CIK{number:010}.json", json.dumps(sub))
                    tickers[str(number)] = {"cik_str": number, "ticker": symbol, "title": symbol}
            with zipfile.ZipFile(root / "facts.zip", "a") as facts:
                facts.writestr("CIK0000000004.json", json.dumps({"facts": {}}))
            (root / "tickers.json").write_text(json.dumps(tickers))
            build(root, root / "facts.zip", root / "subs.zip", root / "tickers.json",
                  2024, 2025, "2026-02-01")
            folder, info = current_snapshot(root)
            firms = pd.read_parquet(folder / "issuers.parquet")
            self.assertEqual(audit_exports(folder, info, coverage_index(folder), firms)[-1],
                             3 * len(financial_query.IFRS_ACCOUNTS))
            outputs = []
            export = financial_query.ifrs_export

            def capture(frame):
                outputs.append(export(frame))
                return outputs[-1]

            with patch("financial_query.ifrs_export", capture):
                app = query("RYAAY")
                app.text_area[0].input("RYAAY, NOFACTS, NOID, AAPL").run()
                app.sidebar.radio[-1].set_value("Anual").run()
                self.assertFalse(app.exception or app.error)
                self.assertEqual(len(app.get("download_button")), 2)
            data = outputs[-1]
            self.assertEqual(data.groupby("ticker").size().to_dict(),
                             dict.fromkeys(("RYAAY", "NOFACTS", "NOID"), 2 * len(financial_query.IFRS_ACCOUNTS)))
            missing = data.loc[data.cik.ne(CIK)]
            self.assertTrue(missing.estado_dato.eq("Faltante").all())
            self.assertTrue(missing[["value", "unit", "tag", "filing_url", "accession"]].isna().all().all())
            self.assertEqual(set(missing.status), {"sin_companyfacts", "cik_no_verificable", "antes_del_historial_sec"})
            self.assertEqual(set(data.unit.dropna()), {"EUR"})

    def test_suggestions_are_checked_for_each_company_and_industry_at_both_frequencies(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pd.DataFrame({"cik": ["1", "2", "3"], "sic": ["6021", "6021", None]}).to_parquet(root / "issuers.parquet")
            data = [
                ("1", "FY", "assets", "0"), ("2", "FY", "cash", "5"),
                ("1", "Q1", "bank_income", "13"), ("2", "Q1", "liabilities", None),
                ("3", "Q1", "deposits", "10"),
            ]
            samples = pd.DataFrame(data, columns=["cik", "period", "account", "value"])
            samples.assign(fiscal_year=2025, quality_flag=None).to_parquet(root / "annual.parquet")
            self.assertEqual(audit_suggestions(root, 2020, 2025), (4, 2))

            def omit_zero_only_in_group(counts):
                if counts.at["assets", "available"] and counts.at["cash", "available"]:
                    return ["cash"]
                return financial_query.suggested_accounts(counts)

            with patch("coverage_audit.suggested_accounts", omit_zero_only_in_group), self.assertRaisesRegex(
                    ValueError, "SIC 6021"):
                audit_suggestions(root, 2020, 2025)
            for choices in ([], ["liabilities"], ["assets", "assets"]):
                with patch("coverage_audit.suggested_accounts", return_value=choices), self.assertRaisesRegex(
                        ValueError, "Selección de cuentas"):
                    audit_suggestions(root, 2020, 2025)

    def test_cached_network_check_does_not_expose_a_changed_local_file(self):
        from snapshot_release import validate
        with installed() as (folder, _), patch("annual_sources.DEFAULT_ROOT", folder.parent):
            os.environ.pop("EDGAR_SNAPSHOT_ROOT")
            with patch("snapshot_release.refresh", side_effect=lambda root: validate(*current_snapshot(root))) as sync:
                app = query("AAPL")
                self.assertTrue(app.get("download_button"))
                self.assertTrue(any(f"/releases/tag/sec-{folder.name}" in c.value for c in app.caption))
                app.run()
                self.assertEqual(sync.call_count, 1)
                path = folder / "annual.parquet"
                good = path.read_bytes()
                frame = pd.read_parquet(path)
                frame.loc[frame.value.notna(), "value"] = "0"
                frame.to_parquet(path, index=False)
                app.run()
                self.assertFalse(app.exception)
                self.assertEqual(sync.call_count, 2)
                self.assertFalse(app.get("download_button"))
                path.write_bytes(good)
                app.run()
                self.assertFalse(app.exception)
                self.assertTrue(app.get("download_button"))

    def test_monthly_download_sample_reaches_every_active_cik_without_losing_industry_extremes(self):
        firms = pd.DataFrame([
            (f"{i:010}", "6021" if i <= 24 else "3674", i % 2, i % 4 + 1)
            for i in range(1, 49)
        ] + [("0000000049", "3674", 1, 0), ("0000000050", "3674", 0, 0)],
            columns=["cik", "sic", "us_years", "us_quarters"])
        covered = set()
        for month in range(1, 13):
            selected = export_sample(firms, month)
            self.assertEqual(selected, export_sample(firms.iloc[::-1], month))
            self.assertLess(len(selected), len(firms) // 2)
            for _, group in firms.groupby("sic"):
                for kind in ("us_years", "us_quarters"):
                    available = group[group[kind].gt(0)][kind]
                    actual = group[group.cik.isin(selected) & group[kind].gt(0)][kind]
                    self.assertEqual((actual.min(), actual.max()), (available.min(), available.max()))
            covered.update(selected)
        self.assertEqual(covered, set(firms.cik.iloc[:-1]))

    def test_release_round_trips_both_downloads_and_rejects_silent_csv_changes(self):
        with installed() as (folder, info):
            firms = pd.read_parquet(folder / "issuers.parquet")
            args = folder, info, coverage_index(folder), firms
            year, _, filers, us, intl = audit_exports(*args)
            self.assertEqual((year, filers, us, intl),
                             (2025, 2, 5 * len(financial_query.ACCOUNTS), len(financial_query.IFRS_ACCOUNTS)))

            def drop_leading_zeros(data):
                return financial_query.csv_for(data).replace(b"0000320193", b"320193", 1)

            def replace_gap(data):
                return financial_query.csv_for(data).replace(b"Faltante", b"Reportado", 1)

            def change_unit(data):
                return financial_query.ifrs_export(data).assign(unit="USD")

            for fn in (drop_leading_zeros, replace_gap):
                with patch("coverage_audit.csv_for", fn), self.assertRaisesRegex(ValueError, "CSV"):
                    audit_exports(*args)
            with patch("coverage_audit.ifrs_export", change_unit), self.assertRaisesRegex(ValueError, "CSV"):
                audit_exports(*args)

    def test_local_data_change_blocks_download_even_with_the_same_shape(self):
        with installed() as (folder, _):
            path = folder / "annual.parquet"
            data = pd.read_parquet(path)
            data.loc[data.value.notna(), "value"] = "0"
            data.to_parquet(path, index=False)
            app = query("AAPL")
            self.assertFalse(app.exception)
            self.assertIn("verificar la versión local", app.error[0].value)
            self.assertFalse(app.get("download_button"))

    def test_multiple_symbols_share_one_issuer_but_keep_the_requested_label(self):
        with installed() as (folder, _):
            issuers = pd.read_parquet(folder / "issuers.parquet")
            issuers.loc[issuers.ticker.eq("AAPL"), "ticker"] = "AAA / AAPL / AAPL-P"
            issuers.to_parquet(folder / "issuers.parquet", index=False)
            update_fixture_hashes(folder)
            with patch.object(financial_query, "csv_for", wraps=financial_query.csv_for) as download:
                app = query("AAPL")
                self.assertFalse(app.exception)
                self.assertTrue(any(c.value.startswith("AAPL · ") for c in app.caption))
                self.assertTrue(app.multiselect[0].options[0].startswith("AAPL · "))
                app.text_area[0].input("AAPL-P, AAPL").run()
                self.assertTrue(any(c.value.startswith("AAPL-P · ") for c in app.caption))
                data = download.call_args.args[0]
                self.assertEqual(data.ticker.unique().tolist(), ["AAA / AAPL / AAPL-P"])
                self.assertFalse(data.duplicated(["cik", "account", "fiscal_year", "period"]).any())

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

    def test_every_interval_and_frequency_and_suggested_year(self):
        with installed() as (folder, info):
            index = coverage_index(folder)
            self.assertIn("verificadas · 12", summary(folder, info))
            self.assertEqual(other_periods(index, [2024], True), {CIK: (2025, False)})
            with patch("coverage_audit.other_periods", return_value={CIK: (2024, True)}):
                with self.assertRaisesRegex(ValueError, "Alternativa fiscal"):
                    summary(folder, info)
            with patch("coverage_audit.coverage_index", return_value=index.assign(us_quarters=0)):
                with self.assertRaisesRegex(ValueError, "descargables"):
                    summary(folder, info)

    def test_offline_audit_finds_duplicate_keys_and_wrong_q4_balance(self):
        with installed() as (folder, info):
            path = folder / "annual.parquet"
            frame = pd.read_parquet(path)
            q4 = frame.account.eq("assets") & frame.period.eq("Q4") & frame.value.notna()
            self.assertTrue(q4.any())
            frame.loc[q4, "value"] = "1"
            frame.to_parquet(path, index=False)
            with self.assertRaisesRegex(ValueError, "saldos"):
                summary(folder, info)
            frame.loc[q4, "account"] = "liabilities"
            frame.to_parquet(path, index=False)
            with self.assertRaisesRegex(ValueError, "Cuadrícula"):
                summary(folder, info)

    def test_audit_prevents_publishing_inverted_fiscal_dates(self):
        with installed() as (folder, info):
            path = folder / "annual.parquet"
            frame = pd.read_parquet(path)
            frame.loc[frame.fiscal_year.eq(2025), "end"] = "2024-01-01"
            frame.to_parquet(path, index=False)
            with self.assertRaisesRegex(ValueError, "orden fiscal"):
                summary(folder, info)

    def test_audit_checks_quarter_and_ytd_closes_even_with_the_same_accession(self):
        with installed() as (folder, info):
            path = folder / "annual.parquet"
            frame = pd.read_parquet(path)
            issuer = frame.cik.eq("0000320193") & frame.fiscal_year.eq(2025)
            for p, end in (("Q2", "2025-03-29"), ("H1", "2025-03-28")):
                scope = issuer & frame.period.eq(p)
                frame.loc[scope, ["form", "accession", "end"]] = ["10-Q", "second", end]
                frame.loc[scope & frame.account.eq("revenue"), ["value", "tag", "status", "unit"]] = [
                    "700", "Revenues", "observado", "USD"]
            frame.to_parquet(path, index=False)
            with self.assertRaisesRegex(ValueError, "acumulados incompatibles"):
                summary(folder, info)

    def test_misplaced_q1_balance_fails_even_without_a_q2(self):
        with installed() as (folder, info):
            path = folder / "annual.parquet"
            frame = pd.read_parquet(path)
            first = frame.cik.eq("0000320193") & frame.fiscal_year.eq(2025) & frame.period.eq("Q1")
            frame.loc[first, ["form", "accession", "end"]] = ["10-Q", "first", "2025-03-29"]
            frame.loc[first & frame.account.eq("assets"), ["value", "tag", "status", "unit"]] = [
                "700", "Assets", "observado", "USD"]
            frame.to_parquet(path, index=False)
            with self.assertRaisesRegex(ValueError, "otro periodo"):
                summary(folder, info)

    def test_non_basic_zero_is_downloadable_and_manual_choices_are_preserved(self):
        with installed() as (folder, info):
            path = folder / "annual.parquet"
            frame = pd.read_parquet(path)
            mask = frame.cik.eq("0000320193") & frame.fiscal_year.eq(2025)
            frame.loc[mask, ["value", "status"]] = [None, "cuenta_ausente"]
            frame.loc[mask & frame.account.eq("goodwill") & frame.period.isin(["Q4", "FY"]),
                      ["value", "status", "tag", "unit", "taxonomy"]] = ["0", "observado", "Goodwill", "USD", "us-gaap"]
            frame.to_parquet(path, index=False)
            self.assertIn("otras cuentas US GAAP · 2", summary(folder, info))
            update_fixture_hashes(folder)
            a = query("AAPL")
            self.assertEqual(len(a.multiselect[0].options), 1)
            a.selectbox(key="first_fy").set_value(2025).run()
            self.assertFalse(a.exception)
            self.assertTrue(a.checkbox(key="pick_goodwill").value)
            self.assertFalse(a.checkbox(key="pick_assets").value)
            self.assertEqual(a.dataframe[0].value["Crédito mercantil"].tolist(), ["—", "—", "—", "0"])
            a.checkbox(key="pick_assets").check().run()
            a.selectbox(key="first_fy").set_value(2024).run()
            self.assertTrue(a.checkbox(key="pick_goodwill").value)
            self.assertTrue(a.checkbox(key="pick_assets").value)

    def test_export_uses_first_filing_from_catalog_for_early_gaps(self):
        with installed() as (folder, _):
            issuers = pd.read_parquet(folder / "issuers.parquet")
            issuers.loc[issuers.ticker.eq("AAPL"), "first_sec_filing"] = "2025-01-01"
            issuers.to_parquet(folder / "issuers.parquet", index=False)
            rows = pd.read_parquet(folder / "annual.parquet")
            early = rows.cik.eq("0000320193") & rows.fiscal_year.eq(2024)
            rows.loc[early, ["value", "status"]] = [None, "sin_10q_identificado"]
            rows.to_parquet(folder / "annual.parquet", index=False)
            update_fixture_hashes(folder)
            with patch.object(financial_query, "csv_for", wraps=financial_query.csv_for) as download:
                app = query("AAPL")
                self.assertFalse(app.exception)
                export = download.call_args.args[0]
            prior = export.loc[export.fiscal_year.eq(2024)]
            self.assertGreater(len(prior), 0)
            self.assertTrue(prior.value.isna().all())
            self.assertTrue(prior.status.eq("antes_del_historial_sec").all())
            self.assertTrue(export.loc[export.fiscal_year.eq(2025), "value"].notna().any())

    def test_hidden_issuer_is_preserved_by_link_paste_and_year_shortcut(self):
        with installed():
            a = query("AAPL")
            self.assertEqual(len(a.multiselect[0].options), 1)
            next(b for b in a.button if b.label == "Ver todas").click().run()
            self.assertEqual(len(a.multiselect[0].options), 2)
            next(b for b in a.button if b.label == "Solo con datos").click().run()
            a.selectbox(key="last_fy").set_value(2024).run()
            a.text_area[0].input("RYAAY").run()
            self.assertFalse(a.exception)
            self.assertFalse(a.get("download_button"))
            next(b for b in a.button if b.label == "Ver datos anuales de 2025").click().run()
            self.assertFalse(a.exception)
            self.assertEqual(a.sidebar.radio[-1].value, "Anual")
            self.assertEqual(a.dataframe[0].value.Ingresos.tolist(), ["13,948.5"])

    def test_live_alternative_excludes_cumulative_periods(self):
        data = pd.DataFrame([
            ("1", 2025, "9M", "us-gaap", "10"), ("2", 2026, "Q1", "us-gaap", "0"),
            ("3", 2024, "FY", "ifrs-full", "25"), ("4", 2025, "Q2", None, None),
        ], columns=["cik", "fiscal_year", "period", "taxonomy", "value"])
        self.assertEqual(other_periods(live_index(data), [2024], True),
                         {"2": (2026, True), "3": (2024, False)})
        self.assertFalse(other_periods(live_index(data.iloc[-1:]), [2025], True))

    def test_full_history_diagnosis_distinguishes_source_from_form(self):
        row = {"status": "sin_companyfacts", "value": None, "period": "FY"}
        self.assertEqual(coverage_gap([row], [], [], "2025-12-31"), "sin_companyfacts")
        row["status"] = "sin_10k_identificado"
        self.assertEqual(coverage_gap([row], [], [], "2025-12-31"), "sin_formulario_compatible")
        filings = [("id", "20-F", "2025-01-31", "2025-03-31")]
        extra = [row | {"status": "moneda_ifrs_incompatible"}]
        self.assertEqual(coverage_gap([row], extra, filings, "2025-12-31"), "moneda_ifrs_incompatible")
        extra[0].update(value="0", status="observado_ifrs")
        self.assertIsNone(coverage_gap([row], extra, filings, "2025-12-31"))

    def test_unchanged_sources_cannot_lose_one_account_even_if_totals_hold(self):
        with installed() as (folder, info), tempfile.TemporaryDirectory() as tmp:
            other = Path(tmp)
            for path in folder.glob("*.parquet"):
                (other / path.name).write_bytes(path.read_bytes())
            path = other / "annual.parquet"
            frame = pd.read_parquet(path)
            mask = frame.account.eq("contract_revenue") & frame.fiscal_year.eq(2025) & frame.period.eq("FY")
            frame.loc[mask, ["value", "status"]] = [None, "cuenta_ausente"]
            frame.to_parquet(path, index=False)
            with self.assertRaisesRegex(ValueError, "mismas fuentes"):
                summary(other, info, (folder, info))
            # A later date and a different global ZIP do not explain a
            # disappearance when the issuer's own evidence is unchanged.
            later = info | {"as_of": "2026-02-02", "sources_sha256": {"companyfacts": "other"}}
            # A later release has a later cutoff in its rows as well.
            # First prove that merely relabeling the manifest fails.
            with patch("builtins.print"), self.assertRaisesRegex(ValueError, "corte del panel IFRS"):
                summary(other, later, (folder, info))
            for name in ("annual.parquet", "ifrs.parquet"):
                table = other / name
                pd.read_parquet(table).assign(as_of=later["as_of"]).to_parquet(table, index=False)
            with patch("builtins.print"), self.assertRaisesRegex(ValueError, "0000320193"):
                summary(other, later, (folder, info))
            path = other / "issuers.parquet"
            catalog = pd.read_parquet(path)
            catalog.loc[catalog.cik.eq("0000320193"), "source_sha256"] = "a" * 64
            catalog.to_parquet(path, index=False)
            with patch("builtins.print"):
                report = summary(other, later, (folder, info))
                self.assertIn("| US GAAP | contract_revenue | 1 | 1 |", report)
                self.assertIn("idénticas fuentes y reglas · 1", report)

    def test_unchanged_issuer_checks_additions_replacements_and_provenance_for_both_standards(self):
        with installed() as (folder, info), tempfile.TemporaryDirectory() as tmp:
            other = Path(tmp)
            for path in folder.glob("*.parquet"):
                (other / path.name).write_bytes(path.read_bytes())
            later = info | {"as_of": "2026-02-02"}
            self.assertEqual(audit_unchanged_issuers(other, later, folder, info), 2)
            for name in ("annual.parquet", "ifrs.parquet"):
                file = other / name
                data = pd.read_parquet(folder / name)
                valid = data.index[data.value.notna()][0]
                for key, wrong in (("value", "123456789.01"), ("unit", "JPY"), ("tag", "Other"),
                                   ("accession", "other"), ("value", None)):
                    changed = data.copy()
                    changed.loc[valid, key] = wrong
                    changed.to_parquet(file, index=False)
                    with self.subTest(file=name, key=key), self.assertRaisesRegex(ValueError, "mismas fuentes"):
                        audit_unchanged_issuers(other, later, folder, info)
                    with self.assertRaisesRegex(ValueError, "mismas fuentes"):
                        audit_unchanged_issuers(folder, info, other, later)
                data.to_parquet(file, index=False)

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
