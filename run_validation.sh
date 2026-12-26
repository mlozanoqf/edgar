#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
.venv/bin/python -m py_compile app.py coverage_audit.py coverage_reports.py historical_coverage.py annual_data.py sector_data.py balance_evidence.py period_evidence.py filing_identity.py quarter_evidence.py statement_evidence.py sec_notes.py precision_index.py rounding.py source_checks.py joint_history.py ifrs_data.py annual_sources.py feed_alignment.py build_annual_snapshot.py financial_query.py snapshot_release.py tests/*.py
.venv/bin/python -m unittest discover -v -s tests -p "test_*.py"
