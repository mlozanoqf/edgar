#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
.venv/bin/python -m py_compile ./*.py tests/*.py
.venv/bin/python -m unittest discover -v -s tests -p "test_*.py"
