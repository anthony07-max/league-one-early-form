#!/usr/bin/env bash
# Full reproducible pipeline: download -> rebuild tables -> analysis + charts
set -e
cd "$(dirname "$0")"
PY="${PYTHON:-$(command -v python || command -v python3)}"
"$PY" src/download.py
"$PY" src/clean.py
"$PY" src/analysis.py
