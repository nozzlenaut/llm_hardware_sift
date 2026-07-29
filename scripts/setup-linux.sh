#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 is required" >&2
  exit 1
fi

python3 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -e ".[dev]"
./.venv/bin/python -m pytest
./.venv/bin/python -m app.runner setup-llama --backend cpu
./.venv/bin/python -m app.runner doctor

echo
echo "Ready. Start the ordered CPU benchmark with:"
echo "./.venv/bin/python -m app.runner benchmark-suite"
