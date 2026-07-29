#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

python3 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -e ".[dev]"
./.venv/bin/python -m pytest
./.venv/bin/python -m app.runner setup-llama --backend metal
./.venv/bin/python -m app.runner doctor

echo
echo "Ready. Start the ordered benchmark with:"
echo "./.venv/bin/python -m app.runner benchmark-suite"
