#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3.11 || true)}"

if [[ -z "${PYTHON_BIN}" ]]; then
  echo "Python 3.11+ is required. Install it or set PYTHON_BIN."
  exit 1
fi

"${PYTHON_BIN}" -m venv "${ROOT}/.venv"
"${ROOT}/.venv/bin/python" -m pip install --upgrade pip
"${ROOT}/.venv/bin/python" -m pip install -r "${ROOT}/requirements.txt"
echo "Environment ready at ${ROOT}/.venv"

