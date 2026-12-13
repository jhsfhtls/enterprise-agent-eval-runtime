#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

python3 -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)'

if [ ! -d ".venv" ]; then
    python3 -m venv .venv
fi

.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e ".[dev]"

RUNTIME_ROOT="${HOME}/.eae-runtime"
mkdir -p "$RUNTIME_ROOT"

.venv/bin/eae index --seed 42

if [ "${1:-}" != "--skip-tests" ]; then
    .venv/bin/python -m pytest -q
fi

echo "Bootstrap completed in ${REPO_ROOT}/.venv (runtime state: ${RUNTIME_ROOT})."
