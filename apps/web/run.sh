#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${PYTHON:-python}"
"${PY}" -m pip install -r "$ROOT/apps/web/server/requirements-web.txt"
exec "${PY}" -m uvicorn app:app --app-dir "$ROOT/apps/web/server" --host "${HOST:-0.0.0.0}" --port "${PORT:-8080}"
