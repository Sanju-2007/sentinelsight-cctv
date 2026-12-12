#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== SentinelSight AI CCTV Platform ==="

if ! pg_isready -h 127.0.0.1 -p 5432 >/dev/null 2>&1; then
  echo "PostgreSQL is not accepting connections on 127.0.0.1:5432."
  echo "Start it first with: brew services start postgresql@16"
  exit 1
fi

echo "1/3 Running database migrations..."
(cd "$ROOT_DIR/backend" && ./.venv/bin/alembic upgrade head)

cleanup() {
  echo ""
  echo "Stopping SentinelSight servers..."
  kill "${BACKEND_PID:-}" "${FRONTEND_PID:-}" >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

echo "2/3 Starting FastAPI backend on http://127.0.0.1:8000 ..."
(cd "$ROOT_DIR/backend" && ./.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload) &
BACKEND_PID=$!

echo "3/3 Starting React dashboard on http://127.0.0.1:5173 ..."
(cd "$ROOT_DIR/frontend" && npm run dev -- --host 127.0.0.1 --port 5173) &
FRONTEND_PID=$!

echo ""
echo "Dashboard: http://127.0.0.1:5173"
echo "API Docs:  http://127.0.0.1:8000/docs"
echo "Press Ctrl+C to stop both services."
echo ""

wait
