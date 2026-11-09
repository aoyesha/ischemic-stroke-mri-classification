#!/usr/bin/env bash
# Starts the FastAPI backend and the Vite frontend with one command (macOS/Linux).
# Run from the repo root:  bash dev.sh
# Press Ctrl+C to stop both.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$ROOT/backend/.venv/bin/python"

if [ ! -x "$PY" ]; then
  echo "Backend venv not found at backend/.venv. See README (Backend setup) first." >&2
  exit 1
fi

# Backend (FastAPI) in the background
(cd "$ROOT/backend" && exec "$PY" -m uvicorn stroke_classifier.api.main:app --reload --port 8000) &
API_PID=$!

# Stop the backend when this script exits (Ctrl+C or Vite stops)
cleanup() { kill "$API_PID" 2>/dev/null; wait "$API_PID" 2>/dev/null; }
trap cleanup EXIT INT TERM

# Frontend (Vite) in the foreground
cd "$ROOT/frontend" && npm run dev
