#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "[AR-Nerve-Block-3D] Starting Edge Compute Server on http://localhost:8765 ..."
(cd "$ROOT_DIR/edge" && uvicorn server:app --host 0.0.0.0 --port 8765) &
EDGE_PID=$!

cleanup() {
  echo ""
  echo "[AR-Nerve-Block-3D] Stopping Edge Server (PID $EDGE_PID)..."
  kill "$EDGE_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

sleep 1
echo "[AR-Nerve-Block-3D] Starting WebGL/WebXR Frontend on http://localhost:5173 ..."
cd "$ROOT_DIR/webxr" && npm run dev
