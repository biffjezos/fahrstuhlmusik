#!/usr/bin/env bash
set -Eeuo pipefail

PORT="${PORT:-8080}"

echo "========================================"
echo "FAHRSTUHLMUSIK DIAGNOSTICS"
echo "========================================"

echo "Entrypoint: RUNNING"
echo "Architecture: $(uname -m)"
echo "Cloudflared: $(command -v cloudflared || echo MISSING)"
echo "Backend: $(test -x /app/trip-hop-backend && echo OK || echo MISSING)"
echo "PORT: ${PORT}"
echo "TUNNEL_LABEL: ${TUNNEL_LABEL:-UNSET}"

echo "Testing Cloudflare binary..."
cloudflared --version || true

echo "Starting backend..."
/app/trip-hop-backend &
backend_pid=$!

# Wait until the backend actually answers on the port (max 30s)
backend_ready=0
for i in {1..30}; do
    if curl -fsS "http://127.0.0.1:${PORT}/" >/dev/null 2>&1; then
        echo "Backend is answering on :${PORT}"
        backend_ready=1
        break
    fi
    # If the process died, fail fast with its exit code
    if ! kill -0 "$backend_pid" 2>/dev/null; then
        echo "ERROR: Backend exited during startup!"
        wait "$backend_pid" || true
        exit 1
    fi
    sleep 1
done

if [ "$backend_ready" -ne 1 ]; then
    echo "ERROR: Backend did not answer on http://127.0.0.1:${PORT} within 30s."
    echo "Hint: does the backend actually bind \$PORT (${PORT})?"
    kill "$backend_pid" 2>/dev/null || true
    exit 1
fi

echo "Starting Cloudflare (http2, UDP/QUIC bypassed for vast.ai compatibility)..."
exec cloudflared tunnel \
    --no-autoupdate \
    --loglevel debug \
    --protocol http2 \
    --url "http://127.0.0.1:${PORT}"