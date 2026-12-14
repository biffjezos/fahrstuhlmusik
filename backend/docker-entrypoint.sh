
#!/usr/bin/env bash
set -Eeuo pipefail

echo "========================================"
echo "FAHRSTUHLMUSIK DIAGNOSTICS"
echo "========================================"

echo "Entrypoint: RUNNING"
echo "Architecture: $(uname -m)"
echo "Cloudflared: $(command -v cloudflared || echo MISSING)"
echo "Backend: $(test -x /app/trip-hop-backend && echo OK || echo MISSING)"
echo "PORT: ${PORT:-UNSET}"
echo "CLOUDFLARE_TUNNEL: ${CLOUDFLARE_TUNNEL:-UNSET}"

echo "Testing Cloudflare binary..."
cloudflared --version || true

echo "Testing backend..."
/app/trip-hop-backend &
backend_pid=$!

sleep 5

if ! kill -0 "$backend_pid" 2>/dev/null; then
    echo "ERROR: Backend exited!"
    wait "$backend_pid" || true
    exit 1
fi

echo "Backend process is running."

echo "Starting Cloudflare..."
exec cloudflared tunnel \
    --no-autoupdate \
    --loglevel debug \
    --url "http://127.0.0.1:${PORT:-8080}"
