#!/usr/bin/env bash
set -Eeuo pipefail

: "${PORT:=8080}"
: "${DATA_DIR:=/app/data}"

# A named tunnel requires a token created by Cloudflare Zero Trust.
if [[ -z "${CLOUDFLARE_TUNNEL_TOKEN:-}" ]]; then
  echo "ERROR: CLOUDFLARE_TUNNEL_TOKEN is not set. Configure a named Cloudflare Tunnel token in Vast.ai." >&2
  exit 1
fi

if [[ -z "${CLOUDFLARE_TUNNEL_URL:-}" ]]; then
  echo "ERROR: CLOUDFLARE_TUNNEL_URL is not set (for example, https://api.example.com)." >&2
  exit 1
fi

if [[ ! "${CLOUDFLARE_TUNNEL_URL}" =~ ^https:// ]]; then
  echo "ERROR: CLOUDFLARE_TUNNEL_URL must start with https://." >&2
  exit 1
fi

mkdir -p "$DATA_DIR"

echo "Starting Fahrstuhlmusik backend on port $PORT..."
/app/trip-hop-backend &
backend_pid=$!

echo "Starting named Cloudflare Tunnel..."
echo "Public backend URL: $CLOUDFLARE_TUNNEL_URL"
cloudflared tunnel --no-autoupdate run --token "$CLOUDFLARE_TUNNEL_TOKEN" &
tunnel_pid=$!

cleanup() {
  kill "$backend_pid" "$tunnel_pid" 2>/dev/null || true
  wait "$backend_pid" 2>/dev/null || true
  wait "$tunnel_pid" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# Keep the container alive while both required processes are running.
set +e
wait -n "$backend_pid" "$tunnel_pid"
status=$?
set -e

echo "Backend or Cloudflare Tunnel exited (status $status)." >&2
exit "$status"
