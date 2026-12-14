
#!/usr/bin/env bash
set -Eeuo pipefail

# Start the Fahrstuhlmusik API.
 /app/trip-hop-backend &
backend_pid=$!

# Start a free Cloudflare Quick Tunnel.
cloudflared tunnel --no-autoupdate \
  --url "http://127.0.0.1:${PORT:-8080}" 2>&1 |
  while IFS= read -r line; do
    printf '%s\n' "$line"

    if [[ "$line" =~ (https://[[:alnum:].-]+\.trycloudflare\.com) ]]; then
      printf 'Public backend URL: %s\n' "${BASH_REMATCH[1]}"
    fi
  done &
tunnel_pid=$!

echo "Fahrstuhlmusik backend and Cloudflare Tunnel started."

# Keep the container alive while both processes run.
if wait -n "$backend_pid" "$tunnel_pid"; then
  status=0
else
  status=$?
fi

kill "$backend_pid" "$tunnel_pid" 2>/dev/null || true
wait "$backend_pid" 2>/dev/null || true
wait "$tunnel_pid" 2>/dev/null || true

exit "$status"
