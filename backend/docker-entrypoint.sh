
#!/usr/bin/env bash
set -Eeuo pipefail

: "${PORT:=8080}"
: "${DATA_DIR:=/app/data}"

mkdir -p "$DATA_DIR"

tunnel_pid=""
backend_pid=""

cleanup() {
  for p in "$backend_pid" "$tunnel_pid"; do
    [[ -n "$p" ]] && kill "$p" 2>/dev/null || true
  done
  for p in "$backend_pid" "$tunnel_pid"; do
    [[ -n "$p" ]] && wait "$p" 2>/dev/null || true
  done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

case "${CLOUDFLARE_TUNNEL:-}" in
  ""|quick)
    ;;
  *)
    echo "START FAILED: CLOUDFLARE TUNNEL must be empty or 'quick'" >&2
    exit 1
    ;;
esac

# Keeps a quick tunnel up beside the server. A failure never stops the server,
# and the waits grow, because Cloudflare refuses frequent requests (429).
keep_tunnel() {
  local log=/tmp/cloudflared.log delay=60 pid="" url
  trap '[[ -n "$pid" ]] && kill "$pid" 2>/dev/null; exit 0' TERM INT
  while true; do
    cloudflared tunnel --no-autoupdate \
      --url "http://127.0.0.1:${PORT}" >"$log" 2>&1 &
    pid=$!
    url=""

    for _ in $(seq 1 90); do
      url=$(grep -Eo \
        'https://[a-z0-9-]+\.trycloudflare\.com' \
        "$log" | head -1 || true)

      [[ -n "$url" ]] && break
      kill -0 "$pid" 2>/dev/null || break
      sleep 1
    done

    if [[ -n "$url" ]]; then
      echo "FAHRSTUHL ADDRESS: $url"
      delay=60
      wait "$pid" || true
      echo "The tunnel stopped." >&2
    else
      kill "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
      echo "No tunnel:" >&2
      tail -5 "$log" >&2
    fi

    echo "The server keeps running on port $PORT. Next tunnel attempt in $delay s." >&2
    sleep "$delay" &
    wait $! || true
    delay=$((delay < 450 ? delay * 2 : 900))
  done
}

echo "Starting Fahrstuhlmusik backend on port $PORT..."
/app/trip-hop-backend &
backend_pid=$!

# A tunnel is only asked for once the server answers, so a server that does not
# start costs Cloudflare no requests.
if [[ "${CLOUDFLARE_TUNNEL:-}" == quick ]]; then
  while kill -0 "$backend_pid" 2>/dev/null; do
    if curl -fsS -o /dev/null "http://127.0.0.1:${PORT}/health" 2>/dev/null; then
      keep_tunnel &
      tunnel_pid=$!
      break
    fi
    sleep 1
  done
fi

set +e
wait "$backend_pid"
status=$?
set -e

echo "Backend exited (status $status)." >&2
exit "$status"
