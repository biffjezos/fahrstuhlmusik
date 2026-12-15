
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
  "")
    ;;
  quick)
    log=/tmp/cloudflared.log
    cloudflared tunnel --no-autoupdate \
      --url "http://127.0.0.1:${PORT}" >"$log" 2>&1 &
    tunnel_pid=$!
    url=""

    for _ in $(seq 1 90); do
      url=$(grep -Eo \
        'https://[a-z0-9-]+\.trycloudflare\.com' \
        "$log" | head -1 || true)

      [[ -n "$url" ]] && break

      if ! kill -0 "$tunnel_pid" 2>/dev/null; then
        echo "START FAILED: cloudflared stopped:" >&2
        tail -20 "$log" >&2
        exit 1
      fi

      sleep 1
    done

    if [[ -z "$url" ]]; then
      echo "START FAILED: no tunnel address after 90 s:" >&2
      tail -20 "$log" >&2
      exit 1
    fi

    echo "FAHRSTUHL ADDRESS: $url"
    ;;
  *)
    echo "START FAILED: CLOUDFLARE TUNNEL must be empty or 'quick'" >&2
    exit 1
    ;;
esac

echo "Starting Fahrstuhlmusik backend on port $PORT..."
/app/trip-hop-backend &
backend_pid=$!

pids=("$backend_pid")
[[ -n "$tunnel_pid" ]] && pids+=("$tunnel_pid")

set +e
wait -n "${pids[@]}"
status=$?
set -e

echo "Backend or Cloudflare Tunnel exited (status $status)." >&2
exit "$status"
