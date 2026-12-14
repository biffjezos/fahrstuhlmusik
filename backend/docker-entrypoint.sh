
#!/usr/bin/env bash
set -Eeuo pipefail

: "${PORT:=8080}"
: "${DATA_DIR:=/app/data}"

mkdir -p "$DATA_DIR"

backend_pid=""
tunnel_pid=""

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

echo "=== FAHRSTUHLMUSIK STARTUP ==="
echo "PORT=$PORT"
echo "DATA_DIR=$DATA_DIR"
echo "CLOUDFLARE_TUNNEL=${CLOUDFLARE_TUNNEL:-disabled}"

if ! command -v cloudflared >/dev/null 2>&1 && [[ "${CLOUDFLARE_TUNNEL:-}" == "quick" ]]; then
  echo "ERROR: cloudflared executable not found"
  exit 1
fi

echo "Starting backend..."
/app/trip-hop-backend &
backend_pid=$!

echo "Waiting for backend on port $PORT..."

ready=0
for _ in $(seq 1 30); do
  if ! kill -0 "$backend_pid" 2>/dev/null; then
    echo "ERROR: Backend exited during startup"
    exit 1
  fi

  if (echo > "/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; then
    ready=1
    break
  fi

  sleep 1
done

if [[ "$ready" != "1" ]]; then
  echo "ERROR: Backend did not open port $PORT"
  exit 1
fi

echo "Backend is listening."

case "${CLOUDFLARE_TUNNEL:-}" in
  "")
    echo "Cloudflare tunnel disabled."
    ;;
  quick)
    log=/tmp/cloudflared.log
    : > "$log"

    echo "Starting Cloudflare Quick Tunnel..."

    cloudflared tunnel \
      --no-autoupdate \
      --loglevel info \
      --url "http://127.0.0.1:${PORT}" \
      >"$log" 2>&1 &

    tunnel_pid=$!
    url=""

    for _ in $(seq 1 90); do
      if ! kill -0 "$tunnel_pid" 2>/dev/null; then
        echo "ERROR: cloudflared exited:"
        cat "$log"
        exit 1
      fi

      url=$(grep -Eo -m1 \
        'https://[a-zA-Z0-9-]+\.trycloudflare\.com' \
        "$log" || true)

      if [[ -n "$url" ]]; then
        echo ""
        echo "======================================"
        echo "FAHRSTUHL ADDRESS: $url"
        echo "======================================"
        break
      fi

      sleep 1
    done

    if [[ -z "$url" ]]; then
      echo "ERROR: No Cloudflare URL received."
      echo "Cloudflared output:"
      cat "$log"
      exit 1
    fi
    ;;
  *)
    echo "ERROR: CLOUDFLARE_TUNNEL must be empty or 'quick'"
    exit 1
    ;;
esac

echo "Startup complete."

pids=("$backend_pid")
[[ -n "$tunnel_pid" ]] && pids+=("$tunnel_pid")

set +e
wait -n "${pids[@]}"
status=$?
set -e

echo "ERROR: Backend or Cloudflare Tunnel exited ($status)"
exit "$status"
