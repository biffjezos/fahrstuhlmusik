#!/usr/bin/env bash
# The container's start: start the backend, optionally open an https address with a Cloudflare quick tunnel,
# and keep both alive; whichever ends first ends the container with its code.
#   TUNNEL_MODE=quick   starts `cloudflared tunnel --url http://127.0.0.1:<port>` and prints the https
#                       address ("FAHRSTUHLMUSIK ADDRESS: https://....trycloudflare.com").
#                       If cloudflared cannot make a tunnel within 90 s, or stops later, the container
#                       stops with that message: no plain-http start instead.
#   TUNNEL_MODE unset   no tunnel (the host's own https, or a plain port for a test from the same network).
set -u
PORT="${PORT:-8080}"

echo "========================================"
echo "FAHRSTUHLMUSIK DIAGNOSTICS"
echo "========================================"
echo "Entrypoint: RUNNING"
echo "Architecture: $(uname -m)"
echo "Cloudflared: $(command -v cloudflared || echo MISSING)"
echo "Backend: $(test -x /app/trip-hop-backend && echo OK || echo MISSING)"
echo "PORT: ${PORT}"
cloudflared --version || true

# Backend: start it, but its not-yet-listening state is information, not a fatal error.
# The tunnel comes up regardless; until the backend answers, requests just get a 502.
/app/trip-hop-backend &
srv=$!
sleep 1
kill -0 "$srv" 2>/dev/null || {
    echo "START FAILED: the backend exited immediately:" >&2
    wait "$srv" || true
    exit 1
}

tun=""
case "${TUNNEL_MODE:-}" in
  "") ;;
  quick)
    log=/tmp/cloudflared.log
    cloudflared tunnel \
        --no-autoupdate \
        --loglevel info \
        --protocol http2 \
        --url "http://127.0.0.1:${PORT}" >"$log" 2>&1 &
    tun=$!
    url=""
    for _ in $(seq 1 90); do
      url=$(grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' "$log" | head -1)
      [ -n "$url" ] && break
      kill -0 "$tun" 2>/dev/null || { echo "START FAILED: cloudflared stopped:" >&2; tail -20 "$log" >&2; exit 1; }
      sleep 1
    done
    [ -n "$url" ] || { echo "START FAILED: no tunnel address after 90 s:" >&2; tail -20 "$log" >&2; kill "$tun" 2>/dev/null; exit 1; }
    echo "FAHRSTUHLMUSIK ADDRESS: $url   (open this in the browser; the backend is proxied on port ${PORT})"
    ;;
  *) echo "START FAILED: TUNNEL_MODE must be empty or 'quick', not '${TUNNEL_MODE}'" >&2; exit 1 ;;
esac

# whichever of the two ends first ends the container, with its code
wait -n ${tun:+"$tun"} "$srv"
code=$?
if [ -n "$tun" ] && ! kill -0 "$tun" 2>/dev/null; then
  echo "STOPPED: the tunnel ended (code $code)" >&2
  tail -20 "$log" 2>/dev/null >&2
elif ! kill -0 "$srv" 2>/dev/null; then
  echo "STOPPED: the server ended (code $code)" >&2
else
  echo "STOPPED (code $code)" >&2
fi
kill "$srv" ${tun:+"$tun"} 2>/dev/null
exit $((code == 0 ? 1 : code))