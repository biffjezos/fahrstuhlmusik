#!/bin/sh
# Starts the server in a container, the way scriptonait's llm-server does it.
# A server reachable from the internet must not start without its token.
# CLOUDFLARE_TUNNEL=quick also opens an https address through a Cloudflare
# quick tunnel and prints it as "Server address: https://...". A tunnel that
# fails does not stop the server; restart the instance to ask again.
# The server speaks plain HTTP and listens on this machine only. With the
# tunnel it stays that way. A public BIND_ADDRESS is for a platform that
# terminates TLS in front of it, without the tunnel.
echo "Build: ${BUILD_NUMBER:-dev}"
if [ -z "$API_TOKEN" ]; then
  echo 'API_TOKEN is not set' >&2
  exit 1
fi
PORT="${PORT:-8080}"
export PORT
mkdir -p "${DATA_DIR:-/app/data}"
if [ "$CLOUDFLARE_TUNNEL" = "quick" ]; then
  if [ -n "$BIND_ADDRESS" ] && [ "$BIND_ADDRESS" != "127.0.0.1" ]; then
    echo 'With CLOUDFLARE_TUNNEL=quick the server listens on 127.0.0.1 only: unset BIND_ADDRESS, or unset CLOUDFLARE_TUNNEL' >&2
    exit 1
  fi
  BIND_ADDRESS=127.0.0.1
  export BIND_ADDRESS
  # Only the tunnel reaches the server, and Cloudflare adds the client's address.
  TRUSTED_PROXY_HOPS=1
  export TRUSTED_PROXY_HOPS
  (
    env -u API_TOKEN cloudflared tunnel --no-autoupdate --url "http://127.0.0.1:$PORT" 2>&1 \
      | while IFS= read -r line; do
          case "$line" in
            *https://*trycloudflare.com*)
              address="$(echo "$line" | grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' | head -n 1)"
              if [ -n "$address" ] && [ "$address" != "$shown" ]; then
                shown="$address"
                echo "Server address: $address"
              fi ;;
          esac
        done
    echo 'The Cloudflare tunnel stopped' >&2
  ) &
fi
exec /app/fahrstuhlmusik-backend
