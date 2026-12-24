#!/bin/sh
# Starts the server in a container, the way scriptonait's llm-server does it.
# A server reachable from the internet must not start without its token.
# CLOUDFLARE_TUNNEL=quick also opens an https address through a Cloudflare
# quick tunnel and prints it as "Server address: https://...". A tunnel that
# fails does not stop the server; restart the instance to ask again.
echo "Build: ${BUILD_NUMBER:-dev}"
if [ -z "$API_TOKEN" ]; then
  echo 'API_TOKEN is not set' >&2
  exit 1
fi
PORT="${PORT:-8080}"
export PORT
mkdir -p "${DATA_DIR:-/app/data}"
if [ "$CLOUDFLARE_TUNNEL" = "quick" ]; then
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
