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
    # The exit status would be lost in the pipe, so it follows as the last line.
    { env -u API_TOKEN cloudflared tunnel --no-autoupdate --url "http://127.0.0.1:$PORT" 2>&1; echo "exit-status $?"; } \
      | while IFS= read -r line; do
          # api.trycloudflare.com is where the address is asked for, not the address.
          address="$(echo "$line" | grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' | grep -v '//api\.' | head -n 1)"
          if [ -n "$address" ]; then
            if [ "$address" != "$shown" ]; then
              shown="$address"
              echo "Server address: $address"
            fi
            continue
          fi
          case "$line" in
            "exit-status "*) echo "The Cloudflare tunnel stopped: cloudflared ended with status ${line#exit-status }" >&2 ;;
            # Everything but its routine messages: the warnings and why it failed.
            *' INF '*) ;;
            *) echo "cloudflared: $line" >&2 ;;
          esac
        done
  ) &
fi
exec /app/fahrstuhlmusik-backend
