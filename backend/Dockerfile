# The compute server for a rented GPU machine (vast.ai or any host with the NVIDIA container runtime).
# Build from the repository root:  docker build -f Dockerfile -t trip-hop-backend .
# (FSD's workflow builds and publishes the image; if you publish yours the same way, no one has to run docker by hand)

FROM rust:1-bookworm AS builder

WORKDIR /src
# rust:1-bookworm is built on buildpack-deps: it already has build-essential,
# pkg-config, libssl-dev, ca-certificates and curl — no apt-get layer needed here.
COPY Cargo.* ./
COPY src ./src

# --locked keeps the build reproducible, like FSD's image.
RUN cargo build --release --locked --features cuda \
    && file target/release/trip-hop-backend

# --- cloudflared (Cloudflare's own release, latest at build time, NOT pinned):
# only started when TUNNEL_MODE=quick. The TARGETARCH case makes the build fail
# loudly on an unexpected arch instead of shipping a binary that dies with
# "Exec format error" on the rented host.
ARG TARGETARCH

RUN case "$TARGETARCH" in \
      amd64|arm64) ;; \
      *) echo "Unsupported architecture: $TARGETARCH"; exit 1 ;; \
    esac && \
    curl -fsSL \
      "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-${TARGETARCH}" \
      -o /usr/local/bin/cloudflared && \
    chmod +x /usr/local/bin/cloudflared && \
    file /usr/local/bin/cloudflared && \
    /usr/local/bin/cloudflared --version

# --- Runtime stage: plain CUDA 13 runtime, no extra packages.
FROM nvidia/cuda:13.0.0-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /src/target/release/trip-hop-backend /app/trip-hop-backend
COPY --from=builder /usr/local/bin/cloudflared /usr/local/bin/cloudflared
COPY --chmod=755 docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

# Baked-in configuration, the way FSD bakes FSD_ADDR: the image defines the
# contract, the host only sets secrets (token/origin) and TUNNEL_MODE=quick.
# The backend must READ this variable and bind 0.0.0.0:<port> — if the Rust
# config expects a different name, rename it here once and it stays correct
# for every host.
ENV PORT=8080 \
    DATA_DIR=/app/data

EXPOSE 8080

# TUNNEL_MODE=quick (set in the instance template, not here) starts the Cloudflare
# quick tunnel and prints the trycloudflare.com address; unset means no tunnel.
ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
