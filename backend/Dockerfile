FROM nvidia/cuda:13.0.0-devel-ubuntu22.04 AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl build-essential pkg-config libssl-dev ca-certificates file \
    && rm -rf /var/lib/apt/lists/*

RUN curl https://sh.rustup.rs -sSf | sh -s -- -y

ENV PATH="/root/.cargo/bin:${PATH}"

WORKDIR /src

# Copy manifests first (includes Cargo.lock when present) for better layer caching
COPY Cargo.* ./

COPY src ./src

RUN cargo build --release --features cuda \
    && file target/release/trip-hop-backend

# --- cloudflared (kept as the last builder steps so cargo cache stays warm) ---
ARG TARGETARCH

RUN echo "Building for architecture: ${TARGETARCH}" && \
    case "$TARGETARCH" in \
      amd64|arm64) ;; \
      *) echo "Unsupported architecture: $TARGETARCH"; exit 1 ;; \
    esac && \
    curl -fsSL \
      "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-${TARGETARCH}" \
      -o /usr/local/bin/cloudflared && \
    chmod +x /usr/local/bin/cloudflared && \
    file /usr/local/bin/cloudflared && \
    /usr/local/bin/cloudflared --version

# --- Runtime stage: runtime CUDA libs are enough to run the compiled binary ---
FROM nvidia/cuda:13.0.0-runtime-ubuntu22.04

# curl is REQUIRED: the entrypoint's backend readiness probe uses it
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /src/target/release/trip-hop-backend /app/trip-hop-backend
COPY --from=builder /usr/local/bin/cloudflared /usr/local/bin/cloudflared
COPY --chmod=755 docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

RUN mkdir -p /app/data && /usr/local/bin/cloudflared --version

ENV PORT=8080
ENV DATA_DIR=/app/data

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]