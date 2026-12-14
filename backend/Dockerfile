
FROM nvidia/cuda:13.0.0-devel-ubuntu22.04 AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl build-essential pkg-config libssl-dev ca-certificates file \
    && rm -rf /var/lib/apt/lists/*

RUN curl https://sh.rustup.rs -sSf | sh -s -- -y

ENV PATH="/root/.cargo/bin:${PATH}"

WORKDIR /src

COPY Cargo.toml .
COPY src ./src

RUN cargo build --release --features cuda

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

FROM nvidia/cuda:13.0.0-devel-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /src/target/release/trip-hop-backend /app/trip-hop-backend
COPY --from=builder /usr/local/bin/cloudflared /usr/local/bin/cloudflared
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

RUN chmod +x /usr/local/bin/docker-entrypoint.sh \
    && mkdir -p /app/data \
    && /usr/local/bin/cloudflared --version

ENV PORT=8080
ENV DATA_DIR=/app/data

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]