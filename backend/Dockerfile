
# syntax=docker/dockerfile:1

# --- Builder stage ---
FROM --platform=linux/amd64 rust:1-bookworm AS builder

WORKDIR /src

COPY Cargo.* ./
COPY src ./src

RUN cargo generate-lockfile \
    && cargo build --release --locked --features cuda \
    && file target/release/trip-hop-backend

# --- Runtime stage ---
FROM --platform=linux/amd64 nvidia/cuda:13.0.0-runtime-ubuntu22.04

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        bash \
        curl \
        ca-certificates \
        libvulkan1 \
    && rm -rf /var/lib/apt/lists/*

# Install cloudflared for AMD64
RUN curl -fsSL \
        -o /usr/local/bin/cloudflared \
        "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64" \
    && chmod +x /usr/local/bin/cloudflared \
    && cloudflared --version

WORKDIR /app

# Copy backend
COPY --from=builder \
    /src/target/release/trip-hop-backend \
    /app/trip-hop-backend

# Copy and normalize entrypoint
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

RUN sed -i 's/\r$//' /usr/local/bin/docker-entrypoint.sh \
    && chmod 755 /usr/local/bin/docker-entrypoint.sh

ENV PORT=8080 \
    DATA_DIR=/app/data

EXPOSE 8080

# Explicitly invoke Bash instead of relying on the shebang
ENTRYPOINT ["/bin/bash", "/usr/local/bin/docker-entrypoint.sh"]
