FROM rust:1-bookworm AS builder
WORKDIR /src
COPY Cargo.* ./
COPY src ./src
RUN cargo generate-lockfile
RUN cargo build --release --locked --features cuda \
    && file target/release/trip-hop-backend

# --- Runtime stage: plain CUDA 13 runtime, no extra packages.
FROM nvidia/cuda:13.0.0-runtime-ubuntu22.04
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates libvulkan1 cuda-nvrtc-13-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN curl -fsSL -o /usr/local/bin/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x /usr/local/bin/cloudflared && cloudflared --version
COPY --from=builder /src/target/release/trip-hop-backend /app/trip-hop-backend
COPY --chmod=755 docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
ENV PORT=0.0.0.0:8080 \
    DATA_DIR=/app/data
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
