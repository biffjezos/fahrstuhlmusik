# syntax=docker/dockerfile:1

# $TARGETPLATFORM makes the builder stage match the platform you're
# building FOR (not the machine you're building ON), so cargo produces
# the right architecture even when building from an arm64 Mac.
FROM --platform=$TARGETPLATFORM rust:1-bookworm AS builder
WORKDIR /src
COPY Cargo.* ./
COPY src ./src
RUN cargo generate-lockfile \
    && cargo build --release --locked --features cuda \
    && file target/release/trip-hop-backend

# --- Runtime stage: plain CUDA 13 runtime, no extra packages.
FROM --platform=$TARGETPLATFORM nvidia/cuda:13.0.0-runtime-ubuntu22.04
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates libvulkan1 \
    && rm -rf /var/lib/apt/lists/* \
    # Detect the image's real architecture at build time and fetch the
    # matching cloudflared binary. `file` catches format errors early.
    && arch="$(dpkg --print-architecture)" \
    && case "$arch" in \
         amd64) cf_arch=amd64 ;; \
         arm64) cf_arch=arm64 ;; \
         *) echo "START FAILED: unsupported architecture: $arch" >&2; exit 1 ;; \
       esac \
    && echo "Installing cloudflared for ${arch}" \
    && curl -fsSL -o /usr/local/bin/cloudflared \
         "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-${cf_arch}" \
    && chmod +x /usr/local/bin/cloudflared \
    && cloudflared --version
WORKDIR /app
COPY --from=builder /src/target/release/trip-hop-backend /app/trip-hop-backend
COPY --chmod=755 docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
ENV PORT=8080 \
    DATA_DIR=/app/data
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
