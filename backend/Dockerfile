# The compute/image server for a rented GPU machine (vast.ai or any host with the NVIDIA container runtime).
# Build from the repository root:  docker build -f Dockerfile -t trip-hop-backend .
# (FSD's workflow builds and publishes the image; if you publish yours the same way, no one has to run docker by hand)

FROM nvidia/cuda:13.0.0-devel-ubuntu22.04 AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl build-essential pkg-config libssl-dev ca-certificates file \
    && rm -rf /var/lib/apt/lists/*

RUN curl https://sh.rustup.rs -sSf | sh -s -- -y

ENV PATH="/root/.cargo/bin:${PATH}"

WORKDIR /src

# manifests first (Cargo.lock included) for dependency layer caching;
# --locked makes the build reproducible, like FSD
COPY Cargo.toml Cargo.lock ./
COPY src ./src

# the cuda feature needs nvcc and the toolkit headers, hence the -devel base:
# kernels are compiled at build time here, the runtime stage only runs the binary
RUN cargo build --release --locked --features cuda \
    && file target/release/trip-hop-backend

# --- cloudflared (Cloudflare's own release, latest at build time, NOT pinned):
# only started when TUNNEL_MODE=quick, to get an https address on a host that offers none.
# Kept in the builder with the TARGETARCH case, so the build fails loudly on an unexpected arch
# instead of shipping a binary that dies with "Exec format error" on the rented host.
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

# curl was dropped here: the entrypoint no longer probes the backend, so nothing uses it
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /src/target/release/trip-hop-backend /app/trip-hop-backend
COPY --from=builder /usr/local/bin/cloudflared /usr/local/bin/cloudflared
COPY --chmod=755 docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

RUN chmod +x /app/trip-hop-backend \
    && mkdir -p /app/data \
    && /usr/local/bin/cloudflared --version

# The backend must READ this variable and bind 0.0.0.0:<port> — FSD bakes FSD_ADDR into the
# image for exactly this reason. Verify the Rust config parses PORT; if it takes a different
# variable name or a config file, rename this or add an ARGS-equivalent env here.
ENV PORT=8080 \
    DATA_DIR=/app/data

EXPOSE 8080

# TUNNEL_MODE=quick (set in the instance template, not here) starts the Cloudflare quick tunnel
# and prints the trycloudflare.com address; unset means no tunnel.
ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]