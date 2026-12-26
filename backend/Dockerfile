# syntax=docker/dockerfile:1

# --- Builder stage ---
# The CUDA image is built for x86-64 hosts only.
ARG PLATFORM=linux/amd64
FROM --platform=$PLATFORM rust:1.97.0-bookworm AS builder

# The build context is the repository root: the server is one member of the
# workspace, and Cargo needs every member's files.
WORKDIR /src

COPY Cargo.toml Cargo.lock ./
COPY backend ./backend
COPY crates ./crates
COPY frontend/wasm ./frontend/wasm

RUN cargo build --release --locked -p fahrstuhlmusik-backend \
    && file target/release/fahrstuhlmusik-backend

# --- Tunnel stage ---
# Cloudflare's own image of one release, pinned by digest (2026.12.2).
FROM --platform=$PLATFORM cloudflare/cloudflared:2026.12.2@sha256:1984c699f48667554b8249e4f4953bf3d217ec20a9f6974a3770fb79712087e4 AS cloudflared

# --- Runtime stage ---
FROM --platform=$PLATFORM nvidia/cuda:12.9.2-devel-ubuntu22.04

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        bash curl ca-certificates libvulkan1 libegl1 libxext6 \
    && rm -rf /var/lib/apt/lists/*

# Card numbers as nvidia-smi counts them. "graphics" brings the host's Vulkan
# driver into the container.
ENV CUDA_DEVICE_ORDER=PCI_BUS_ID \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics

ENV PORT=8080 \
    DATA_DIR=/app/data \
    CLOUDFLARE_TUNNEL=quick

COPY --from=cloudflared /usr/local/bin/cloudflared /usr/local/bin/cloudflared
RUN cloudflared --version

WORKDIR /app

COPY --from=builder /src/target/release/fahrstuhlmusik-backend /app/fahrstuhlmusik-backend
COPY backend/docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

# The EnCodec weights that hmmly-ml accepts, pinned by digest.
ADD --checksum=sha256:47a15ffbaf7bb76176d0833e10590de0a8988a7848748608cefc36a1c88adfdc --chmod=644 \
    https://huggingface.co/facebook/encodec_48khz/resolve/main/model.safetensors /app/encodec_48khz.safetensors

RUN sed -i 's/\r$//' /usr/local/bin/docker-entrypoint.sh \
    && chmod 755 /usr/local/bin/docker-entrypoint.sh

# Set by the image workflow; last, so a new number reuses every layer.
ARG BUILD_NUMBER=dev
ENV BUILD_NUMBER=$BUILD_NUMBER

# Reachable through this port only with BIND_ADDRESS=0.0.0.0, behind TLS.
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
