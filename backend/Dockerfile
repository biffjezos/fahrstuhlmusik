# syntax=docker/dockerfile:1

# --- Builder stage ---
FROM --platform=linux/amd64 rust:1-bookworm AS builder

WORKDIR /src

COPY Cargo.* ./
COPY src ./src
# Worker scripts are resolved relative to CARGO_MANIFEST_DIR at runtime.
COPY python ./python

RUN cargo generate-lockfile \
    && cargo build --release --locked --features cuda \
    && file target/release/trip-hop-backend

# --- Runtime stage ---
FROM --platform=linux/amd64 nvidia/cuda:12.9.2-devel-ubuntu22.04

ARG PYTORCH_INDEX_URL=https://download.pytorch.org/whl/cu128

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        bash \
        curl \
        ca-certificates \
        libvulkan1 \
        libgomp1 \
        python3 \
        python3-venv \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /src/python /src/python

# Install a self-contained Python environment for the transitional EnCodec
# and Full-Song workers. Override PYTORCH_INDEX_URL for a different supported
# CPU/CUDA wheel channel when building a deployment image.
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip \
    && /opt/venv/bin/pip install --no-cache-dir torch torchaudio --index-url "${PYTORCH_INDEX_URL}" \
    && /opt/venv/bin/pip install --no-cache-dir -r /src/python/requirements-codec.txt \
    && /opt/venv/bin/python -c "import numpy, safetensors, torch, torchaudio, encodec" \
    && /opt/venv/bin/python -m py_compile /src/python/encodec_worker.py /src/python/neural_training_worker.py

ENV PATH="/opt/venv/bin:${PATH}"

# Install cloudflared for AMD64
RUN curl -fsSL \
        -o /usr/local/bin/cloudflared \
        "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64" \
    && chmod +x /usr/local/bin/cloudflared \
    && cloudflared --version

WORKDIR /app

# Copy backend binary and the Python workers at the exact paths used by
# env!("CARGO_MANIFEST_DIR") in the compiled backend.
COPY --from=builder \
    /src/target/release/trip-hop-backend \
    /app/trip-hop-backend
# Normalize the entrypoint line endings and permissions.
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

RUN sed -i 's/\r$//' /usr/local/bin/docker-entrypoint.sh \
    && chmod 755 /usr/local/bin/docker-entrypoint.sh

ENV PORT=8080 \
    DATA_DIR=/app/data \
    CODEC_PYTHON=python3

EXPOSE 8080

ENTRYPOINT ["/bin/bash", "/usr/local/bin/docker-entrypoint.sh"]
