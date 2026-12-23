# syntax=docker/dockerfile:1

# --- Builder stage ---
# The CUDA image is built for x86-64 hosts only.
ARG PLATFORM=linux/amd64
FROM --platform=$PLATFORM rust:1-bookworm AS builder

WORKDIR /src

COPY Cargo.* ./
COPY src ./src
# Worker scripts are resolved relative to CARGO_MANIFEST_DIR at runtime.
COPY python ./python

RUN cargo generate-lockfile \
    && cargo build --release --locked --features cuda \
    && file target/release/trip-hop-backend

# --- Runtime stage ---
FROM --platform=$PLATFORM nvidia/cuda:12.9.2-devel-ubuntu22.04

# CUDA 12.6 wheels are the newest that still run on Pascal GPUs (GTX 10-series,
# Titan Xp); the 12.8 and 12.9 builds dropped them. torchaudio must match, and
# 2.8 is also the last release whose load/save need no extra decoder package.
ARG PYTORCH_INDEX_URL=https://download.pytorch.org/whl/cu126
ARG PYTORCH_VERSION=2.8.0

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        bash curl ca-certificates libvulkan1 libgomp1 python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /src/python /src/python

# Install the pinned worker environment inside the GPU runtime image.
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip \
    && /opt/venv/bin/pip install --no-cache-dir "torch==${PYTORCH_VERSION}" "torchaudio==${PYTORCH_VERSION}" --index-url "${PYTORCH_INDEX_URL}" \
    && /opt/venv/bin/pip install --no-cache-dir -r /src/python/requirements-codec.txt \
    && /opt/venv/bin/python -c "import numpy, safetensors, soundfile, torch, torchaudio, encodec; assert 'soundfile' in torchaudio.list_audio_backends()" \
    && /opt/venv/bin/python -m py_compile /src/python/encodec_worker.py /src/python/neural_training_worker.py \
    && /opt/venv/bin/python -c "import torch; assert torch.version.cuda == '12.6', torch.version.cuda"

ENV PATH="/opt/venv/bin:${PATH}" \
    PORT=8080 \
    DATA_DIR=/app/data \
    CODEC_PYTHON=/opt/venv/bin/python

RUN curl -fsSL -o /usr/local/bin/cloudflared \
        "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64" \
    && chmod +x /usr/local/bin/cloudflared \
    && cloudflared --version

WORKDIR /app

COPY --from=builder /src/target/release/trip-hop-backend /app/trip-hop-backend
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

# The EnCodec decoder weights that hmmly-ml accepts, pinned by digest.
ADD --checksum=sha256:47a15ffbaf7bb76176d0833e10590de0a8988a7848748608cefc36a1c88adfdc --chmod=644 \
    https://huggingface.co/facebook/encodec_48khz/resolve/main/model.safetensors /app/encodec_48khz.safetensors

RUN sed -i 's/\r$//' /usr/local/bin/docker-entrypoint.sh \
    && chmod 755 /usr/local/bin/docker-entrypoint.sh

EXPOSE 8080
ENTRYPOINT ["/bin/bash", "/usr/local/bin/docker-entrypoint.sh"]
