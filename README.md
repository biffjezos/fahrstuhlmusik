
# Trip-Hop Lab

A browser-based music-learning experiment with a Rust/WASM audio preprocessor and a mandatory CUDA GPU backend.

## Architecture

The processing pipeline has two execution environments.

### Client-side preprocessing

The browser performs:

- Audio decoding through Web Audio API.
- Channel mixing.
- Resampling to 22.05 kHz.
- STFT calculation using Rust/WASM.
- Logarithmic spectral feature extraction.

This is the only part of the pipeline that intentionally uses the client CPU.

Source: `frontend/wasm/audio-preprocessor/`

### CUDA backend

All model computation and audio synthesis run on an NVIDIA GPU.

The backend uses Rust and `cudarc` with NVRTC-compiled CUDA kernels.

GPU operations include:

- Training the mean spectral representation.
- Calculating adjacent-frame transitions.
- Generating spectral coefficients.
- Inverse spectral reconstruction.
- Overlap-add audio synthesis.

The CPU is used only for HTTP handling, input validation, model persistence, memory orchestration, and final WAV serialization.

There is no CPU DSP fallback.

The backend refuses to start if CUDA initialization or NVRTC kernel compilation fails.

## Requirements

- Rust stable.
- wasm-pack.
- NVIDIA GPU.
- Compatible NVIDIA driver.
- CUDA 13.0 development libraries and NVRTC.
- NVIDIA Container Toolkit when running in Docker.

## Build the WASM preprocessor

```bash
cd frontend/wasm/audio-preprocessor

wasm-pack build \
  --target web \
  --out-dir ../../pkg
```

## Run locally

The backend requires an NVIDIA GPU and a working CUDA installation.

```bash
cd backend

cargo run --release --features cuda
```

Serve `frontend/` through a local static web server and open `index.html`.

Configure the backend URL and optional application token.

## Docker deployment

Build the image:

```bash
docker build -t trip-hop-backend ./backend
```

Run with GPU access:

```bash
docker run --rm \
  --gpus all \
  -p 8080:8080 \
  -e PORT=8080 \
  -e DATA_DIR=/app/data \
  -e API_TOKEN=YOUR_SECRET_TOKEN \
  -v trip-hop-data:/app/data \
  trip-hop-backend
```

CUDA is mandatory. A container without a working NVIDIA GPU and driver will fail during backend initialization.

## API

- `GET /health`
- `POST /train`
- `GET /model`
- `POST /model`
- `POST /generate`

Training accepts preprocessed spectral frames.

Generation returns WAV audio.

## Important limitations

This is a spectral-transition baseline, not a neural foundation model.

Its GPU kernels accelerate the existing learning and generation approach. They do not turn the baseline into a high-quality commercial music-generation model.

The generated audio uses approximate random-phase spectral reconstruction.

For production deployment:

- Configure HTTPS.
- Restrict CORS to the actual frontend origin.
- Use a strong application token.
- Apply request limits and rate limits.
- Persist model checkpoints.
- Monitor GPU memory and utilization.
- Never expose Vast.ai management credentials to the browser.
