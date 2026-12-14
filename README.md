# Trip-Hop Lab — minimal music-learning MVP

A static GitHub Pages UI, Rust/WASM spectral preprocessor, and Rust HTTP backend intended for a Vast.ai GPU instance.

## What this MVP actually implements

- Browser decoding through Web Audio API (browser codec support determines which MP3/MP4/M4A/MP4V files decode).
- Rust/WASM STFT preprocessing of mono PCM.
- Upload of spectrogram frames and file-derived metadata.
- Persistent, versioned spectral-transition baseline model.
- Continuous spectral-frame generation, inverse STFT and WAV response.
- Vast.ai deployment scaffold and a portable untrained model snapshot.

**Model scope:** this is a deliberately small spectral-transition baseline, not a neural foundation model or a commercial-quality music generator. It learns a frame-transition table from uploaded spectra. It is useful for validating the end-to-end workflow; richer neural training and GPU-accelerated tensor kernels are a subsequent engineering milestone.

**CUDA status:** the backend includes an optional `cudarc` CUDA driver feature and device initialization/probe. The baseline transition-table update itself is CPU-side. It does not claim GPU-accelerated training. The Vast.ai template provisions a CUDA-capable container so the CUDA path can be verified and expanded without changing the API.

## Run locally

Requirements: Rust stable, `wasm-pack`, a modern browser.

1. Build the WASM package:
   ```sh
   cd frontend/wasm/audio-preprocessor
   wasm-pack build --target web --out-dir ../../pkg
   ```
2. Start the backend:
   ```sh
   cd backend
   cargo run
   ```
3. Serve `frontend/` from a local static web server. Open `index.html`.
4. Enter the backend URL (for local testing `http://localhost:8080`) and an optional bearer token.

The backend accepts `API_TOKEN` as an environment variable. Leave it unset for local development.

## GitHub Pages

Push this repository to GitHub. Enable GitHub Pages using GitHub Actions. The workflow publishes `frontend/`. Build the WASM package before committing/publishing; the workflow expects `frontend/pkg/` to exist. The workflow also has a WASM build step.

Set the backend URL in the UI after deploying the backend. GitHub Pages is static hosting; it does not host the GPU backend.

## Vast.ai

Use `backend/Dockerfile` as the container build context (`backend/`). The image exposes port 8080 and starts the Rust service. Configure:
- `PORT=8080`
- `API_TOKEN=<long random secret>`
- persistent storage mounted at `/app/data`
- CUDA-capable instance and NVIDIA runtime

The `vast/template.env` file is a deployment checklist, not an API token or a ready-made Vast.ai account template. In Vast.ai, create a template using the built image, expose TCP port 8080, set the environment variables, and attach persistent storage.

## API

- `GET /health`
- `POST /train` JSON `{ "frames": [[...]], "metadata": {...} }`
- `GET /model`
- `POST /generate` JSON `{ "seconds": 12, "temperature": 0.8 }` returns WAV audio.

For production deployment, put the API behind HTTPS, configure CORS to the exact Pages origin, use a strong token, add upload limits/rate limits, and do not expose a Vast.ai management API token to the browser. The browser token here is an application-level backend token, not a Vast.ai account API token. Prefer a server-side deployment secret for Vast.ai control-plane credentials.
