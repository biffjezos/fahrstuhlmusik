# Training quickguide

This guide covers **training a model only**. Music generation is not part of this workflow.

## 1. Deploy the GPU backend on Vast.ai

1. Build and publish the backend image from the repository's backend Dockerfile. Use the published image tag shown by the successful image-build workflow.
2. Create a Vast.ai template using that image.
3. Attach persistent storage and mount it at `/app/data`. This is where datasets, model artifacts, tokenized audio, jobs and checkpoints are stored.
4. Select an NVIDIA CUDA-capable GPU. The server and codec/training workers are GPU-only; a CPU-only instance is not supported.
5. Copy the variables from `vast/template.env` into the Vast template:
   - `PORT=8080`
   - `DATA_DIR=/app/data`
   - `API_TOKEN`: a random secret of at least 32 characters (for example from `openssl rand -hex 32`). The server does not start without it.
   - `ALLOWED_ORIGIN`: the exact GitHub Pages origin, without a path or trailing slash.
   - `CLOUDFLARE_TUNNEL=quick` when using the temporary Cloudflare URL.
   - `CODEC_DEVICE=cuda`
   - `CODEC_PYTHON=/opt/venv/bin/python`
6. Start the instance and copy the `https://…trycloudflare.com` address printed in its log.

Do not use your Vast.ai account API key as `API_TOKEN`.

## 2. Connect the app

1. Open the deployed Fahrstuhlmusik frontend.
2. In Connection settings, enter the Cloudflare backend URL and the same `API_TOKEN` configured on Vast.
3. Save the connection and use **Check connection**. If it fails, verify the URL, token, `ALLOWED_ORIGIN`, and that the instance is running.

## 3. Load a training dataset

1. Open **Datasets** and select multiple MP3, M4A, WAV, FLAC, OGG, MP4 or M4V files.
2. The browser decodes the selected media locally. For MP4/M4V, the audio track is extracted; the Rust/WASM preprocessor converts decoded PCM to WAV. The original video is not uploaded.
3. The app displays the loaded files and automatically creates a dataset manifest in the editable manifest area. **You do not need to create or upload a manifest file yourself.**
4. Review the dataset description, rights declaration, provenance, artist IDs, metadata and train/validation/test splits. Filenames in the form `Artist - Track.ext` are parsed automatically. If a filename does not identify its artist, edit that item's `metadata.artist_id` in the manifest; unknown files are grouped conservatively rather than assumed to be different artists. You can edit the manifest JSON directly in the app to add or correct fields.
5. Confirm that you have permission to use every recording for model training.
6. Click **Validate manifest & upload audio**. The app validates the manifest, computes SHA-256 digests for the converted WAV files, and uploads those WAV files against their manifest entries.

The Full-Song dataset validator requires all three splits and at least three independent artist/audio groups. Keep each artist in only one split. If your browser cannot decode a file's codec/container, the app will report a local conversion error; try a browser with support for that media format.

## 4. Initialize a model

1. On **Training**, pick a **model size**. The server reads its GPU and disables sizes that do not fit. The memory figures are estimates.
2. Choose a model ID and seed and click **Initialize Transformer**.

`tiny` (about 30 MB) is the quickest to train. `base` (about 500 MB) is the full model.

## 5. Train

1. Set epochs, learning rate, **save a checkpoint every N steps**.
2. Click **Start training**. New files are tokenized and the examples packed first; files tokenized earlier are reused.
3. These settings can be changed while the job runs with **Apply settings to running job**. The model size cannot.
4. **Download every Nth checkpoint** saves checkpoints to your computer while the page stays open. **Download latest checkpoint** does it once.
5. To continue a cancelled or interrupted job, enter its job ID, tick **Resume from checkpoint** and start.
6. When the job is **completed**, click **Download trained model**.

To add tracks later, load them into the same dataset, upload, and start training again.

## 6. Publish a model

```sh
cargo run --release --manifest-path backend/Cargo.toml -- add-model ~/Downloads/model.safetensors "Display name"
```

Run it from the repository root; it needs no GPU. Commit and push the `models` folder to `main`. The app lists it under **Models → Published models**. Published files in a public repository can be downloaded by anyone.

## What this workflow does—and does not do

- It trains the Full-Song model from the dataset you selected.
- Audio/video decoding and WAV conversion happen in the browser; EnCodec tokenization and model training happen on the GPU backend.
- The manifest is generated automatically and remains editable in the app.
- This guide does not cover music generation.
- The Full-Song trainer is still an experimental transitional Python worker. A successful frontend build or backend image build does not by itself prove a Vast.ai training run. Before a long experiment, perform a small GPU smoke run and verify that it reaches a completed state and writes a checkpoint.
