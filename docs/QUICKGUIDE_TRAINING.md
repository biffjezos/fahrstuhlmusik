# Training quickguide

This guide covers **training a model only**. Music generation is not part of this workflow.

## 1. Deploy the GPU backend on Vast.ai

1. Build and publish the backend image from the repository's backend Dockerfile. Use the tag `build-<short commit ID>` of the successful "Build and publish" run; the app and `/health` show the same ID.
2. Create a Vast.ai template using that image.
3. Attach persistent storage and mount it at `/app/data`. This is where datasets, model artifacts, tokenized audio, jobs and checkpoints are stored.
4. Select an NVIDIA GPU. The server offers CUDA and, where the host passes its driver into the container, Vulkan; `ENABLE_CPU=1` also offers the CPU (slow). Choose what trains and generates under **Settings**.
5. Copy the variables from `vast/template.env` into the Vast template:
   - `PORT=8080`
   - `DATA_DIR=/app/data`
   - `API_TOKEN`: a random secret of at least 32 characters (for example from `openssl rand -hex 32`). The server does not start without it.
   - `ALLOWED_ORIGINS`: the exact GitHub Pages origin, without a path or trailing slash.
   - `CLOUDFLARE_TUNNEL=quick` for the temporary Cloudflare URL (the image default). The server then listens on `127.0.0.1` only, so a mapped port does not reach it. Behind something that terminates TLS, set `CLOUDFLARE_TUNNEL=` (empty) and `BIND_ADDRESS=0.0.0.0` instead.
6. Start the instance and copy the `https://…trycloudflare.com` address printed in its log.

Do not use your Vast.ai account API key as `API_TOKEN`.

## 2. Connect the app

1. Open the deployed Fahrstuhlmusik frontend and go to **Settings**.
2. Enter the Cloudflare backend URL and the same `API_TOKEN` configured on Vast.
3. There is no save button: the app saves a field when you leave it and tests the connection. If the test fails, the message says why; check the URL, token, `ALLOWED_ORIGINS` and that the instance is running.

## 3. Choose recordings

1. On **Train**, select multiple MP3, M4A, WAV, FLAC, OGG, MP4 or M4V files.
2. The browser reads them at once. For MP4/M4V only the audio track is used; the video is not uploaded. If a file cannot be decoded the app says so; remove it, or use a browser that supports its format.
3. Under **Libraries → Models**, name a new model and set its size: layers, hidden size, attention heads, feed-forward size, context and training chunk in codec frames (150 per second, fixed by EnCodec), and memory tokens. The fields start at the smaller example below. Press **New model**, then enter its name on **Train**. The server refuses a model that does not fit its GPU; the memory figures are estimates. For comparison, 4 layers, hidden size 256, 4 heads, feed-forward 1024, context 900, chunk 300 and 32 memory tokens is about 30 MB; 12, 768, 12, 3072, 4500, 300 and 256 is about 500 MB.
4. Set epochs, learning rate and **save a checkpoint every N steps**.
5. Confirm that you have permission to use every recording for model training.

Under **Advanced** you can edit the dataset manifest (provenance, rights, artist IDs, splits) and delete the dataset. Under **Libraries → Models** every model, of any type, can be exported, copied and deleted, and a `.safetensors` model file can be imported. Filenames in the form `Artist - Track.ext` are read for the artist. The dataset needs at least three independent artist or audio groups.

## 4. Train

1. Press **Train**. The app uploads the recordings, creates the model if it does not exist and starts the job. New files are tokenized first; files tokenized earlier are reused.
2. Epochs, learning rate and the checkpoint interval apply to the running job as soon as you leave the field. The model size cannot change.
3. **Download every Nth checkpoint** saves checkpoints to your computer while the page stays open. **Download latest checkpoint** does it once.
4. **Resume training** appears after a job was stopped, failed or interrupted.
5. When the job is **completed**, press **Download trained model**.

To add tracks later, choose them on **Train** and press **Train** again.

## 6. Publish a model

```sh
cargo run --release --manifest-path backend/Cargo.toml -- add-model ~/Downloads/model.safetensors
```

Run it from the repository root; it needs no GPU. Commit and push the `models` folder to `main`. The app lists it under **Model Library → Published models**. Published files in a public repository can be downloaded by anyone.

## What this workflow does—and does not do

- It trains the Transformer model from the dataset you selected.
- Audio/video decoding happens in the browser; EnCodec tokenization and model training happen on the GPU backend.
- The manifest is generated automatically and remains editable in the app.
- This guide does not cover music generation.
- Transformer training runs in Rust on the GPU (`hmmly-ml`) and has not been run on a real card yet. A successful build does not prove a Vast.ai training run. Before a long experiment, run **Settings → Check GPUs** and a small training run that reaches a completed state and writes a checkpoint.


The Transformer model's chunk setting is used when the server prepares training examples. The last part of a recording is kept even when it is shorter than the configured chunk. The size estimate shows chunk duration, context duration, total sequence positions and estimated training/generation memory. The EnCodec frame rate is fixed at 150 frames per second; it cannot be changed independently of the codec.
