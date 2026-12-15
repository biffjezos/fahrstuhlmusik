# Quickguide: training a model

## Important: which training path is available?

The current browser Training page can run the experimental **Spectral Analysis** trainer. It does not yet provide the complete Full-Song neural training workflow. The Full-Song dataset, codec-token, example-preparation, model-initialization, and training endpoints exist in the backend, but the current UI does not drive that workflow.

This guide separates what can be done in the current UI from what still needs to be connected. Do not treat a successful Spectral Analysis run as a trained Full-Song music model.

## Before you start

1. Deploy the backend container on a Vast.ai instance with an NVIDIA CUDA GPU and the NVIDIA runtime enabled.
2. Expose TCP port 8080 and mount persistent storage at `/app/data`.
3. Configure the environment from `vast/template.env`. Set a unique `API_TOKEN` and the exact frontend origin in `ALLOWED_ORIGIN`. Keep `CODEC_DEVICE=cuda`; this application deployment is GPU-only.
4. Start the instance. If `CLOUDFLARE_TUNNEL=quick`, copy the HTTPS address printed as `FAHRSTUHL ADDRESS`.
5. Open the frontend, enter that backend URL and the application token, save the connection, and use **Check backend**.

Do not enter a Vast.ai account API key in the browser. The browser needs the application's `API_TOKEN`.

## Current UI: experimental Spectral Analysis training

1. Open the Training page and select multiple supported audio files.
2. Set the analysis parameters on the Settings page. The current backend requires 22,050 Hz, a power-of-two FFT size, and a hop size equal to one quarter of the FFT size.
3. Choose **Spectral Analysis** as the model type. You can continue training a compatible model already in the model library or use the default active model.
4. Select **Preprocess files locally**. The browser decodes audio and runs the WASM spectral feature transform locally.
5. When preprocessing succeeds, choose **Upload and train**. The UI sends spectral-frame batches to `POST /train`; the backend performs its registered Spectral Analysis update on CUDA and persists the active model.
6. Confirm the returned model version and learned-frame count. Use the model library to save a named snapshot or export the model artifact.

The current UI's file picker accepts MP3, M4A, M4V, and MP4, but actual MP4/M4V audio-track decoding depends on browser media-decoder support and has not been validated across browsers.

## Full-Song neural training: backend pipeline (not yet wired into the current UI)

The backend's intended Full-Song preparation sequence is:

1. Create a dataset manifest with unique item IDs, source SHA-256 digests, duration, sample rate, channel count, train/validation/test split, provenance, rights basis, and optional conditioning metadata.
2. Validate and persist it with `POST /datasets/validate`.
3. Upload each declared source using the one-shot or resumable upload endpoints. The server verifies the content digest.
4. Check `GET /datasets/:dataset_id/status` until every item is ingested.
5. Prepare EnCodec tokens with `POST /datasets/:dataset_id/codec-tokens/prepare`.
6. Prepare model-ready frame examples with `POST /datasets/:dataset_id/codec-training-examples/prepare`.
7. Initialize a Full-Song model with `POST /models/full-song/initialize`.
8. Start training with `POST /models/full-song/train`, then poll `GET /models/full-song/training-jobs/:job_id`. The backend exposes cancellation on the same job route.

The manifest is a backend contract, not something users should have to author by hand. The planned UI must build it from the selected-file queue, compute hashes, expose editable metadata/rights fields, assign splits, and upload the files automatically. That workflow is not implemented in the current Training page yet.

## What the UI does not currently cover

The current UI does not call the dataset manifest, upload, status, preprocessing, codec-tokenization, codec-training-example, split-assignment, filename-metadata, or Full-Song training routes. It also does not yet show a persistent multi-file queue with per-file conversion state or an editable generated manifest. These are required before the UI can be considered ready for the Full-Song training workflow.

## Operational checks

- Confirm CUDA is available inside the container before using GPU credits.
- Keep `/app/data` on persistent storage; model files, dataset objects, upload sessions, and training jobs are stored there.
- Start with a small, rights-cleared dataset. Include independent train, validation, and test groups; do not split the same artist across sets.
- Watch GPU memory and job status during training. Keep the instance running until the job has completed and the final artifact/checkpoint is saved.
- This guide describes API and UI behavior present in the repository; it is not evidence that a Vast.ai deployment or a full training run has passed an end-to-end smoke test.
