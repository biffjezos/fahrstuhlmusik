# Neural Full-Song Model Implementation Plan

## Goal

Extend Fahrstuhlmusik beyond its working Spectral Analysis baseline with a genuinely executable neural music model that can be initialized, imported in a supported format, trained on the server GPU, saved, reloaded, and used to generate complete musical tracks.

The target is convincing, coherent long-form music. "Studio quality" is an evaluation goal, not a guarantee implied by architecture size or parameter count. Existing Spectral Analysis artifacts and workflows must remain usable throughout.

## Existing implementation constraints

**Important current limitation:** Spectral Analysis is the only registered executable runtime. Full-Song is reserved but unavailable. The initializer creates a small spectral-statistics artifact, not a neural network. The current CUDA kernels do not implement neural-network backpropagation, optimizer updates, neural inference, or codec decoding. Arbitrary PyTorch/ONNX checkpoints are not supported. User-supplied pretrained models can only be used after their architecture and artifact format have an explicit supported loader/runtime.

## Design constraints and decisions

1. Keep Spectral Analysis backward-compatible and independently usable.
2. Keep a distinct music-planning interface in the architecture (tempo, meter, harmony, motifs, instrumentation, energy, sections and duration). The first planner may be deterministic/application-level or integrated into the generator; add a separately learned planner only when listening tests show it improves coherence or controllability.
3. Choose an audio token/codec representation and model architecture based on measured dataset, GPU, VRAM, context-length and quality constraints. Do not lock in a parameter count before benchmarks.
4. No bundled pretrained foundation model is currently selected or available. The first neural implementation must support random initialization and training from scratch. A later compatible user-supplied pretrained checkpoint may be supported only after its architecture, dependencies, tensor format and loader are implemented and tested.
5. Keep artifact manifests human-readable and tensor weights in a safe, versioned binary format. Validate all uploads server-side; never trust client parameter counts or tensor metadata.
6. Treat training, checkpointing, validation, model import, and generation as separate operations with progress, cancellation/error reporting where applicable, and durable recovery.
7. Dataset rights and provenance are required. Do not train on recordings unless the project has documented permission or a suitable license.
8. Do not advertise Full-Song as trainable or generative until the complete path is implemented and tested.

## Implementation plan

### Step 1 — Select the neural representation, architecture, and data contract

**Progress (2026-12-15):** A versioned dataset-manifest contract exists in `backend/src/dataset_manifest.rs`, with unit tests for required fields, hash shape, duplicate IDs, cross-split duplicate content, and required splits. The authenticated `POST /datasets/validate` endpoint now validates submitted manifests and returns corpus/split summaries. The request contract is documented in `docs/DATASET_MANIFEST.md`. These checks validate declarations only: the server does not yet ingest audio, recompute hashes, decode/tokenize files, or verify license claims. The manifest is not wired into preprocessing or training.



**Additional progress (2026-12-15):** Added authenticated raw-audio upload at `POST /datasets/:dataset_id/items/:item_id/audio`. It streams request chunks to disk while computing SHA-256, rejects empty uploads and digest mismatches, caps each item at 512 MiB, stores verified bytes by content hash, and writes a per-item receipt under `DATA_DIR/datasets/records`. Unit tests cover safe IDs, digest validation, successful storage and mismatch rejection. See `docs/DATASET_MANIFEST.md`. This is a byte-ingestion slice only: it does not yet cross-check uploads against a submitted manifest, decode/resample audio, or resume interrupted uploads.

**Still open:** The neural audio representation, codec/tokenizer, model architecture, conditioning schema, and target-hardware benchmark have not been selected. Do not treat this step as complete.

- Evaluate practical audio representations for long-form music generation, including compatible neural audio codecs/tokenizers and their decoding requirements. Select one supported representation for the first implementation rather than building several at once.
- Define the first integrated neural generator: sequence modeling over the selected representation, metadata conditioning (for example genre, mood, tempo, key, instrumentation and duration), context strategy, positional/temporal handling, and long-form continuation.
- Specify the architecture configuration schema and derive parameter counts from the actual architecture. Benchmark small configurations before choosing a larger target.
- Define supported dtypes/precision modes, inference and training memory estimates, maximum context/sequence lengths, batch constraints, and minimum hardware requirements.
- Define the dataset manifest and preprocessing contract: audio decoding, resampling/channel policy, codec tokenization, sequence packing, metadata normalization, rights/provenance, duplicate detection, and train/validation/test splits by recording and preferably artist.
- Establish an evaluation protocol for musical coherence, diversity, conditioning adherence, artifacts, and complete-song structure. Include human listening evaluation; automated metrics alone are insufficient.
- Record architecture and representation decisions, licenses/dependencies, reproducible preprocessing versions, and benchmark results in project documentation.

**Acceptance criteria:** A documented first neural model and representation are selected; a small end-to-end data preparation prototype produces validated training examples; resource estimates are backed by measurements on target hardware; dataset rights and split rules are explicit.

**Next engineering increment:** Benchmark candidate codec/tokenizers and generator architectures on the same small, rights-cleared evaluation set before selecting the foundation model. Canonical preprocessing v1 now provides an immutable mono 22.05 kHz derivative while preserving source objects and digests.





**Ingestion reliability follow-up (2026-12-15):** Verified uploads now atomically persist their per-item JSON receipts under `DATA_DIR/datasets/records/<dataset-id>/<item-id>.json` after the content-addressed object is published. Receipt persistence is covered by the WAV ingestion test. A failed receipt write may leave an unreferenced content-addressed object, but retrying the same upload is safe and deduplicated.
**Further progress (2026-12-15):** `POST /datasets/validate` now persists the validated manifest. Audio uploads must refer to a declared dataset/item and the supplied digest must match the manifest; the server independently hashes the streamed bytes. The ingestion path validates WAV sample rate, channels and duration (100 ms tolerance), then decodes the complete supported PCM/float sample payload before publishing. Truncated/corrupt sample data and non-finite float samples are rejected; a regression test covers the latter. General codec decoding, resampling/channel normalization, and resumable uploads remain open.

### Step 2 — Implement neural artifacts and model initialization/import

- Extend the artifact contract for neural models with architecture ID/version/configuration, parameter count, tensor dtype, weight format/version, tokenizer/codec identity and version, conditioning schema, preprocessing version, initialization seed/scheme, provenance, and training state.
- Store large tensor weights in a safe binary checkpoint format rather than JSON. Define integrity checks, size limits, path safety, atomic writes, and compatibility/migration behavior.
- Implement architecture-derived parameter counting and realistic storage/training/inference memory estimates. Backend validation must recompute critical values.
- Add Full-Song initialization to the Initialize Model page only after the backend can create and validate that architecture. Support documented seeded random initialization; do not offer all-zero initialization as a neural default.
- Support upload/import only for the registered architecture and exact supported tensor/codec contract. Reject arbitrary or incompatible PyTorch/ONNX/model files with actionable errors; do not silently convert or accept them.
- Make initialization and upload safe for large models: stream or chunk files, show progress, handle cancellation/failure, and avoid constructing large tensors in browser memory.
- Preserve the existing Spectral Analysis artifact format and import/export behavior.

**Acceptance criteria:** A neural model can be initialized reproducibly, downloaded, uploaded, validated and reloaded with identical architecture/configuration/tensors. Invalid, corrupted, oversized, incompatible and unsupported artifacts are rejected without damaging existing library entries.

### Step 3 — Implement the neural GPU training runtime

- Add a dedicated Full-Song runtime implementation behind the existing runtime/registry abstraction. It must own architecture construction, tensor loading, training-input validation, training, checkpoint serialization, and training-state reporting.
- Implement real forward and backward passes and optimizer updates on the GPU. Use a maintained deep-learning backend/framework where practical rather than expanding the current spectral CUDA kernels into a bespoke general-purpose neural framework.
- Support mixed precision only where the hardware/backend supports it, gradient accumulation, memory-aware batching, gradient clipping, optimizer/scheduler configuration, deterministic seed handling where feasible, and validation intervals.
- Implement training session lifecycle: queued/running/validating/checkpointing/completed/failed/cancelled states, progress counters, loss/validation metrics, structured errors, cancellation, and recovery after process interruption.
- Save periodic durable checkpoints atomically and allow resume from the latest valid checkpoint. Preserve the imported/initialized starting artifact and save training outputs as new revisions.
- Add resource preflight checks for VRAM, disk space, sequence length and batch size. Fail early with actionable guidance rather than crashing the service or silently shrinking the model.
- Ensure long jobs do not block API responsiveness. Use a job/worker model with bounded queues and explicit GPU ownership/concurrency policy.
- Keep Spectral Analysis training routed to its existing runtime and test that it remains unaffected.

**Acceptance criteria:** On supported CUDA hardware, a small neural configuration completes a real optimizer step, reduces training loss on a controlled fixture, validates, checkpoints, resumes, and reloads. Job progress/cancellation/failure states work, and Spectral Analysis regression tests pass.

### Step 4 — Build the production data ingestion and preprocessing pipeline

- Accept supported audio sources and decode them with explicit format, duration, sample-rate, channel and corruption validation.
- Implement the selected codec/tokenizer pipeline with version-pinned dependencies and reproducible settings.
- Support streaming/chunked uploads and preprocessing so large recordings/corpora do not require one enormous browser allocation or HTTP request.
- Store source metadata, rights/provenance, preprocessing version, token counts, and per-item processing status.
- Implement dataset manifests, resumable preprocessing, bounded queues/backpressure, caching, and safe cleanup of temporary data.
- Enforce leakage-resistant train/validation/test splits and provide dataset summaries before training.
- Provide actionable diagnostics for unsupported audio, missing metadata, invalid licenses/rights declarations, tokenization failures and resource limits.

**Acceptance criteria:** A user can prepare a documented corpus through the application; preprocessing is reproducible and resumable; training receives correctly shaped token sequences and metadata; dataset splits and provenance are inspectable.

### Step 5 — Implement neural inference, decoding, and long-form generation

- Implement inference for the registered neural architecture using the same model/codec versions as training.
- Implement conditioning input validation and mapping for genre, mood, tempo, key, instrumentation, duration and supported prompt fields.
- Implement robust long-form generation using a tested context/continuation strategy. Handle boundaries, overlap/continuity, sampling controls, deterministic seeds, and graceful stop conditions.
- Decode generated tokens through the selected neural codec into playable audio; validate sample rate, channels, duration, clipping and file integrity.
- Support generation progress, cancellation, structured errors, and resource preflight. Avoid holding unnecessary full-song intermediate tensors in GPU memory.
- Save generated audio and generation metadata (model ID/revision, seed, conditioning, settings, codec version) as downloadable outputs.
- Add safeguards against incompatible model/codec combinations and ensure generation uses the explicitly selected trained model rather than an implicit active model.

**Acceptance criteria:** A trained neural artifact can be loaded after service restart and generate a complete playable track. Repeated seeded runs are reproducible to the documented extent. Long-form continuation does not exhibit unacceptable discontinuities in the evaluation set.

### Step 6 — Integrate the complete model lifecycle into the UI

- Extend the initializer with Full-Song only when Steps 1–2 are executable. Expose supported architecture settings, derived parameter count, disk size and VRAM estimates, initialization mode, and warnings.
- Extend model library cards/details with architecture, revision, parameter count, dtype, codec/tokenizer, training state, provenance and compatibility status.
- Add upload/preflight progress and clear errors for unsupported formats or insufficient resources.
- Under Training material, let users select an exact neural model revision, prepare a dataset, configure supported training options, and start/resume/cancel jobs.
- Show live job state, progress, training/validation metrics, checkpoint time, resource use when available, and failure/recovery actions.
- Add neural generation controls tied to a specific trained model, with supported conditioning, duration and sampling settings; show progress and generated audio playback/download.
- Keep Spectral Analysis controls separate and unchanged where possible. Clearly distinguish model type, model artifact/revision, training session, and generated output.
- Ensure keyboard accessibility, responsive layouts, useful empty states, and clear explanations of resource-intensive actions.

**Acceptance criteria:** A user can complete initialize/import → upload → dataset preparation → train/resume → select trained revision → generate → play/download without using undocumented API calls. Unsupported states are clearly communicated.

### Step 7 — Validate, benchmark, and release

- Add unit and integration tests for architecture configuration, parameter counting, artifact integrity, tensor shape/dtype validation, codec compatibility, preprocessing, training sessions, checkpoints, resume, inference and generation.
- Add regression tests for existing Spectral Analysis artifacts, training and generation.
- Run Rust/backend tests, frontend checks, dependency/security checks, and build/container checks.
- Run CUDA tests on documented supported hardware; record GPU model, VRAM, driver/runtime, precision, throughput, peak memory and failure behavior.
- Benchmark training throughput and inference latency across representative sequence lengths and batch sizes. Use measurements to set supported defaults and hardware warnings.
- Run end-to-end initialize/import → preprocess → train → checkpoint → restart/reload → generate → decode tests.
- Evaluate complete generated tracks with blinded listening sessions and documented criteria for musical coherence, transitions, endings, artifacts, diversity and conditioning adherence.
- Open a release PR only when all required acceptance criteria are met. If hardware or quality evaluation remains incomplete, keep the work explicitly marked as draft/experimental and state what remains unverified.

**Acceptance criteria:** CI passes; supported-hardware end-to-end tests pass; resource requirements are documented from measurements; generated full-length examples pass technical checks and documented listening evaluation; no unsupported quality claims are made.

## Compute and quality policy

- Do not impose an arbitrary small parameter ceiling merely to shorten training. Select capacity based on the architecture, data, context length, target quality, VRAM and measured throughput.
- A 5 TFLOPS peak rating alone cannot determine feasibility. Record the exact GPU, VRAM, memory bandwidth, supported precision, driver/runtime and sustained model-specific throughput before committing to a training schedule.
- Use mixed precision, accumulation, checkpointing, activation recomputation, efficient attention and sequence chunking where appropriate, but do not silently change architecture capacity or context length to make a run fit.
- A 500-hour corpus is useful for experimentation but does not guarantee that a large model trained from scratch will produce convincing music. Dataset diversity, rights, metadata quality and effective token count matter.
- Parameter count and loss are not substitutes for complete-track listening evaluation. "Studio quality" remains a target, never a guaranteed property.

## Scope clarification: user-supplied pretrained models

There is no bundled pretrained foundation model in the current application. The first neural runtime is planned to support random initialization and training from scratch. Users may bring their own pretrained model only after Fahrstuhlmusik implements and documents a compatible architecture loader, tensor format, codec/tokenizer dependencies and validation contract. Until then, arbitrary external checkpoints are not executable.

## Current status

Step 1 is **in progress**. The first metadata manifest contract and its unit tests are committed on the working branch, but no neural codec, model architecture, tokenizer, or end-to-end audio prototype has been selected or benchmarked.

- [x] Add an initial versioned, rights-aware dataset manifest schema and validation tests.
- [x] Expose authenticated metadata validation and document the manifest request/response contract.
- [x] Add bounded streaming audio upload with SHA-256 verification, content-addressed storage and durable item receipts.
- [x] Persist validated manifests and bind each upload to its declared item digest and WAV metadata.
- [ ] Select and prototype the neural audio representation, architecture and data contract.
- [ ] Implement binary neural artifacts, initialization and supported import.
- [ ] Implement real neural GPU training runtime and resumable jobs.
- [x] Add full manifest-to-receipt corpus status reporting with receipt and streamed object SHA-256 integrity checks.
- [ ] Add broader audio decoding, resampling/channel normalization and resumable preprocessing.
- [ ] Implement neural inference, codec decoding and long-form generation.
- [ ] Integrate the complete neural lifecycle into the UI.
- [ ] Complete supported-hardware, end-to-end and listening validation.


**Dataset observability follow-up (2026-12-15):** Added authenticated
`GET /datasets/:dataset_id/status`. It enumerates manifest items, checks
durable receipts against declared item IDs and SHA-256 digests, and streams
each referenced content-addressed object through SHA-256 verification. It
reports missing, unreadable, malformed, mismatched, or corrupt records without
loading complete recordings into memory. It is an ingestion inventory, not an
audio-quality or rights audit.

**Resumable upload follow-up (2026-12-15):** Added authenticated upload protocol v1 with manifest-bound session creation, sequential 4 MiB chunks, byte-offset conflict detection, durable staging/offset metadata, resume lookup, process-restart lock recovery, and a finalization step that reuses the existing full digest/WAV validation and atomic object/receipt publication. A regression test covers interrupted/resumed chunk transfer, stale offsets, and finalization. Session expiry/garbage collection remains open; general codec decoding and canonical resampling/downmixing are still outstanding.


**Canonical preprocessing follow-up (2026-12-15):** Added authenticated
`POST /datasets/:dataset_id/items/:item_id/preprocess`. It verifies the
manifest-bound source object's SHA-256, then creates a separately stored,
content-addressed mono 22.05 kHz signed-16-bit WAV derivative. Version
`mono-22050-sinc32-v1` specifies arithmetic-mean channel downmix and a
32-tap Hann-windowed sinc resampler with anti-alias cutoff adjustment. The
implementation streams through a bounded sample window and leaves source
objects and source receipts immutable. A deterministic stereo-to-mono,
44.1-to-22.05 kHz regression test covers output metadata, frame count and
repeatability. This does not select a neural codec/tokenizer or complete
metadata/token preparation; those remain open.
