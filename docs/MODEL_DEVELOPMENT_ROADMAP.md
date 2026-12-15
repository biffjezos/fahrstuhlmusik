# Neural Full-Song Model Implementation Roadmap

## Goal

Extend Fahrstuhlmusik beyond its working Spectral Analysis baseline with an executable neural music model that can be initialized, imported in a supported format, trained on the server GPU, saved, reloaded, and used to generate complete musical tracks.

Convincing, coherent long-form music is the quality target. “Studio quality” is an evaluation goal, not a guarantee implied by architecture size or parameter count. Existing Spectral Analysis artifacts and workflows must remain usable throughout.

## Current implementation constraints

- Spectral Analysis is the only registered executable runtime. Full-Song is reserved but unavailable.
- The current initializer creates a spectral-statistics artifact, not a neural network.
- Existing CUDA kernels do not implement neural-network backpropagation, optimizer updates, neural inference, or codec decoding.
- Arbitrary PyTorch/ONNX checkpoints are not supported. External pretrained models require an explicitly supported architecture, tensor format, codec dependencies, loader, and validation path.
- No bundled pretrained foundation model has been selected.
- Dataset rights and provenance are required for eventual release use. Rights clearance, reliable artist identity, and human corpus/benchmark review are explicitly on hold for the current engineering phase; this does not establish that any corpus is cleared for production use.

## Design constraints

1. Preserve Spectral Analysis compatibility and independent usability.
2. Keep a music-planning interface in the architecture (tempo, meter, harmony, motifs, instrumentation, energy, sections, and duration). Start with deterministic/application-level planning or integrate planning into the generator; add a separately learned planner only if listening tests justify it.
3. Select the audio representation, codec/tokenizer, and model architecture using measured dataset, GPU, VRAM, context-length, and quality constraints. Do not choose a parameter count before benchmarking.
4. The first neural implementation must support random initialization and training from scratch. Pretrained import is a later capability, limited to explicitly supported formats.
5. Keep artifact manifests human-readable and tensor weights in a safe, versioned binary format. Validate all uploads server-side.
6. Treat training, checkpointing, validation, import, and generation as separate operations with progress, cancellation/error reporting where applicable, and durable recovery.
7. Do not advertise Full-Song as trainable or generative until its complete path is implemented and tested.

## Implementation plan

### Step 1 — Select the neural representation, architecture, and data contract

**Status: in progress.** The dataset manifest and initial source-audio handling are implemented, but the neural representation, codec/tokenizer, generator architecture, conditioning schema, and target-hardware benchmark are not selected. No end-to-end tokenized training-example prototype exists yet.

Remaining work:

- Evaluate practical audio representations for long-form music generation, including compatible neural codecs/tokenizers and decoding requirements. A reproducible scalar-quantizer baseline endpoint now records bitrate, reconstruction error, and CPU throughput against canonical audio; a learned codec and decoder still need to be benchmarked on target GPU before selecting the production representation.
- Define the first integrated neural generator: sequence modeling over the selected representation, metadata conditioning (e.g. genre, mood, tempo, key, instrumentation, duration), context strategy, positional/temporal handling, and long-form continuation.
- Specify the architecture configuration schema and derive parameter counts from the architecture. Benchmark small configurations before choosing a larger target.
- Define supported dtypes/precision modes, inference and training memory estimates, maximum context/sequence lengths, batch constraints, and minimum hardware requirements.
- Complete the data contract: audio decoding, canonical sample format, codec tokenization, sequence packing, metadata normalization, rights/provenance, duplicate detection, and train/validation/test split construction. Manifest validation now rejects cross-split duplicate audio and, when `metadata.artist_id` is supplied, cross-split artist leakage. Regression tests cover case/whitespace normalization, multiple recordings by one artist in a single split, and missing IDs; split assignment now has a deterministic, group-aware balancing helper that requires at least three independent groups and populates all three splits. Reliable artist identity, rights clearance, and human corpus/benchmark review are on hold by project decision. Filename-derived artist/title metadata is now supported for descriptive training metadata; parsed artist names are not treated as stable artist IDs.
- Establish evaluation for coherence, diversity, conditioning adherence, artifacts, and complete-song structure. Include human listening evaluation; automated metrics alone are insufficient.
- Record architecture and representation decisions, licenses/dependencies, preprocessing versions, and benchmark results.
- [x] Parse common artist-title filenames into artist_name plus track_name or album_name, with optional version/variation and year metadata; persist through an authenticated manifest endpoint.
- [ ] Add broader metadata enrichment and catalog lookup only if useful; automatic album-to-track splitting is deferred.
- [x] Parse common artist-title filenames into artist_name plus track_name or album_name, with optional version/variation and year metadata; persist through an authenticated manifest endpoint.
- [ ] Add broader metadata enrichment and catalog lookup only if useful; automatic album-to-track splitting is deferred.

Acceptance criteria: a documented first neural model and representation are selected; a small end-to-end data-preparation prototype produces validated training examples; resource estimates are measured on target hardware; rights and split rules are explicit.

### Step 2 — Implement neural artifacts and model initialization/import

- Extend the artifact contract with architecture ID/version/configuration, parameter count, tensor dtype, weight format/version, tokenizer/codec identity and version, conditioning schema, preprocessing version, initialization seed/scheme, provenance, and training state.
- Store tensor weights in a safe binary checkpoint format. Define integrity checks, size limits, path safety, atomic writes, and compatibility/migration behavior.
- Implement architecture-derived parameter counting and realistic storage/training/inference memory estimates. Backend validation must recompute critical values.
- Add Full-Song initialization to the Initialize Model page only after the backend can create and validate that architecture. Support documented seeded random initialization; do not use all-zero initialization as the neural default.
- Support upload/import only for the registered architecture and exact supported tensor/codec contract. Reject arbitrary or incompatible PyTorch/ONNX/model files with actionable errors.
- Make large-model initialization and upload stream/chunk safely, show progress, handle cancellation/failure, and avoid constructing large tensors in browser memory.
- Preserve the existing Spectral Analysis artifact format and import/export behavior.

Acceptance criteria: a neural model can be initialized reproducibly, downloaded, uploaded, validated, and reloaded with identical architecture/configuration/tensors. Invalid, corrupted, oversized, incompatible, and unsupported artifacts are rejected without damaging existing library entries.

### Step 3 — Implement the neural GPU training runtime

- Add a dedicated Full-Song runtime behind the existing runtime/registry abstraction. It owns architecture construction, tensor loading, training-input validation, training, checkpoint serialization, and training-state reporting.
- Implement real forward/backward passes and optimizer updates on the GPU. Prefer a maintained deep-learning backend/framework over extending spectral CUDA kernels into a bespoke general-purpose neural framework.
- Support hardware-appropriate mixed precision, gradient accumulation, memory-aware batching, gradient clipping, optimizer/scheduler configuration, reproducible seed handling where feasible, and validation intervals.
- Implement job states (queued, running, validating, checkpointing, completed, failed, cancelled), progress counters, loss/validation metrics, structured errors, cancellation, and recovery after interruption.
- Save periodic durable checkpoints atomically and resume from the latest valid checkpoint. Preserve the starting artifact and save training outputs as new revisions.
- Add VRAM, disk, sequence-length, and batch-size preflight checks with actionable failures.
- Keep long jobs off API request threads; use bounded queues and explicit GPU ownership/concurrency policy.
- Keep Spectral Analysis training routed to its existing runtime and test it remains unaffected.

Acceptance criteria: on supported CUDA hardware, a small neural configuration completes a real optimizer step, reduces loss on a controlled fixture, validates, checkpoints, resumes, and reloads. Job progress/cancellation/failure states work, and Spectral Analysis regression tests pass.

### Step 4 — Complete the production data ingestion and preprocessing pipeline

**Status: partially implemented.** The application now has a manifest-bound WAV ingestion path, resumable uploads, corpus integrity reporting, and a versioned canonical WAV derivative. These are useful source-ingestion foundations, not a codec/tokenization or training-ready dataset pipeline.

Remaining work:

- Add broader supported audio decoding beyond the current WAV formats, with explicit format, duration, sample-rate, channel, and corruption validation.
- Select and implement the neural codec/tokenizer pipeline with version-pinned dependencies and reproducible settings.
- Support streaming/chunked preprocessing so large recordings/corpora do not require one enormous browser allocation or HTTP request.
- Store and expose source metadata, rights/provenance, preprocessing version, token counts, and per-item processing status.
- Implement resumable preprocessing, bounded queues/backpressure, caching, and safe cleanup/expiry of temporary data and abandoned upload sessions.
- Enforce leakage-resistant train/validation/test splits and provide dataset summaries before training.
- Provide actionable diagnostics for unsupported audio, missing metadata, invalid rights declarations, tokenization failures, and resource limits.

Acceptance criteria: a user can prepare a documented corpus through the application; preprocessing is reproducible and resumable; training receives correctly shaped token sequences and metadata; dataset splits and provenance are inspectable.

### Step 5 — Implement neural inference, decoding, and long-form generation

- Implement inference for the registered neural architecture using the same model/codec versions as training.
- Validate and map conditioning inputs for genre, mood, tempo, key, instrumentation, duration, and supported prompts.
- Implement long-form generation with a tested context/continuation strategy, boundary handling, overlap/continuity, sampling controls, deterministic seeds, and graceful stop conditions.
- Decode generated tokens through the selected neural codec into playable audio; validate sample rate, channels, duration, clipping, and file integrity.
- Support generation progress, cancellation, structured errors, and resource preflight. Avoid holding unnecessary full-song intermediate tensors in GPU memory.
- Save generated audio and metadata (model ID/revision, seed, conditioning, settings, codec version) as downloadable outputs.
- Prevent incompatible model/codec combinations and ensure generation uses the explicitly selected trained model.

Acceptance criteria: a trained neural artifact reloads after service restart and generates a complete playable track. Seeded runs are reproducible to the documented extent, and long-form continuation meets the listening-evaluation criteria.

### Step 6 — Integrate the complete model lifecycle into the UI

- Extend the initializer with Full-Song only when Steps 1–2 are executable. Expose supported architecture settings, derived parameter count, disk/VRAM estimates, initialization mode, and warnings.
- Extend model library cards/details with architecture, revision, parameter count, dtype, codec/tokenizer, training state, provenance, and compatibility status.
- Add upload/preflight progress and clear errors for unsupported formats or insufficient resources.
- Let users select an exact neural model revision, prepare a dataset, configure supported training options, and start/resume/cancel jobs.
- Show job state, progress, training/validation metrics, checkpoint time, resource use when available, and failure/recovery actions.
- Add generation controls tied to a specific trained model, with supported conditioning, duration, and sampling settings; show progress and generated-audio playback/download.
- Keep Spectral Analysis controls separate and unchanged where possible. Clearly distinguish model type, artifact/revision, training session, and generated output.
- Ensure keyboard accessibility, responsive layouts, useful empty states, and clear explanations of resource-intensive actions.

Acceptance criteria: a user can complete initialize/import → upload → dataset preparation → train/resume → select trained revision → generate → play/download without undocumented API calls. Unsupported states are clearly communicated.

### Step 7 — Validate, benchmark, and release

- Add unit/integration tests for architecture configuration, parameter counting, artifact integrity, tensor shape/dtype validation, codec compatibility, preprocessing, training sessions, checkpoints, resume, inference, and generation.
- Add regression tests for existing Spectral Analysis artifacts, training, and generation.
- Run Rust/backend tests, frontend checks, dependency/security checks, and build/container checks.
- Run CUDA tests on documented supported hardware; record GPU model, VRAM, driver/runtime, precision, throughput, peak memory, and failure behavior.
- Benchmark training throughput and inference latency across representative sequence lengths and batch sizes. Use measurements to set supported defaults and hardware warnings.
- Run end-to-end initialize/import → preprocess → train → checkpoint → restart/reload → generate → decode tests.
- Evaluate complete generated tracks with blinded listening sessions and documented criteria for coherence, transitions, endings, artifacts, diversity, and conditioning adherence.
- Open a release PR only when required acceptance criteria are met. If hardware or quality evaluation remains incomplete, keep the work explicitly experimental and state what remains unverified.

Acceptance criteria: CI passes; supported-hardware end-to-end tests pass; resource requirements are documented from measurements; generated full-length examples pass technical checks and listening evaluation; no unsupported quality claims are made.

## Implemented foundation (working branch)

The following items are implemented and covered by the repository's tests/documentation:

- [x] Versioned dataset manifest schema and validation tests (required fields, hash shape, duplicate IDs, cross-split duplicate content, required splits, and optional artist-level split isolation).
- [x] Authenticated `POST /datasets/validate` endpoint; validated manifests are persisted.
- [x] Manifest-bound, bounded streaming WAV upload with SHA-256 verification, content-addressed source storage, and durable per-item receipts.
- [x] WAV metadata validation against the manifest (sample rate, channels, duration tolerance) and full supported PCM/float payload decoding; malformed/truncated samples and non-finite float samples are rejected.
- [x] Authenticated dataset status reporting that reconciles manifest entries, receipts, declared digests, and streamed source-object SHA-256 integrity.
- [x] Resumable upload protocol v1: manifest-bound sessions, sequential 4 MiB chunks, byte-offset conflict detection, durable staging/offset metadata, resume lookup, process-restart lock recovery, and finalization through the verified ingest path.
- [x] Canonical preprocessing v1 endpoint. It verifies the source digest and creates a separate content-addressed mono 22.05 kHz signed-16-bit WAV derivative using arithmetic-mean downmix and a 32-tap Hann-windowed sinc resampler. Processing uses a bounded sample window; source objects and receipts remain immutable. A deterministic stereo 44.1-to-22.05 kHz regression test covers metadata, frame count, and repeatability.

Known limits of this foundation:

- Canonical preprocessing v1 accepts the currently supported WAV input formats; it is not general-purpose codec decoding.
- No neural codec/tokenizer has been selected or implemented. Versioned codec-neutral sequence examples now reference verified canonical audio using fixed sample-frame windows and normalized conditioning metadata; they are not codec tokens, embeddings, or model-ready training tensors. An authenticated baseline evaluation compares uniform PCM8 and μ-law8 scalar quantizers for bitrate, distortion, and CPU throughput; these are reference baselines, not production codecs.
- Resumable upload sessions do not yet have expiry/garbage collection for abandoned sessions.
- Manifest rights/provenance fields are declarations; this pipeline does not independently verify legal permission or license claims.
- Artist-level split isolation only works when submitters provide stable, correct `metadata.artist_id` values; it does not identify artists, generate splits, or prevent leakage through aliases/collaborations.

## Authoritative status checklist

This checklist is the concise status summary. Detailed requirements and acceptance criteria remain in the implementation steps above.

- [x] Initial dataset manifest contract and authenticated validation.
- [x] Manifest persistence and manifest-bound source upload with digest verification.
- [x] WAV payload validation, durable receipts, and corpus integrity/status reporting.
- [x] Manifest-level leakage guard: identical audio cannot cross splits; optional `metadata.artist_id` values are normalized and constrained to one split.
- [x] Deterministic group-aware split construction via `assign_splits`, integrated into authenticated `POST /datasets/:dataset_id/splits/assign`: seeded SHA-256 ordering, artist grouping, audio-digest fallback, ratio validation, minimum three independent groups, guaranteed representation in all three splits, post-assignment manifest validation, atomic persistence, and regression tests.
- [x] Filename-derived descriptive metadata parsing for artist, track/album title, optional version/variation and year; authenticated manifest update endpoint.
- [x] Resumable source upload protocol v1.
- [x] Deterministic canonical WAV preprocessing v1 with immutable source preservation.
- [x] Versioned codec-neutral sequence-example preparation endpoint: canonical audio references, 10-second sample-frame windows, train/validation/test labels, normalized genre/mood/key/instrumentation/tempo conditioning, digest/version provenance, atomic JSONL index, and integration tests. This is a data contract/prototype, not codec tokenization.
- [x] Add an authenticated, reproducible PCM8/μ-law8 scalar-quantizer baseline evaluation over verified canonical audio, reporting bitrate, reconstruction error, and CPU throughput; keep results explicitly non-selective for production.
- [ ] Select and benchmark the neural codec/tokenizer and generator architecture on a rights-cleared evaluation set.
- [ ] Select a codec/tokenizer, then convert the versioned audio-window examples into validated token sequences and model-ready packed training examples; corpus review remains on hold.
- [ ] Implement versioned binary neural artifacts, initialization, and supported import.
- [ ] Implement the real neural GPU training runtime, job lifecycle, checkpointing, and resume.
- [ ] Complete general codec decoding, broader preprocessing orchestration, codec tokenization, model-ready sequence packing, and abandoned-session cleanup.
- [ ] Implement neural inference, codec decoding, and long-form generation.
- [ ] Integrate the complete neural lifecycle into the UI.
- [ ] Complete supported-hardware, end-to-end, and human listening validation.

### Explicitly on hold (current phase)

- [ ] Rights clearance and provenance review — on hold by user decision; not verified by the application.
- [ ] Reliable artist identity resolution — on hold; filename-derived artist_name is descriptive only and does not populate artist_id.
- [ ] Human corpus/split review and benchmarking — on hold; automated assignments and metrics remain unreviewed.

These are deferred project gates, not completed tasks or evidence that the corpus is suitable for production training.

## Next engineering milestone

The first metadata/sequence-example contract and data-preparation prototype are implemented. The authenticated `POST /datasets/:dataset_id/examples/prepare` endpoint verifies and canonicalizes each ingested item, creates contiguous 10-second sample-frame windows, normalizes supported conditioning metadata, and atomically persists a versioned JSONL index. These are codec-neutral window descriptors, not tokenized model inputs. Next: evaluate and select a codec/tokenizer, then implement tokenization and sequence packing against this stable contract. Codec benchmarking, rights clearance, stable artist identity, and human corpus review remain dependent on a suitable evaluation corpus and target GPU or are explicitly on hold by project decision.

## Compute and quality policy

- Do not impose an arbitrary small parameter ceiling merely to shorten training. Select capacity based on architecture, data, context length, target quality, VRAM, and measured throughput.
- Peak TFLOPS alone cannot determine feasibility. Record the exact GPU, VRAM, memory bandwidth, supported precision, driver/runtime, and sustained model-specific throughput before committing to a training schedule.
- Use mixed precision, accumulation, checkpointing, activation recomputation, efficient attention, and sequence chunking where appropriate, but do not silently change architecture capacity or context length to make a run fit.
- A 500-hour corpus is useful for experimentation but does not guarantee convincing music from a large model trained from scratch. Dataset diversity, rights, metadata quality, and effective token count matter.
- Parameter count and loss are not substitutes for complete-track listening evaluation. “Studio quality” remains a target, never a guaranteed property.

## Scope clarification: user-supplied pretrained models

There is no bundled pretrained foundation model in the current application. The first neural runtime is planned to support random initialization and training from scratch. Users may bring a pretrained model only after Fahrstuhlmusik implements and documents a compatible architecture loader, tensor format, codec/tokenizer dependencies, and validation contract. Until then, arbitrary external checkpoints are not executable.
