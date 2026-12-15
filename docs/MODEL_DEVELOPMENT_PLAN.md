# Model Development Plan

This is the milestone-oriented execution plan for the neural full-song model. The detailed implementation history and technical acceptance criteria remain in [MODEL_DEVELOPMENT_ROADMAP.md](MODEL_DEVELOPMENT_ROADMAP.md); both documents must be updated as implementation changes.

## Goal

Build a genuinely trainable neural music-generation model capable of producing coherent long-form tracks, while preserving the existing Spectral Analysis workflow. Model quality is an evaluation target, not a guarantee.

## Milestones

### Milestone 1 — Build a trainable model

These are the model-critical tasks. Complete them in order where dependencies require it.

1. **Select and integrate the audio representation and neural codec/tokenizer.** Establish a stable discrete token layout, pinned codec implementation, decoder compatibility, codebook structure, sample rate, segmentation, normalization metadata, and a deployment-selectable CPU/GPU runtime. Hardware benchmarking is not a selection gate; device choice and performance tuning belong to each deployment.
2. **Specify the generator architecture.** Define the sequence model, conditioning, context/temporal strategy, long-form continuation, configuration schema, parameter-count derivation, precision, memory behavior, and resource preflight without hard-coding one machine's GPU.
3. **Complete codec-specific tokenization and training-data packing.** Preserve source channels, persist versioned token sequences and model-ready examples with codec identity, segment boundaries, BOS/EOS policy, masks, conditioning, split isolation, and validation.
4. **Implement versioned neural artifacts and initialization/import.** Add safe tensor storage, architecture/config manifests, integrity and compatibility validation, and reproducible seeded initialization; support import only for explicitly compatible formats.
5. **Implement the real neural GPU training runtime.** Add forward/backward passes, optimizer updates, runtime device selection and resource preflight, job lifecycle/progress/cancellation, durable checkpoints, and resume/recovery.

**Milestone 1 exit criteria:** a small Full-Song neural configuration can be initialized, supplied with codec-specific training examples, execute real optimizer steps that reduce loss on a controlled fixture, checkpoint, resume, and reload on a supported deployment. The existing Spectral Analysis runtime remains unaffected.

### Milestone 2 — Make the model usable and validate it

6. **Implement neural inference and long-form generation.** Use the training-compatible codec and architecture; support conditioning, continuation, sampling controls, decoding, output validation, and durable generated audio.
7. **Complete end-to-end technical and quality validation.** Test the full lifecycle, regression and recovery paths, complete-track coherence, artifacts, diversity, and conditioning adherence. Hardware-specific profiling can be performed when deployment machines and configurations are known; it is not a development gate.

**Milestone 2 exit criteria:** a trained neural artifact can be reloaded and generate a complete playable track, with reproducible correctness and quality evaluation.

### Milestone 3 — Production operations and app integration

8. **Complete scalable preprocessing orchestration.** Add resumable/chunked processing, bounded queues/backpressure, caching, per-item processing status, and safe expiry/garbage collection for abandoned uploads and temporary data.
9. **Integrate the neural lifecycle into the UI.** Support initialization/import, dataset preparation, training/resume/cancel, revision selection, generation, playback/download, and clear resource/error states while preserving Spectral Analysis.

**Milestone 3 exit criteria:** the full workflow is operational and maintainable through the app, with observable and recoverable preprocessing and model jobs.

## Current progress

- **Milestone 1:** in progress.
- **Milestone 2:** not started.
- **Milestone 3:** not started.
- **Active engineering tasks:** 9, grouped into the three milestones above.
- **Current task:** Milestone 2, Task 6 — neural inference and long-form generation.

### Milestone 1, Task 1 progress — complete: learned codec selected and integrated

- [x] Select Meta EnCodec 48 kHz stereo as the initial learned codec, using the 6 kbps operating point: four residual codebooks, 1,024 entries per codebook, and a 150 Hz code-frame rate.
- [x] Define the versioned token container (FSCODEC1), including codec identity, segment frame counts, and per-segment normalization scales.
- [x] Add a Python encode/decode worker pinned to `encodec==0.1.1`; PyTorch/torchaudio wheels remain deployment-specific.
- [x] Add the Rust runtime adapter and authenticated `POST /datasets/:dataset_id/codec-tokens/prepare` endpoint.
- [x] Make device selection deployment-configurable through `CODEC_DEVICE=auto|cpu|cuda` and Python selection configurable through `CODEC_PYTHON`.
- [x] Instrument actual encode/decode jobs with model-load and operation time, end-to-end worker time, audio duration, real-time factor, audio-seconds per wall-second, token throughput, peak process RSS, device identity, CUDA peak allocated/reserved memory, and GPU utilization when available; aggregate per-dataset wall time and encode time.
- [x] Keep PCM8/μ-law8 as optional scalar reference baselines only; they do not gate codec selection.
- [x] Preserve source stereo for EnCodec tokenization by decoding the verified source object directly; stereo left/right channels remain distinct, mono is duplicated, and multichannel inputs above stereo are rejected for explicit conversion.

Task 1 is complete: the selected codec, versioned token layout, decoder input policy, Rust/Python runtime adapter, device selection, and live job telemetry are implemented. The separate canonical dataset-example pipeline remains mono by design; EnCodec tokenization uses the verified source directly to preserve stereo. No comparative pre-run hardware benchmark is required; runtime telemetry is collected during ordinary jobs.

### Milestone 1, Task 2 progress — architecture specified

- [x] Define the frame-aligned causal decoder-only Transformer against EnCodec 48 kHz stereo token format v1.
- [x] Specify per-codebook input embeddings/output heads, RMSNorm/RoPE causal attention, SwiGLU blocks, and next-frame training objective.
- [x] Specify 30-second rolling acoustic context, 2-second generation chunks, and 256 recurrent memory tokens with chunk-boundary memory updates.
- [x] Define metadata/section conditioning and the codec-aligned long-form generation contract.
- [x] Add a versioned Rust configuration contract with validation, parameter-count derivation, weight-size and K/V-cache estimates.
- [x] Expose the architecture report at `GET /models/full-song/architecture`.
- [x] Document the architecture, reference dimensions, estimate limitations, and what is not yet implemented.

Task 2 is complete as an architecture/configuration specification. The architecture's training-example masks and conditioning alignment are now defined in Task 3; native artifacts are implemented in Task 4; PyTorch tensor operations, memory updates, optimizer, training loop, and runtime preflight are being implemented and validated in Task 5. The reference profile is device-independent and is not a hardware recommendation.

### Milestone 1, Task 3 progress — complete: EnCodec training examples

- [x] Parse and validate the FSCODEC1 v1 container, including codec identity, format, segment scales/boundaries, codebook count/index ranges, payload length, and trailing bytes.
- [x] Pack frame-aligned four-codebook examples into 300-frame (2-second) chunks while preserving recording order and item identity.
- [x] Define explicit per-codebook BOS/EOS IDs outside the 1,024-entry codec vocabulary, next-frame labels, loss masks, and attention masks.
- [x] Carry dataset split, source/token digests, conditioning metadata, segment offsets/scales, and chunk indices into persisted JSONL examples.
- [x] Mark recurrent-memory update boundaries without fabricating latent memory targets; the architecture's learned memory update is a runtime operation.
- [x] Add an authenticated preparation endpoint at `POST /datasets/:dataset_id/codec-training-examples/prepare`.

Task 3 is complete as a validated codec-specific example format and packer. The endpoint accepts tokenization receipt references from the caller; it re-verifies source identity and token artifact SHA-256 before parsing. It writes ordered examples grouped by split. These JSONL examples are a durable training-data contract, not yet a tensor loader or train/validation batching implementation. Chunk-level memory state must be computed by the model during sequential training; it is not precomputed as labels.

### Milestone 1, Task 4 progress — complete: versioned neural artifacts

- [x] Add the non-executable FSTENSOR1 binary container with a bounded JSON manifest and little-endian float32 payload; no pickle or arbitrary code deserialization.
- [x] Bind artifacts to the Full-Song architecture ID/config, EnCodec codec/version, tensor schema, parameter count, payload length, initialization seed/scheme, and SHA-256.
- [x] Add deterministic seeded initialization with bounded parameter counts and atomic publication of the artifact.
- [x] Add streaming payload integrity/length validation and compatibility checks, plus authenticated initialization, binary import, and artifact validation endpoints.
- [x] Add regression tests for deterministic initialization, architecture compatibility, wrong model identity, and payload corruption.

Task 4 is complete for the initial native FSTENSOR1 format and float32 parameter tensor. Endpoints: `POST /models/full-song/initialize`, `POST /models/full-song/import/:model_id` (raw FSTENSOR1 bytes), and `GET /models/full-song/:model_id/artifact`. The current artifact schema stores a single flat parameter tensor; named per-layer tensor layouts, float16/bfloat16 serialization, external PyTorch/safetensors import, and UI integration remain unsupported and must not be implied.

### Milestone 1, Task 5 — complete: initial PyTorch training runtime

- [x] Add a PyTorch functional causal frame Transformer matching the architecture parameter layout: four codebook embeddings/heads, RMSNorm, RoPE, causal attention, SwiGLU blocks, and recurrent memory tokens.
- [x] Add teacher-forced four-codebook cross-entropy training over ordered 2-second chunks, carrying detached learned memory state between chunks for each recording.
- [x] Add AdamW updates, gradient clipping, train/validation split separation, per-chunk loss/progress, and finite-loss checks.
- [x] Add CUDA/CPU device selection and CUDA free-memory preflight; bound CPU worker threads and serialize Full-Song GPU jobs with a single-owner guard.
- [x] Add durable FSTENSOR1 weight checkpoints and safe NumPy optimizer-state checkpoints every 10 optimizer steps and at the final step (or cancellation); support resuming weights and optimizer moments.
- [x] Add persistent job states, progress/status lookup, cancellation requests, structured failure reporting, and immutable completed model revisions.
- [x] Add a CPU PyTorch integration test in CI that exercises loss reduction, durable checkpoints, optimizer-state resume, and cancellation.
- [x] Verify loss reduction, durable checkpoint/resume across separate worker processes, and cancellation in the CPU PyTorch CI fixture.

Follow-up before production deployment: run the same acceptance fixture on the supported CUDA target, validate target-device memory behavior, and add mixed precision, gradient accumulation, and multi-process job scheduling/admission. These are deployment-readiness enhancements, not missing code paths in the initial Task 5 implementation.

Task 5 is complete as the initial executable training runtime: the PyTorch worker implements the configured causal frame Transformer, rolling context, recurrent memory, four-codebook loss, AdamW, CUDA/CPU selection, CUDA memory preflight, persistent job lifecycle, cancellation, periodic durable checkpoints, and resume. CI executes a CPU fixture covering loss reduction, checkpoint/resume across worker processes, and cancellation. CUDA target validation and production-scale resource tuning remain deployment follow-ups; no comparative hardware benchmark was run. The runtime currently uses float32 and one chunk per optimizer step; deployment validation and resource tuning remain outstanding.

## Implemented foundation

- Versioned dataset manifests, authenticated validation/persistence, WAV/FLAC/MP3/Ogg-Vorbis streaming ingestion, integrity verification, resumable uploads, and canonical mono 22.05 kHz preprocessing v2.
- Leakage checks and deterministic group-aware split assignment; filename-derived descriptive artist/track/album metadata.
- Versioned codec-neutral sequence-example JSONL preparation and a bounded order-preserving token sequence packer.
- EnCodec 48 kHz discrete tokenization worker and Rust API adapter, with content-addressed FSCODEC1 token artifacts, source-stereo preservation, CPU/CUDA device selection, and live encode/decode runtime/resource telemetry.
- Versioned Full-Song causal frame-Transformer architecture contract, configuration validation, parameter/resource estimates, and read-only architecture report API.
- Native FSTENSOR1 Full-Song float32 artifact format, deterministic seeded initialization, SHA-256/compatibility validation, and authenticated initialize/import/validate APIs.
- EnCodec-specific FSCODEC1 validation and persisted 2-second, four-codebook training examples with BOS/EOS, masks, split isolation, conditioning, segment metadata, and recurrent-memory boundary markers.
- Optional authenticated PCM8/μ-law8 reference evaluation.
- Spectral Analysis remains the only model registered in the generic runtime/library UI. Full-Song now has a dedicated experimental PyTorch training API and worker, but it is not integrated into the generic model registry or frontend, and neural inference/decoding is not implemented.

## Explicitly on hold

- Rights clearance and provenance review.
- Reliable artist identity resolution.
- Human corpus/split review and listening-quality review.

These remain deferred by project decision and are not counted as active engineering tasks. This does not establish that any dataset is cleared for production use; use only data the operator is authorized to process.

## Guardrails

- Do not require hardware benchmarks to select or implement the codec/token representation; keep device choice configurable.
- Do not choose model parameter count before architecture, context, data, and deployment resource requirements are specified.
- Treat the dedicated Full-Song training API as experimental until CUDA deployment validation and frontend lifecycle integration are complete; do not advertise Full-Song as generative until inference and codec decoding are implemented.
- Preserve Spectral Analysis compatibility and independent usability.
- Keep pretrained import limited to an explicitly supported architecture, tensor format, codec, and validation contract.
