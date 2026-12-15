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
- **Current task:** Milestone 1, Task 2 — generator architecture specification.

### Milestone 1, Task 1 progress — initial codec selected and integrated

- [x] Select Meta EnCodec 48 kHz stereo as the initial learned codec, using the 6 kbps operating point: four residual codebooks, 1,024 entries per codebook, and a 150 Hz code-frame rate.
- [x] Define the versioned token container (FSCODEC1), including codec identity, segment frame counts, and per-segment normalization scales.
- [x] Add a Python encode/decode worker pinned to `encodec==0.1.1`; PyTorch/torchaudio wheels remain deployment-specific.
- [x] Add the Rust runtime adapter and authenticated `POST /datasets/:dataset_id/codec-tokens/prepare` endpoint.
- [x] Make device selection deployment-configurable through `CODEC_DEVICE=auto|cpu|cuda` and Python selection configurable through `CODEC_PYTHON`.
- [x] Instrument actual encode/decode jobs with model-load and operation time, end-to-end worker time, audio duration, real-time factor, audio-seconds per wall-second, token throughput, peak process RSS, device identity, CUDA peak allocated/reserved memory, and GPU utilization when available; aggregate per-dataset wall time and encode time.
- [x] Keep PCM8/μ-law8 as optional scalar reference baselines only; they do not gate codec selection.
- [x] Preserve source stereo for EnCodec tokenization by decoding the verified source object directly; stereo left/right channels remain distinct, mono is duplicated, and multichannel inputs above stereo are rejected for explicit conversion.

Task 1 is complete: the selected codec, versioned token layout, decoder input policy, Rust/Python runtime adapter, device selection, and live job telemetry are implemented. The separate canonical dataset-example pipeline remains mono by design; EnCodec tokenization uses the verified source directly to preserve stereo. No comparative pre-run hardware benchmark is required; runtime telemetry is collected during ordinary jobs.

## Implemented foundation

- Versioned dataset manifests, authenticated validation/persistence, WAV/FLAC/MP3/Ogg-Vorbis streaming ingestion, integrity verification, resumable uploads, and canonical mono 22.05 kHz preprocessing v2.
- Leakage checks and deterministic group-aware split assignment; filename-derived descriptive artist/track/album metadata.
- Versioned codec-neutral sequence-example JSONL preparation and a bounded order-preserving token sequence packer.
- EnCodec 48 kHz discrete tokenization worker and Rust API adapter, with content-addressed FSCODEC1 token artifacts, CPU/CUDA device selection, and live encode/decode runtime/resource telemetry.
- Optional authenticated PCM8/μ-law8 reference evaluation.
- The existing Spectral Analysis runtime remains the only executable generator/training runtime. Neural codec tokenization is now available, but no neural generator or neural training loop has been implemented.

## Explicitly on hold

- Rights clearance and provenance review.
- Reliable artist identity resolution.
- Human corpus/split review and listening-quality review.

These remain deferred by project decision and are not counted as active engineering tasks. This does not establish that any dataset is cleared for production use; use only data the operator is authorized to process.

## Guardrails

- Do not require hardware benchmarks to select or implement the codec/token representation; keep device choice configurable.
- Do not choose model parameter count before architecture, context, data, and deployment resource requirements are specified.
- Do not advertise Full-Song as trainable or generative until its complete path is implemented and tested.
- Preserve Spectral Analysis compatibility and independent usability.
- Keep pretrained import limited to an explicitly supported architecture, tensor format, codec, and validation contract.
