# Model Development Plan

This is the milestone-oriented execution plan for the neural full-song model. The detailed implementation history and technical acceptance criteria remain in [MODEL_DEVELOPMENT_ROADMAP.md](MODEL_DEVELOPMENT_ROADMAP.md); both documents must be updated as implementation changes.

## Goal

Build a genuinely trainable neural music-generation model capable of producing coherent long-form tracks, while preserving the existing Spectral Analysis workflow. Model quality is an evaluation target, not a guarantee.

## Milestones

### Milestone 1 — Build a trainable model

These are the model-critical tasks. Complete them in order where dependencies require it.

1. **Select the audio representation and neural codec/tokenizer.** Compare practical learned codecs using a pinned encoder/decoder, consistent quality settings, token/bitrate rate, reconstruction quality, encode/decode throughput and latency, target-GPU VRAM, and long-form context expansion. Record dependency/license terms and reproducible hardware/configuration evidence. Do not select from scalar baselines alone.
2. **Specify the generator architecture.** Define the sequence model, conditioning, context/temporal strategy, long-form continuation, configuration schema, parameter-count derivation, precision, memory estimates, and initial supported hardware envelope.
3. **Complete codec-specific tokenization and training-data packing.** Persist versioned token sequences and model-ready examples with codec identity, boundary tokens, masks, conditioning, split isolation, and validation.
4. **Implement versioned neural artifacts and initialization/import.** Add safe tensor storage, architecture/config manifests, integrity and compatibility validation, and reproducible seeded initialization; support import only for explicitly compatible formats.
5. **Implement the real neural GPU training runtime.** Add forward/backward passes, optimizer updates, resource preflight, job lifecycle/progress/cancellation, durable checkpoints, and resume/recovery.

**Milestone 1 exit criteria:** a small Full-Song neural configuration can be initialized, supplied with codec-specific training examples, execute real GPU optimizer steps that reduce loss on a controlled fixture, checkpoint, resume, and reload. The existing Spectral Analysis runtime remains unaffected.

### Milestone 2 — Make the model usable and measurable

6. **Implement neural inference and long-form generation.** Use the training-compatible codec and architecture; support conditioning, continuation, sampling controls, decoding, output validation, and durable generated audio.
7. **Complete technical validation and hardware benchmarking.** Test the end-to-end lifecycle, record supported-GPU throughput/VRAM/latency, exercise regression and recovery paths, and evaluate complete-track coherence, artifacts, diversity, and conditioning adherence. Keep unsupported quality claims explicit.

**Milestone 2 exit criteria:** a trained neural artifact can be reloaded and generate a complete playable track on documented hardware, with reproducible technical measurements and quality evaluation.

### Milestone 3 — Production operations and app integration

8. **Complete scalable preprocessing orchestration.** Add resumable/chunked processing, bounded queues/backpressure, caching, per-item processing status, and safe expiry/garbage collection for abandoned uploads and temporary data.
9. **Integrate the neural lifecycle into the UI.** Support initialization/import, dataset preparation, training/resume/cancel, revision selection, generation, playback/download, and clear resource/error states while preserving Spectral Analysis.

**Milestone 3 exit criteria:** the full workflow is operational and maintainable through the app, with observable and recoverable preprocessing and model jobs.

## Current progress

- **Milestone 1:** in progress.
- **Milestone 2:** not started.
- **Milestone 3:** not started.
- **Active engineering tasks:** 9, grouped into the three milestones above.
- **Current task:** Milestone 1, Task 1 — codec/representation selection evidence.

### Milestone 1, Task 1 progress

- [x] Keep the PCM8 and μ-law8 scalar quantizers as reproducible reference baselines, not production candidates.
- [x] Add an explicit selection gate to the codec-evaluation report. It reports that no production codec is selected and lists the evidence still required: a pinned learned encoder/decoder and license, matched quality/bitrate measurements, target-GPU throughput/latency/VRAM, long-form token/context rate, and reproducible input/hardware/configuration details.
- [ ] Select and integrate one or more learned codec candidates for an apples-to-apples evaluation.
- [ ] Run candidate benchmarks on the intended target GPU and record the hardware/software configuration.
- [ ] Compare candidate quality, rate, speed, memory, long-form context cost, and licensing; document the selected representation and rationale.

The current codec-evaluation endpoint still runs CPU scalar baselines only. Its response now explicitly reports the benchmark scope and a blocked selection status; it does not pretend a target-GPU benchmark has occurred. The candidate integration and hardware measurements remain open.

## Implemented foundation

- Versioned dataset manifests, authenticated validation/persistence, WAV/FLAC/MP3/Ogg-Vorbis streaming ingestion, integrity verification, resumable uploads, and canonical mono 22.05 kHz preprocessing v2.
- Leakage checks and deterministic group-aware split assignment; filename-derived descriptive artist/track/album metadata.
- Versioned codec-neutral sequence-example JSONL preparation and a bounded order-preserving token sequence packer.
- Authenticated PCM8/μ-law8 reference evaluation with bitrate, distortion, CPU throughput, and sequence-packing statistics.
- The existing Spectral Analysis runtime remains the only executable model runtime. No neural codec, neural generator, neural training loop, or model-ready codec-token dataset has been selected/implemented.

## Explicitly on hold

- Rights clearance and provenance review.
- Reliable artist identity resolution.
- Human corpus/split review and listening benchmark work.

These remain deferred by project decision and are not counted as active engineering tasks. This does not establish that any dataset is cleared for production use; use only data the operator is authorized to process.

## Guardrails

- Do not infer production codec suitability from PCM8/μ-law8 scalar baselines.
- Do not choose model parameter count before codec, context, data, and target-hardware measurements.
- Do not advertise Full-Song as trainable or generative until its complete path is implemented and tested.
- Preserve Spectral Analysis compatibility and independent usability.
- Keep pretrained import limited to an explicitly supported architecture, tensor format, codec, and validation contract.
