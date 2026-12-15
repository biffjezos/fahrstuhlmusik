# Neural Full-Song Model Implementation Roadmap

## Goal

Extend Fahrstuhlmusik beyond its working Spectral Analysis baseline with an executable neural music model that can be initialized, imported in a supported format, trained on the server GPU, saved, reloaded, and used to generate complete musical tracks.

Convincing, coherent long-form music is the quality target. “Studio quality” is an evaluation goal, not a guarantee implied by architecture size or parameter count. Existing Spectral Analysis artifacts and workflows must remain usable throughout.

## Current implementation constraints

- Spectral Analysis remains the only model registered in the generic runtime/library UI. Full-Song has dedicated experimental training endpoints, but its PyTorch trainer is transitional and is not integrated into the generic registry or frontend; neural inference and codec decoding remain unavailable.
- Full-Song model weights now use the standard Safetensors format through the Rust `safetensors` crate. The initial schema stores one flat float32 tensor plus a string-metadata manifest; named per-layer tensors are a follow-up to the native Rust model mapping.
- Existing CUDA kernels remain Spectral Analysis-specific. Full-Song training still runs in a transitional PyTorch worker; the target is a Rust-native tensor/autodiff/optimizer stack and a Rust EnCodec 48 kHz stereo implementation.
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

**Status: complete at the initial implementation level.** Meta EnCodec 48 kHz stereo 6 kbps is selected; FSCODEC1 tokens, validated model-ready examples, and the Full-Song architecture contract are implemented. The Python codec worker is transitional and must be replaced for the Rust-native deployment target. The dataset manifest, multi-format packet-streaming audio decoder (WAV/FLAC/MP3/Ogg-Vorbis), canonical WAV pipeline, codec-neutral sequence examples, scalar quantizer baselines, and a bounded 4,096-token packing prototype are implemented. The baseline packer measures token/sequence counts but does not persist training tokens. No production neural codec/tokenizer, decoder, generator architecture, or target-hardware benchmark has been selected.

Remaining work:

- Evaluate practical audio representations for long-form music generation, including compatible neural codecs/tokenizers and decoding requirements. A reproducible scalar-quantizer endpoint now records bitrate, reconstruction error, CPU throughput, and bounded 4,096-token sequence-packing statistics against canonical audio. These are engineering baselines only; a learned codec and decoder still need target-GPU evaluation before selecting a production representation.
- Define the first integrated neural generator: sequence modeling over the selected representation, metadata conditioning (e.g. genre, mood, tempo, key, instrumentation, duration), context strategy, positional/temporal handling, and long-form continuation.
- Specify the architecture configuration schema and derive parameter counts from the architecture. Benchmark small configurations before choosing a larger target.
- Define supported dtypes/precision modes, inference and training memory estimates, maximum context/sequence lengths, batch constraints, and minimum hardware requirements.
- Complete the data contract: broaden source decoding beyond the currently supported WAV/FLAC/MP3/Ogg-Vorbis set, canonical sample format, codec tokenization, sequence packing, metadata normalization, rights/provenance, duplicate detection, and train/validation/test split construction. Manifest validation now rejects cross-split duplicate audio and, when `metadata.artist_id` is supplied, cross-split artist leakage. Regression tests cover case/whitespace normalization, multiple recordings by one artist in a single split, and missing IDs; split assignment now has a deterministic, group-aware balancing helper that requires at least three independent groups and populates all three splits. Reliable artist identity, rights clearance, and human corpus/benchmark review are on hold by project decision. Filename-derived artist/title metadata is now supported for descriptive training metadata; parsed artist names are not treated as stable artist IDs.
- Establish evaluation for coherence, diversity, conditioning adherence, artifacts, and complete-song structure. Include human listening evaluation; automated metrics alone are insufficient.
- Record architecture and representation decisions, licenses/dependencies, preprocessing versions, and benchmark results.
- [x] Parse common artist-title filenames into artist_name plus track_name or album_name, with optional version/variation and year metadata; persist through an authenticated manifest endpoint.
- [ ] Add broader metadata enrichment and catalog lookup only if useful; automatic album-to-track splitting is deferred.

Acceptance criteria: a documented first neural model and representation are selected; a small end-to-end data-preparation prototype produces validated training examples; resource estimates are measured on target hardware; rights and split rules are explicit.

### Step 2 — Implement neural artifacts and model initialization/import

**Status: Safetensors implementation started.** The Rust `safetensors` crate now writes and validates standard Safetensors files with a Full-Song metadata manifest, a bounded float32 tensor, and SHA-256/architecture/codec/model checks. The current schema is a single flat parameter tensor; named per-layer tensors and Rust-only optimizer/checkpoint serialization remain follow-ups.

- Extend the artifact contract with architecture ID/version/configuration, parameter count, tensor dtype, weight format/version, tokenizer/codec identity and version, conditioning schema, preprocessing version, initialization seed/scheme, provenance, and training state.
- Store tensor weights in a safe binary checkpoint format. Define integrity checks, size limits, path safety, atomic writes, and compatibility/migration behavior.
- Implement architecture-derived parameter counting and realistic storage/training/inference memory estimates. Backend validation must recompute critical values.
- Add Full-Song initialization to the Initialize Model page only after the backend can create and validate that architecture. Support documented seeded random initialization; do not use all-zero initialization as the neural default.
- Support upload/import only for the registered architecture and exact supported tensor/codec contract. Reject arbitrary or incompatible PyTorch/ONNX/model files with actionable errors.
- Make large-model initialization and upload stream/chunk safely, show progress, handle cancellation/failure, and avoid constructing large tensors in browser memory.
- Preserve the existing Spectral Analysis artifact format and import/export behavior.

Acceptance criteria: a neural model can be initialized reproducibly, downloaded, uploaded, validated, and reloaded with identical architecture/configuration/tensors. Invalid, corrupted, oversized, incompatible, and unsupported artifacts are rejected without damaging existing library entries.

### Step 3 — Implement the neural GPU training runtime

**Status: prototype exists; Rust-native rewrite pending.** A PyTorch reference trainer currently implements the frame Transformer, recurrent memory, AdamW, CUDA/CPU selection, job lifecycle, checkpoints, and resume. It is not the final deployment architecture. The replacement will be implemented in Rust without Burn, Candle, LibTorch, or another external autodiff/training framework.

- Add a dedicated Full-Song runtime behind the existing runtime/registry abstraction. It owns architecture construction, tensor loading, training-input validation, training, checkpoint serialization, and training-state reporting.
- Implement native Rust tensor operations and reverse-mode autodiff for the Full-Song forward/backward graph, with custom CUDA kernels using the existing Rust CUDA integration. Implement AdamW and optimizer-state checkpoints in Rust; retain a CPU reference backend for gradient and numerical validation.
- Support hardware-appropriate mixed precision, gradient accumulation, memory-aware batching, gradient clipping, optimizer/scheduler configuration, reproducible seed handling where feasible, and validation intervals.
- Implement job states (queued, running, validating, checkpointing, completed, failed, cancelled), progress counters, loss/validation metrics, structured errors, cancellation, and recovery after interruption.
- Save periodic durable checkpoints atomically and resume from the latest valid checkpoint. Preserve the starting artifact and save training outputs as new revisions.
- Add VRAM, disk, sequence-length, and batch-size preflight checks with actionable failures.
- Keep long jobs off API request threads; use bounded queues and explicit GPU ownership/concurrency policy.
- Keep Spectral Analysis training routed to its existing runtime and test it remains unaffected.

Acceptance criteria: on supported CUDA hardware, a small neural configuration completes a real optimizer step, reduces loss on a controlled fixture, validates, checkpoints, resumes, and reloads. Job progress/cancellation/failure states work, and Spectral Analysis regression tests pass.

### Step 4 — Complete the production data ingestion and preprocessing pipeline

**Status: partially implemented.** Manifest-bound streaming ingestion, resumable uploads, canonical derivatives, EnCodec FSCODEC1 tokenization, persisted model-ready examples, and split-aware packing are implemented. The EnCodec encoder/decoder still runs through Python and is a key remaining Rust-native migration item. Scalable preprocessing orchestration remains incomplete.

Remaining work:

- Extend beyond the currently supported WAV/FLAC/MP3/Ogg-Vorbis formats as needed; retain explicit format, duration, sample-rate, channel, and corruption validation.
- Select and implement the neural codec/tokenizer pipeline with version-pinned dependencies and reproducible settings.
- Support streaming/chunked preprocessing so large recordings/corpora do not require one enormous browser allocation or HTTP request.
- Store and expose source metadata, rights/provenance, preprocessing version, token counts, and per-item processing status.
- Implement resumable preprocessing, bounded queues/backpressure, caching, and safe cleanup/expiry of temporary data and abandoned upload sessions.
- Enforce leakage-resistant train/validation/test splits and provide dataset summaries before training.
- Provide actionable diagnostics for unsupported audio, missing metadata, invalid rights declarations, tokenization failures, and resource limits.

Acceptance criteria: a user can prepare a documented corpus through the application; preprocessing is reproducible and resumable; training receives correctly shaped token sequences and metadata; dataset splits and provenance are inspectable.

### Step 5 — Implement neural inference, decoding, and long-form generation

**Status: not started.**

- Implement inference for the registered neural architecture using the same model/codec versions as training.
- Validate and map conditioning inputs for genre, mood, tempo, key, instrumentation, duration, and supported prompts.
- Implement long-form generation with a tested context/continuation strategy, boundary handling, overlap/continuity, sampling controls, deterministic seeds, and graceful stop conditions.
- Decode generated tokens through the selected neural codec into playable audio; validate sample rate, channels, duration, clipping, and file integrity.
- Support generation progress, cancellation, structured errors, and resource preflight. Avoid holding unnecessary full-song intermediate tensors in GPU memory.
- Save generated audio and metadata (model ID/revision, seed, conditioning, settings, codec version) as downloadable outputs.
- Prevent incompatible model/codec combinations and ensure generation uses the explicitly selected trained model.

Acceptance criteria: a trained neural artifact reloads after service restart and generates a complete playable track. Seeded runs are reproducible to the documented extent, and long-form continuation meets the listening-evaluation criteria.

### Step 6 — Integrate the complete model lifecycle into the UI

**Status: not started.**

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

**Status: not started.**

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
- [x] Manifest-bound, bounded streaming audio upload (WAV/FLAC/MP3/Ogg-Vorbis) with SHA-256 verification, packet-by-packet decode validation, content-addressed source storage, and durable per-item receipts.
- [x] Decoded audio metadata validation against the manifest (sample rate, channels, duration tolerance) across WAV/FLAC/MP3/Ogg-Vorbis; malformed packets, incomplete frames, unsupported codecs, and non-finite samples are rejected.
- [x] Authenticated dataset status reporting that reconciles manifest entries, receipts, declared digests, and streamed source-object SHA-256 integrity.
- [x] Resumable upload protocol v1: manifest-bound sessions, sequential 4 MiB chunks, byte-offset conflict detection, durable staging/offset metadata, resume lookup, process-restart lock recovery, and finalization through the verified ingest path.
- [x] Canonical preprocessing v2 endpoint. It verifies the source digest, packet-decodes supported formats to a temporary float WAV, then creates a separate content-addressed mono 22.05 kHz signed-16-bit derivative using arithmetic-mean downmix and a 32-tap Hann-windowed sinc resampler. Decoding and resampling are bounded/streamed; source objects and receipts remain immutable.

Known limits of this foundation:

- The decoder currently supports WAV, FLAC, MP3, and Ogg/Vorbis; it is not an exhaustive implementation of all audio containers/codecs. Canonical preprocessing v2 is versioned separately from v1 because decoded source handling changed.
- No neural codec/tokenizer has been selected or implemented. Versioned codec-neutral sequence examples reference verified canonical audio using fixed sample-frame windows and normalized conditioning metadata. The PCM8/μ-law8 baseline evaluator now also streams candidate token IDs through a bounded 4,096-token packer and reports sequence counts; it does not persist tokens or define BOS/EOS, padding, attention masks, cross-window packing, embeddings, or model-ready tensors. These remain reference baselines, not production codecs.
- Resumable upload sessions do not yet have expiry/garbage collection for abandoned sessions.
- Manifest rights/provenance fields are declarations; this pipeline does not independently verify legal permission or license claims.
- Artist-level split isolation only works when submitters provide stable, correct `metadata.artist_id` values; it does not identify artists, generate splits, or prevent leakage through aliases/collaborations.

## Authoritative status checklist

The milestone-oriented implementation plan has nine active tasks grouped into three delivery milestones. This list is the authoritative execution order.

**Nine product tasks remain in three delivery milestones; the native-Rust migration is additional foundational work:**

**Milestone 1 — Build a trainable model**
1. **Select and integrate the audio representation and neural codec/tokenizer.** The initial representation is now Meta EnCodec 48 kHz stereo at 6 kbps, with a pinned token layout and a deployment-selectable CPU/CUDA worker. Hardware benchmarking is not a selection gate. Codec tokenization decodes the verified source directly: stereo is preserved, mono is duplicated, and inputs above two channels are rejected for explicit conversion. The separate canonical example pipeline remains mono.
2. **Specify the generator architecture.** COMPLETE: versioned causal frame-Transformer contract, EnCodec-aligned token I/O, metadata conditioning, 30-second rolling context, 2-second chunks, recurrent memory, validated config, parameter/weight/KV-cache estimates, and read-only report API. Neural kernels and runtime preflight remain later implementation work.
3. **Complete codec-specific tokenization and training-data packing.** COMPLETE: FSCODEC1 validation, 300-frame four-codebook examples, BOS/EOS and masks, segment metadata, conditioning, split isolation, and authenticated JSONL preparation endpoint. Memory update boundaries are recorded; learned memory states are generated by the model runtime.
4. **Implement versioned neural artifacts and initialization/import.** IN PROGRESS: custom FSTENSOR1 has been replaced by standard Safetensors in the working branch. Current artifact has one flat float32 tensor plus a metadata manifest; named tensor mapping, reduced precision, migration of old FSTENSOR1 files, and UI integration remain unsupported.
5. **Implement the real neural GPU training runtime.** PROTOTYPE EXISTS; Rust rewrite pending. The PyTorch prototype has a frame Transformer, four-codebook losses, recurrent memory, AdamW, CUDA/CPU policy, job lifecycle, checkpoints, resume, and CPU CI coverage. The Rust-native custom tensor/autodiff/optimizer/CUDA implementation and gradient verification remain to be built.

**Milestone 2 — Make the model usable and validate it**
6. **Implement neural inference and long-form generation.** Add model/codec-compatible conditioning, continuation, sampling controls, decoding, output validation, and durable generated outputs.
7. **Complete end-to-end technical and quality validation.** Add lifecycle, regression, recovery, complete-track coherence, artifacts, diversity, and conditioning-adherence checks. Hardware-specific profiling can wait until deployment machines/configurations are known; it is not a development gate.

**Milestone 3 — Production operations and app integration**
8. **Complete scalable preprocessing orchestration.** Add resumable/chunked processing, bounded queues/backpressure, caching, per-item processing status, and safe expiry/garbage collection of abandoned uploads and temporary data.
9. **Integrate the neural lifecycle into the UI.** Support initialization/import, dataset preparation, training/resume/cancel, model revision selection, generation, and playback/download while preserving Spectral Analysis.

Milestone 1 has an initial end-to-end prototype, but is not accepted as complete for the user's Rust-native deployment target. The current active foundation work is Safetensors migration, replacing the Python EnCodec worker, and replacing the PyTorch trainer with native Rust tensor/autodiff/optimizer code. Milestone 2 inference/generation should follow only after that foundation is implemented and validated. The EnCodec input path preserves stereo independently of the mono canonical-example derivative.

Full-Song causal frame-Transformer architecture contract, versioned config validation, parameter and memory estimates, and architecture report endpoint.

Completed foundation:
- [x] Versioned dataset manifest, authenticated validation/persistence, source WAV ingestion, digest verification, receipts, and corpus integrity/status.
- [x] Resumable source upload protocol v1 and deterministic canonical WAV preprocessing v1.
- [x] Leakage checks and deterministic group-aware split assignment.
- [x] Filename-derived descriptive artist/track/album metadata parsing.
- [x] Versioned codec-neutral sequence-example JSONL preparation with canonical audio references and normalized conditioning.
- [x] Optional authenticated PCM8/μ-law8 reference evaluation with 4,096-token streaming packing statistics; these baselines do not gate codec selection.
- [x] Initial EnCodec 48 kHz stereo 6 kbps integration: pinned Python worker, versioned FSCODEC1 code container, retained per-segment scales, Rust tokenization adapter/API, and CPU/CUDA device selection.
- [x] Preserve source stereo for codec tokenization by decoding the verified source directly; mono is duplicated, and sources above two channels require explicit conversion.
- [x] Live runtime telemetry during encode/decode jobs, including operation/worker timings, audio and token throughput, process/device memory, and optional GPU utilization; aggregate dataset tokenization timing.
- [x] Bounded, order-preserving token sequence packer with buffer recycling and regression tests; integrated into baseline evaluation to report sequence/token counts. It remains a packing primitive, not a persisted codec-token dataset.
- [x] Regression coverage and documentation for the above.

### Explicitly on hold (current phase)

- [ ] Rights clearance and provenance review — on hold by user decision; not verified by the application.
- [ ] Reliable artist identity resolution — on hold; filename-derived artist_name is descriptive only and does not populate artist_id.
- [ ] Human corpus/split review and listening-quality review — on hold; automated assignments and metrics remain unreviewed.

These are deferred project gates, not completed tasks or evidence that the corpus is suitable for production training.

## Next engineering milestone

Milestone 1, Task 1 now has an initial codec implementation: Meta EnCodec 48 kHz stereo at 6 kbps, four 1,024-entry residual codebooks at 150 code frames per second, one-second segments with 1% overlap, and per-segment scale metadata. The Python worker is pinned to encodec 0.1.1; the Rust API invokes it and stores content-addressed FSCODEC1 token artifacts. CPU/CUDA selection is deployment-configurable. Ordinary encode/decode jobs now emit runtime telemetry (model-load and operation time, end-to-end worker time, audio duration, real-time factor, audio-seconds per wall-second, token throughput, peak process RSS, device identity, CUDA peak memory, and GPU utilization when available); dataset tokenization aggregates elapsed time. No comparative pre-run hardware benchmarking is required or claimed. The separate canonical sequence-example pipeline remains mono 22.05 kHz, but the EnCodec path no longer uses that derivative and preserves source stereo. Next, specify the generator architecture (Milestone 1, Task 2), Task 3 will build codec-specific training windows and masks on top of the preserved codec input. Rights clearance, stable artist identity, and human corpus review remain explicitly on hold.

## Compute and quality policy

- Do not impose an arbitrary small parameter ceiling merely to shorten training. Select capacity based on architecture, data, context length, target quality, VRAM, and measured throughput.
- Keep architecture and token formats portable across machines. Resolve available devices and memory at runtime; hardware-specific profiling can be added when concrete deployment configurations are selected.
- Use mixed precision, accumulation, checkpointing, activation recomputation, efficient attention, and sequence chunking where appropriate, but do not silently change architecture capacity or context length to make a run fit.
- A 500-hour corpus is useful for experimentation but does not guarantee convincing music from a large model trained from scratch. Dataset diversity, rights, metadata quality, and effective token count matter.
- Parameter count and loss are not substitutes for complete-track listening evaluation. “Studio quality” remains a target, never a guaranteed property.

## Scope clarification: user-supplied pretrained models

There is no bundled pretrained foundation model in the current application. The first neural runtime is planned to support random initialization and training from scratch. Users may bring a pretrained model only after Fahrstuhlmusik implements and documents a compatible architecture loader, tensor format, codec/tokenizer dependencies, and validation contract. Until then, arbitrary external checkpoints are not executable.


## Milestone 1, Task 3 — EnCodec model-ready example contract

The working branch now exposes the authenticated endpoint `POST /datasets/<dataset-id>/codec-training-examples/prepare`. The request supplies tokenization receipt references (`item_id`, source SHA-256, token SHA-256, and token object key). The backend verifies each source digest against the validated manifest and streams the token artifact through SHA-256 before parsing FSCODEC1. The parser validates codec/version/configuration, segment metadata and scales, codebook indices, exact payload sizes, and rejects trailing bytes.

The versioned JSONL schema stores ordered 300-frame (2-second) chunks with four codebook IDs per frame, explicit BOS/EOS IDs outside the codec vocabulary, next-frame labels, loss/attention masks, split, source/token digests, conditioning, segment boundaries/scales, and chunk indices. Outputs are grouped by train/validation/test without cross-split packing. Recurrent-memory update boundaries are explicit, but latent memory targets are intentionally not fabricated: the learned memory-update block must compute them in the neural runtime. This is a training-data contract, not yet a tensor loader or batching runtime.


## Milestone 1, Task 5 — neural training runtime implementation

The branch now includes `backend/python/neural_training_worker.py`, a PyTorch functional causal frame Transformer matching the configured flat parameter layout. It sums four codebook embeddings, applies RMSNorm/RoPE causal attention and SwiGLU blocks, predicts each of four codebooks with independent 1,024-way heads, and updates recurrent memory tokens at 2-second chunk boundaries. Training is sequential within each recording so memory state is carried across ordered chunks and reset between recordings. AdamW updates, gradient clipping, validation loss, periodic durable Safetensors weights and NumPy optimizer state (every 10 optimizer steps, at final completion, and when cancellation is observed), resume, progress/status, and cancellation are wired through authenticated job endpoints. A single-process GPU lease prevents concurrent Full-Song jobs from claiming the device.

This implementation is still experimental: only float32 and one optimizer step per chunk are supported; there is no mixed precision, gradient accumulation, distributed execution, or robust multi-process GPU lease. CI runs a small CPU PyTorch integration fixture; it does not execute CUDA or production-size training. CUDA loss-reduction, resume/restart and cancellation acceptance tests must run on a supported deployment before Task 5 can be marked complete or the model described as production-ready.

## Milestone 1, Task 4 — Safetensors Full-Song artifacts

The working branch now uses the official Rust `safetensors` crate and standard Safetensors containers. Architecture/config/codec/model identity and initialization metadata are carried in the Safetensors string metadata map. Rust validates container structure, tensor name, dtype, shape, bounded file size, and SHA-256 of the tensor payload. Rust initialization and authenticated import/validation endpoints write/read `.safetensors` files; the transitional Python worker reads and writes the same format. Current limitation: the first migration schema still stores one flat `flat_parameters_v1` float32 tensor; named per-layer tensors will be introduced with the native Rust parameter mapping. FSTENSOR1 files are not silently accepted by the new validator.


Task 5 runtime API: `POST /models/full-song/train` starts an asynchronous job with a model ID, dataset ID, epoch count, learning rate, and optional resume job ID. `GET /models/full-song/training-jobs/<job-id>` reports durable status and progress; `POST` to the same URL requests cancellation. Completed weights are published under the model's `revisions/<job-id>/weights.safetensors`. Only train/validation examples are consumed; test examples remain held out. The generic model registry/frontend still does not expose this dedicated API; UI integration is Milestone 3, Task 9. The trainer is float32 and requires target CUDA validation before production use.


## Rust-native ML migration (current implementation direction)

The user has selected a Rust-native stack: do not adopt Burn, Candle, LibTorch, or another external autodiff/training framework. Safetensors is the shared weight-file standard; Rust owns artifact validation and initialization. The first Safetensors migration slice is in place, while the transitional PyTorch trainer and Python EnCodec worker remain until their Rust replacements pass acceptance tests.

### From-scratch engineering estimate

For one experienced Rust/ML engineer, reusing the existing API, dataset formats, Rust CUDA driver integration, and Safetensors crate but implementing tensor/autodiff/training operations directly:

| Workstream | Estimate |
|---|---:|
| CPU tensor core, memory layout, operator primitives, reverse-mode autodiff | 4–7 engineer-weeks |
| Full-Song forward/backward graph (embeddings, RMSNorm, RoPE, causal attention, SwiGLU, recurrent memory, four-head loss) | 6–10 engineer-weeks |
| AdamW, clipping, optimizer-state format, deterministic resume/job lifecycle | 3–5 engineer-weeks |
| CUDA kernels, device memory planning, CPU/CUDA parity and target-device validation | 6–10 engineer-weeks |
| Gradient checks, finite-difference tests, numerical parity, performance/failure testing | 4–7 engineer-weeks |
| **Full-Song trainer subtotal** | **23–39 engineer-weeks** |
| Exact EnCodec 48 kHz stereo 6 kbps Rust port, pretrained weight mapping, encode/decode and parity tests | **14–24 engineer-weeks** |
| **Total** | **37–63 engineer-weeks** |

A CPU correctness prototype is estimated at 10–16 weeks. A production-capable CPU/CUDA trainer plus exact EnCodec port is estimated at 9–15 months for one engineer or roughly 5–9 months for two experienced engineers working in parallel. These are planning estimates, not commitments; pretrained EnCodec numerical parity is the largest uncertainty.

### Required acceptance gates

- Every trainable parameter receives finite, non-zero gradients on a controlled fixture; finite-difference checks validate each custom differentiable primitive.
- Deterministic training reduces loss on the same controlled dataset and Rust optimizer-state checkpoints resume equivalently.
- CPU and CUDA implementations agree within documented numeric tolerances and pass target-device memory preflight.
- Rust EnCodec encode/decode matches the pinned reference codec on stereo fixtures, including token frames, segment boundaries, scales, and decoded audio tolerances.
- Python/PyTorch dependencies are removed only after Rust parity, checkpoint/resume, cancellation, and codec round-trip CI passes.
