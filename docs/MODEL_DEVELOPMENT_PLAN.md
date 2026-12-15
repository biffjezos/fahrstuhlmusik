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

### Milestone 1.a — Replace transitional Python with a Rust-native ML stack (Burn + Candle)

This sub-milestone makes the Full-Song training and inference path fully Rust-native, replacing both Python workers and their runtime dependencies. Use **Burn** for the trainable model, autodiff, optimizer, and training lifecycle; use **Candle** (`candle-core`, `candle-nn`, and `candle-transformers`) for tensor execution and supported neural/Transformer components. Keep the two frameworks behind narrow internal interfaces and avoid maintaining duplicate implementations of the same model operation. Select one canonical implementation per operation based on feature coverage and numerical validation. Keep Safetensors as the serialization format—it stores weights and metadata, while Burn/Candle perform computation. The Rust crates are being introduced first; Python removal remains gated on full feature parity and end-to-end tests.

1. **Establish the Burn/Candle runtime boundary (CPU first).**
   - Define stable model tensor, dtype, device, and named-parameter contracts; keep framework-specific types behind internal adapters.
   - Use Burn autodiff for trainable operations and optimizer integration; use Candle primitives and `candle-transformers` where they provide the required model/inference functionality.
   - Implement only missing project-specific operations (including rolling context and recurrent-memory updates) rather than creating a parallel general-purpose tensor engine.
   - Add finite-value checks, deterministic fixtures, and numerical/gradient comparisons at framework boundaries.

2. **Implement the Full-Song model on that engine.**
   - Implement the complete forward graph: four codebook embeddings and output heads, RMSNorm, RoPE, causal attention, SwiGLU blocks, rolling context, and recurrent memory.
   - Implement the corresponding backward graph and ensure every trainable parameter receives finite, non-zero gradients on controlled fixtures.
   - Preserve the architecture/configuration contract and map parameters to stable, named Safetensors tensors (rather than the current flat parameter buffer).

3. **Implement native training and optimization.**
   - Implement four-head next-frame loss, AdamW, weight decay, gradient clipping, learning-rate scheduling, and deterministic random-number handling.
   - Implement batching/data loading from the persisted training examples, train/validation separation, and sequential recurrent-memory handling.
   - Persist model weights and optimizer state; support deterministic checkpoint/resume, job progress, cancellation, and recovery.

4. **Add a native GPU backend.**
   - Retain the CPU implementation as the correctness reference.
   - Use the existing Rust CUDA integration to manage devices, allocations, transfers, and kernels for the operations that benefit from GPU execution.
   - Validate CPU/CUDA numerical parity, memory limits, failure handling, and actual target-device execution. GPU acceleration follows CPU correctness; it must not be required to validate the initial engine.

5. **Port EnCodec to Rust.**
   - Implement the pinned 48 kHz stereo, 6 kbps EnCodec architecture, including encoder, decoder, residual vector quantization, segmentation, normalization scales, and token I/O.
   - Map the compatible pretrained weights into the named Safetensors representation.
   - Verify token and audio behavior against pinned reference fixtures, including encode/decode parity and stereo handling.

6. **Remove Python from the production ML path.**
   - Replace the Full-Song Python/PyTorch training worker and the EnCodec Python worker with their Rust implementations.
   - Move any remaining required dataset/token processing into Rust where it belongs.
   - Remove PyTorch, NumPy training-state dependencies, the Python worker bridge, `CODEC_PYTHON`, and Python runtime requirements only after equivalent Rust functionality and tests pass.
   - Keep transitional Python tooling out of the production execution path during migration; do not claim Python removal until both training and codec workflows run end to end in Rust.

7. **Verification and completion gates.**
   - Unit-test tensor operations and compare gradients with finite-difference checks.
   - Test complete model forward/backward passes, finite gradients, deterministic loss reduction, and optimizer resume equivalence.
   - Test CPU/CUDA parity within documented tolerances and exercise CUDA on supported hardware.
   - Test EnCodec against pinned reference token/audio fixtures.
   - Demonstrate the complete workflow—prepare examples, train, checkpoint, resume, load weights, generate tokens, and decode playable audio—with no Python process or ML framework involved.

**Scope and sequencing:** start with the narrow CPU tensor operations needed by Full-Song, then autodiff and model integration; add optimizer/training lifecycle, CUDA acceleration, and the Rust EnCodec port. Safetensors is already the chosen storage format and is not a substitute for any of these compute components. The effort estimate below remains a planning estimate and should be revised against measured implementation progress.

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

- **Milestone 1:** implementation exists but is being revised to remove Python and establish a Rust-native ML stack.
- **Milestone 2:** not started; inference and generation remain blocked on the native training/runtime foundation.
- **Milestone 3:** not started.
- **Active engineering tasks:** 9 original tasks, plus the Rust-native migration work tracked below.
- **Current task:** make the existing GPU deployment workflow runnable, then close the Burn model parity and training gaps. The Docker image now packages the transitional Python workers and their PyTorch/torchaudio/EnCodec dependencies at the paths expected by the backend; the new image build has been queued for CI validation. The app still requires a CUDA-capable host for its Spectral Analysis runtime. Next model-critical work is exact split-half RoPE parity, conditioning and masked teacher-forcing/data batching, followed by the native optimizer and job lifecycle. The Rust EnCodec port remains a separate major workstream.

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

### Milestone 1, Task 4 progress — Safetensors migration started

- [x] Add the official Rust `safetensors` crate and replace the custom FSTENSOR1 container with the standard Safetensors file format.
- [x] Store the Full-Song architecture/config manifest in Safetensors string metadata and store the float32 parameter buffer as a tensor.
- [x] Validate Safetensors structure, tensor name/dtype/shape, architecture and codec compatibility, model identity, bounded file size, and SHA-256 of the tensor payload.
- [x] Change Rust initialization/import/validation paths and model revision/checkpoint filenames to `.safetensors`.
- [x] Change the transitional Python worker to read/write the same Safetensors artifact and add the Python package to its temporary dependency set.
- [ ] Replace the transitional flat parameter tensor with named per-layer tensors when the native Rust model parameter mapping is introduced.
- [ ] Remove the Python Safetensors bridge after the native Rust trainer owns checkpoint serialization.

The first Safetensors slice is implemented on this branch. Endpoints remain `POST /models/full-song/initialize`, `POST /models/full-song/import/:model_id` (raw Safetensors bytes), and `GET /models/full-song/:model_id/artifact`. The current file contains one named tensor (`flat_parameters_v1`) plus a metadata manifest; it is a standard Safetensors container, but it is not yet the final named-per-layer model schema. The old FSTENSOR1 format is no longer written or accepted by the new Rust validator. Existing FSTENSOR1 files need explicit migration/reinitialization; no implicit compatibility conversion is provided.

### Rust-native runtime progress — first framework slice

- [x] Add Burn with its pure-Rust Flex backend enabled for CPU-side autodiff development and correctness fixtures.
- [x] Add a trainable Burn SwiGLU feed-forward block and exercise an Adam optimizer step on CPU.
- [x] Add a stacked Burn frame-Transformer prototype with four independent EnCodec embeddings/output heads, RMSNorm, causal attention, rotary positions, and SwiGLU; exercise a two-layer four-head Adam/autodiff step on CPU.
- [x] Add a trainable Burn recurrent-memory bank and audio-conditioned memory-update Transformer block; test explicit memory input and updated-memory output.
- [x] Add Candle tensor primitives for Full-Song dense projections, RMSNorm, and the SwiGLU residual feed-forward path, using the existing row-major parameter convention.
- [x] Use Candle Transformers' `LogitsProcessor` for validated 1,024-way EnCodec codebook sampling.
- [x] Add CPU reference tests for projection layout, RMSNorm, causal masking, codebook embeddings/heads, full-forward parameter layout, sampling, and Burn autodiff/Adam.
- [x] Implement the single-sequence Candle forward path: four codebook embeddings/heads, causal multi-head attention with split-half RoPE, SwiGLU blocks, and audio-conditioned recurrent memory updates.
- [ ] Add global metadata and time-aligned section conditioning to the forward path and training examples.
- [ ] Implement Burn-backed end-to-end training, optimizer/checkpoint state, cancellation/resume, and deterministic parity tests.
- [x] Validate framework dependencies and primitives with repository CI (backend Clippy and tests pass on the current implementation).

### Deployment readiness — worker packaging

- [x] Copy both transitional Python worker scripts into the runtime image at the same `/src/python` path embedded by `CARGO_MANIFEST_DIR`.
- [x] Install an isolated Python environment in the CUDA runtime image with PyTorch, torchaudio, EnCodec, Safetensors, and their Python dependencies.
- [x] Add image-build smoke checks that import the worker dependencies and compile both worker scripts.
- [ ] Validate the complete CUDA image build and start the backend on a supported NVIDIA host; confirm `GET /health`, codec tokenization, and the Full-Song worker launch.

The previous image contained the Rust binary but omitted the Python scripts and runtime packages still invoked by the dataset codec and Full-Song training endpoints. The packaging fix restores those transitional workflows without claiming Python has been removed. The backend remains GPU-only at startup; CPU-only service startup is not yet supported.

The single-sequence Candle forward path executes the Full-Song frame Transformer and recurrent-memory update against the canonical flat Safetensors parameter layout. Burn now also has a trainable four-codebook Transformer with causal attention, four output heads, a learned memory bank, an audio-conditioned recurrent-memory update, a four-head categorical cross-entropy helper, and a checked constructor that maps the canonical flat Safetensors v1 F32 parameter order into Burn trainable parameters. The direct artifact loader now validates the Safetensors container, manifest, and payload SHA-256 before decoding F32 values and constructing the Burn model; exact reference split-half RoPE parity remains outstanding. Metadata conditioning, teacher-forced target shifting/loss masks, dataset orchestration, and the production training/job lifecycle also remain open. The Python trainer remains active.

### Milestone 1, Task 5 — Python trainer is transitional; Rust-native rewrite pending

- [x] Prototype a differentiable causal frame Transformer matching the architecture: four codebook embeddings/heads, RMSNorm, RoPE, causal attention, SwiGLU blocks, and recurrent memory.
- [x] Prototype teacher-forced four-codebook cross-entropy, rolling context, per-recording recurrent memory, AdamW, gradient clipping, train/validation separation, and finite-loss checks.
- [x] Prototype CUDA/CPU selection, CUDA memory preflight, single-GPU-job ownership, persistent job states, cancellation, checkpointing, and resume.
- [x] Add CPU integration coverage for loss reduction, checkpoint/resume across worker processes, and cancellation.
- [x] Begin replacing the custom model artifact format with Safetensors, shared by Rust and the transitional Python worker.
- [x] Add a checked Burn constructor that maps an integrity-checked F32 vector in the canonical flat Safetensors v1 parameter order into trainable embeddings, projections, norms, memory bank, and four output heads.
- [x] Wire the existing Safetensors container/manifest/payload-SHA256 validator directly into the Burn loader and test artifact-to-model loading end to end.
- [ ] Prove exact reference split-half RoPE parity and validate numerical outputs against the Candle/PyTorch reference.
- [x] Add the trainable Burn recurrent-memory bank and chunk-level audio-conditioned memory-update block (prototype).
- [x] Add a four-head categorical cross-entropy helper over the four 1,024-way Burn logits.
- [ ] Integrate shifted teacher-forcing targets, per-example loss masks, metadata/section conditioning, and dataset batching into the Burn training path.
- [ ] Implement native Rust dataset batching and training orchestration around the Burn model, including per-recording rolling context and recurrent memory.
- [ ] Implement and gradient-check reverse-mode automatic differentiation for every trainable operation, including causal attention and memory update.
- [ ] Implement native Rust AdamW, gradient clipping, optimizer-state serialization, deterministic training, checkpoint/resume, and cancellation-safe job lifecycle.
- [ ] Implement CUDA kernels and memory planning using the existing Rust CUDA integration; retain a CPU reference backend for correctness tests.
- [ ] Remove `neural_training_worker.py`, PyTorch, NumPy optimizer state, `CODEC_PYTHON`, and the Full-Song Python runtime dependency after feature parity and CI validation.
- [ ] Port EnCodec 48 kHz stereo encode/decode to Rust and remove `encodec_worker.py` and the EnCodec Python/PyTorch runtime dependency.

The current PyTorch implementation is a working prototype, not the target architecture for deployment. Safetensors migration is the first completed slice of the rewrite; Python remains in the repository until the Rust-native replacement passes equivalent correctness and lifecycle tests. Do not mark the Python-removal objective complete yet.

#### Estimated effort for a from-scratch Rust-native stack

Planning estimate for one experienced Rust/ML engineer, assuming reuse of the existing Rust API, dataset formats, CUDA driver integration, and Safetensors crate, with Burn and Candle used as the neural foundations:

| Workstream | Estimated effort |
|---|---:|
| Burn/Candle integration, model tensor contracts, operator coverage and autodiff validation | 4–7 engineer-weeks |
| Full-Song model integration (embeddings, RMSNorm, RoPE, causal attention, SwiGLU, memory, four output heads/loss) | 6–10 engineer-weeks |
| AdamW, clipping, optimizer-state format, deterministic resume and job lifecycle | 3–5 engineer-weeks |
| Burn/Candle CUDA backend integration, device planning, CPU/CUDA parity and target-device validation | 6–10 engineer-weeks |
| Gradient checks, finite-difference tests, numerical parity, performance and failure testing | 4–7 engineer-weeks |
| **Full-Song Rust training runtime subtotal** | **23–39 engineer-weeks** |
| EnCodec Rust port for the exact 48 kHz stereo 6 kbps model, weight mapping, encode/decode, segmentation/scales and parity tests | 14–24 engineer-weeks |
| **Total Rust-native ML replacement (framework-backed)** | **37–63 engineer-weeks** |

These are provisional engineering estimates, not delivery commitments; framework reuse should reduce the amount of low-level tensor/autodiff code, but integration, model parity, CUDA validation, and the EnCodec port remain substantial. Two experienced engineers working in parallel could plausibly reduce elapsed time to around 5–9 months, subject to integration and GPU validation. The largest uncertainty is reproducing EnCodec's exact pretrained model behavior and numerical parity—not the Safetensors file format.

Acceptance gates for the custom ML stack: every trainable parameter receives finite, non-zero gradients on a controlled fixture; finite-difference checks validate each primitive; loss decreases on a deterministic dataset; Rust CPU and CUDA paths agree within documented tolerances; optimizer checkpoints resume equivalently; and Rust EnCodec round-trips token/audio fixtures against the pinned reference implementation.
## Implemented foundation

- Versioned dataset manifests, authenticated validation/persistence, WAV/FLAC/MP3/Ogg-Vorbis streaming ingestion, integrity verification, resumable uploads, and canonical mono 22.05 kHz preprocessing v2.
- Leakage checks and deterministic group-aware split assignment; filename-derived descriptive artist/track/album metadata.
- Versioned codec-neutral sequence-example JSONL preparation and a bounded order-preserving token sequence packer.
- EnCodec 48 kHz discrete tokenization worker and Rust API adapter, with content-addressed FSCODEC1 token artifacts, source-stereo preservation, CPU/CUDA device selection, and live encode/decode runtime/resource telemetry.
- Versioned Full-Song causal frame-Transformer architecture contract, configuration validation, parameter/resource estimates, and read-only architecture report API.
- Safetensors Full-Song float32 artifact format (single flat parameter tensor in this migration slice), deterministic seeded initialization, SHA-256/compatibility validation, and authenticated initialize/import/validate APIs.
- EnCodec-specific FSCODEC1 validation and persisted 2-second, four-codebook training examples with BOS/EOS, masks, split isolation, conditioning, segment metadata, and recurrent-memory boundary markers.
- Optional authenticated PCM8/μ-law8 reference evaluation.
- Spectral Analysis remains the only model registered in the generic runtime/library UI. Full-Song still has a transitional experimental PyTorch training worker; its artifact format has begun migrating to Safetensors. The target is a Rust-native training/autodiff/optimizer stack and a Rust EnCodec port. It is not integrated into the generic model registry or frontend, and neural inference/decoding is not implemented.

## Explicitly on hold

- Rights clearance and provenance review.
- Reliable artist identity resolution.
- Human corpus/split review and listening-quality review.

These remain deferred by project decision and are not counted as active engineering tasks. This does not establish that any dataset is cleared for production use; use only data the operator is authorized to process.

## Guardrails

- Do not require hardware benchmarks to select or implement the codec/token representation; keep device choice configurable.
- Do not choose model parameter count before architecture, context, data, and deployment resource requirements are specified.
- Treat the dedicated Full-Song training API as experimental until the Rust-native runtime, CUDA deployment validation, and frontend lifecycle integration are complete; do not advertise Full-Song as generative until inference and codec decoding are implemented.
- Preserve Spectral Analysis compatibility and independent usability.
- Keep pretrained import limited to an explicitly supported architecture, tensor format, codec, and validation contract.


### Deployment readiness — worker packaging

- [x] Include the Python codec and Full-Song training worker scripts in the backend runtime image at the compile-time worker path (/src/python).
- [x] Install the pinned EnCodec/Safetensors worker requirements in the backend image so the existing Python-backed dataset and training endpoints can start their workers.
- [ ] Build and boot the published CUDA backend image on a supported GPU host; verify /health, authenticated dataset validation, EnCodec tokenization, and a minimal Full-Song training job end to end.
- [ ] Add a deployment smoke test to CI or the image workflow so missing runtime files/dependencies are caught before publishing.

The runtime image previously copied only the Rust executable, although codec_runtime.rs and the Full-Song job handler resolve Python scripts from CARGO_MANIFEST_DIR/python. The image now copies that directory into /src/python, installs Python 3/pip and the worker requirements, and preserves the existing operator-selected CUDA/PyTorch deployment model. This packaging change has not yet been validated by a Docker build or GPU-host smoke test. The backend still requires CUDA device 0 at startup; CPU-only server startup is not supported by this branch.
