# Model Architecture and Full-Song Generation Roadmap

## Goal

Evolve Fahrstuhlmusik into a multi-model music-generation system. Preserve the existing spectral-statistics model as a working baseline, while adding a future model that can learn a related genre blend and generate complete, coherent songs with an intentional beginning, development, transitions, and ending.

The future Full-Song Model is a separate model type. It must not silently replace, reinterpret, or invalidate existing spectral model files.

## Terminology

- **Model type**: The implementation family and its algorithms (for example, `spectral_analysis` or the future `full_song`).
- **Trained model**: A named, independently stored set of weights and metadata produced by training one model type on a particular collection.
- **Training configuration**: Model-specific preprocessing and training parameters required to interpret the trained model.
- **Training session**: One training run, with its own identity, progress, configuration, and output artifact.

The UI must distinguish choosing a model type for a new training run from choosing a particular trained model for generation.

## Delivery principles

1. Keep the existing Spectral Analysis implementation usable throughout the migration.
2. Make model type explicit in every persisted model artifact and relevant train/generate API request.
3. Route preprocessing, training, serialization, loading, and generation through the selected model type.
4. Allow multiple trained models of the same or different types to coexist.
5. Importing a model adds a new library entry; it must never silently overwrite an existing model.
6. Validate imported files and reject unknown or incompatible model types with actionable UI errors.
7. Commit each independently reviewable step. Keep pull requests focused and based on the preceding feature branch until earlier dependency PRs are merged.
8. Do not describe the Full-Song Model as ready to train until its complete training, persistence, loading, and generation paths exist and have been tested.

## Implementation plan

### Step 1 — Typed model contract and registry foundation

- Define a versioned model-file envelope with `format_version`, unique `model_id`, `type`, human-readable `name`, model-specific training/preprocessing metadata, and model-specific weights or payload.
- Define stable model type identifiers, initially `spectral_analysis`; reserve `full_song` for the future implementation.
- Add a backend registry/factory that resolves a model type to its implementation.
- Adapt the existing spectral implementation to the contract without changing the meaning of its learned weights.
- Validate missing fields, unsupported format versions, and unknown model types.
- Add serialization/deserialization tests and compatibility coverage for existing spectral artifacts.

**Acceptance criteria:** Existing Spectral Analysis training and generation still work; saved spectral models declare `type: "spectral_analysis"`; backend dispatch is explicit; unsupported types fail clearly; no Full-Song implementation is advertised as available.

### Step 2 — Model library and non-destructive import/export

- Introduce persistent server-side storage for multiple trained model artifacts.
- Give every stored model a unique identity independent of its display name and model type.
- Add list, inspect, import, export, and select operations.
- Import validates the envelope and adds a new entry.
- Handle ID collisions safely: generate a new ID or ask for explicit replacement; never overwrite silently.
- Show name, type, training configuration, creation time, and dataset/source description where available.
- Add model-library UI with clear empty, loading, error, and success states.

**Acceptance criteria:** Multiple Spectral Analysis models coexist; importing a second model does not alter the first; export/import preserves type and metadata; generation selects a specific trained model, not merely a model type.

### Step 3 — Model-type-aware UI and API contracts

- Add a model-type selector for starting a training session and a separate trained-model selector for generation.
- Expose model-type capabilities and required preprocessing configuration from the backend.
- Include model type and training-session identity in training requests.
- Include the selected trained-model identity in generation requests.
- Separate common settings from model-specific settings.
- Present reserved/unavailable model types as unavailable rather than selectable.

**Acceptance criteria:** Client preprocessing and backend training agree on model type; backend validates request/session/artifact consistency; existing spectral workflow remains accessible.

### Step 4 — Model-specific preprocessing and training sessions

- Move preprocessing configuration behind model-type-specific definitions.
- Keep current spectral preprocessing inside the Spectral Analysis implementation.
- Define training-session lifecycle: creation, progress, cancellation/error state, and final artifact registration.
- Validate each batch against its session's model type and configuration.
- Define resource limits and backpressure for large batches; do not rely solely on a very large HTTP body limit.
- Test batching, session isolation, invalid configuration, interrupted runs, and finalization.

**Acceptance criteria:** Each model type receives its expected representation; sessions cannot mix batches or weights; each completed run registers a new model without replacing another.

### Step 5 — Full-Song Model design and implementation

- Specify a sequence/temporal architecture suited to the available training data and compute budget.
- Learn both local musical continuity and long-range structure; short-window plausibility alone is insufficient.
- Represent song-level progression: opening, development, transitions, variation, and ending.
- Define genre-mix conditioning and dataset preparation requirements.
- Implement model-specific preprocessing, training, checkpointing, serialization, loading, and generation.
- Add reproducible tests where practical and quality-evaluation procedures for long-form audio.
- Document architecture and resource requirements; avoid promising duration or quality before benchmarks.

**Acceptance criteria:** A user can train and save a `full_song` model from a documented dataset format; reload it from its artifact; and generate complete long-form output. Evaluation examples demonstrate intentional beginnings, sustained development, coherent transitions, and endings. Existing spectral models remain usable.

### Step 6 — Full-Song user experience and visual polish

- Add clear model cards showing model type, trained-model name, dataset/genre description, and status.
- Provide distinct training and generation workflows with progress and actionable errors.
- Make selected model and capabilities obvious before generation.
- Improve visual hierarchy, spacing, responsive behavior, and accessible control states.
- Use project-owned artwork or newly created, appropriately licensed visual assets where they improve the experience; keep controls and important information as real UI, not baked into images.
- Include useful empty states and explain model-specific settings in plain language.

**Acceptance criteria:** Users can identify which model type they are training and which trained model they are generating with; the UI communicates unsupported, incomplete, or resource-intensive operations before starting; core workflows work on narrow and wide screens and with keyboard navigation.

### Step 7 — Release readiness

- Run frontend lint/syntax checks and all available frontend tests.
- Run Rust formatting, tests, and build checks.
- Run CUDA compilation and GPU tests where supported; document unavailable hardware checks.
- Test import/export, ID collision behavior, multi-model coexistence, and backward compatibility.
- Perform an end-to-end train → save → reload → generate test for each model type.
- Verify Full-Song generation creates a complete output and reports progress/failures correctly.
- Open a non-draft PR for the Full-Song Model only when its implementation is genuinely trainable end to end and checks/results are recorded.

## Proposed typed model envelope

Illustrative outer contract only; internal weights remain model-type-specific:

```json
{
  "format_version": 1,
  "model_id": "unique-model-identifier",
  "type": "spectral_analysis",
  "name": "Trip-Hop Spectral Model",
  "created_at": "2026-01-01T00:00:00Z",
  "training": {
    "sample_rate": 22050,
    "fft_size": 1024,
    "hop_size": 256
  },
  "weights": {}
}
```

The future `full_song` artifact will use the same outer envelope but its own training metadata and payload schema. Increment the format version when an incompatible envelope-level change is made.

## Pull-request and readiness policy

- Land the roadmap and foundational changes in small commits.
- Keep dependent PRs based on the preceding feature branch while prerequisite PRs remain unmerged; retarget after dependencies land.
- Do not merge automatically.
- Open the Full-Song Model PR as ready for review only after Step 7 checks are complete. If code exists but required training or hardware validation is unavailable, use a draft PR and state exactly what remains unverified.

## Current status

- [x] Roadmap recorded in the repository.
- [ ] Typed model envelope and registry (implementation present; build/test validation pending).
- [ ] Multi-model storage and non-destructive import/export (implementation present; build/test validation pending).
- [x] Model-type-aware UI and API (implementation committed on `feature/model-type-aware-api`; validation pending).
- [ ] Model-specific preprocessing and training sessions.
- [ ] Full-Song Model implementation.
- [ ] End-to-end training and generation validation.
- [ ] Ready-for-review Full-Song Model PR.


## Compute budget and model-capacity policy

The backend is expected to have a minimum GPU budget of approximately 2–3 TFLOPS, with likely deployments around 7–12 TFLOPS. Training jobs may run for hours, and that duration is acceptable within the project's budget.

- Do not impose an arbitrary small parameter-count or model-size ceiling merely to shorten training.
- Select the Full-Song Model's capacity based on the requirements for studio-quality long-form music, dataset scale/diversity, temporal context, memory footprint, and measured training/inference throughput.
- Plan for long-running jobs from the start: resumable checkpoints, periodic durable saves, progress reporting, failure recovery, and explicit GPU-memory estimates.
- Benchmark on the minimum supported GPU as well as a likely 7–12 TFLOPS deployment. Use gradient accumulation, chunking, mixed precision, or other memory strategies where appropriate without silently reducing the intended model capacity.
- TFLOPS alone does not determine model size or audio quality. GPU architecture, VRAM, memory bandwidth, precision, kernel efficiency, data pipeline, and sequence length also matter. Confirm actual hardware specifications before committing to a concrete parameter count.
- Treat quality evaluation on complete generated songs as a release criterion; parameter count by itself is not evidence of studio quality.


## Step 2 implementation notes

The current model-library feature branch adds a filesystem-backed artifact library under `DATA_DIR/models`, with one versioned JSON artifact per model ID. The API supports listing lightweight metadata, importing a new artifact, exporting an artifact by ID, saving a named snapshot of the active trained model, activating a stored spectral model, and deleting an inactive model. Imports are create-only and return a conflict for an existing ID; path-like IDs are rejected. The selected model ID is persisted in the compatibility active-model file and restored on restart. Legacy `/model` endpoints remain available.

The frontend now includes model-library listing, import/export, save-as-new snapshots, activation, and deletion. The Full-Song model remains unavailable until its implementation exists. Rust/CUDA build and runtime checks are still pending; these changes must not be treated as validated until those checks run.


## Step 3 implementation notes

The model-type-aware feature branch adds a backend capability catalog that reports the executable Spectral Analysis type and the reserved Full-Song type as unavailable. Capabilities include Spectral Analysis preprocessing defaults. Training clients create a typed training session before uploading batches; every batch carries both the selected model type and session ID, and the backend checks that the session, active trained-model identity, and spectral frame dimensions agree. Generation requests identify the selected trained model ID, which the backend verifies against the active model. The UI now has separate model-type and trained-model selectors; unavailable types are shown disabled with an explanation. Common batch/generation settings are separated from Spectral Analysis-specific preprocessing settings.

The current spectral synthesis kernel supports 22.05 kHz output and derives its hop size as FFT size / 4. The API therefore rejects preprocessing configurations it cannot honor instead of silently training incompatible representations. Step 3 code has been committed. Automated Rust unit tests and frontend syntax checks are wired into CI; CUDA runtime validation remains a deployment/GPU-host check. Training-session lifecycle management and durable per-session progress remain Step 4 work.


## Next delivery plan — Full-Song model initialization and training workflow

This plan extends the existing Steps 1–7. It describes the next three implementation steps for the user-facing workflow and the executable Full-Song model path. The target is a metadata-conditioned, long-form music generator capable of learning song-level progression and local musical detail in one generative model. This is an engineering target, not a guarantee of studio quality; quality must be demonstrated by listening tests and repeatable evaluation.

### Step 1 — Specify the Full-Song architecture, weights format, and resource contract

- Design and implement the Full-Song generator and its audio representation for training from random initialization. No pretrained foundation model is currently part of the project, so pretrained checkpoint selection, download, and fine-tuning are explicitly out of scope until a compatible model is selected and integrated in a later phase. Choose the architecture using dataset scale, target song duration, GPU VRAM, sustained throughput, and long-context requirements; do not assume a particular parameter count before benchmarking.
- Treat the generator as one integrated model that learns musical continuity and long-range song structure. User conditioning (genre, mood, tempo, key, instruments, duration and optional text prompt) is represented as model inputs; it is not a separately trained planner. A lightweight software layer may validate and encode conditioning values, but must not hand-author the composition.
- Support random initialization for the implemented architecture. Use a documented seeded initializer and record the seed and initialization scheme in the artifact manifest. Never describe a randomly initialized checkpoint as musically capable before it has been trained. Do not expose a pretrained initialization mode until the project actually integrates and validates a compatible foundation model.
- Do not use all-zero weights as a normal initialization option: zero initialization can prevent symmetric neural-network layers from learning distinct features. Use the architecture's documented random initialization scheme and record its seed.
- Define a versioned, portable artifact manifest containing model family/type, architecture configuration, parameter count, tensor dtype, initialization scheme and seed, codec/tokenizer identity (when applicable), conditioning schema, preprocessing configuration, format version and training state. Keep optional provenance fields extensible for user-supplied pretrained checkpoints imported in the future. Store large tensor weights in a binary tensor/checkpoint format rather than JSON; keep the manifest human-readable.
- Establish supported parameter/configuration ranges only after checking the chosen model implementation, VRAM requirements, context length, precision and measured throughput. Parameter count is computed from the actual architecture configuration, not a client-side guess or hard-coded multiplier. The browser may display an estimate, while the backend independently validates the configuration and reported count.
- Document dataset requirements and metadata schema: recording identity, rights/license, sample rate, genre/subgenre, BPM, meter, key/harmony where known, instrumentation, mood, duration and optional section boundaries/labels. Split train/validation/test data by recording and preferably artist to reduce leakage. Do not assume metadata labels alone teach musical structure; complete audio and long-context training examples are essential.
- Define long-form generation strategy (context management, continuation, section-level progression, overlap/crossfade or codec-native chunking) and evaluation for complete tracks. Do not promise multi-minute coherent output until tested.

**Acceptance criteria:** An architecture decision record names the generator and audio representation to be implemented from random initialization, documents hardware requirements, defines artifact/metadata schemas, and includes reproducible parameter-count and memory-estimation methods. No pretrained mode is advertised.

### Step 2 — Build the model initializer page and downloadable model artifacts

- Add an **Initialize Model** entry/page with model-type selection. Keep Spectral Analysis available and add Full-Song only when its initializer implementation can create a valid artifact. Explain unavailable capabilities instead of presenting nonfunctional choices.
- Show model-specific settings conditionally. For Full-Song, expose only settings supported by the selected architecture (for example model size/configuration, context length, precision/dtype, codec/tokenizer, conditioning options, and initialization mode). Provide defaults and advanced/custom settings with validation and resource warnings.
- Recalculate and display parameter count, estimated weight-file size, and estimated minimum/working GPU memory whenever architecture settings change. Clearly distinguish parameter storage size from total training VRAM.
- Provide **Initialize Model** for the implemented model types. Initialize weights using the architecture's documented seeded random initializer and record the seed. A pretrained mode is not included in this delivery. Users may import their own pretrained artifacts only when they match a supported model type, architecture, tensor format and dependency contract; do not claim that arbitrary external checkpoints are compatible.
- Package the result as a downloadable artifact: manifest plus binary weights and any required tokenizer/codec configuration or explicit references to those dependencies. Ensure the artifact can be validated before download and re-imported without losing architecture or provenance metadata.
- Add safe size limits, progress, cancellation/error reporting, and clear warnings for very large downloads or configurations that exceed known hardware limits. Do not attempt to allocate billion-parameter tensors in browser memory; heavy initialization should run in an appropriate worker/server-side or streamed artifact builder. The client can calculate/display estimates and trigger the operation, but cannot realistically instantiate and serialize a multi-billion-parameter model in a normal browser tab.

**Acceptance criteria:** A user can select an implemented model type, configure valid defaults/custom settings, see an architecture-derived parameter count and resource estimate, initialize random weights, and download a portable artifact. The downloaded artifact passes validation and retains its exact configuration and initialization metadata. Full-Song is selectable only after its initializer and artifact implementation exist.

### Step 3 — Import, select, preprocess and train the selected model on the server GPU

- Extend the existing model library to store supported model artifacts and their binary checkpoint files safely. Users may upload models they have already trained, including their own pretrained models, but the backend must validate the manifest, supported architecture, tensor names/shapes/dtypes, codec/tokenizer compatibility and resource requirements before accepting or activating them. 'Upload any model' means any model matching a registered supported contract, not arbitrary opaque checkpoints. Preserve multiple models of both types; importing must never silently overwrite an existing model.
- On the Training page (currently `index`), allow the user to select and upload the downloaded model artifact. Show upload progress and register it in the server-side model library. The server must treat the uploaded artifact as the source of truth; do not trust client-reported parameter counts or configuration.
- Under **Training material**, populate a trained-model selector from the server library. Selecting a model determines the model-specific preprocessing and training controls. Keep the model-type selector for new training/session configuration distinct from the selector for a specific uploaded/trained model.
- Implement Full-Song-specific source ingestion and preprocessing on the client or server as appropriate for the selected codec and data pipeline. Preserve source metadata and rights/provenance. Validate audio formats, duration, sample rate, channel handling, tokenization and sequence lengths; support batching/streaming so large corpora do not require one enormous request or browser-memory allocation.
- Create a training session tied to the exact selected model ID, model type, artifact revision and preprocessing configuration. Reject batches for a different model/session or incompatible representation.
- Implement actual GPU training for the selected Full-Song architecture, including mixed precision where supported, gradient accumulation, memory-aware batching, resumable checkpoints, periodic durable saves, progress reporting, cancellation, failure recovery and clear CUDA/device errors. Imported user models may be continued/fine-tuned only when their registered architecture explicitly supports loading and training; report their origin and training state in the UI and logs.
- Save checkpoints and completed models back into the model library as new revisions/artifacts without corrupting the imported starting checkpoint. Expose training status, validation metrics and generation readiness.
- Keep Spectral Analysis behavior and existing model files backward-compatible. Do not mark Full-Song training/generation supported until its real implementation is wired end to end.

**Acceptance criteria:** A user can initialize/download a model, upload it to the server, select that exact model under Training material, preprocess and submit compatible source material, run GPU training/fine-tuning with visible progress and durable checkpoints, and reload the resulting artifact. Multiple model types and model IDs coexist. An end-to-end train → checkpoint → reload → generate test passes for Full-Song on supported hardware; any untested GPU/runtime limitation is explicitly reported.

### Important scope and feasibility notes

- "Studio-quality" is a target to evaluate, not a property conferred by a parameter count. Release claims require convincing complete-song examples, listening evaluation, and documented limitations.
- The 500-hour corpus is an experimentation resource, not a guarantee that a large model can learn convincing music from scratch. Since no foundation model is currently integrated, the first Full-Song implementation must be scoped and benchmarked as a from-scratch training system; future foundation-model support is a separate decision.
- A 5 TFLOPS peak rating is insufficient to determine feasibility. Before choosing model size or enabling training, measure GPU model, VRAM, memory bandwidth, supported precision and sustained training throughput. A model may fit for inference but not for training.
- Model initialization, upload, training and generation are separate operations and should report their own progress and errors. The initializer must not claim that a model has been trained merely because its weights have been created or downloaded.


### Scope clarification — no bundled foundation model

The current delivery does not download, bundle, or select a pretrained foundation model. The initializer creates randomly initialized weights for implemented architectures. The model-library import path may accept user-trained or user-pretrained checkpoints only when they conform to a registered, versioned artifact contract and the backend has a loader for that architecture. Unsupported third-party formats must be rejected with a clear compatibility error rather than stored as if they were trainable.

## PR #6 implementation notes — model initializer

- Added a standalone Initialize Model page for the currently executable Spectral Analysis model. It supports zero or seeded small-random initialization, exposes FFT configuration, calculates the actual spectral mean-vector parameter count and raw float32 storage size, and downloads a versioned artifact compatible with the existing model-library import endpoint.
- Full-Song remains explicitly disabled in the initializer. This is intentional: no Full-Song architecture, tensor/checkpoint format, model implementation or training backend exists yet. Enabling a dropdown option before those pieces exist would create artifacts the server cannot validate or train.
- The initializer runs in the browser only for this small spectral artifact. It does not allocate or serialize large neural-network tensors in browser memory.
- Users can import compatible model artifacts they have already pretrained using the existing Model library import workflow. The current backend only validates and executes Spectral Analysis artifacts; arbitrary external neural checkpoints are not yet supported.


## Model execution runtime abstraction

The backend now dispatches training and generation through a model-runtime registry rather than calling Spectral Analysis directly from the HTTP handlers. Each runtime owns its opaque weight validation, training operation, generation operation and output sample rate. The currently registered executable runtime is Spectral Analysis only. Adding another model family requires a runtime implementation and a corresponding artifact/preprocessing contract; Full-Song remains unavailable until those components and its actual GPU implementation exist.

The runtime abstraction is an extension point, not a claim that arbitrary external checkpoint formats can already be executed. Uploaded models must still use a model type and weight schema registered by this backend.
