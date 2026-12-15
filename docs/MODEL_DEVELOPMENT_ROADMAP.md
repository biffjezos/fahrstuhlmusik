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
