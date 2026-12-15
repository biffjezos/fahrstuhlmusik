# Model Development Plan

This file is the concise entry point for the active neural-model implementation plan. The detailed, authoritative step breakdown, acceptance criteria, completed foundation, open-task list, and deferred gates are maintained in [MODEL_DEVELOPMENT_ROADMAP.md](MODEL_DEVELOPMENT_ROADMAP.md). Update that roadmap whenever implementation status changes.

## Current stage

- **Step 1 — Representation, architecture, and data contract:** in progress.
- **Step 4 — Production data ingestion and preprocessing:** partially implemented.
- **Steps 2, 3, 5, 6, and 7:** not started.
- **Active engineering work remaining:** 9 tasks, enumerated in the authoritative roadmap.
- **Explicitly on hold:** rights clearance/provenance review, reliable artist identity resolution, and human corpus/split review and benchmarking.

## Latest completed milestone

The ingestion path now packet-decodes WAV, FLAC, MP3, and Ogg/Vorbis using Symphonia, validates decoded sample rate/channel count/duration and sample integrity, caps decoded staging at one hour and 2 GiB, and keeps source bytes immutable. Canonical preprocessing now uses version `mono-22050-sinc32-v2` to decode supported source formats before deterministic mono 22.05 kHz WAV conversion.

## Next engineering milestone

Strengthen preprocessing orchestration with resumable/chunked processing, bounded queues and backpressure, caching, per-item processing status, and safe expiry/garbage collection for abandoned uploads and temporary data.

Production neural codec/tokenizer selection remains pending a pinned learned codec and decoder, target-GPU measurements, and an evaluation corpus approved for that purpose. Scalar PCM8/μ-law8 measurements remain reference baselines only.
