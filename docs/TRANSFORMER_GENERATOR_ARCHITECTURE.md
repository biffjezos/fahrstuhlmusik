# Transformer Generator Architecture v1

> The Python workers this document mentions are gone: tokenizing and training run in Rust with `hmmly-ml`. Passages about them are history.

Status: **architecture specified; initial PyTorch training runtime implemented and CPU-tested; CUDA deployment validation and inference/decoding remain outstanding**.

This document defines the first generator architecture against the selected EnCodec token contract. It is intentionally device-independent: dimensions and precision are configuration values, and the report endpoint exposes estimates without claiming a particular machine can run them.

## Model family

Use a causal decoder-only frame Transformer with a shared temporal trunk and four categorical output heads. One time step represents one EnCodec frame (150 frames/second), and each frame contains one code index from each of four residual codebooks (1,024 entries per codebook).

- **Input:** sum the four codebook-specific token embeddings to form one hidden vector per codec frame.
- **Temporal trunk:** pre-normalized Transformer blocks using RMSNorm, rotary positional embeddings, causal multi-head self-attention, and SwiGLU feed-forward layers.
- **Output:** four independent 1,024-way categorical heads predict the next frame's codebook indices. Training uses teacher-forced next-frame targets and the mean cross-entropy over codebooks.
- **Conditioning:** project global track metadata (genre, mood, key, tempo, instrumentation, and user prompt/controls when available) into the frame hidden stream. Time-aligned section controls may vary across chunks. Conditioning vocabularies and alignment are part of Milestone 1, Task 3.
- **Long-form generation:** generate in `config.chunk_frames` chunks (duration = `chunk_frames / 150` seconds for the current codec). Each chunk attends to a rolling 4,500-frame (30-second) acoustic context plus 256 recurrent memory tokens. A learned memory-update block compresses chunk information into the memory state at chunk boundaries so the model can retain arrangement context beyond the local acoustic window. The same state is carried across the complete track.
- **Sampling:** sample each codebook head at each frame using configurable temperature/top-k/top-p controls; decode the resulting ordered frame stream through the exact EnCodec codec/version recorded in the artifact.

The recurrent memory state is model state, not a second codec or an independent audio token stream. Training examples preserve song order and model-configured chunk boundaries, define BOS/EOS sentinels, next-frame labels, loss/attention masks, padding ID, and conditioning alignment. The terminal EOS sentinel is masked from the 1,024-way codebook loss. No latent memory targets are fabricated: the PyTorch training worker computes audio-conditioned memory updates and carries detached memory state across consecutive chunks. The worker is experimental; CUDA loss-reduction, restart recovery, and inference/codec decoding remain unverified or unimplemented.

## Reference configuration

The initial portable reference profile is:

| Setting | Value |
|---|---:|
| Architecture ID | `music-transformer-v1` |
| Codec | `facebook/encodec_48khz`, format v1 |
| Sample rate / channels | 48 kHz / stereo |
| Codec frame rate | 150 frames/s |
| Codebooks / vocabulary | 4 / 1,024 |
| Transformer blocks | 12 |
| Hidden size / attention heads | 768 / 12 |
| SwiGLU feed-forward width | 3,072 |
| Acoustic context | 4,500 frames (30 s) |
| Generation chunk | 300 frames (2 s) |
| Recurrent memory | 256 tokens |
| Precision | Configurable; reference default FP32 |

These dimensions are a configuration starting point, not a hardware recommendation or a fixed production model size. The API configuration can be changed within validation bounds; parameter and attention-cache estimates are calculated from the actual configuration.

## Parameter and memory accounting

The current estimator includes:
- four input embedding tables and four output projection heads;
- Q/K/V/output projections, SwiGLU projections, and RMSNorm scales for each temporal block;
- one memory-update block and its learned memory-token bank.

The K/V cache estimate uses `layers × 2 × (context_frames + memory_tokens) × hidden_size × batch_size × bytes_per_parameter`. Weight and cache estimates do not include activations, gradients, optimizer states, CUDA allocator/workspace overhead, data-loader buffers, or framework overhead. They are planning estimates, not a preflight guarantee.

## Runtime contract

`GET /models/transformer/architecture` returns the architecture ID, codec contract, reference configuration, parameter count, weight-byte estimate, single-batch K/V-cache estimate, and implementation caveats. The endpoint is descriptive and does not initialize weights or allocate device memory.

The Rust contract is `hmmly-ml`'s `GeneratorConfig` (`hmmly-ml-audio`, `config`). Its validation rejects codec and token-layout mismatches, incompatible attention dimensions and invalid chunk and context sizes. The Spectral model is a separate model type of the same library.

## Not yet implemented

- Neural tensor modules and forward/backward kernels.
- Learned memory-update operation and training-time memory-state targets.
- Dataset conditioning embeddings, chunk packing, causal masks, and padding masks.
- Optimizer, mixed-precision policy selection, training jobs, checkpoints, and recovery.
- Autoregressive sampling, EnCodec decoding integration, and generated-audio validation.

These remain subsequent Milestone 1 tasks (primarily Tasks 3–5) and Milestone 2, Task 6. Do not describe Transformer as trainable or generative until those paths exist and pass lifecycle tests.


Training and generation use the model artifact's `chunk_frames`; the codec itself remains at 150 frames per second. The UI reports duration and sequence/memory estimates from the model's actual configuration.
