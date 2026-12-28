# Transformer model specification (`music-transformer-v1`)

The implementation is `hmmly-ml`'s `hmmly-ml-audio` (CPU reference) and `hmmly-ml-audio-cuda`.

## Artifact

A safetensors file with one F32 tensor, `flat_parameters_v1`. Its metadata key
`fahrstuhl_manifest` holds JSON: `format` ("safetensors"), `format_version` (1),
`model_id`, `architecture_id`, `config`, `codec_id`, `codec_format_version` (1),
`tensor_name`, `tensor_dtype` ("F32"), `tensor_shape`, `parameter_count`,
`payload_bytes`, `payload_sha256` (of the little-endian tensor bytes),
`initialization` {`scheme`, `seed`}, and for trained models `decode_scale`.

`config`: `layers` L, `hidden_size` d, `attention_heads`, `feed_forward_size` f,
`context_frames`, `chunk_frames`, `memory_tokens` M, plus the fixed codec fields.

## Parameter layout

Consecutive row-major slices of the flat tensor, in this order:

1. 4 embedding tables, each 1024 x d
2. 4 output heads, each 1024 x d (logits = hidden · head transposed)
3. L blocks: q, k, v, o (d x d), gate, up (f x d), down (d x f), norm1, norm2 (d)
4. memory bank, M x d
5. one memory update block with the same layout as in 3

All linear maps are `y = x · Wᵀ`, without bias.

## Block

`n = x · rsqrt(mean(x²) + 1e-6) · norm` (RMSNorm). Causal multi-head
self-attention on `n` (head size d / heads, scaled dot product), residual; then
`down(silu(gate(n2)) * up(n2))`, residual.

Rotary positions on q and k: the head vector is split into a first and second
half (not interleaved); position p and index i use angle `p · 10000^(-i/half)`;
result `(left·cos − right·sin, right·cos + left·sin)`. Positions count from 0 at
the first memory token.

## Tokens and chunks

One frame is 4 EnCodec codebook IDs. The EnCodec model configuration fixes this representation at 150 frames per second. ID 1024 is BOS,
1025 EOS. BOS embeds as zero. A frame embedding is the sum of the 4 lookups.

A chunk's sequence is `[M memory tokens][history frames][BOS][chunk frames]`.
History is the frames of earlier chunks of the same recording (no BOS), at most
`context_frames - chunk_frames - 1`. The output at a position predicts the next
frame, so BOS predicts the chunk's first frame.

## Recurrent memory

The first chunk uses the memory bank as its memory tokens. After each chunk the
state is `memory_out + mean(output at the chunk's frame positions)`, then
RMS-normalized per token without weights. The next chunk's memory tokens are the
memory update block applied to that state.

## Decoding

EnCodec 48 kHz stereo, 6 kbps: segments of 150 frames decode to 48000 samples
and overlap by 480 samples. The model does not predict the per-segment scale;
use `decode_scale`, the median segment scale of the training audio (0.1 if
absent).


`chunk_frames` is a model-artifact setting. Dataset preparation uses that value for every training example, retaining a shorter final chunk. The fixed codec segment layout (150 codec frames per second, one-second segments and overlap) is independent of model chunk boundaries.
