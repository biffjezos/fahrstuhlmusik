# Dataset manifest v1

The backend accepts a versioned JSON manifest at `POST /datasets/validate`.
Send the configured API bearer token in the `Authorization` header.

This endpoint validates manifest metadata only. It does **not** upload, decode,
hash, or inspect audio files; it cannot establish that a declared license is
valid or that the submitter owns the rights. Keep source records and permission
evidence outside the manifest and complete a human rights review before training.

## Example request

```json
{
  "manifest_version": 1,
  "dataset_id": "licensed-seed-corpus-v1",
  "description": "Rights-reviewed seed corpus",
  "items": [
    {
      "item_id": "recording-a-train",
      "audio_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      "duration_ms": 180000,
      "sample_rate": 44100,
      "channels": 2,
      "split": "train",
      "provenance": "Source catalog record and permission evidence archived internally.",
      "rights_basis": "Documented direct license; see internal rights record.",
      "metadata": {
        "artist_id": "artist-catalog-001",
        "genre": "trip-hop",
        "mood": "nocturnal"
      }
    },
    {
      "item_id": "recording-b-validation",
      "audio_sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
      "duration_ms": 210000,
      "sample_rate": 48000,
      "channels": 2,
      "split": "validation",
      "provenance": "Source catalog record and permission evidence archived internally.",
      "rights_basis": "Documented direct license; see internal rights record."
    },
    {
      "item_id": "recording-c-test",
      "audio_sha256": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
      "duration_ms": 195000,
      "sample_rate": 44100,
      "channels": 2,
      "split": "test",
      "provenance": "Source catalog record and permission evidence archived internally.",
      "rights_basis": "Documented direct license; see internal rights record."
    }
  ]
}
```

The example digests are placeholders. Replace them with SHA-256 digests of the
actual source audio before using the manifest.

## Validation rules

- Manifest version must be `1`; dataset and item IDs use 1–128 ASCII letters,
  digits, hyphens, underscores, or periods (excluding `.` and `..`).
- At least one item is required in each of `train`, `validation`, and `test`.
- Item IDs must be unique. Audio digests must be 64 hexadecimal characters.
- Identical audio digests may not appear in different splits.
- When `metadata.artist_id` is supplied, all recordings with that artist ID must remain in one split. IDs are trimmed and compared case-insensitively; missing or blank IDs are ignored.
- The backend exposes `assign_splits` for deterministic, seed-based split construction. It groups known artist IDs together and falls back to source audio digest for items without an artist ID. It accepts train/validation/test ratios that must be positive, finite, and sum to 1; assignment requires at least three independent groups and guarantees at least one group per split. Larger groups are placed first and remaining groups are assigned to the split furthest below its target item count. This approximates item ratios without splitting groups. The helper does not identify artists, verify rights, or replace subsequent manifest validation.
- Duration must be 1 ms–1 hour, sample rate 8–192 kHz, and channel count 1–8.
- Every item must declare non-empty provenance and a rights/license basis.

## Response

A valid request returns `valid: true`, item count, total declared duration,
per-split counts, and `rights_review_required: true`. Invalid JSON or metadata
returns a structured 400 error. Missing/invalid bearer credentials return 401
when API authentication is configured.


## Manifest-bound audio uploads

Submit a valid manifest to `POST /datasets/validate` first. The backend
persists that validated manifest under `DATA_DIR/datasets/manifests`. Upload
an item only when it is declared in that manifest. The request's
`X-Content-SHA256` must match the item's declared digest, and the server
independently recomputes the digest while streaming the body.

The ingestion pipeline supports WAV (PCM/IEEE float), FLAC, MP3, and Ogg/Vorbis
through the packet-streaming Symphonia decoder. It verifies the decoded sample
rate, channel count, and duration against the manifest (duration tolerance:
100 ms), consumes the full stream, and rejects unsupported codecs/containers,
truncated or malformed packets, incomplete frames, and non-finite decoded
samples. Decoding is incremental and bounded to a maximum one-hour duration
(with the existing 100 ms manifest tolerance) and 2 GiB of temporary float-WAV
staging; a full recording is never retained in memory. Verified source bytes remain unchanged and content-addressed; the
response records the validated source metadata. This validation pass does not
rewrite or normalize the uploaded source.

## Resumable upload protocol v1

For large or unreliable transfers, use the session endpoints instead of the
one-shot audio POST. Sessions are bound to an item in the persisted manifest;
the manifest digest remains authoritative.

1. Create a session:

   `POST /datasets/<dataset-id>/items/<item-id>/uploads`

   The authenticated response contains `upload_version: 1`, an opaque
   `upload_id`, `chunk_size: 4194304` (4 MiB), `offset: 0`, and the
   `max_bytes: 536870912` (512 MiB).

2. Send each chunk as raw bytes:

   `PUT /datasets/<dataset-id>/items/<item-id>/uploads/<upload-id>/chunks`

   Include `Authorization: Bearer <API_TOKEN>` and
   `Upload-Offset: <current-byte-offset>`. Chunks must be 1–4 MiB; the final
   chunk may be smaller. The response returns the next committed offset.
   Chunks are strictly sequential. A stale or incorrect offset returns 409;
   query the session endpoint to recover the server's committed cursor.

3. To resume after a disconnect or backend restart, query:

   `GET /datasets/<dataset-id>/items/<item-id>/uploads/<upload-id>`

   Continue from the returned offset. Session metadata and staged bytes live
   under `DATA_DIR/datasets/uploads`; writes are synced before the committed
   offset is advanced. A process-abandoned lock is recoverable on Linux.

4. Finalize:

   `POST /datasets/<dataset-id>/items/<item-id>/uploads/<upload-id>/complete`

   Finalization streams the staged file through the same full SHA-256,
   WAV sample-payload, metadata and duration validation as the one-shot
   endpoint. Only then is the content-addressed object and durable item
   receipt published. Successful finalization removes the session staging
   directory. Failed finalization retains the session so the client can
   inspect/retry; it does not weaken the digest check.

All endpoints require the configured bearer token. Upload session paths are
validated identifiers, each session is serialized against concurrent chunk
writes, and the same 512 MiB per-item ceiling applies. Session expiration and
automated cleanup of abandoned sessions are not yet implemented; operators
should account for retained staging disk usage.

The one-shot WAV endpoint remains supported. Both upload paths decode the supported formats above; canonical resampling and
downmixing remain a separate, versioned preprocessing operation.



## Dataset ingestion status

Use the authenticated endpoint:

```http
GET /datasets/<dataset-id>/status
Authorization: Bearer <API_TOKEN>
```

The response lists each manifest item and reports `missing`, `ingested`,
`receipt_unreadable`, `receipt_invalid`, `receipt_mismatch`, `object_missing`,
`object_corrupt`, or `object_unreadable`. The backend streams each referenced
object through SHA-256 verification before counting it as ingested; it does not
load the entire recording into memory. It includes aggregate item, ingested and missing counts.
The endpoint cross-checks receipt identity, digest and expected content-addressed
object key against the manifest; it does not decode audio again or certify
audio quality or licensing. A receipt is considered ingested only while its
corresponding object exists.


## Canonical audio preprocessing v2

After a source item has been ingested, create its canonical training-audio
derivative with the authenticated endpoint:

`POST /datasets/<dataset-id>/items/<item-id>/preprocess`

The endpoint reads only the manifest-declared content-addressed source object
and independently verifies its SHA-256 before processing. It returns a
`CanonicalAudioReceipt` containing the source digest, derivative digest,
preprocessing version, frame count, duration, byte count and immutable object
key. The derivative is stored separately under
`DATA_DIR/datasets/canonical/mono-22050-sinc32-v2/objects`; the original
source object and its receipt are never rewritten.

Version `mono-22050-sinc32-v2` applies these fixed rules:

- Decode WAV, FLAC, MP3, and Ogg/Vorbis with the packet-streaming Symphonia
  decoder; reject unsupported formats, malformed packets, incomplete frames,
  and non-finite decoded samples.
- Downmix channels using the arithmetic mean, without per-recording loudness
  normalization or automatic gain.
- Resample to 22,050 Hz using a 32-tap, Hann-windowed sinc low-pass kernel.
  The cutoff is reduced for downsampling to suppress aliasing.
- Write mono, signed 16-bit PCM WAV. Output frame count is rounded to the
  nearest integer from the source frame count and sample-rate ratio.
- Clamp only at final PCM quantization; no peak normalization or compression.

The decoder processes bounded packets and caps temporary decoded staging at
2 GiB. The resampler keeps a bounded input window rather than loading the full
recording into memory. Repeated preprocessing of the same source with the same
version produces the same derivative digest. A future change to coefficients,
channel policy, quantization or output format must use a new version identifier.

This is deterministic technical preprocessing, not a codec/tokenizer or a
complete model-ready dataset pipeline. Rights review, metadata normalization,
additional source formats beyond WAV/FLAC/MP3/Ogg-Vorbis, abandoned upload
cleanup, and production neural codec evaluation remain separate work.


## Deterministic split assignment helper

The backend manifest module also exposes a deterministic split-assignment helper
for corpus preparation. It accepts a non-empty seed and positive train,
validation, and test ratios that sum to 1.0. It groups items by normalized
`metadata.artist_id`; items without a usable artist ID are grouped by their
source audio digest. Groups are assigned as indivisible units, with larger
groups placed first and seeded SHA-256 ordering used to break equal-size ties.
The helper requires at least three independent groups so all three splits can
be populated.

The helper is integrated into the authenticated corpus-preparation API:

`POST /datasets/<dataset-id>/splits/assign`

Send JSON containing a non-empty `seed` and numeric `train_ratio`,
`validation_ratio`, and `test_ratio` values (for example
`{"seed":"corpus-v1","train_ratio":0.8,"validation_ratio":0.1,"test_ratio":0.1}`).
The endpoint loads the previously validated manifest, assigns groups, validates
the resulting manifest again, and atomically persists the updated split labels.
Its response reports the seed, requested ratios, and resulting item counts.
Invalid ratios, too few independent groups, or a resulting invalid manifest
are rejected without saving a partial assignment.

This is a deterministic preparation step, not an automatic corpus approval
process. It cannot infer artist identity, resolve aliases/collaborations,
verify rights, or guarantee close item-count ratios when artist groups are
large. Review artist IDs, source/rights evidence, and resulting split counts
before training. Repeating the request with the same manifest, seed, and ratios
reproduces the same assignments.


## Filename-derived artist and title metadata

The authenticated endpoint
`POST /datasets/<dataset-id>/metadata/parse-filenames` can populate descriptive
metadata for a batch of manifest items. Each entry supplies the manifest
`item_id`, original filename, and whether the file represents a `track` or
an `album`. Example:

```json
{
  "items": [
    {"item_id":"track-001","filename":"Massive Attack - Teardrop (Live Version).flac","kind":"track"},
    {"item_id":"album-001","filename":"Portishead - Dummy Remastered (1994).wav","kind":"album"}
  ]
}
```

Track entries produce `artist_name`, `track_name`, and, when present,
`track_version` or `release_year`. Album entries produce `artist_name`,
`album_name`, and optional `album_variation` and `release_year`.
The parser accepts a filename with an extension and requires the first
` - ` separator. It handles common trailing variation labels such as
Remix, Remastered, Live, Deluxe, and Instrumental. It does not split album
audio into tracks, query external music catalogs, or infer tracklists.

Existing metadata values are preserved; parsed values only fill missing keys.
The endpoint validates and persists the updated manifest. Filename-derived
`artist_name` is descriptive metadata only and is deliberately not copied to
`artist_id`, which remains an independently supplied grouping identifier.


## Versioned sequence-example preparation v1

After the manifest has been validated, each declared source recording must be
uploaded and verified. Prepare a codec-neutral sequence-example index with the
authenticated endpoint:

`POST /datasets/<dataset-id>/examples/prepare`

The endpoint canonicalizes each verified source using
`mono-22050-sinc32-v2` (or reuses its deterministic content-addressed
 derivative), then writes a versioned JSONL index at
`DATA_DIR/datasets/examples/<dataset-id>/sequence-examples-v1.jsonl`. The
response includes the prepared examples and item/window counts. Preparation is
all-or-error: an absent, corrupt, or unsupported source prevents a successful
response; source recordings remain immutable.

Each example records the dataset/item IDs, split, source and canonical SHA-256
digests, preprocessing version, canonical object key, mono 22,050 Hz format,
total frame count, normalized conditioning metadata, and contiguous windows of
at most 10 seconds expressed as sample-frame offsets. Supported conditioning
keys are `genre`, `mood`, `key`, `instrumentation`, and `tempo_bpm`;
text values are trimmed/lowercased, while tempo must be numeric and between 20
and 300 BPM. Missing values remain absent rather than being fabricated.

**Important boundary:** these are reproducible audio-window descriptors, not
neural codec tokens, learned embeddings, or model-ready training tensors. They
provide a stable data/conditioning contract while codec/tokenizer selection is
pending. Do not feed these descriptors directly to a neural model. The JSONL
index is regenerated atomically when preparation is repeated.


## EnCodec 48 kHz discrete tokenization v1

The initial learned audio representation is **Meta EnCodec 48 kHz stereo at 6 kbps** (\`facebook/encodec_48khz\`). The versioned token layout uses four residual codebooks, 1,024 entries per codebook, a 150 Hz code-frame rate, one-second codec segments, 1% segment overlap, and a per-segment normalization scale. This is a fixed representation contract; choosing CPU or CUDA is a deployment setting, not a reason to change token layout.

Install a PyTorch/torchaudio build that matches the host machine (CPU or its installed CUDA runtime), then install the pinned worker package:

\`\`\`sh
python -m pip install -r backend/python/requirements-codec.txt
\`\`\`

The authenticated endpoint

\`POST /datasets/<dataset-id>/codec-tokens/prepare\`

decodes each verified source while preserving mono/stereo channel layout, invokes the EnCodec worker (which resamples to 48 kHz and duplicates mono only), and stores versioned \`FSCODEC1\` token containers under
\`DATA_DIR/datasets/codecs/encodec-48khz-6kbps-v1/objects/<digest-prefix>/<digest>.fsc\`.
Each container has a validated JSON header and little-endian 16-bit codebook indices; per-segment normalization scales and segment frame counts are retained for decoding. The response includes codec identity, source/decoded-codec-input/token digests, code-frame counts, segment counts, object keys, and per-item runtime telemetry. Encode and decode workers report model-load and operation wall time, total worker time, audio duration, real-time factor (operation seconds divided by audio seconds), audio-seconds per wall-second, token frames per second, peak process RSS, and selected device identity. CUDA runs additionally report peak allocated/reserved device memory and GPU utilization when the installed PyTorch backend exposes it; unavailable hardware metrics are null. The dataset response aggregates audio duration, codec operation time, and end-to-end tokenization wall time. These are measurements from actual jobs on the selected deployment, not pre-run benchmark results or codec-selection gates.

The worker uses \`encodec==0.1.1\` and automatically chooses CUDA when available, otherwise CPU. Set \`CODEC_DEVICE=cpu\`, \`CODEC_DEVICE=cuda\`, or \`CODEC_DEVICE=auto\` to override device selection; \`CODEC_PYTHON\` can select the Python executable. No comparative hardware benchmark is required to select the codec. Runtime telemetry is collected during ordinary encode/decode jobs and is informational.

**Codec channel policy:** codec tokenization decodes the verified source object directly rather than using the mono canonical derivative. Mono is duplicated to stereo by EnCodec's audio conversion; stereo inputs retain their distinct left/right channels. Inputs with more than two channels are rejected and must be explicitly converted to stereo before tokenization. The separate canonical dataset-example pipeline remains mono 22.05 kHz.

These token containers are codec-specific discrete audio tokens, but they are not yet complete generator training examples: codec-aware window boundaries, BOS/EOS policy, padding/masks, conditioning alignment, split-isolated packing, and model-ready batches remain Milestone 1, Task 3. Use only source audio that you are authorized to process. Confirm the pretrained model checkpoint's applicable usage terms for your deployment before redistribution.

## Codec candidate baseline evaluation v1

After sequence examples have been prepared and all source items are ingested, run
the authenticated reference evaluation:

`POST /datasets/<dataset-id>/codec-evaluation/run`

The endpoint verifies each manifest source through the existing canonical
preprocessing path, then measures two deterministic 8-bit waveform baselines
against the canonical mono 22.05 kHz signed-16-bit audio:

- `linear-pcm8-baseline-v1`: uniform 8-bit scalar quantization.
- `mu-law8-baseline-v1`: logarithmic 8-bit scalar companding.

Per item and candidate, the report includes nominal bitrate, encoded byte count,
signal-to-noise ratio (when defined), RMS and peak reconstruction error, and
CPU encode/decode throughput. The report records source/canonical digests and
the canonical preprocessing version so measurements can be traced to inputs.
The operation runs in a blocking worker and does not modify source or canonical
audio objects.

**Selection boundary:** these are deliberately simple scalar quantizer
baselines, not neural audio codecs, learned tokenizers, or suitable production
music representations. They establish a reproducible lower-level reference
for bitrate/distortion/throughput; they do not measure GPU codec performance,
long-context token efficiency, perceptual music quality, or decode quality of a
learned codec. Do not select a production codec or train a Full-Song model from
these results. A learned codec comparison still requires a pinned candidate,
its decoder, target-GPU measurements, and an evaluation corpus approved for
that use. Human corpus review and rights clearance remain on hold as directed.


The baseline report also streams each candidate's 8-bit token IDs through a
bounded sequence packer (maximum 4,096 tokens per sequence) and reports packed
sequence count, total packed tokens, and final partial-sequence length. The
packer preserves token order and recycles its bounded buffer; it does not yet
add model-specific BOS/EOS tokens, padding, attention masks, cross-window
concatenation, or persist token arrays. These packing metrics are context-length
planning measurements only, not a training-ready dataset.

## EnCodec Full-Song training examples v1

After `POST /datasets/<dataset-id>/codec-tokens/prepare` has produced FSCODEC1 artifacts, prepare model-ready frame examples with the authenticated endpoint:

`POST /datasets/<dataset-id>/codec-training-examples/prepare`

The JSON request supplies tokenization receipt references for the dataset: `items` is an array of objects containing `item_id`, `source_sha256`, `token_sha256`, and `token_object_key`. The backend matches each item to the validated manifest, verifies the source digest and streams the token artifact through SHA-256 before parsing. FSCODEC1 header identity, package/version, 48 kHz stereo layout, 6 kbps bandwidth, four 1,024-entry codebooks, 150 Hz frame rate, segment scales/counts, payload bounds and trailing bytes are validated. A malformed or incompatible token object fails preparation; arbitrary object paths are rejected.

Schema `encodec-frame-examples-v1` writes JSONL under `DATA_DIR/datasets/training-examples/<dataset-id>/`. Each example contains up to 300 contiguous frames (2 seconds), with four codebook indices per frame, a BOS input frame, an EOS sentinel target frame, next-frame labels, loss/attention masks, split, source/token digests, normalized conditioning metadata, codec segment boundaries, global segment starts, frame counts/scales (including segments overlapping a chunk boundary), and chunk offsets. Special IDs are BOS=1024, EOS=1025, PAD=1026; the learned codec vocabulary remains 0–1023. BOS/PAD are structural sentinels and map to fixed zero input embeddings (they do not expand the learned codebook embedding tables). The terminal EOS sentinel is masked from the 1,024-way codebook cross-entropy, because EOS is not a learned EnCodec codebook value; generation termination is controlled by the requested duration/section plan. Examples are written in train, validation, test order, and no sequence crosses a manifest split boundary.

Chunk metadata marks recurrent-memory update boundaries. The training runtime must carry learned memory state from one chunk to the next in recording order. No synthetic memory latent labels are included because those targets are produced by the model's memory-update operation. This output is a durable data contract; it is not itself a tensor batch, optimizer, or training run. Keep each recording's chunks ordered when constructing batches, and do not shuffle chunks independently when recurrent memory is enabled.