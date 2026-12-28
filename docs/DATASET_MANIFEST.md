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
        "genre": "fahrstuhlmusik",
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
- Duration must be 1 ms–1 hour, sample rate 8–192 kHz, and channel count 1–2.
- Every item must declare non-empty provenance and a rights/license basis.

## Response

A valid request returns `valid: true`, item count, total declared duration,
per-split counts, and `rights_review_required: true`. Invalid JSON or metadata
returns a structured 400 error. Missing/invalid bearer credentials return 401
when API authentication is configured.


## Manifest-bound audio uploads

Submit a valid manifest to `POST /datasets/validate` first. The backend
persists that validated manifest under `DATA_DIR/datasets/manifests`. Upload
an item only when it is declared in that manifest, using the resumable upload
protocol below. The server recomputes the digest when the upload is finalized
and compares it with the item's declared digest.

The ingestion pipeline supports WAV (PCM/IEEE float), FLAC, MP3, and Ogg/Vorbis
through the `hmmly-audio` decoder (mono or stereo). It verifies the decoded sample
rate, channel count, and duration against the manifest (duration tolerance:
100 ms), consumes the full stream, and rejects unsupported codecs/containers,
truncated or malformed packets, incomplete frames, and non-finite decoded
samples. Decoding is incremental, into a temporary file beside the upload: a
recording of any length is taken, a full one is never held in memory, and only
running out of storage stops it. Verified source bytes remain unchanged and
content-addressed; the
response records the validated source metadata. This validation pass does not
rewrite or normalize the uploaded source.

## Tokenizing

Audio is tokenized while it is processed, not when training starts.
`POST /audio/{sha256}/tokens` with `{"backend": …, "card": …}` queues a stored
recording; `GET` reports `queued` (with what it waits for), `running` (with the
segments done), `done`, `failed` (with the reason) or `none`; `DELETE` stops it.
The server works on one recording at a time. A dataset item gets the tokens of
its audio from `GET /datasets/{id}/items/{item}/availability`, which answers
`available` when the item has tokens. Training refuses an item without them.

## Audio upload protocol v3

A recording is uploaded by the SHA-256 of its bytes, before any manifest
declares it.

1. Ask for the audio:

   `POST /audio/<sha256>/uploads`

   Where the server holds it already, the response is `{"stored": {…}}` with
   what the server read from it: `audio_sha256`, `bytes`, `sample_rate`,
   `channels` and `duration_ms`. Otherwise it is a session with
   `upload_version: 3`, an opaque `upload_id`, `chunk_size: 4194304` (4 MiB),
   `offset: 0`.

2. Send each chunk as raw bytes:

   `PUT /audio/<sha256>/uploads/<upload-id>/chunks`

   Include `Authorization: Bearer <API_TOKEN>` and
   `Upload-Offset: <current-byte-offset>`. Chunks must be 1–4 MiB; the final
   chunk may be smaller. The response returns the next committed offset.
   Chunks are strictly sequential. A stale or incorrect offset returns 409;
   query the session endpoint to recover the server's committed cursor.

3. To resume after a disconnect or backend restart, query:

   `GET /audio/<sha256>/uploads/<upload-id>`

   Continue from the returned offset. Session metadata and staged bytes live
   under `DATA_DIR/datasets/uploads`; writes are synced before the committed
   offset is advanced.

4. Finalize:

   `POST /audio/<sha256>/uploads/<upload-id>/complete`

   The server checks the SHA-256 of the staged bytes, decodes the whole
   recording and publishes the content-addressed object. The response is what
   it read from it.

A dataset takes a stored recording when its item is validated with
`POST /datasets/validate` and then asked for with
`GET /datasets/<dataset-id>/items/<item-id>/availability`, which checks the
declared values against the audio and writes the item's receipt.

All endpoints require the configured bearer token. Upload session paths are
validated identifiers, each session is serialized against concurrent chunk
writes. A recording has no size limit. Session expiration and
automated cleanup of abandoned sessions are not yet implemented; operators
should account for retained staging disk usage.

The upload path decodes the supported formats above; resampling for
EnCodec is a separate, versioned preparation step.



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


## Audio preparation

Training input for EnCodec is prepared with `hmmly-audio`: 48 kHz stereo float
(mono is copied to both channels), decoded from the verified source object. No
prepared audio is kept. Stored tokens record their preprocessing version and are
made again when it differs.

## Splits and file name metadata

The page prepares both before it sends the manifest, with `hmmly-media`
(`hmmly-dataset`, compiled to WebAssembly).

Splits are 80/10/10 for train, validation and test, seeded by the dataset ID,
so the same recordings give the same splits. Recordings of one
`metadata.artist_id` stay together; one without an artist ID is grouped by its
audio digest. Fewer than three such groups cannot fill all three splits, and
everything is then in `train`.

A file name of the form `Artist - Title` gives `artist_name` and `track_name`,
and where present `track_version` or `release_year`. `artist_name` only
describes; grouping uses `artist_id`. Neither step identifies artists or
verifies rights: review both in the manifest before training.

## Deleting a dataset

`DELETE /datasets/<dataset-id>` (authenticated) removes the manifest, upload
records and unfinished uploads, tokens, training examples and every source recording that
no other dataset declares. Trained models and training-job checkpoints are kept.
It returns 409 while training or other dataset work is running.

`DELETE /audio/<sha256>` removes one recording and its unfinished uploads where
no dataset declares it, and answers `{"removed": false}` where one does. The
page sends it for a recording that is removed, and for every recording it sent
when **Delete dataset from server** is used.

At start-up the server also removes files that belong to no dataset: interrupted
temporary files, and the shared audio copies, window indexes and token objects
written by earlier versions.

## EnCodec 48 kHz discrete tokenization v1

The initial learned audio representation is **Meta EnCodec 48 kHz stereo at 6 kbps** (\`facebook/encodec_48khz\`). The versioned token layout uses four residual codebooks, 1,024 entries per codebook, a 150 Hz code-frame rate, one-second codec segments, 1% segment overlap, and a per-segment normalization scale. This is a fixed representation contract; choosing CPU or CUDA is a deployment setting, not a reason to change token layout.

A training job (`POST /models/transformer/train`) tokenizes every item that has no stored tokens. It decodes each verified source while preserving mono/stereo channel layout, resamples it to 48 kHz stereo (`hmmly-audio`, which also cuts the segments), encodes each segment with `hmmly-ml`'s EnCodec encoder on the CPU, and stores versioned \`FSCODEC1\` token containers under
\`DATA_DIR/datasets/codec-tokens/<dataset-id>/encodec-48khz-6kbps-v1/<digest-prefix>/<digest>.fsc\`.
Each container has a validated JSON header and little-endian 16-bit codebook indices; per-segment normalization scales and segment frame counts are retained for decoding.

The image carries the model weights; `ENCODEC_WEIGHTS` names another copy of the same file.

**Codec channel policy:** Mono is copied to both channels; stereo inputs retain their distinct left/right channels. Inputs with more than two channels are rejected and must be explicitly converted to stereo before tokenization.

These token containers are codec-specific discrete audio tokens, but they are not yet complete generator training examples: codec-aware window boundaries, BOS/EOS policy, padding/masks, conditioning alignment, split-isolated packing, and model-ready batches remain Milestone 1, Task 3. Use only source audio that you are authorized to process. Confirm the pretrained model checkpoint's applicable usage terms for your deployment before redistribution.


## EnCodec Transformer training examples v1

The training job packs model-ready frame examples from the tokens of every item
in the manifest. Token receipts are stored per item, so tracks added later are
tokenized on their own and earlier items are reused even after their source
audio was removed. Submitting a manifest for an existing dataset adds its items
to the stored ones; an item ID cannot be reused for different audio.

Schema `encodec-frame-examples-v2` writes JSONL under `DATA_DIR/datasets/training-examples/<dataset-id>/`. Each example contains up to the model artifact's configured `chunk_frames` contiguous frames (the final example of a recording may be shorter), with four codebook indices per frame, a BOS input frame, an EOS sentinel target frame, next-frame labels, loss/attention masks, split, source/token digests, normalized conditioning metadata, codec segment boundaries, global segment starts, frame counts/scales (including segments overlapping a chunk boundary), and chunk offsets. Special IDs are BOS=1024, EOS=1025, PAD=1026; the learned codec vocabulary remains 0–1023. BOS/PAD are structural sentinels and map to fixed zero input embeddings (they do not expand the learned codebook embedding tables). The terminal EOS sentinel is masked from the 1,024-way codebook cross-entropy, because EOS is not a learned EnCodec codebook value; generation termination is controlled by the requested duration/section plan. Examples are written in train, validation, test order, and no sequence crosses a manifest split boundary.

Chunk metadata marks recurrent-memory update boundaries. The training runtime must carry learned memory state from one chunk to the next in recording order. No synthetic memory latent labels are included because those targets are produced by the model's memory-update operation. This output is a durable data contract; it is not itself a tensor batch, optimizer, or training run. Keep each recording's chunks ordered when constructing batches, and do not shuffle chunks independently when recurrent memory is enabled.


### Model-sized training chunks (examples v2)

The dataset's token files remain codec-specific and unchanged. During preparation, the backend reads the selected model artifact and cuts each recording into chunks of exactly `config.chunk_frames` where possible. A final short chunk is retained rather than dropped or padded with fake audio. Chunks may cross EnCodec segment boundaries; segment start offsets, frame counts and normalization scales are carried through for correct decoding metadata. The BOS/EOS, masks, and recurrent-memory boundaries are rebuilt for the model's chunk size. Existing `FSCODEC1` token files and trained model artifacts remain compatible; old v1 JSONL examples are not reused as model-sized v2 examples and are regenerated from the stored token files.

The codec rate is not a user-tunable training setting. `hmmly-ml-audio`'s EnCodec configuration defines 150 frames/second for this codec artifact. Changing it requires a different codec architecture/tokenization contract and model artifact, not a UI-only setting.
