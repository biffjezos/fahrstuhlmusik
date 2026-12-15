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
- Duration must be 1 ms–1 hour, sample rate 8–192 kHz, and channel count 1–8.
- Every item must declare non-empty provenance and a rights/license basis.

## Response

A valid request returns `valid: true`, item count, total declared duration,
per-split counts, and `rights_review_required: true`. Invalid JSON or metadata
returns a structured 400 error. Missing/invalid bearer credentials return 401
when API authentication is configured.


## Uploading audio bytes

After reviewing the manifest and rights evidence, upload each item as a raw
request body:

```http
POST /datasets/licensed-seed-corpus-v1/items/recording-a-train/audio
Authorization: Bearer <API_TOKEN>
Content-Type: audio/wav
X-Content-SHA256: <64-character SHA-256 of the exact file bytes>

<raw audio bytes>
```

The endpoint streams chunks to a temporary file while computing SHA-256,
rejects empty files and digest mismatches, and publishes verified objects under
`DATA_DIR/datasets/objects/<first-two-hex>/<sha256>`. It writes a per-item JSON
receipt under `DATA_DIR/datasets/records/<dataset-id>/<item-id>.json`.
Dataset/item IDs are strictly validated and never interpreted as filesystem
paths. Uploads are limited to 512 MiB per item.

A successful response includes the verified digest, byte count and object key.
Identical content is deduplicated. This endpoint stores bytes only: it does not
decode audio, inspect embedded metadata, prove licensing, or yet verify that
the digest matches an item in a previously submitted manifest. The receipt is
the durable link between dataset/item IDs and the verified object. Keep rights
evidence and complete human review before training.


## Manifest-bound WAV uploads

Submit a valid manifest to `POST /datasets/validate` first. The backend
persists that validated manifest under `DATA_DIR/datasets/manifests`. Upload
an item only when it is declared in that manifest. The request's
`X-Content-SHA256` must match the item's declared digest, and the server
independently recomputes the digest while streaming the body.

The current ingestion prototype deliberately accepts readable WAV files only.
It verifies the WAV sample rate, channel count and duration against the
manifest (duration tolerance: 100 ms) before publishing the object. Unsupported
or corrupt WAV data and metadata mismatches are rejected. Verified files remain
content-addressed; the response includes the observed audio metadata.

This is not yet a general-purpose decoder/resampler or a resumable upload
protocol. WAV container validation is not a substitute for listening/quality
checks, and rights declarations still require human review.
