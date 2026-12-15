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


## Manifest-bound WAV uploads

Submit a valid manifest to `POST /datasets/validate` first. The backend
persists that validated manifest under `DATA_DIR/datasets/manifests`. Upload
an item only when it is declared in that manifest. The request's
`X-Content-SHA256` must match the item's declared digest, and the server
independently recomputes the digest while streaming the body.

The current ingestion prototype deliberately accepts WAV files only. It verifies
the WAV sample rate, channel count and duration against the manifest (duration
tolerance: 100 ms), and decodes the complete sample payload before publishing.
Supported encodings are 8/16/24/32-bit integer PCM and 32-bit IEEE float; malformed
or truncated sample data and non-finite float samples are rejected. Verified
source files remain content-addressed; the response includes the observed audio
metadata. This validation pass does not yet resample, downmix, or create a
canonical training representation.

This is not yet a general-purpose decoder/resampler or a resumable upload
protocol. WAV container validation is not a substitute for listening/quality
checks, and rights declarations still require human review.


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
