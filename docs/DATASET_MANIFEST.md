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
