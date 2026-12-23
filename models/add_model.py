#!/usr/bin/env python3
"""Add a downloaded .safetensors model to this folder and its index.

    python3 models/add_model.py path/to/model.safetensors "Display name"

Files are split into parts below GitHub's 100 MB limit per file. The app joins
them again and checks the SHA-256.
"""
import hashlib
import json
import struct
import sys
from pathlib import Path

PART_BYTES = 90 * 1024 * 1024


def model_id(path: Path) -> str:
    with path.open("rb") as handle:
        length = struct.unpack("<Q", handle.read(8))[0]
        if not 0 < length <= 16 * 1024 * 1024:
            raise SystemExit("Not a safetensors file.")
        header = json.loads(handle.read(length))
    return json.loads(header["__metadata__"]["fahrstuhl_manifest"])["model_id"]


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    source, name = Path(sys.argv[1]), sys.argv[2]
    folder = Path(__file__).resolve().parent
    identifier = model_id(source)
    if not identifier or not all(c.isalnum() or c in "-_" for c in identifier):
        raise SystemExit("The model ID in the file is not usable as a file name.")
    digest, parts, size = hashlib.sha256(), [], 0
    for old in folder.glob(f"{identifier}.safetensors.part*"):
        old.unlink()
    with source.open("rb") as handle:
        while chunk := handle.read(PART_BYTES):
            part = f"{identifier}.safetensors.part{len(parts):02d}"
            (folder / part).write_bytes(chunk)
            parts.append(part)
            digest.update(chunk)
            size += len(chunk)
    index_path = folder / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["models"] = [m for m in index["models"] if m["id"] != identifier]
    index["models"].append({"id": identifier, "name": name, "bytes": size,
                            "sha256": digest.hexdigest(), "parts": parts})
    index_path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    print(f"Added {identifier}: {len(parts)} part(s), {size} bytes. Commit and push the models folder.")


if __name__ == "__main__":
    main()
