#!/usr/bin/env python3
"""Write a tiny synthetic model and the trainer's outputs for it, so another
implementation of the Full-Song model can check itself. No audio or user data.

    python make_golden_fixture.py fixtures
"""
import json
import sys
from pathlib import Path

import torch

import neural_training_worker as worker

CONFIG = {
    "architecture_id": "full-song-frame-transformer-v1", "codec_id": "facebook/encodec_48khz",
    "codec_format_version": 1, "sample_rate": 48000, "codebook_count": 4, "codebook_size": 1024,
    "code_frame_rate": 150, "layers": 2, "hidden_size": 16, "attention_heads": 2,
    "feed_forward_size": 32, "context_frames": 24, "chunk_frames": 8, "memory_tokens": 4,
    "precision": "float32",
}


def parameter_count() -> int:
    d, f = CONFIG["hidden_size"], CONFIG["feed_forward_size"]
    block = 4 * d * d + 3 * d * f + 2 * d
    return 2 * 4 * 1024 * d + (CONFIG["layers"] + 1) * block + CONFIG["memory_tokens"] * d


def weights() -> torch.Tensor:
    """Deterministic, so the file does not depend on a random generator."""
    index = torch.arange(parameter_count(), dtype=torch.float64)
    return (torch.sin(index * 12.9898) * 0.2).to(torch.float32)


def outputs() -> dict:
    """Two consecutive chunks: the second uses the history and memory state of the first."""
    model = worker.FrameTransformer(weights(), CONFIG, torch.device("cpu"))
    chunks = [[[(7 * frame + 11 * book + chunk) % 1024 for book in range(4)] for frame in range(8)]
              for chunk in range(2)]
    bos = [[worker.BOS] * 4]
    state, history, results = None, [], []
    with torch.no_grad():
        for frames in chunks:
            input_ids = history + bos + frames
            logits, state = model.forward(input_ids, state, len(history) + 1)
            results.append({
                "input_ids": input_ids,
                "memory_update_start": len(history) + 1,
                "last_position_logits": [book[0, -1].tolist() for book in logits],
                "next_state_first_token": state[0, 0].tolist(),
            })
            history = history + frames
    return {"tolerance": 1e-4, "chunks": results}


def main() -> None:
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    header = {"model_id": "golden-tiny", "architecture_id": CONFIG["architecture_id"], "config": CONFIG,
              "codec_id": CONFIG["codec_id"], "codec_format_version": 1,
              "initialization": {"scheme": "sin-index-fixture", "seed": 0}}
    worker.write_artifact(folder / "golden-tiny.safetensors", header, weights())
    (folder / "golden-tiny.json").write_text(json.dumps(outputs(), separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
