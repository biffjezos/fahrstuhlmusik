"""CPU integration tests for the Full-Song PyTorch worker."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

import neural_training_worker as worker


class NeuralTrainingWorkerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory(prefix="full-song-worker-test-")
        self.root = Path(self.temp.name)
        self.config = {
            "architecture_id": "full-song-frame-transformer-v1",
            "codec_id": "facebook/encodec_48khz",
            "codec_format_version": 1,
            "sample_rate": 48000,
            "codebook_count": 4,
            "codebook_size": 1024,
            "code_frame_rate": 150,
            "layers": 2,
            "hidden_size": 128,
            "attention_heads": 8,
            "feed_forward_size": 256,
            "context_frames": 600,
            "chunk_frames": 300,
            "memory_tokens": 8,
            "precision": "float32",
        }
        d, f = 128, 256
        block = 4 * d * d + 3 * d * f + 2 * d
        self.parameter_count = 2 * 4 * 1024 * d + 2 * block + 8 * d + block
        flat = torch.randn(self.parameter_count, dtype=torch.float32) * 0.015
        matrix_count = 4 * d * d + 3 * d * f
        embedding_count = 2 * 4 * 1024 * d
        for start in [embedding_count, embedding_count + block, embedding_count + 2 * block + 8 * d]:
            flat[start + matrix_count:start + block] = 1.0
        self.artifact = self.root / "initial.safetensors"
        header = {
            "format": "safetensors",
            "format_version": 1,
            "model_id": "cpu-test-model",
            "architecture_id": self.config["architecture_id"],
            "config": self.config,
            "codec_id": self.config["codec_id"],
            "codec_format_version": 1,
            "tensor_name": "flat_parameters_v1",
            "tensor_dtype": "F32",
            "tensor_shape": [self.parameter_count],
            "parameter_count": self.parameter_count,
            "payload_bytes": self.parameter_count * 4,
            "payload_sha256": "",
            "initialization": {"scheme": "test-fixture", "seed": 17},
        }
        worker.write_artifact(self.artifact, header, flat)
        self.examples = self.root / "examples.jsonl"
        tokens = [[1, 2, 3, 4], [2, 3, 4, 5], [1, 2, 3, 4]]
        item = {
            "schema_version": 1,
            "codec_id": "facebook/encodec_48khz",
            "item_id": "track-a",
            "chunk_index": 0,
            "input_ids": [[worker.BOS] * 4] + tokens,
            "labels": tokens + [[worker.EOS] * 4],
            "loss_mask": [1, 1, 1, 0],
        }
        second = dict(item, chunk_index=1)
        validation = dict(item, item_id="track-val", split="validation")
        item["split"] = "train"
        second["split"] = "train"
        with self.examples.open("w", encoding="utf-8") as handle:
            for example in (item, second, validation):
                handle.write(json.dumps(example) + "\n")

    def tearDown(self):
        self.temp.cleanup()

    def run_worker(self, job_dir: Path, *extra):
        script = Path(worker.__file__)
        subprocess.run(
            [sys.executable, str(script), "--artifact", str(self.artifact),
             "--examples", str(self.examples), "--job-dir", str(job_dir),
             "--epochs", "20", "--learning-rate", "0.001", "--device", "cpu", *extra],
            check=True, text=True, timeout=180,
        )
        return json.loads((job_dir / "status.json").read_text(encoding="utf-8"))

    def test_training_reduces_loss_checkpoints_and_resumes(self):
        header, flat, _ = worker.read_artifact(self.artifact)
        model = worker.FrameTransformer(flat, self.config, torch.device("cpu"))
        example = worker.load_examples(self.examples, "validation")[0]
        with torch.no_grad():
            logits, _ = model.forward(example["input_ids"], None)
            labels = torch.tensor(example["labels"], dtype=torch.long)
            mask = torch.tensor(example["loss_mask"], dtype=torch.float32)
            labels = torch.where(mask.bool().unsqueeze(-1), labels, torch.zeros_like(labels))
            initial_loss = sum(
                (torch.nn.functional.cross_entropy(logits[b].reshape(-1, worker.VOCAB),
                 labels[:, b], reduction="none") * mask).sum() / mask.sum()
                for b in range(worker.CODEBOOKS)
            ).item() / worker.CODEBOOKS

        job = self.root / "job"
        status = self.run_worker(job)
        self.assertEqual(status["state"], "completed")
        self.assertTrue(torch.isfinite(torch.tensor(status["validation_loss"])))
        self.assertLess(status["validation_loss"], initial_loss)
        self.assertTrue((job / "checkpoint.safetensors").is_file())
        self.assertTrue((job / "optimizer-state.npz").is_file())
        resumed = self.run_worker(job, "--resume")
        self.assertEqual(resumed["state"], "completed")
        self.assertEqual(resumed["step"], 80)

    def test_cancel_request_is_observed_before_first_optimizer_step(self):
        job = self.root / "cancelled-job"
        job.mkdir()
        (job / "cancel").write_text("cancel", encoding="utf-8")
        status = self.run_worker(job)
        self.assertEqual(status["state"], "cancelled")
        self.assertEqual(status["step"], 0)


SMALL_CONFIG = {"hidden_size": 128, "attention_heads": 8, "feed_forward_size": 256, "layers": 2,
          "context_frames": 600, "chunk_frames": 300, "memory_tokens": 8, "code_frame_rate": 150}


def small_model():
    d, f = 128, 256
    block = 4 * d * d + 3 * d * f + 2 * d
    count = 2 * 4 * 1024 * d + 2 * block + 8 * d + block
    torch.manual_seed(3)
    model = worker.FrameTransformer(torch.randn(count) * 0.015, SMALL_CONFIG, torch.device("cpu"))
    model.flat.requires_grad_(False)
    return model


class MemoryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_memory_update_block_receives_gradient(self):
        model = small_model()
        model.flat.requires_grad_(True)
        model = worker.FrameTransformer(model.flat.detach().clone(), SMALL_CONFIG, torch.device("cpu"))
        ids = torch.randint(0, 1024, (10, 4)).tolist()
        _, state = model.forward(ids, None)
        logits, _ = model.forward(ids, state)
        sum(book.square().mean() for book in logits).backward()
        block = 4 * 128 * 128 + 3 * 128 * 256 + 2 * 128
        self.assertGreater(model.flat.grad[-block:].abs().sum().item(), 0.0)


class GoldenFixtureTests(unittest.TestCase):
    """The committed reference for other implementations matches the trainer."""

    def test_fixture_matches_the_trainer(self):
        import make_golden_fixture as golden
        folder = Path(__file__).with_name("fixtures")
        stored = json.loads((folder / "golden-tiny.json").read_text(encoding="utf-8"))
        _, flat, _ = worker.read_artifact(folder / "golden-tiny.safetensors")
        self.assertTrue(torch.equal(flat, golden.weights()))
        for expected, actual in zip(stored["chunks"], golden.outputs()["chunks"]):
            self.assertEqual(expected["input_ids"], actual["input_ids"])
            for key in ("last_position_logits", "next_state_first_token"):
                self.assertTrue(torch.allclose(torch.tensor(expected[key]), torch.tensor(actual[key]), atol=stored["tolerance"]))


if __name__ == "__main__":
    unittest.main()
