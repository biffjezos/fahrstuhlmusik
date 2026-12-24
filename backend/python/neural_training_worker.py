#!/usr/bin/env python3
"""Full-Song causal frame Transformer trainer.

Reads the standard Safetensors float32 format and codec-frame-examples-v1
JSONL. Optimizer state is stored as NumPy arrays (allow_pickle=False), never
as a Python pickle.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint

TENSOR_NAME = "flat_parameters_v1"
MANIFEST_KEY = "fahrstuhl_manifest"
CODEBOOKS = 4
VOCAB = 1024
BOS, EOS = 1024, 1025
DEFAULT_DECODE_SCALE = 0.1


def read_artifact(path: Path):
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        if MANIFEST_KEY not in metadata:
            raise ValueError("Safetensors file is missing the Full-Song manifest.")
        header = json.loads(metadata[MANIFEST_KEY])
        if handle.keys() != [TENSOR_NAME]:
            raise ValueError("Unexpected tensor names in Full-Song Safetensors artifact.")
    if header["format"] != "safetensors" or header["format_version"] != 1:
        raise ValueError("Unsupported Safetensors artifact version.")
    if header["codec_id"] != "facebook/encodec_48khz" or header["codec_format_version"] != 1:
        raise ValueError("Artifact codec does not match EnCodec v1.")
    if header["tensor_name"] != TENSOR_NAME or header["tensor_dtype"] != "F32":
        raise ValueError("Unsupported Full-Song tensor layout or dtype.")
    tensors = load_file(str(path), device="cpu")
    flat = tensors[TENSOR_NAME]
    if flat.dtype != torch.float32 or list(flat.shape) != header["tensor_shape"]:
        raise ValueError("Safetensors tensor shape or dtype does not match its manifest.")
    payload = flat.contiguous().numpy().astype("<f4", copy=False).tobytes()
    if len(payload) != header["payload_bytes"] or hashlib.sha256(payload).hexdigest() != header["payload_sha256"]:
        raise ValueError("Safetensors tensor digest or byte count mismatch.")
    return header, flat, 0


def write_artifact(path: Path, header: dict, weights: torch.Tensor):
    payload = weights.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().astype("<f4", copy=False).tobytes()
    header = dict(header)
    header["format"] = "safetensors"
    header["format_version"] = 1
    header["tensor_name"] = TENSOR_NAME
    header["tensor_dtype"] = "F32"
    header["tensor_shape"] = [int(weights.numel())]
    header["parameter_count"] = int(weights.numel())
    header["payload_bytes"] = len(payload)
    header["payload_sha256"] = hashlib.sha256(payload).hexdigest()
    temporary = path.with_suffix(path.suffix + ".tmp")
    save_file(
        {TENSOR_NAME: weights.detach().to(device="cpu", dtype=torch.float32).contiguous()},
        str(temporary),
        metadata={MANIFEST_KEY: json.dumps(header, separators=(",", ":"), sort_keys=True)},
    )
    os.replace(temporary, path)
    return header


def write_json(path: Path, value: dict):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, separators=(",", ":")), encoding="utf-8")
    os.replace(temporary, path)


def rms_norm(x, weight):
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6) * weight


def apply_rope(x):
    # x: [batch, heads, sequence, head_dim]
    dim = x.shape[-1]
    if dim % 2:
        raise ValueError("RoPE requires an even attention head dimension.")
    half = dim // 2
    positions = torch.arange(x.shape[-2], device=x.device, dtype=torch.float32)
    frequencies = torch.pow(10_000.0, -torch.arange(half, device=x.device, dtype=torch.float32) / max(half, 1))
    angles = positions[:, None] * frequencies[None, :]
    cos, sin = angles.cos()[None, None, :, :], angles.sin()[None, None, :, :]
    left, right = x[..., :half], x[..., half:]
    return torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)


class FrameTransformer:
    def __init__(self, flat: torch.Tensor, config: dict, device: torch.device):
        self.flat = torch.nn.Parameter(flat.to(device=device, dtype=torch.float32))
        self.config = config
        self.device = device
        self.offset = 0
        d, f, layers = config["hidden_size"], config["feed_forward_size"], config["layers"]
        self.embeddings = [self.take((VOCAB, d)) for _ in range(CODEBOOKS)]
        self.heads = [self.take((VOCAB, d)) for _ in range(CODEBOOKS)]
        self.blocks = [self.take_block(d, f) for _ in range(layers)]
        self.memory_bank = self.take((config["memory_tokens"], d))
        self.memory_block = self.take_block(d, f)
        if self.offset != self.flat.numel():
            raise ValueError("Architecture parameter layout does not match artifact tensor.")

    def take(self, shape):
        count = math.prod(shape)
        value = self.flat[self.offset:self.offset + count].view(shape)
        self.offset += count
        return value

    def take_block(self, d, f):
        return {
            "q": self.take((d, d)), "k": self.take((d, d)),
            "v": self.take((d, d)), "o": self.take((d, d)),
            "gate": self.take((f, d)), "up": self.take((f, d)),
            "down": self.take((d, f)), "norm1": self.take((d,)),
            "norm2": self.take((d,)),
        }

    def block(self, x, params):
        d, heads = self.config["hidden_size"], self.config["attention_heads"]
        head_dim = d // heads
        if head_dim % 2:
            raise ValueError("Attention head dimension must be even for RoPE.")
        b, t, _ = x.shape
        normalized = rms_norm(x, params["norm1"])
        def project(name):
            return F.linear(normalized, params[name]).view(b, t, heads, head_dim).transpose(1, 2)
        q, k, v = apply_rope(project("q")), apply_rope(project("k")), project("v")
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attended = attended.transpose(1, 2).contiguous().view(b, t, d)
        x = x + F.linear(attended, params["o"])
        normalized = rms_norm(x, params["norm2"])
        gated = F.silu(F.linear(normalized, params["gate"])) * F.linear(normalized, params["up"])
        return x + F.linear(gated, params["down"])

    def embed(self, input_ids):
        ids = torch.as_tensor(input_ids, dtype=torch.long, device=self.device).unsqueeze(0)
        books = []
        for book in range(CODEBOOKS):
            book_ids = ids[:, :, book]
            embedded = F.embedding(book_ids.clamp(max=VOCAB - 1), self.embeddings[book])
            # BOS/PAD are structural sentinels, not EnCodec codebook entries.
            books.append(torch.where((book_ids < VOCAB).unsqueeze(-1), embedded, torch.zeros_like(embedded)))
        return sum(books)

    def memory(self, state):
        """The memory tokens for the next chunk. It is computed from the previous
        chunk's state inside the next forward pass, so the update block learns."""
        if state is None:
            return self.memory_bank.unsqueeze(0)
        return self.block(state, self.memory_block)

    @staticmethod
    def next_state(memory_tokens, audio_tokens):
        state = memory_tokens + audio_tokens.mean(dim=1, keepdim=True)
        return (state * torch.rsqrt(state.square().mean(dim=-1, keepdim=True) + 1e-6)).detach()

    def forward(self, input_ids, state, memory_update_start=0):
        x = self.embed(input_ids)
        memory = self.memory(state)
        combined = torch.cat((memory, x), dim=1)
        for block in self.blocks:
            if torch.is_grad_enabled():
                # Recompute activations in the backward pass to fit 8 GB cards.
                combined = checkpoint(self.block, combined, block, use_reentrant=False)
            else:
                combined = self.block(combined, block)
        memory_tokens, audio_tokens = combined[:, :memory.shape[1]], combined[:, memory.shape[1]:]
        current_audio = audio_tokens[:, memory_update_start:]
        if current_audio.shape[1] == 0:
            raise ValueError("A training chunk must contain at least one audio frame.")
        logits = [F.linear(audio_tokens, head) for head in self.heads]
        return logits, self.next_state(memory_tokens, current_audio)


def load_examples(path: Path, split: str):
    examples = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("schema_version") != 1 or item.get("codec_id") != "facebook/encodec_48khz":
                raise ValueError("Unsupported training example schema or codec.")
            if item.get("split") == split:
                examples.append(item)
    examples.sort(key=lambda e: (e["item_id"], e["chunk_index"]))
    return examples


def save_optimizer(path: Path, optimizer, step: int):
    state = optimizer.state[optimizer.param_groups[0]["params"][0]]
    first = state.get("exp_avg", torch.zeros_like(optimizer.param_groups[0]["params"][0])).detach().cpu().numpy()
    second = state.get("exp_avg_sq", torch.zeros_like(optimizer.param_groups[0]["params"][0])).detach().cpu().numpy()
    temp = path.with_suffix(".npz.tmp")
    with temp.open("wb") as f:
        np.savez(f, step=np.asarray([step], dtype=np.int64), first=first, second=second)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def restore_optimizer(path: Path, optimizer, device):
    if not path.exists():
        return 0
    with np.load(path, allow_pickle=False) as saved:
        step = int(saved["step"][0])
        parameter = optimizer.param_groups[0]["params"][0]
        state = optimizer.state[parameter]
        state["step"] = torch.tensor(float(step))
        state["exp_avg"] = torch.as_tensor(saved["first"].copy(), device=device)
        state["exp_avg_sq"] = torch.as_tensor(saved["second"].copy(), device=device)
    return step


SETTING_LIMITS = {
    "epochs": (1, 100),
    "learning_rate": (1e-7, 1e-2),
    "checkpoint_every": (1, 100_000),
}


def read_settings(path: Path, current: dict) -> dict:
    """Settings the server may change while the job runs."""
    try:
        requested = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return current
    updated = dict(current)
    for name, (low, high) in SETTING_LIMITS.items():
        value = requested.get(name)
        if isinstance(value, (int, float)) and low <= value <= high:
            updated[name] = value if name == "learning_rate" else int(value)
    return updated


def decode_scale(examples: list) -> float:
    """Typical EnCodec segment scale of the training audio, needed to decode
    generated tokens at a sensible level."""
    scales = sorted(scale for example in examples for scale in example.get("segment_scales", []))
    return float(scales[len(scales) // 2]) if scales else DEFAULT_DECODE_SCALE


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--examples", required=True, type=Path)
    parser.add_argument("--job-dir", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=200)
    args = parser.parse_args()
    if not 1 <= args.epochs <= 100 or not 1e-7 <= args.learning_rate <= 1e-2:
        raise ValueError("Epochs or learning rate are outside supported limits.")
    for name in ("checkpoint_every",):
        low, high = SETTING_LIMITS[name]
        if not low <= getattr(args, name) <= high:
            raise ValueError(f"{name} must be between {low} and {high}.")
    args.job_dir.mkdir(parents=True, exist_ok=True)
    header, initial, _ = read_artifact(args.artifact)
    if args.resume and (args.job_dir / "checkpoint.safetensors").exists():
        header, initial, _ = read_artifact(args.job_dir / "checkpoint.safetensors")
    config = header["config"]
    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device)
    device = torch.device(device_name)
    if device.type == "cpu":
        torch.set_num_threads(max(1, int(os.environ.get("NEURAL_CPU_THREADS", "1"))))
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable in the PyTorch runtime.")
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        estimated = int(initial.numel() * 16 + config["layers"] * config["context_frames"] * config["hidden_size"] * 8)
        if estimated > free_bytes * 0.85:
            raise RuntimeError(f"GPU memory preflight failed: estimated {estimated} bytes, free {free_bytes} bytes.")
    train_examples = load_examples(args.examples, "train")
    validation_examples = load_examples(args.examples, "validation")
    if not train_examples:
        raise ValueError("No train-split EnCodec examples were found.")
    if not validation_examples:
        raise ValueError("No validation-split EnCodec examples were found.")
    model = FrameTransformer(initial, config, device)
    optimizer = torch.optim.AdamW([model.flat], lr=args.learning_rate)
    optimizer_path = args.job_dir / "optimizer-state.npz"
    if args.resume and not optimizer_path.is_file():
        raise ValueError("Cannot resume without the matching optimizer-state checkpoint.")
    step = restore_optimizer(optimizer_path, optimizer, device) if args.resume else 0
    best_validation = None
    started = time.perf_counter()
    settings_path = args.job_dir / "settings.json"
    settings = {name: getattr(args, name) for name in SETTING_LIMITS}
    header = dict(header)
    header["decode_scale"] = decode_scale(train_examples)
    progress = {"checkpoint_step": None}

    def report(state, **fields):
        write_json(args.job_dir / "status.json", {"state": state, "step": step, "device": str(device), "settings": settings, **progress, **fields})

    def save_checkpoint():
        write_artifact(args.job_dir / "checkpoint.safetensors", header, model.flat)
        save_optimizer(optimizer_path, optimizer, step)
        progress["checkpoint_step"] = step

    max_history = max(0, config["context_frames"] - config["chunk_frames"] - 1)
    total_examples = len(train_examples)
    report("running", completed_steps=0, total_steps=None, loss=None, validation_loss=None)
    try:
        epoch = 0
        while True:
            settings = read_settings(settings_path, settings)
            if epoch >= settings["epochs"]:
                break
            state_by_item = {}
            context_by_item = {}
            total_loss = 0.0
            for index, example in enumerate(train_examples):
                if (args.job_dir / "cancel").exists():
                    if step > 0:
                        save_checkpoint()
                    report("cancelled", completed_steps=epoch * total_examples + index)
                    return
                settings = read_settings(settings_path, settings)
                for group in optimizer.param_groups:
                    group["lr"] = settings["learning_rate"]
                item_id = example["item_id"]
                history = context_by_item.get(item_id, [])
                current_inputs = example["input_ids"]
                context_length = len(history)
                optimizer.zero_grad(set_to_none=True)
                logits, next_state = model.forward(history + current_inputs, state_by_item.get(item_id), context_length + 1)
                logits = [book_logits[:, context_length:, :] for book_logits in logits]
                context_by_item[item_id] = (history + current_inputs[1:])[-max_history:] if max_history else []
                mask = torch.as_tensor(example["loss_mask"], dtype=torch.float32, device=device)
                labels = torch.as_tensor(example["labels"], dtype=torch.long, device=device)
                labels = torch.where(mask.bool().unsqueeze(-1), labels, torch.zeros_like(labels))
                losses = [F.cross_entropy(logits[book].reshape(-1, VOCAB), labels[:, book], reduction="none") for book in range(CODEBOOKS)]
                loss = sum((values * mask).sum() / mask.sum().clamp_min(1.0) for values in losses) / CODEBOOKS
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss.")
                loss.backward()
                torch.nn.utils.clip_grad_norm_([model.flat], 1.0)
                optimizer.step()
                state_by_item[item_id] = next_state
                step += 1
                total_loss += float(loss.detach().cpu())
                if step % settings["checkpoint_every"] == 0:
                    save_checkpoint()
                report("running", epoch=epoch + 1, completed_steps=epoch * total_examples + index + 1,
                       total_steps=settings["epochs"] * total_examples, loss=total_loss / (index + 1),
                       elapsed_seconds=time.perf_counter() - started)
            save_checkpoint()
            # Sequential validation; memory resets at each recording.
            report("validating", epoch=epoch + 1)
            val_total = 0.0
            state_by_item = {}
            context_by_item = {}
            with torch.no_grad():
                for example in validation_examples:
                    item_id = example["item_id"]
                    history = context_by_item.get(item_id, [])
                    current_inputs = example["input_ids"]
                    context_length = len(history)
                    logits, next_state = model.forward(history + current_inputs, state_by_item.get(item_id), context_length + 1)
                    logits = [book_logits[:, context_length:, :] for book_logits in logits]
                    context_by_item[item_id] = (history + current_inputs[1:])[-max_history:] if max_history else []
                    mask = torch.as_tensor(example["loss_mask"], dtype=torch.float32, device=device)
                    labels = torch.as_tensor(example["labels"], dtype=torch.long, device=device)
                    labels = torch.where(mask.bool().unsqueeze(-1), labels, torch.zeros_like(labels))
                    values = [F.cross_entropy(logits[b].reshape(-1, VOCAB), labels[:, b], reduction="none") for b in range(CODEBOOKS)]
                    val_total += float((sum((v * mask).sum() / mask.sum().clamp_min(1.0) for v in values) / CODEBOOKS).cpu())
                    state_by_item[item_id] = next_state
            best_validation = val_total / max(len(validation_examples), 1)
            report("checkpointing", epoch=epoch + 1, loss=total_loss / total_examples, validation_loss=best_validation)
            epoch += 1
        final_path = args.job_dir / "final.safetensors"
        final_header = write_artifact(final_path, header, model.flat)
        report("completed", validation_loss=best_validation, artifact=str(final_path),
               artifact_sha256=final_header["payload_sha256"], elapsed_seconds=time.perf_counter() - started)
    except Exception as error:
        report("failed", error=str(error))
        raise


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"neural_training_worker: {exc}", file=sys.stderr)
        raise
