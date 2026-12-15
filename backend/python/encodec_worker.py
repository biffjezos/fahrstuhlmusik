#!/usr/bin/env python3
"""EnCodec 48 kHz stereo tokenization worker.

The worker writes a small, versioned binary container rather than a pickle or
Torch checkpoint. PyTorch is installed separately for the machine's CPU/CUDA
configuration; EnCodec itself is pinned in requirements-codec.txt.
"""
from __future__ import annotations

import argparse
import json
import math
import importlib.metadata
import os
import resource
import time
import struct
import sys
from pathlib import Path

import numpy as np
import torch
import torchaudio
from encodec import EncodecModel
from encodec.utils import convert_audio

MAGIC = b"FSCODEC1"
FORMAT_VERSION = 1
MODEL_ID = "facebook/encodec_48khz"
SAMPLE_RATE = 48_000
CHANNELS = 2
CODEBOOK_SIZE = 1024
FRAME_RATE = 150
SUPPORTED_BANDWIDTHS = {3.0: 2, 6.0: 4, 12.0: 8, 24.0: 16}


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CODEC_DEVICE=cuda was requested but CUDA is unavailable.")
    return torch.device(requested)


def load_model(device: torch.device, bandwidth: float) -> EncodecModel:
    installed_version = importlib.metadata.version("encodec")
    if installed_version != "0.1.1":
        raise RuntimeError(f"Expected encodec==0.1.1, found encodec=={installed_version}.")
    if bandwidth not in SUPPORTED_BANDWIDTHS:
        raise ValueError(f"Unsupported EnCodec bandwidth {bandwidth}; choose {sorted(SUPPORTED_BANDWIDTHS)}.")
    model = EncodecModel.encodec_model_48khz()
    model.set_target_bandwidth(bandwidth)
    model.to(device)
    model.eval()
    return model


def cuda_sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _gpu_utilization(device: torch.device):
    if device.type != "cuda":
        return None
    try:
        return int(torch.cuda.utilization(device))
    except (RuntimeError, AttributeError):
        return None


def runtime_metrics(device: torch.device, started: float, audio_seconds: float, operation_seconds: float, model_load_seconds: float) -> dict:
    cuda_sync(device)
    elapsed = max(time.perf_counter() - started, 1e-9)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_bytes = int(rss if sys.platform == "darwin" else rss * 1024)
    return {
        "device_type": device.type,
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "model_load_seconds": model_load_seconds,
        "operation_seconds": operation_seconds,
        "worker_total_seconds": elapsed,
        "audio_duration_seconds": audio_seconds,
        "realtime_factor": operation_seconds / max(audio_seconds, 1e-9),
        "audio_seconds_per_wall_second": audio_seconds / elapsed,
        "peak_process_rss_bytes": peak_rss_bytes,
        "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None,
        "peak_cuda_reserved_bytes": int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else None,
        "gpu_utilization_percent": _gpu_utilization(device),
    }


def encode(args: argparse.Namespace) -> None:
    worker_started = time.perf_counter()
    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model_started = time.perf_counter()
    model = load_model(device, args.bandwidth_kbps)
    model_load_seconds = time.perf_counter() - model_started
    waveform, source_rate = torchaudio.load(args.input)
    if waveform.numel() == 0:
        raise ValueError("Input audio is empty.")
    waveform = convert_audio(waveform, source_rate, SAMPLE_RATE, CHANNELS)
    if waveform.shape[0] != CHANNELS or waveform.shape[1] == 0:
        raise ValueError("Audio conversion did not produce non-empty stereo audio.")
    cuda_sync(device)
    operation_started = time.perf_counter()
    with torch.inference_mode():
        encoded_frames = model.encode(waveform.unsqueeze(0).to(device))
    cuda_sync(device)
    operation_seconds = time.perf_counter() - operation_started

    expected_codebooks = SUPPORTED_BANDWIDTHS[args.bandwidth_kbps]
    segments = []
    payloads = []
    total_frames = 0
    for codes, scale in encoded_frames:
        if codes.ndim != 3 or codes.shape[0] != 1 or codes.shape[1] != expected_codebooks:
            raise RuntimeError("EnCodec returned an unexpected code tensor shape.")
        if scale is None or not torch.isfinite(scale).all():
            raise RuntimeError("EnCodec did not return a finite per-segment normalization scale.")
        code_array = codes[0].detach().to(device="cpu", dtype=torch.int64).numpy()
        if code_array.size == 0 or int(code_array.min()) < 0 or int(code_array.max()) >= CODEBOOK_SIZE:
            raise RuntimeError("EnCodec returned an invalid codebook index.")
        frame_count = int(code_array.shape[1])
        scale_value = float(scale.detach().to(device="cpu").reshape(-1)[0].item())
        if not math.isfinite(scale_value) or scale_value <= 0.0:
            raise RuntimeError("EnCodec returned an invalid segment scale.")
        segments.append({"frame_count": frame_count, "scale": scale_value})
        payloads.append(code_array.astype("<u2", copy=False).tobytes(order="C"))
        total_frames += frame_count

    if not segments:
        raise RuntimeError("EnCodec produced no token segments.")
    metadata = {
        "format_version": FORMAT_VERSION,
        "codec_id": MODEL_ID,
        "codec_package": "encodec==0.1.1",
        "sample_rate": SAMPLE_RATE,
        "channels": CHANNELS,
        "bandwidth_kbps": args.bandwidth_kbps,
        "codebook_size": CODEBOOK_SIZE,
        "codebook_count": expected_codebooks,
        "frame_rate": FRAME_RATE,
        "segment_seconds": 1.0,
        "overlap_fraction": 0.01,
        "normalization": "per-segment-rms-scale",
        "original_sample_count": int(waveform.shape[1]),
        "segments": segments,
        "token_frame_count": total_frames,
    }
    header = json.dumps(metadata, separators=(",", ":"), sort_keys=True).encode("utf-8")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as handle:
        handle.write(MAGIC)
        handle.write(struct.pack("<I", len(header)))
        handle.write(header)
        for payload in payloads:
            handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())

    metrics = runtime_metrics(device, worker_started, waveform.shape[1] / SAMPLE_RATE, operation_seconds, model_load_seconds)
    print(json.dumps({
        "codec_id": MODEL_ID,
        "bandwidth_kbps": args.bandwidth_kbps,
        "sample_rate": SAMPLE_RATE,
        "channels": CHANNELS,
        "codebook_count": expected_codebooks,
        "codebook_size": CODEBOOK_SIZE,
        "frame_rate": FRAME_RATE,
        "segment_count": len(segments),
        "token_frame_count": total_frames,
        "original_sample_count": int(waveform.shape[1]),
        "runtime": metrics,
        "tokens_per_second": total_frames / max(operation_seconds, 1e-9),
    }, separators=(",", ":")))


def read_container(path: Path):
    with path.open("rb") as handle:
        if handle.read(len(MAGIC)) != MAGIC:
            raise ValueError("Invalid EnCodec token container magic.")
        length_bytes = handle.read(4)
        if len(length_bytes) != 4:
            raise ValueError("Truncated EnCodec token container header.")
        header_length = struct.unpack("<I", length_bytes)[0]
        if header_length == 0 or header_length > 16 * 1024 * 1024:
            raise ValueError("Invalid EnCodec token container header length.")
        metadata = json.loads(handle.read(header_length))
        if metadata.get("format_version") != FORMAT_VERSION or metadata.get("codec_id") != MODEL_ID:
            raise ValueError("Unsupported EnCodec token container version or codec.")
        codebooks = int(metadata["codebook_count"])
        if codebooks != SUPPORTED_BANDWIDTHS.get(float(metadata["bandwidth_kbps"])):
            raise ValueError("EnCodec token container codebook count does not match bandwidth.")
        frames = []
        for segment in metadata["segments"]:
            count = int(segment["frame_count"])
            scale = float(segment["scale"])
            if count <= 0 or not math.isfinite(scale) or scale <= 0.0:
                raise ValueError("Invalid EnCodec segment metadata.")
            size = codebooks * count * 2
            payload = handle.read(size)
            if len(payload) != size:
                raise ValueError("Truncated EnCodec token payload.")
            codes = np.frombuffer(payload, dtype="<u2").astype(np.int64, copy=True)
            codes = torch.from_numpy(codes.reshape(1, codebooks, count))
            scale_tensor = torch.tensor([[scale]], dtype=torch.float32)
            frames.append((codes, scale_tensor))
        if handle.read(1):
            raise ValueError("Unexpected trailing bytes in EnCodec token container.")
    return metadata, frames


def decode(args: argparse.Namespace) -> None:
    worker_started = time.perf_counter()
    metadata, encoded_frames = read_container(Path(args.input))
    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model_started = time.perf_counter()
    model = load_model(device, float(metadata["bandwidth_kbps"]))
    model_load_seconds = time.perf_counter() - model_started
    encoded_frames = [
        (codes.to(device), scale.to(device)) for codes, scale in encoded_frames
    ]
    cuda_sync(device)
    operation_started = time.perf_counter()
    with torch.inference_mode():
        waveform = model.decode(encoded_frames)
    cuda_sync(device)
    operation_seconds = time.perf_counter() - operation_started
    sample_count = int(metadata["original_sample_count"])
    waveform = waveform[0, :, :sample_count].detach().to(device="cpu", dtype=torch.float32)
    if waveform.shape[0] != CHANNELS or waveform.shape[1] != sample_count:
        raise RuntimeError("Decoded audio shape does not match the token container metadata.")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(str(output), waveform, SAMPLE_RATE)
    metrics = runtime_metrics(device, worker_started, sample_count / SAMPLE_RATE, operation_seconds, model_load_seconds)
    print(json.dumps({
        "codec_id": MODEL_ID,
        "sample_rate": SAMPLE_RATE,
        "channels": CHANNELS,
        "sample_count": sample_count,
        "runtime": metrics,
    }, separators=(",", ":")))


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    encoder = subparsers.add_parser("encode")
    encoder.add_argument("--input", required=True)
    encoder.add_argument("--output", required=True)
    encoder.add_argument("--bandwidth-kbps", type=float, choices=sorted(SUPPORTED_BANDWIDTHS), default=6.0)
    encoder.add_argument("--device", default=os.environ.get("CODEC_DEVICE", "auto"))
    decoder = subparsers.add_parser("decode")
    decoder.add_argument("--input", required=True)
    decoder.add_argument("--output", required=True)
    decoder.add_argument("--device", default=os.environ.get("CODEC_DEVICE", "auto"))
    args = parser.parse_args()
    if args.command == "encode":
        encode(args)
    else:
        decode(args)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"encodec_worker: {error}", file=sys.stderr)
        raise
