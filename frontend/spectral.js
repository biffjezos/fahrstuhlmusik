// The Spectral model: read recordings in the browser, train and generate.
import init, { spectrogram } from "./pkg/audio_preprocessor.js";
import { request, blobRequest } from "./http.js?v=dev";
import { $, emit, status } from "./ui.js?v=dev";
import { getSettings } from "./settings.js?v=dev";

// A long recording contributes at most this many frames, spread over its length.
const MAX_FRAMES_PER_FILE = 4000;
let wasm = null;

async function spectralFrames(file, context, { sampleRate, fftSize }) {
  const decoded = await context.decodeAudioData(await file.arrayBuffer());
  const mono = new Float32Array(decoded.length);
  for (let c = 0; c < decoded.numberOfChannels; c++) {
    const channel = decoded.getChannelData(c);
    for (let i = 0; i < channel.length; i++) mono[i] += channel[i] / decoded.numberOfChannels;
  }
  // The context resamples while decoding; only the step down is left.
  const ratio = context.sampleRate / sampleRate;
  const resampled = new Float32Array(Math.floor(mono.length / ratio));
  for (let i = 0; i < resampled.length; i++) resampled[i] = mono[Math.floor(i * ratio)] || 0;
  return spectrogram(resampled, fftSize, fftSize / 4, MAX_FRAMES_PER_FILE).map((value) => Math.log1p(value));
}

// All recordings' frames in one array.
async function prepare(files, settings) {
  wasm ||= init();
  await wasm;
  const context = new AudioContext();
  try {
    const parts = [];
    for (const [index, file] of files.entries()) {
      status("trainStatus", `Reading ${file.name} (${index + 1}/${files.length})…`);
      parts.push(await spectralFrames(file, context, settings));
    }
    const frames = new Float32Array(parts.reduce((sum, part) => sum + part.length, 0));
    let offset = 0;
    for (const part of parts) {
      frames.set(part, offset);
      offset += part.length;
    }
    return frames;
  } finally {
    await context.close();
  }
}

$("train").addEventListener("click", async () => {
  const files = [...$("musicFiles").files];
  if (!files.length) return status("trainStatus", "Choose at least one recording.", true);
  const settings = getSettings();
  const bins = settings.fftSize / 2 + 1;
  $("train").disabled = true;
  $("progress").style.width = "0%";
  let sent = 0;
  try {
    const frames = await prepare(files, settings);
    const total = frames.length / bins;
    if (total < 2) throw new Error("The recordings are too short: at least two spectral frames are needed.");
    const active = $("trainingModelSelect").value;
    if (active) await request(`/models/${encodeURIComponent(active)}/activate`, { method: "POST" });
    const session = await request("/training-sessions", { method: "POST", json: { preprocessing: {
      sample_rate: settings.sampleRate, fft_size: settings.fftSize, hop_size: settings.fftSize / 4,
    } } });
    // Split evenly, so that no request is left with a single frame.
    const requests = Math.ceil(total / settings.batchSize);
    const size = Math.ceil(total / requests);
    let version = 0;
    const began = performance.now();
    const rate = () => Math.round(sent / Math.max(0.001, (performance.now() - began) / 1000)).toLocaleString("en");
    while (sent < total) {
      const next = Math.min(sent + size, total);
      status("trainStatus", `Training… ${sent}/${total} frames${sent ? ` · ${rate()} frames/s · model version ${version}` : ""}.`);
      const result = await request(`/training-sessions/${encodeURIComponent(session.training_session_id)}/frames`, {
        method: "POST",
        headers: { "Content-Type": "application/octet-stream" },
        body: frames.subarray(sent * bins, next * bins),
      });
      sent = next;
      version = result.version;
      $("progress").style.width = `${Math.round(sent / total * 100)}%`;
    }
    status("trainStatus", `Training complete · ${sent} frames · ${rate()} frames/s · model version ${version}.`);
    emit("modelschanged");
  } catch (error) {
    status("trainStatus", `Training failed after ${sent} frames: ${error.message}`, true);
  } finally {
    $("train").disabled = false;
  }
});

$("generate").addEventListener("click", async () => {
  const model = $("trainedModelSelect").value;
  if (!model) return status("generateStatus", "Train a model first.", true);
  $("generate").disabled = true;
  try {
    status("generateStatus", "Generating…");
    const began = performance.now();
    const { generationSeconds: seconds, temperature } = getSettings();
    const blob = await blobRequest("/generate", { method: "POST", json: { model_id: model, seconds, temperature } });
    URL.revokeObjectURL($("player").src);
    $("player").src = URL.createObjectURL(blob);
    const took = ((performance.now() - began) / 1000).toFixed(1);
    status("generateStatus", `Audio is ready: ${seconds} s made in ${took} s.`);
    // The browser may refuse to play by itself; the player stays usable.
    await $("player").play().catch(() => status("generateStatus", `Audio is ready: ${seconds} s made in ${took} s. Press play.`));
  } catch (error) {
    status("generateStatus", `Generation failed: ${error.message}`, true);
  } finally {
    $("generate").disabled = false;
  }
});
