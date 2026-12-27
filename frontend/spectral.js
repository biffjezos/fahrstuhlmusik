// The Spectral model: read recordings in the browser, train and generate.
import init, { spectral_frames as spectralInput } from "./pkg/audio_preprocessor.js";
import { request } from "./http.js?v=dev";
import { $, emit, on, status } from "./ui.js?v=dev";
import { getSettings } from "./settings.js?v=dev";
import { cardsMissing, chosen } from "./cards.js?v=dev";
import { onServer, saveModel } from "./local-models.js?v=dev";
import { recordingFiles } from "./datasets.js?v=dev";

// A long recording contributes at most this many frames, spread over its length.
const MAX_FRAMES_PER_FILE = 4000;
let wasm = null;
let training = false;

async function spectralFrames(file, context, { sampleRate, fftSize }) {
  const decoded = await context.decodeAudioData(await file.arrayBuffer());
  const planar = new Float32Array(decoded.length * decoded.numberOfChannels);
  for (let c = 0; c < decoded.numberOfChannels; c++) planar.set(decoded.getChannelData(c), c * decoded.length);
  // The context resamples while decoding; the library takes the step down.
  return spectralInput(planar, decoded.numberOfChannels, context.sampleRate, sampleRate, fftSize, fftSize / 4, MAX_FRAMES_PER_FILE);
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

const preprocessing = ({ sampleRate, fftSize }) => ({ sample_rate: sampleRate, fft_size: fftSize, hop_size: fftSize / 4 });

// A file of the model before any training.
$("createSpectralModel").addEventListener("click", async () => {
  if (!$("spectralModelId").reportValidity()) return status("trainStatus", "Enter a model name.", true);
  $("createSpectralModel").disabled = true;
  try {
    status("trainStatus", await saveModel($("spectralModelId").value.trim(), "spectral", () => ({ preprocessing: preprocessing(getSettings()) })));
  } catch (error) {
    status("trainStatus", error.message, true);
  }
  showButton();
});

$("train").addEventListener("click", async () => {
  const { files, without } = await recordingFiles();
  // Recordings loaded from a library hold tokens, which this model cannot use.
  const leftOut = without ? ` ${without} recording(s) from a library have no audio here and were left out.` : "";
  if (!files.length) return status("trainStatus", `Add recordings on the Recordings tab first.${leftOut}`, true);
  if (!$("spectralModelId").reportValidity()) return status("trainStatus", "Enter a model name.", true);
  const settings = getSettings();
  const bins = settings.fftSize / 2 + 1;
  training = true;
  emit("busy", { source: "spectral", running: true });
  showButton();
  $("progress").style.width = "0%";
  let sent = 0;
  try {
    const frames = await prepare(files, settings);
    const total = frames.length / bins;
    if (total < 2) throw new Error("The recordings are too short: at least two spectral frames are needed.");
    const { backend, cards: [card] } = chosen("train");
    await onServer($("spectralModelId").value.trim(), "train");
    const session = await request("/training-sessions", { method: "POST", json: {
      model_id: $("spectralModelId").value.trim(),
      backend, card,
      preprocessing: preprocessing(settings),
    } });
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
    status("trainStatus", `Training complete · ${sent} frames · ${rate()} frames/s · model version ${version}.${leftOut}`);
    emit("modelschanged");
  } catch (error) {
    status("trainStatus", `Training failed after ${sent} frames: ${error.message}`, true);
  } finally {
    training = false;
    emit("busy", { source: "spectral", running: false });
    showButton();
  }
});

const showButton = () => {
  $("train").disabled = training || cardsMissing("train");
  $("createSpectralModel").disabled = training || cardsMissing("train");
};
on("cardschanged", showButton);
showButton();
