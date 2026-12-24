// One panel generates with either trainer. A Transformer song is a job whose
// segments play as they appear; the Spectral model returns one finished file.
import { blobRequest, request, save } from "./http.js?v=dev";
import { $, fill, invalid, keepOnChange, on, status } from "./ui.js?v=dev";
import { duration, gpuTiles, number, tiles } from "./metrics.js?v=dev";
import { browserSong } from "./browser-song.js?v=dev";

// Frames of audio per second, and tokens in one frame.
const FRAME_RATE = 150;
const CODEBOOKS = 4;

// Where a song can be made, and on what. `missing` says why one cannot.
const here = () => $("generateLocation").value === "browser";
const BACKENDS = {
  server: [{ id: "cuda", name: "CUDA" }],
  browser: [{ id: "cpu", name: "CPU" }, { id: "webgpu", name: "WebGPU", missing: "not available yet" }],
};

// Everything on a server goes to the generation server.
const api = (path, options) => request(path, { ...options, server: "generate" });

// What each trainer allows: its length and temperature.
const LIMITS = {
  transformer: { generateSeconds: [1, 3600, 30], generateTemperature: [0.05, 2, 1] },
  spectral: { generateSeconds: [2, 600, 12], generateTemperature: [0.1, 2, 0.8] },
};
// Every segment is a 16-bit stereo WAV with this header length.
const HEADER_BYTES = 44;
// A continuous song is fetched this many seconds ahead of what plays, and
// "Save audio" holds its last hour (a segment is 0.99 s).
const LEAD_SECONDS = 30;
const KEPT_SEGMENTS = 3637;

const trainer = () => window.Trainers.selected().id;
// The Transformer song being followed, and the Spectral file made last.
let job = null;
let segments = [];
let fetched = 0;
let continuous = false;
let audio = null;
let playAt = 0;
let timer = null;
let running = false;
let spectralAudio = null;
let spectralBusy = false;
let models = [];
// Stops the song being made in this browser; `songName` is its file name.
let stopHere = null;
let songName = "";

function buttons() {
  const transformer = trainer() === "transformer";
  $("generate").disabled = transformer ? running : spectralBusy;
  $("generateStop").disabled = !running;
  $("generateSave").disabled = transformer ? !segments.length : !spectralAudio;
}

// Length and temperature are kept per trainer.
const key = (field) => `generate.${trainer()}.${field.id}`;

// Only what exists can be chosen; the rest says why not.
function showLocation() {
  const location = $("generateLocation");
  const browser = location.querySelector('option[value="browser"]');
  browser.disabled = trainer() !== "transformer";
  browser.textContent = browser.disabled ? "This browser (Transformer only)" : "This browser";
  if (browser.disabled) location.value = "server";
  $("generateBackend").replaceChildren(...BACKENDS[location.value].map((backend) => Object.assign(
    new Option(backend.missing ? `${backend.name} (${backend.missing})` : backend.name, backend.id),
    { disabled: !!backend.missing })));
  $("localModel").hidden = !here();
  // A song in the browser is made to the end before the page can pace it.
  if (here()) $("generateContinuous").checked = false;
  $("generateContinuous").disabled = here();
}

function showTrainer() {
  showLocation();
  for (const [id, [min, max, value]] of Object.entries(LIMITS[trainer()])) {
    const field = $(id);
    Object.assign(field, { min, max });
    field.value = localStorage.getItem(key(field)) ?? value;
    invalid(field, "");
  }
  $("generateSeconds").disabled = trainer() === "transformer" && $("generateContinuous").checked;
  showModels();
  buttons();
}

function showModels() {
  const own = models.filter((model) => model.type === trainer() && (trainer() === "transformer" || model.trained));
  const options = own.map((model) =>
    new Option(`${model.model_id} · ${model.trained ? "trained" : "untrained"}`, model.model_id));
  fill($("generateModel"), options.length ? options : [new Option("Train a model first", "")]);
}

for (const id of ["generateModel", "generateSeconds", "generateTemperature"]) {
  keepOnChange($(id), () => key($(id)));
}
$("generateContinuous").addEventListener("change", showTrainer);
$("generateLocation").addEventListener("change", () => {
  // Leaving the server mode keeps the continuous choice for the way back.
  if (!here()) $("generateContinuous").checked = localStorage.getItem("field.generateContinuous") === "true";
  showTrainer();
});
on("trainerchange", showTrainer);
async function loadModels() {
  try {
    models = await api("/models");
  } catch {
    // Not connected: Settings says why.
    models = [];
  }
  showModels();
}

for (const event of ["connected", "generationconnected", "serverschanged", "modelschanged"]) on(event, loadModels);
on("viewshown", (view) => {
  if (view === "generate") loadModels();
});

async function play(blob) {
  const buffer = await audio.decodeAudioData(await blob.arrayBuffer());
  const source = audio.createBufferSource();
  source.buffer = buffer;
  source.connect(audio.destination);
  playAt = Math.max(playAt, audio.currentTime + 0.1);
  source.start(playAt);
  playAt += buffer.duration;
}

// One WAV file from the segments' samples, under the first segment's header.
async function song() {
  const header = new Uint8Array(await segments[0].slice(0, HEADER_BYTES).arrayBuffer());
  const data = segments.map((segment) => segment.slice(HEADER_BYTES));
  const bytes = data.reduce((sum, part) => sum + part.size, 0);
  const view = new DataView(header.buffer);
  view.setUint32(4, HEADER_BYTES - 8 + bytes, true);
  view.setUint32(40, bytes, true);
  return new Blob([header, ...data], { type: "audio/wav" });
}

function finished() {
  running = false;
  buttons();
}

function showReport(report, load = []) {
  tiles($("transformerGenerateMetrics"), [
    ["STATE", report.state],
    ["AUDIO MADE", duration(report.seconds)],
    ["FRAMES", number(report.frames)],
    ["TOKENS / S", number(report.tokens_per_second)],
    ["SPEED", report.realtime_factor ? `${number(report.realtime_factor, 2)} × real time` : null],
    ["ELAPSED", duration(report.elapsed_seconds)],
    ["SEED", report.seed],
    ["MATRIX MATH", report.matmul],
    ...load,
  ]);
}

// What both ways of making a song start from.
async function newSong() {
  clearTimeout(timer);
  job = null;
  segments = [];
  fetched = 0;
  running = true;
  buttons();
  $("transformerGenerateMetrics").replaceChildren();
  await audio?.close();
  // Opened on the click, so that the browser allows sound.
  audio = new AudioContext({ sampleRate: 48000 });
  playAt = 0;
}

async function follow(id) {
  if (id !== job) return;
  try {
    const report = await api(`/models/transformer/generation-jobs/${id}`);
    const due = () => !continuous || report.state !== "running" || playAt - audio.currentTime < LEAD_SECONDS;
    while (fetched < report.segments && id === job && due()) {
      const blob = await blobRequest(`/models/transformer/generation-jobs/${id}/segments/${fetched}`, { server: "generate" });
      if (id !== job) return;
      fetched += 1;
      segments.push(blob);
      if (segments.length > KEPT_SEGMENTS) segments.shift();
      buttons();
      await play(blob);
    }
    const load = report.state === "running" ? await gpuTiles("generate") : [];
    if (id !== job) return;
    showReport(report, load);
    const made = `${Math.floor(report.seconds)} s`;
    if (report.state === "running") {
      status("transformerGenerateStatus", `Generating… ${made} ready. Seed ${report.seed}.`);
      timer = setTimeout(() => follow(id), 1000);
      return;
    }
    const failed = report.state === "failed";
    status("transformerGenerateStatus", failed ? `Generation failed: ${report.error}`
      : report.state === "interrupted" ? "The server restarted during generation."
        : `${report.state === "cancelled" ? "Stopped" : "Done"}: ${made}. Seed ${report.seed}.`, failed);
    finished();
  } catch (error) {
    status("transformerGenerateStatus", `${error.message} Retrying…`, true);
    timer = setTimeout(() => follow(id), 3000);
  }
}

async function generateSong(model, seconds, temperature) {
  continuous = $("generateContinuous").checked;
  status("transformerGenerateStatus", "Starting…");
  try {
    await newSong();
    const seed = $("generateSeed").value.trim();
    const started = await api("/models/transformer/generate", { method: "POST", json: {
      model_id: model, seconds: continuous ? 0 : seconds, temperature, ...(seed ? { seed: Number(seed) } : {}),
    } });
    job = started.job_id;
    songName = job;
    await follow(job);
  } catch (error) {
    status("transformerGenerateStatus", `Generation failed: ${error.message}`, true);
    finished();
  }
}

async function generateHere(model, seconds, temperature) {
  continuous = false;
  status("transformerGenerateStatus", "Loading the model and EnCodec (76 MB the first time)…");
  try {
    await newSong();
    const file = $("generateModelFile").files[0];
    const bytes = await (file ?? await blobRequest(`/models/${encodeURIComponent(model)}/file`, { server: "generate" })).arrayBuffer();
    const seed = Number($("generateSeed").value.trim() || crypto.getRandomValues(new Uint32Array(1))[0]);
    songName = `${file ? file.name.replace(/\.safetensors$/i, "") : model}-${seed}`;
    const began = performance.now();
    let playing = Promise.resolve();
    let report = { state: "running", seed, frames: 0, seconds: 0 };
    const update = (changes) => {
      const elapsed = (performance.now() - began) / 1000;
      report = { ...report, ...changes, elapsed_seconds: elapsed };
      report.seconds = report.frames / FRAME_RATE;
      report.tokens_per_second = report.frames ? report.frames * CODEBOOKS / elapsed : null;
      report.realtime_factor = report.frames ? report.seconds / elapsed : null;
      showReport(report);
    };
    stopHere = browserSong(bytes, { seconds, temperature, seed }, (wav, frames) => {
      segments.push(wav);
      update({ frames });
      status("transformerGenerateStatus", `Generating here… ${Math.floor(report.seconds)} s ready. Seed ${seed}.`);
      buttons();
      playing = playing.then(() => play(wav)).catch((error) => status("transformerGenerateStatus", `Could not play: ${error.message}`, true));
    }, (error) => {
      stopHere = null;
      const stopped = error === undefined && report.frames < seconds * FRAME_RATE;
      update({ state: error ? "failed" : stopped ? "cancelled" : "completed" });
      status("transformerGenerateStatus", error ? `Generation failed: ${error}`
        : `${stopped ? "Stopped" : "Done"}: ${Math.floor(report.seconds)} s. Seed ${seed}.`, !!error);
      finished();
    });
    update({});
  } catch (error) {
    status("transformerGenerateStatus", `Generation failed: ${error.message}`, true);
    finished();
  }
}

async function generateFile(model, seconds, temperature) {
  spectralBusy = true;
  buttons();
  $("spectralGenerateMetrics").replaceChildren();
  status("spectralGenerateStatus", "Generating…");
  try {
    const began = performance.now();
    spectralAudio = await blobRequest("/generate", { server: "generate", method: "POST", json: { model_id: model, seconds, temperature } });
    const took = (performance.now() - began) / 1000;
    URL.revokeObjectURL($("player").src);
    $("player").src = URL.createObjectURL(spectralAudio);
    tiles($("spectralGenerateMetrics"), [
      ["AUDIO MADE", duration(seconds)],
      ["TIME TAKEN", `${number(took, 1)} s`],
      ["SPEED", `${number(seconds / Math.max(took, 0.001), 1)} × real time`],
    ]);
    status("spectralGenerateStatus", "Audio is ready.");
    // The browser may refuse to play by itself; the player stays usable.
    await $("player").play().catch(() => status("spectralGenerateStatus", "Audio is ready. Press play."));
  } catch (error) {
    status("spectralGenerateStatus", `Generation failed: ${error.message}`, true);
  } finally {
    spectralBusy = false;
    buttons();
  }
}

$("generate").addEventListener("click", () => {
  const name = trainer();
  const model = $("generateModel").value;
  const ownFile = here() && $("generateModelFile").files.length;
  if (!model && !ownFile) return status(`${name}GenerateStatus`, "Train a model first.", true);
  const fields = [$("generateSeconds"), $("generateTemperature")].filter((field) => !field.disabled);
  if (!fields.every((field) => field.checkValidity())) return status(`${name}GenerateStatus`, "Correct the marked values first.", true);
  const start = name === "spectral" ? generateFile : here() ? generateHere : generateSong;
  return start(model, Number($("generateSeconds").value), Number($("generateTemperature").value));
});

$("generateStop").addEventListener("click", async () => {
  try {
    await audio?.suspend();
    if (stopHere) return stopHere();
    await api(`/models/transformer/generation-jobs/${job}`, { method: "POST" });
  } catch (error) {
    status("transformerGenerateStatus", error.message, true);
  }
});

$("generateSave").addEventListener("click", async () => {
  const name = trainer();
  try {
    if (name === "transformer") save(await song(), `${songName}.wav`);
    else save(spectralAudio, "spectral.wav");
  } catch (error) {
    status(`${name}GenerateStatus`, `Could not save the audio: ${error.message}`, true);
  }
});

// The fields show the choice made last for this trainer.
$("generateModel").value = localStorage.getItem(key($("generateModel"))) ?? "";
showTrainer();
