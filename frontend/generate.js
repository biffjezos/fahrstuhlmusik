// One panel generates with either trainer. A Transformer song is a job whose
// segments play as they appear; the Spectral model returns one finished file.
import { blobRequest, modelBlob, request, save } from "./http.js?v=dev";
import * as kept from "./local-models.js?v=dev";
import { $, fill, invalid, keepOnChange, on, status } from "./ui.js?v=dev";
import { duration, gpuTiles, number, tiles } from "./metrics.js?v=dev";
import { browserSong } from "./browser-song.js?v=dev";
import { backendOf, choiceMissing, chosen, warnFit } from "./places.js?v=dev";
import { BROWSER, chosenServer, where } from "./servers.js?v=dev";
import { keepSong } from "./music.js?v=dev";

// Where a song is made: this browser or the generation server.
const here = () => where("generate") === BROWSER;
// Whose models are listed besides the browser's own. A song made here may use
// one of the training server's.
const modelServer = () => (here() ? chosenServer("train")?.id || "generate" : "generate");

// Everything on a server goes to the generation server.
const api = (path, options) => request(path, { ...options, server: "generate" });

// What each trainer allows: its length and temperature.
const LIMITS = {
  transformer: { generateSeconds: [1, "", 30], generateTemperature: ["", "", 1] },
  spectral: { generateSeconds: [2, 600, 12], generateTemperature: [0.1, 2, 0.8] },
};
// Every segment is a 16-bit stereo WAV with this header length.
const HEADER_BYTES = 44;
// A continuous song is fetched this many seconds ahead of what plays, and
// "Save audio" holds its last hour (a segment is 0.99 s); a fixed length is
// held whole.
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
// Those this browser keeps.
let ownModels = [];
// A song asked of the server and not answered yet.
let starting = false;
// Stops what is being made in this browser; `songName` is its file name.
let stopHere = null;
let songName = "";

function buttons() {
  const transformer = trainer() === "transformer";
  const unchosen = !where("generate") || choiceMissing("generate");
  // Asking the server for a new song stops the one it is making.
  const busy = transformer ? (here() ? running : starting) : spectralBusy;
  $("generate").disabled = busy || unchosen;
  $("generateStop").disabled = !(transformer ? running : spectralBusy && stopHere);
  $("generateSave").disabled = transformer ? !segments.length : !spectralAudio;
  // A file has its own player; a song made in pieces is played from here.
  $("generatePlay").hidden = !transformer;
  $("generatePlay").disabled = !segments.length;
  $("generatePlay").textContent = audio?.state === "running" ? "Pause" : "Play";
}

// Length and temperature are kept per trainer.
const key = (field) => `generate.${trainer()}.${field.id}`;

function showLocation() {
  $("localModel").hidden = !here();
  // A song in the browser is made to the end before the page can pace it.
  if (here()) $("generateContinuous").checked = false;
  $("generateContinuous").disabled = here();
}

function showFit() {
  const modelId = $("generateModel").value;
  const onServer = trainer() === "transformer" && !here() && modelId && models.some((model) => model.model_id === modelId);
  warnFit("generateFit", "generate", onServer ? { model_id: modelId } : null);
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

// The server's and this browser's. Of two with one name the server's is meant,
// unless only the browser's is trained.
function listedModels() {
  const all = new Map(models.map((model) => [model.model_id, model]));
  for (const own of ownModels) {
    const held = all.get(own.model_id);
    if (!held || (own.trained && !held.trained)) all.set(own.model_id, own);
  }
  return [...all.values()];
}

// The server keeps its copy of a name, so this browser's cannot be sent to it.
async function toServer(model) {
  const meant = listedModels().find((entry) => entry.model_id === model);
  if (meant?.file && models.some((entry) => entry.model_id === model)) {
    throw new Error(`The server has an untrained model ${model}, so your trained one cannot be sent. Generate on This browser, or delete the server's copy once nothing is training it.`);
  }
  await kept.onServer(model, "generate");
}

function showModels() {
  const listed = listedModels();
  // Both types are listed: the model chosen says which one is at work.
  const own = listed.filter((model) => model.type === "transformer" || model.trained);
  const options = own.map((model) =>
    new Option(`${model.model_id} · ${model.trained ? "trained" : "untrained"}${model.file ? " · in this browser" : ""}`, model.model_id));
  // With several models the user picks one; a single one needs no picking.
  if (options.length > 1) options.unshift(new Option("Select a model", ""));
  fill($("generateModel"), options.length ? options : [new Option("Train a model first", "")]);
  if (followModel(listed)) return;
  showFit();
}

// Makes the chosen model's type the one at work; true if that changed it.
function followModel(listed) {
  const name = $("generateModel").value;
  const model = listed.find((entry) => entry.model_id === name);
  if (!model || model.type === trainer()) return false;
  localStorage.setItem(`generate.${model.type}.generateModel`, name);
  $("trainerChoice").value = model.type;
  $("trainerChoice").dispatchEvent(new Event("change"));
  return true;
}

for (const id of ["generateModel", "generateSeconds", "generateTemperature"]) {
  keepOnChange($(id), () => key($(id)));
}
$("generateContinuous").addEventListener("change", showTrainer);
$("generateModel").addEventListener("change", () => {
  if (!followModel(listedModels())) showFit();
});
on("cardschanged", showFit);
on("placeschanged", (step) => {
  if (step !== "generate") return;
  // Leaving the server keeps the continuous choice for the way back.
  if (!here()) $("generateContinuous").checked = localStorage.getItem("field.generateContinuous") === "true";
  showTrainer();
});
on("trainerchange", showTrainer);
async function loadModels() {
  ownModels = await kept.localModels();
  try {
    models = await request("/models", { server: modelServer() });
  } catch {
    // Not connected: Settings says why.
    models = [];
  }
  showModels();
  await findSong();
}

for (const event of ["connected", "generationconnected", "serverschanged", "modelschanged", "localmodelschanged"]) on(event, loadModels);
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

// Music goes into the library by itself, a long song also while it is made, so
// that a reload does not lose it. One save after the other, so that a part
// never replaces the whole.
let saving = Promise.resolve(true);
const SAVE_EVERY = 10;

// Whether it was kept; `name` is that of the trainer whose panel says why not.
function keep(title, made, name = "transformer") {
  saving = saving.then(async () => {
    try {
      await keepSong(`${title}.wav`, await made());
      return true;
    } catch (error) {
      status(`${name}GenerateStatus`, `Could not save the music to the library: ${error.message}. Use Save audio.`, true);
      return false;
    }
  });
  return saving;
}

const keepSoFar = () => {
  const parts = [...segments];
  return keep(songName, () => song(parts));
};

// One WAV file from the segments' samples, under the first segment's header.
async function song(parts = [...segments]) {
  const header = new Uint8Array(await parts[0].slice(0, HEADER_BYTES).arrayBuffer());
  const data = parts.map((segment) => segment.slice(HEADER_BYTES));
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
  newAudio();
}

// Silent until Play: the pieces are lined up as they come.
function newAudio() {
  audio = new AudioContext({ sampleRate: 48000 });
  audio.suspend();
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
      if (continuous && segments.length > KEPT_SEGMENTS) segments.shift();
      buttons();
      if (fetched % SAVE_EVERY === 0 && localStorage.getItem("keptSong") !== id) keepSoFar();
      await play(blob);
    }
    const load = report.state === "running" ? await gpuTiles("generate", report.backend === "cuda" ? [report.card] : []) : [];
    if (id !== job) return;
    showReport(report, load);
    const made = duration(report.seconds);
    if (report.state === "running") {
      status("transformerGenerateStatus", `Generating… ${made} ready. Seed ${report.seed}.`);
      timer = setTimeout(() => follow(id), 1000);
      return;
    }
    const failed = report.state === "failed";
    status("transformerGenerateStatus", failed ? `Generation failed: ${report.error}`
      : report.state === "interrupted" ? "The server restarted during generation."
        : `${report.state === "cancelled" ? "Stopped" : "Done"}: ${made}. Seed ${report.seed}.`, failed);
    // Once: a song deleted from the library stays deleted after a reload.
    if (segments.length && localStorage.getItem("keptSong") !== id && await keepSoFar()) localStorage.setItem("keptSong", id);
    finished();
  } catch (error) {
    status("transformerGenerateStatus", `${error.message} Retrying…`, true);
    timer = setTimeout(() => follow(id), 3000);
  }
}

// A song the server is making that this page lost, as after a reload: it is
// shown again, so that it can be heard and stopped.
async function findSong() {
  if (running || here()) return;
  let report;
  try {
    report = await api("/models/transformer/generation-jobs");
  } catch {
    // Not connected: Settings says why.
    return;
  }
  if (!report.job_id || running) return;
  continuous = report.continuous;
  await newSong();
  job = report.job_id;
  songName = job;
  // A continuous song keeps only what was not yet heard.
  fetched = continuous ? Math.max(0, report.segments - LEAD_SECONDS) : 0;
  buttons();
  await follow(job);
}

async function generateSong(model, seconds, temperature) {
  continuous = $("generateContinuous").checked;
  starting = true;
  status("transformerGenerateStatus", "Starting…");
  try {
    await newSong();
    const seed = $("generateSeed").value.trim();
    await toServer(model);
    const { backend, cards: [card] } = chosen("generate");
    const started = await api("/models/transformer/generate", { method: "POST", json: {
      model_id: model, backend, card, seconds: continuous ? 0 : seconds, temperature, ...(seed ? { seed: Number(seed) } : {}),
    } });
    job = started.job_id;
    songName = job;
    starting = false;
    buttons();
    await follow(job);
  } catch (error) {
    starting = false;
    status("transformerGenerateStatus", `Generation failed: ${error.message}`, true);
    finished();
  }
}

// The model to make a song from here, the one the list shows.
async function localModel(model, stopped) {
  const meant = listedModels().find((listed) => listed.model_id === model);
  const own = !meant || meant.file ? await kept.localModel(model) : null;
  const say = (message) => status(`${trainer()}GenerateStatus`, message);
  const bytes = await (own?.file ?? await modelBlob(model, {
    server: modelServer(), stopped, tell: say,
    progress: (done, total) => say(`Loading the model · ${(done / 1e6).toFixed(0)}${total ? ` of ${(total / 1e6).toFixed(0)}` : ""} MB…`),
  })).arrayBuffer();
  return { bytes, name: model };
}

// A file chosen here is loaded like any other and selected.
$("chooseModelFile").addEventListener("click", () => $("generateModelFile").click());
$("generateModelFile").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  event.target.value = "";
  if (!file) return;
  try {
    const { name, problem } = await kept.keepModel(file, (known) => confirm(`Replace the model "${known}" kept in this browser?`));
    if (!name) return;
    await loadModels();
    $("generateModel").value = name;
    if (problem) status(`${trainer()}GenerateStatus`, `${name} is loaded until this page is closed; the browser could not store it: ${problem}`, true);
  } catch (error) {
    status(`${trainer()}GenerateStatus`, error.message, true);
  }
});

async function generateHere(model, seconds, temperature) {
  continuous = false;
  status("transformerGenerateStatus", "Loading the model and EnCodec…");
  // Stop also ends the wait for the model, before anything is made.
  let given = false;
  try {
    await newSong();
    stopHere = () => {
      given = true;
      stopHere = null;
      status("transformerGenerateStatus", "Stopped.");
      finished();
    };
    buttons();
    const { bytes, name } = await localModel(model, () => given);
    if (given) return;
    const backend = backendOf("generate");
    const seed = Number($("generateSeed").value.trim() || crypto.getRandomValues(new Uint32Array(1))[0]);
    songName = `${name}-${seed}`;
    let playing = Promise.resolve();
    let report = { state: "running", seed, frames: 0, seconds: 0 };
    showReport(report);
    stopHere = browserSong(bytes, { trainer: "transformer", backend, seconds, temperature, seed }, (wav, made) => {
      segments.push(wav);
      report = { ...report, ...made };
      showReport(report);
      status("transformerGenerateStatus", `Generating here… ${duration(report.seconds)} ready. Seed ${seed}.`);
      buttons();
      if (segments.length % SAVE_EVERY === 0) keepSoFar();
      playing = playing.then(() => play(wav)).catch((error) => status("transformerGenerateStatus", `Could not play: ${error.message}`, true));
    }, (error, stopped) => {
      stopHere = null;
      showReport({ ...report, state: error ? "failed" : stopped ? "cancelled" : "completed" });
      status("transformerGenerateStatus", error ? `Generation failed: ${error}`
        : `${stopped ? "Stopped" : "Done"}: ${duration(report.seconds)}. Seed ${seed}.`, !!error);
      if (segments.length) keepSoFar();
      finished();
    }, (note) => status("transformerGenerateStatus", note));
    buttons();
  } catch (error) {
    if (given) return;
    stopHere = null;
    status("transformerGenerateStatus", `Generation failed: ${error.message}`, true);
    finished();
  }
}

function showFile(blob, seconds, began) {
  spectralAudio = blob;
  const took = (performance.now() - began) / 1000;
  URL.revokeObjectURL($("player").src);
  $("player").src = URL.createObjectURL(blob);
  tiles($("spectralGenerateMetrics"), [
    ["AUDIO MADE", duration(seconds)],
    ["TIME TAKEN", `${number(took, 1)} s`],
    ["SPEED", `${number(seconds / Math.max(took, 0.001), 1)} × real time`],
  ]);
  status("spectralGenerateStatus", "Audio is ready.");
  keep(`spectral-${new Date().toISOString().slice(0, 19).replaceAll(":", "-")}`, () => blob, "spectral");
}

async function fromServer(model, seconds, temperature) {
  await toServer(model);
  const { backend, cards: [card] } = chosen("generate");
  return blobRequest("/generate", { server: "generate", method: "POST", json: { model_id: model, backend, card, seconds, temperature } });
}

// Null if the user stops it.
async function fromHere(model, seconds, temperature) {
  const { bytes } = await localModel(model);
  return new Promise((resolve, reject) => {
    let made = null;
    stopHere = browserSong(bytes, { trainer: "spectral", backend: backendOf("generate"), seconds, temperature },
      (wav) => { made = wav; },
      (error) => {
        stopHere = null;
        if (error) reject(new Error(error));
        else resolve(made);
      });
    buttons();
  });
}

async function generateFile(model, seconds, temperature) {
  spectralBusy = true;
  buttons();
  $("spectralGenerateMetrics").replaceChildren();
  status("spectralGenerateStatus", "Generating…");
  try {
    const began = performance.now();
    const blob = await (here() ? fromHere : fromServer)(model, seconds, temperature);
    if (blob) showFile(blob, seconds, began);
    else status("spectralGenerateStatus", "Stopped.");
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
  if (!model) return status(`${name}GenerateStatus`, $("generateModel").length > 1 ? "Select a model." : "Train a model first.", true);
  const fields = [$("generateSeconds"), $("generateTemperature")].filter((field) => !field.disabled);
  if (!fields.every((field) => field.checkValidity())) return status(`${name}GenerateStatus`, "Correct the marked values first.", true);
  const start = name === "spectral" ? generateFile : here() ? generateHere : generateSong;
  if (!where("generate") || (here() && !backendOf("generate"))) return status(`${name}GenerateStatus`, "Choose where to generate and the backend.", true);
  return start(model, Number($("generateSeconds").value), Number($("generateTemperature").value));
});

$("generatePlay").addEventListener("click", async () => {
  try {
    // A finished song that was heard to its end starts over.
    if (!running && audio.currentTime >= playAt) {
      await audio.close();
      newAudio();
      for (const segment of segments) await play(segment);
    }
    await (audio.state === "running" ? audio.suspend() : audio.resume());
  } catch (error) {
    status("transformerGenerateStatus", `Could not play: ${error.message}`, true);
  }
  buttons();
});

$("generateStop").addEventListener("click", async () => {
  try {
    if (trainer() === "transformer") {
      await audio?.suspend();
      buttons();
    }
    if (stopHere) return stopHere();
    // A song made here has no job on a server.
    if (!job) return;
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
on("cardschanged", buttons);
