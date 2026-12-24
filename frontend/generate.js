// One panel generates with either trainer. A Transformer song is a job whose
// segments play as they appear; the Spectral model returns one finished file.
import { request, blobRequest, save } from "./http.js?v=dev";
import { $, fill, invalid, on } from "./ui.js?v=dev";
import { duration, gpuTiles, number, tiles } from "./metrics.js?v=dev";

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
const say = (name, message, bad = false) => {
  const node = $(`${name}GenerateStatus`);
  node.textContent = message;
  node.classList.toggle("is-error", bad);
};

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

function buttons() {
  const transformer = trainer() === "transformer";
  $("generate").disabled = transformer ? running : spectralBusy;
  $("generateStop").disabled = !running;
  $("generateSave").disabled = transformer ? !segments.length : !spectralAudio;
}

// Length and temperature are kept per trainer.
const key = (field) => `generate.${trainer()}.${field.id}`;

function showTrainer() {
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

$("generateModel").addEventListener("change", () => localStorage.setItem(key($("generateModel")), $("generateModel").value));
for (const id of ["generateSeconds", "generateTemperature"]) {
  const field = $(id);
  field.addEventListener("change", () => {
    invalid(field, field.checkValidity() ? "" : field.validationMessage);
    if (field.checkValidity()) localStorage.setItem(key(field), field.value);
  });
}
$("generateContinuous").addEventListener("change", showTrainer);
on("trainerchange", showTrainer);
on("modelsloaded", (all) => {
  models = all;
  showModels();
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

async function follow(id) {
  if (id !== job) return;
  try {
    const report = await request(`/models/transformer/generation-jobs/${id}`);
    const due = () => !continuous || report.state !== "running" || playAt - audio.currentTime < LEAD_SECONDS;
    while (fetched < report.segments && id === job && due()) {
      const blob = await blobRequest(`/models/transformer/generation-jobs/${id}/segments/${fetched}`);
      if (id !== job) return;
      fetched += 1;
      segments.push(blob);
      if (segments.length > KEPT_SEGMENTS) segments.shift();
      buttons();
      await play(blob);
    }
    const load = report.state === "running" ? await gpuTiles() : [];
    if (id !== job) return;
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
    const made = `${Math.floor(report.seconds)} s`;
    if (report.state === "running") {
      say("transformer", `Generating… ${made} ready. Seed ${report.seed}.`);
      timer = setTimeout(() => follow(id), 1000);
      return;
    }
    const failed = report.state === "failed";
    say("transformer", failed ? `Generation failed: ${report.error}`
      : report.state === "interrupted" ? "The server restarted during generation."
        : `${report.state === "cancelled" ? "Stopped" : "Done"}: ${made}. Seed ${report.seed}.`, failed);
    finished();
  } catch (error) {
    say("transformer", `${error.message} Retrying…`, true);
    timer = setTimeout(() => follow(id), 3000);
  }
}

async function generateSong(model, seconds, temperature) {
  clearTimeout(timer);
  job = null;
  segments = [];
  fetched = 0;
  continuous = $("generateContinuous").checked;
  running = true;
  buttons();
  $("transformerGenerateMetrics").replaceChildren();
  say("transformer", "Starting…");
  try {
    await audio?.close();
    // Opened on the click, so that the browser allows sound.
    audio = new AudioContext({ sampleRate: 48000 });
    playAt = 0;
    const seed = $("generateSeed").value.trim();
    const started = await request("/models/transformer/generate", { method: "POST", json: {
      model_id: model, seconds: continuous ? 0 : seconds, temperature, ...(seed ? { seed: Number(seed) } : {}),
    } });
    job = started.job_id;
    await follow(job);
  } catch (error) {
    say("transformer", `Generation failed: ${error.message}`, true);
    finished();
  }
}

async function generateFile(model, seconds, temperature) {
  spectralBusy = true;
  buttons();
  $("spectralGenerateMetrics").replaceChildren();
  say("spectral", "Generating…");
  try {
    const began = performance.now();
    spectralAudio = await blobRequest("/generate", { method: "POST", json: { model_id: model, seconds, temperature } });
    const took = (performance.now() - began) / 1000;
    URL.revokeObjectURL($("player").src);
    $("player").src = URL.createObjectURL(spectralAudio);
    tiles($("spectralGenerateMetrics"), [
      ["AUDIO MADE", duration(seconds)],
      ["TIME TAKEN", `${number(took, 1)} s`],
      ["SPEED", `${number(seconds / Math.max(took, 0.001), 1)} × real time`],
    ]);
    say("spectral", "Audio is ready.");
    // The browser may refuse to play by itself; the player stays usable.
    await $("player").play().catch(() => say("spectral", "Audio is ready. Press play."));
  } catch (error) {
    say("spectral", `Generation failed: ${error.message}`, true);
  } finally {
    spectralBusy = false;
    buttons();
  }
}

$("generate").addEventListener("click", () => {
  const name = trainer();
  const model = $("generateModel").value;
  if (!model) return say(name, "Train a model first.", true);
  const fields = [$("generateSeconds"), $("generateTemperature")].filter((field) => !field.disabled);
  if (!fields.every((field) => field.checkValidity())) return say(name, "Correct the marked values first.", true);
  const start = name === "transformer" ? generateSong : generateFile;
  return start(model, Number($("generateSeconds").value), Number($("generateTemperature").value));
});

$("generateStop").addEventListener("click", async () => {
  try {
    await audio?.suspend();
    await request(`/models/transformer/generation-jobs/${job}`, { method: "POST" });
  } catch (error) {
    say("transformer", error.message, true);
  }
});

$("generateSave").addEventListener("click", async () => {
  const name = trainer();
  try {
    if (name === "transformer") save(await song(), `${job}.wav`);
    else save(spectralAudio, "spectral.wav");
  } catch (error) {
    say(name, `Could not save the audio: ${error.message}`, true);
  }
});

// The fields show the choice made last for this trainer.
$("generateModel").value = localStorage.getItem(key($("generateModel"))) ?? "";
showTrainer();
