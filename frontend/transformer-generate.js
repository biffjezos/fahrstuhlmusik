// Transformer generation: start a job, play its segments as they appear and save
// the song as one WAV file.
import { request, blobRequest, save } from "./http.js?v=dev";
import { fill } from "./ui.js?v=dev";
import { duration, gpuTiles, number, tiles } from "./metrics.js?v=dev";

const element = (id) => document.getElementById(id);

const status = element("transformerGenerateStatus");
// Every segment is a 16-bit stereo WAV with this header length.
const HEADER_BYTES = 44;
// A continuous song is fetched this many seconds ahead of what plays, and
// "Save song" holds its last hour (a segment is 0.99 s).
const LEAD_SECONDS = 30;
const KEPT_SEGMENTS = 3637;

let job = null;
let segments = [];
let fetched = 0;
let continuous = false;
let audio = null;
let playAt = 0;
let timer = null;

function busy(running) {
  element("transformerGenerate").disabled = running;
  element("transformerStop").disabled = !running;
}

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
      element("transformerSave").disabled = false;
      await play(blob);
    }
    const load = report.state === "running" ? await gpuTiles() : [];
    if (id !== job) return;
    tiles(element("transformerGenerateMetrics"), [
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
      status.textContent = `Generating… ${made} ready. Seed ${report.seed}.`;
      timer = setTimeout(() => follow(id), 1000);
      return;
    }
    status.textContent = report.state === "failed" ? `Generation failed: ${report.error}`
      : report.state === "interrupted" ? "The server restarted during generation."
      : `${report.state === "cancelled" ? "Stopped" : "Done"}: ${made}. Seed ${report.seed}.`;
    busy(false);
  } catch (error) {
    status.textContent = `${error.message} Retrying…`;
    timer = setTimeout(() => follow(id), 3000);
  }
}

document.addEventListener("modelsloaded", (event) => {
  const models = event.detail.filter((model) => model.type === "transformer");
  const options = models.map((model) =>
    new Option(`${model.model_id} · ${model.trained ? "trained" : "initialized"}`, model.model_id));
  if (!options.length) options.push(new Option("Create a model first", ""));
  fill(element("transformerGenerateModel"), options);
});

const lengthFollowsContinuous = () => {
  element("transformerSeconds").disabled = element("transformerContinuous").checked;
};
element("transformerContinuous").addEventListener("change", lengthFollowsContinuous);
lengthFollowsContinuous();

element("transformerGenerate").addEventListener("click", async () => {
  clearTimeout(timer);
  job = null;
  segments = [];
  fetched = 0;
  continuous = element("transformerContinuous").checked;
  await audio?.close();
  // Opened on the click, so that the browser allows sound.
  audio = new AudioContext({ sampleRate: 48000 });
  playAt = 0;
  element("transformerSave").disabled = true;
  busy(true);
  status.textContent = "Starting…";
  element("transformerGenerateMetrics").replaceChildren();
  try {
    const seed = element("transformerGenerationSeed").value.trim();
    const started = await request("/models/transformer/generate", { method: "POST", json: {
      model_id: element("transformerGenerateModel").value.trim(),
      seconds: continuous ? 0 : Number(element("transformerSeconds").value),
      temperature: Number(element("transformerTemperature").value),
      ...(seed ? { seed: Number(seed) } : {}),
    } });
    job = started.job_id;
    await follow(job);
  } catch (error) {
    status.textContent = error.message;
    busy(false);
  }
});

element("transformerStop").addEventListener("click", async () => {
  try {
    await audio?.suspend();
    await request(`/models/transformer/generation-jobs/${job}`, { method: "POST" });
  } catch (error) {
    status.textContent = error.message;
  }
});

element("transformerSave").addEventListener("click", async () => {
  try {
    save(await song(), `${job}.wav`);
  } catch (error) {
    status.textContent = `Could not save the song: ${error.message}`;
  }
});
