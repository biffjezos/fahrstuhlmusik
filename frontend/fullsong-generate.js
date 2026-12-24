// Full-Song generation: start a job, play its segments as they appear and save
// the song as one WAV file.
import { request, blobRequest, save } from "./http.js?v=dev";

const element = (id) => document.getElementById(id);

// The panel is built here, so the pages do not repeat this markup.
const panel = document.createElement("div");
panel.className = "panel neural-panel";
panel.dataset.trainer = "full_song";
panel.hidden = window.Trainers.selected().id !== "full_song";
panel.innerHTML = `
<h3>Full-Song generation</h3>
  <div class="form-grid">
    <div><label class="field-label" for="fullSongGenerateModel">Model</label><select id="fullSongGenerateModel" class="form-select dark-input"><option value="">Select a model</option></select></div>
    <div><label class="field-label" for="fullSongSeconds">Length in seconds</label><input id="fullSongSeconds" class="form-control dark-input" type="number" min="1" max="3600" value="30"></div>
    <div><label class="field-label" for="fullSongTemperature">Variation</label><input id="fullSongTemperature" class="form-control dark-input" type="number" min="0.05" max="2" step="0.05" value="1"></div>
    <div><label class="field-label" for="fullSongGenerationSeed">Seed (optional)</label><input id="fullSongGenerationSeed" class="form-control dark-input" type="number" min="0"></div>
  </div>
  <div class="button-row secondary-row">
    <label class="check-line"><input id="fullSongContinuous" type="checkbox"> Continuous (until you stop it)</label>
    <button id="fullSongGenerate" class="btn-primary-custom" type="button">Generate song</button>
    <button id="fullSongStop" class="btn-danger-quiet" type="button" disabled>Stop</button>
    <button id="fullSongSave" class="btn-outline-custom" type="button" disabled>Save song</button>
  </div>
  <div id="fullSongGenerateStatus" class="inline-status" role="status">Generate with a trained or initialized Full-Song model.</div>

`;
element("generation").append(panel);

const status = element("fullSongGenerateStatus");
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
  element("fullSongGenerate").disabled = running;
  element("fullSongStop").disabled = !running;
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
    const report = await request(`/models/full-song/generation-jobs/${id}`);
    const due = () => !continuous || report.state !== "running" || playAt - audio.currentTime < LEAD_SECONDS;
    while (fetched < report.segments && id === job && due()) {
      const blob = await blobRequest(`/models/full-song/generation-jobs/${id}/segments/${fetched}`);
      if (id !== job) return;
      fetched += 1;
      segments.push(blob);
      if (segments.length > KEPT_SEGMENTS) segments.shift();
      element("fullSongSave").disabled = false;
      await play(blob);
    }
    if (id !== job) return;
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
  const select = element("fullSongGenerateModel");
  const previous = select.value;
  const models = event.detail.filter((model) => model.type === "full_song");
  select.replaceChildren(...models.map((model) =>
    new Option(`${model.model_id} · ${model.trained ? "trained" : "initialized"}`, model.model_id)));
  if (!models.length) select.append(new Option("Initialize a model first", ""));
  if (models.some((model) => model.model_id === previous)) select.value = previous;
});

element("fullSongContinuous").addEventListener("change", (event) => {
  element("fullSongSeconds").disabled = event.target.checked;
});

element("fullSongGenerate").addEventListener("click", async () => {
  clearTimeout(timer);
  job = null;
  segments = [];
  fetched = 0;
  continuous = element("fullSongContinuous").checked;
  await audio?.close();
  // Opened on the click, so that the browser allows sound.
  audio = new AudioContext({ sampleRate: 48000 });
  playAt = 0;
  element("fullSongSave").disabled = true;
  busy(true);
  status.textContent = "Starting…";
  try {
    const seed = element("fullSongGenerationSeed").value.trim();
    const started = await request("/models/full-song/generate", { method: "POST", json: {
      model_id: element("fullSongGenerateModel").value.trim(),
      seconds: continuous ? 0 : Number(element("fullSongSeconds").value),
      temperature: Number(element("fullSongTemperature").value),
      ...(seed ? { seed: Number(seed) } : {}),
    } });
    job = started.job_id;
    await follow(job);
  } catch (error) {
    status.textContent = error.message;
    busy(false);
  }
});

element("fullSongStop").addEventListener("click", async () => {
  await audio?.suspend();
  try {
    await request(`/models/full-song/generation-jobs/${job}`, { method: "POST" });
  } catch (error) {
    status.textContent = error.message;
  }
});

element("fullSongSave").addEventListener("click", async () => {
  save(await song(), `${job}.wav`);
});
