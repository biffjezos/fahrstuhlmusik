// Panels for the Full-Song model: machine limits, live training settings and the
// model library. Loaded by studio.js, so the pages do not repeat this markup.
export const DEFAULT_LIBRARY = "https://raw.githubusercontent.com/biffjezos/fahrstuhlmusik/main/models/index.json";

const $ = (id) => document.getElementById(id);
let api = null;
let lastCheckpoint = null;
let checkpointsSeen = 0;

function element(tag, properties = {}, children = []) {
  const node = Object.assign(document.createElement(tag), properties);
  node.append(...children);
  return node;
}

function field(label, input) {
  return element("div", {}, [element("label", {className: "field-label", htmlFor: input.id, textContent: label}), input]);
}

function numberInput(id, value, min, max, step = 1) {
  return element("input", {id, type: "number", value, min, max, step, className: "form-control dark-input"});
}

function button(id, text, className = "btn-quiet") {
  return element("button", {id, type: "button", className, textContent: text});
}

function save(blob, name) {
  const url = URL.createObjectURL(blob);
  const link = element("a", {href: url, download: name});
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}

async function blobRequest(path, options = {}) {
  const {base, token} = api.connection();
  const headers = new Headers(options.headers || {});
  if (token) headers.set("Authorization", `Bearer ${token}`);
  const response = await fetch(`${base}${path}`, {...options, headers});
  if (!response.ok) throw new Error(`${response.status} ${await response.text()}`);
  return response.blob();
}

export function trainingSettings() {
  const value = (id) => Number($(id).value);
  return {
    epochs: value("fullSongEpochs"),
    learning_rate: value("fullSongLearningRate"),
    checkpoint_every: value("checkpointEvery")
  };
}

export function modelPreset() {
  return $("modelPreset")?.value || "base";
}

async function loadCapabilities() {
  const select = $("modelPreset");
  try {
    const report = await api.request("/capabilities");
    const gigabytes = (bytes) => (bytes / 1e9).toFixed(1);
    select.replaceChildren(...report.presets.map(preset => element("option", {
      value: preset.id,
      disabled: !preset.can_train,
      textContent: `${preset.id} · ${(preset.parameter_count / 1e6).toFixed(0)}M parameters · about ${gigabytes(preset.training_memory_bytes)} GB to train${preset.can_train ? "" : " (does not fit)"}`
    })));
    const best = [...report.presets].reverse().find(preset => preset.can_train);
    if (best) select.value = best.id;
    $("machineStatus").textContent = report.gpu
      ? `${report.gpu.name} · ${gigabytes(report.gpu.memory_total_bytes)} GB · ${report.note}`
      : "The server could not read its GPU, so no model size is ruled out.";
  } catch (error) {
    $("machineStatus").textContent = `Machine limits unavailable: ${error.message}`;
  }
}

async function applySettings() {
  const jobId = $("fullSongJobId").value.trim();
  if (!jobId) throw new Error("No job to change. New settings are used when you start training.");
  await api.request(`/models/full-song/training-jobs/${encodeURIComponent(jobId)}/settings`, {method: "POST", json: trainingSettings()});
  api.status("fullSongStatus", "Settings sent. The running job picks them up at its next step.");
}

// Called for every job status update.
export async function onTrainingJob(job) {
  const checkpoint = job.checkpoint_step ?? null;
  const key = checkpoint === null ? null : `${job.job_id}:${checkpoint}`;
  if (key && key !== lastCheckpoint) {
    lastCheckpoint = key;
    checkpointsSeen += 1;
    const every = Number($("downloadEvery")?.value || 0);
    if (every > 0 && checkpointsSeen % every === 0) {
      const blob = await blobRequest(`/models/full-song/training-jobs/${encodeURIComponent(job.job_id)}/checkpoint`);
      save(blob, `${job.model_id}-${job.job_id}-step${checkpoint}.safetensors`);
    }
  }
}

export function trainingDetail(job) {
  if (job.state === "preparing") return ` · tokenizing ${job.items_done ?? 0}/${job.items_total ?? "?"} files`;
  if (job.error) return ` · ${job.error}`;
  if (job.state === "interrupted") return " · the server restarted; tick resume and start again";
  const parts = [];
  if (job.total_steps) parts.push(`step ${job.completed_steps}/${job.total_steps}`);
  if (job.checkpoint_step) parts.push(`checkpoint at step ${job.checkpoint_step}`);
  return parts.length ? ` · ${parts.join(" · ")}` : "";
}

function trainingPanel() {
  const anchor = $("fullSongStatus");
  if (!anchor) return;
  const apply = button("applyTrainingSettings", "Apply settings to running job");
  const checkpoint = button("downloadCheckpoint", "Download latest checkpoint");
  anchor.before(element("div", {className: "form-grid"}, [
    field("Model size (used by Initialize)", element("select", {id: "modelPreset", className: "form-control dark-input"}, [
      element("option", {value: "base", textContent: "base"})
    ])),
    field("Save a checkpoint every N steps", numberInput("checkpointEvery", 200, 1, 100000)),
    field("Download every Nth checkpoint (0 = off)", numberInput("downloadEvery", 0, 0, 1000))
  ]), element("p", {id: "machineStatus", className: "panel-description"}), element("div", {className: "button-row secondary-row"}, [apply, checkpoint]));
  apply.addEventListener("click", () => applySettings().catch(error => api.status("fullSongStatus", error.message, true)));
  checkpoint.addEventListener("click", async () => {
    try {
      const jobId = $("fullSongJobId").value.trim();
      if (!jobId) throw new Error("Enter a job ID first.");
      save(await blobRequest(`/models/full-song/training-jobs/${encodeURIComponent(jobId)}/checkpoint`), `${jobId}-checkpoint.safetensors`);
    } catch (error) { api.status("fullSongStatus", error.message, true); }
  });
  loadCapabilities();
}

async function sha256Hex(blob) {
  const digest = await crypto.subtle.digest("SHA-256", await blob.arrayBuffer());
  return [...new Uint8Array(digest)].map(byte => byte.toString(16).padStart(2, "0")).join("");
}

export function libraryUrl() {
  return localStorage.getItem("modelLibraryUrl") || DEFAULT_LIBRARY;
}

async function fetchChecked(url) {
  const response = await fetch(url, {cache: "no-store"});
  if (!response.ok) throw new Error(`HTTP ${response.status} for ${url}`);
  return response;
}

async function downloadLibraryModel(entry, indexUrl, say) {
  const chunks = [];
  for (const [index, part] of entry.parts.entries()) {
    say(`Downloading ${entry.name}: part ${index + 1}/${entry.parts.length}…`);
    const url = new URL(part, indexUrl);
    if (url.protocol !== "https:" && url.origin !== location.origin) throw new Error("Library files must use HTTPS.");
    chunks.push(await (await fetchChecked(url)).blob());
  }
  const model = new Blob(chunks, {type: "application/octet-stream"});
  if (await sha256Hex(model) !== String(entry.sha256).toLowerCase()) throw new Error("The downloaded file does not match the library's SHA-256.");
  return model;
}

function libraryPanel() {
  const section = $("models");
  if (!section) return;
  const status = element("div", {className: "inline-status", id: "githubLibraryStatus"});
  const list = element("div", {className: "model-list"});
  const refresh = button("refreshGithubLibrary", "↻ Load published models", "btn-outline-custom");
  section.append(element("div", {className: "panel mt-3"}, [
    element("div", {className: "panel-kicker", textContent: "PUBLISHED MODELS"}),
    element("p", {className: "panel-description", textContent: `Library: ${libraryUrl()} (change it in Settings).`}),
    refresh, status, list
  ]));
  const say = (message, bad = false) => api.status("githubLibraryStatus", message, bad);
  refresh.addEventListener("click", async () => {
    try {
      const indexUrl = new URL(libraryUrl(), location.href);
      const index = await (await fetchChecked(indexUrl)).json();
      const models = (index.models || []).filter(entry => /^[A-Za-z0-9_-]{1,96}$/.test(entry.id) && Array.isArray(entry.parts) && entry.parts.length);
      list.replaceChildren(...models.map(entry => {
        const load = button("", "Load onto server", "btn-outline-custom");
        const keep = button("", "Download to computer");
        const run = (control, action) => control.addEventListener("click", async () => {
          control.disabled = true;
          try { await action(); } catch (error) { say(error.message, true); }
          control.disabled = false;
        });
        run(load, async () => {
          const model = await downloadLibraryModel(entry, indexUrl, say);
          say(`Uploading ${entry.name} to the server…`);
          await blobRequest(`/models/full-song/import/${encodeURIComponent(entry.id)}`, {method: "POST", headers: {"Content-Type": "application/octet-stream"}, body: model});
          say(`${entry.name} is on the server as model "${entry.id}".`);
        });
        run(keep, async () => {
          save(await downloadLibraryModel(entry, indexUrl, say), `${entry.id}.safetensors`);
          say(`Downloaded ${entry.name}.`);
        });
        return element("div", {className: "button-row"}, [
          element("strong", {textContent: `${entry.name} · ${(Number(entry.bytes) / 1048576).toFixed(0)} MiB`}), load, keep
        ]);
      }));
      say(models.length ? `${models.length} published model(s).` : "The library has no models yet.");
    } catch (error) { say(`Could not load the library: ${error.message}`, true); }
  });
}

export function initNeural(shared) {
  api = shared;
  trainingPanel();
  libraryPanel();
}
