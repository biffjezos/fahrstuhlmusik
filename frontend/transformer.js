// Transformer training: what the server's machine can train, one button from
// recordings to a running job, and the job's progress.
import { blobRequest, request, save } from "./http.js?v=dev";
import { $, element, emit, invalid, on, status } from "./ui.js?v=dev";
import { ensureDataset } from "./datasets.js?v=dev";

const JOB_KEY = "transformerJob";
const ACTIVE = ["queued", "preparing", "running", "validating", "checkpointing"];
const RESUMABLE = ["interrupted", "failed", "cancelled"];
const LIVE_FIELDS = ["transformerEpochs", "transformerLearningRate", "checkpointEvery"];

const report = (message, bad = false) => status("transformerStatus", message, bad);
const job = () => JSON.parse(localStorage.getItem(JOB_KEY) || "null");
const jobPath = () => `/models/transformer/training-jobs/${encodeURIComponent(job().jobId)}`;

let timer = null;
let watch = 0;
let state = null;
let starting = false;
let lastCheckpoint = null;
let checkpoints = 0;

const settings = () => ({
  epochs: Number($("transformerEpochs").value),
  learning_rate: Number($("transformerLearningRate").value),
  checkpoint_every: Number($("checkpointEvery").value),
});

// True if every named field holds a usable value; the others are marked.
function valid(ids) {
  const wrong = ids.map($).filter((field) => !field.checkValidity());
  for (const field of wrong) invalid(field, field.validationMessage);
  return wrong.length === 0;
}

function showButtons(checkpoint) {
  $("startTraining").disabled = starting || ACTIVE.includes(state);
  $("cancelTraining").hidden = !ACTIVE.includes(state);
  $("resumeTraining").hidden = starting || !RESUMABLE.includes(state);
  $("downloadModel").hidden = state !== "completed";
  $("downloadCheckpoint").hidden = !checkpoint;
}

function detail(current) {
  if (current.state === "preparing") return ` · tokenizing ${current.items_done ?? 0}/${current.items_total ?? "?"} files`;
  if (current.error) return ` · ${current.error}`;
  if (current.state === "interrupted") return " · the server restarted; press Resume training";
  const parts = [];
  if (current.total_steps) parts.push(`step ${current.completed_steps}/${current.total_steps}`);
  if (current.checkpoint_step) parts.push(`checkpoint at step ${current.checkpoint_step}`);
  return parts.length ? ` · ${parts.join(" · ")}` : "";
}

async function downloadDueCheckpoint(current) {
  const step = current.checkpoint_step;
  if (!step || lastCheckpoint === `${current.job_id}:${step}`) return;
  lastCheckpoint = `${current.job_id}:${step}`;
  checkpoints += 1;
  const every = Number($("downloadEvery").value);
  if (every > 0 && checkpoints % every === 0) {
    save(await blobRequest(`${jobPath()}/checkpoint`), `${current.model_id}-${current.job_id}-step${step}.safetensors`);
  }
}

function show(current) {
  const before = state;
  state = current?.state ?? null;
  const values = current ? [
    ["STATE", state],
    ["STEP", current.completed_steps ?? "—"],
    ["LOSS", typeof current.loss === "number" ? current.loss.toFixed(5) : "—"],
  ] : [];
  $("transformerJobMetrics").replaceChildren(...values.map(([label, value]) =>
    element("div", {}, [element("small", { textContent: label }), element("strong", { textContent: String(value) })])));
  showButtons(current?.checkpoint_step);
  if (!current) return;
  report(`Training ${job().modelId}: ${state}${detail(current)}`, state === "failed");
  if (state === "completed" && before && before !== "completed") emit("modelschanged");
  downloadDueCheckpoint(current).catch((error) => report(`Checkpoint download failed: ${error.message}`, true));
}

// Follow the job this browser started last, across reloads.
async function follow() {
  clearTimeout(timer);
  const current = ++watch;
  if (!job()) return show(null);
  try {
    const result = await request(jobPath());
    if (current !== watch) return;
    show(result);
    if (ACTIVE.includes(result.state)) timer = setTimeout(follow, 2500);
  } catch (error) {
    if (current !== watch) return;
    if (error.message.startsWith("404")) {
      // This server does not know the job.
      localStorage.removeItem(JOB_KEY);
      return show(null);
    }
    report(`Cannot read the job: ${error.message} Retrying…`, true);
    timer = setTimeout(follow, 5000);
  }
}

async function begin(modelId, datasetId, resume) {
  const previous = job();
  const started = await request("/models/transformer/train", { method: "POST", json: {
    ...settings(), model_id: modelId, dataset_id: datasetId, resume,
    ...(resume ? { job_id: previous.jobId } : {}),
  } });
  localStorage.setItem(JOB_KEY, JSON.stringify({ jobId: started.job_id, modelId, datasetId }));
  state = null;
  await follow();
}

async function ensureModel(modelId) {
  const models = await request("/models");
  const existing = models.find((model) => model.model_id === modelId);
  if (existing && existing.type !== "transformer") throw new Error(`"${modelId}" is a ${existing.type} model. Choose another name.`);
  if (existing) return;
  report(`Creating model ${modelId}…`);
  await request("/models/transformer/initialize", { method: "POST", json: {
    model_id: modelId, seed: Number($("transformerSeed").value), preset: $("modelPreset").value,
  } });
  emit("modelschanged");
}

async function starter(action) {
  starting = true;
  showButtons();
  try {
    await action();
  } catch (error) {
    report(error.message, true);
  } finally {
    starting = false;
    showButtons();
  }
}

$("startTraining").addEventListener("click", () => {
  if (!valid(["transformerModelId", "transformerSeed", ...LIVE_FIELDS])) return report("Correct the marked values first.", true);
  return starter(async () => {
    const modelId = $("transformerModelId").value.trim();
    report("Preparing the recordings…");
    const datasetId = await ensureDataset();
    await ensureModel(modelId);
    report("Starting the job…");
    await begin(modelId, datasetId, false);
  });
});

$("resumeTraining").addEventListener("click", () => {
  if (!valid(LIVE_FIELDS)) return report("Correct the marked values first.", true);
  return starter(async () => {
    const { modelId, datasetId } = job();
    report("Resuming…");
    await begin(modelId, datasetId, true);
  });
});

async function attempt(action) {
  try {
    await action();
  } catch (error) {
    report(error.message, true);
  }
}

$("cancelTraining").addEventListener("click", () => attempt(async () => {
  await request(jobPath(), { method: "POST" });
  report("Stopping…");
  await follow();
}));

$("downloadModel").addEventListener("click", () => attempt(async () => {
  const { modelId, jobId } = job();
  const blob = await blobRequest(`/models/transformer/${encodeURIComponent(modelId)}/revisions/${encodeURIComponent(jobId)}/artifact`);
  save(blob, `${modelId}-${jobId}.safetensors`);
}));

$("downloadCheckpoint").addEventListener("click", () => attempt(async () => {
  const { modelId, jobId } = job();
  save(await blobRequest(`${jobPath()}/checkpoint`), `${modelId}-${jobId}-checkpoint.safetensors`);
}));

// A running job takes changed settings at its next step.
for (const id of LIVE_FIELDS) {
  $(id).addEventListener("change", () => attempt(async () => {
    if (!ACTIVE.includes(state) || !valid(LIVE_FIELDS)) return;
    await request(`${jobPath()}/settings`, { method: "POST", json: settings() });
    report("Settings sent to the running job.");
  }));
}

$("transformerArtifactFile").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  if (valid(["transformerModelId"])) {
    await attempt(async () => {
      const modelId = $("transformerModelId").value.trim();
      report(`Importing ${file.name}…`);
      await request(`/models/transformer/import/${encodeURIComponent(modelId)}`,
        { method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: file });
      report(`Imported ${modelId}.`);
      emit("modelschanged");
    });
  }
  event.target.value = "";
});

$("checkModelFile").addEventListener("click", () => attempt(async () => {
  const modelId = $("transformerModelId").value.trim();
  const result = await request(`/models/transformer/${encodeURIComponent(modelId)}/artifact`);
  report(`The model file of ${modelId} is valid · ${Number(result.parameter_count).toLocaleString()} parameters.`);
}));

function showMachine(capabilities) {
  const select = $("modelPreset");
  const gigabytes = (bytes) => (bytes / 1e9).toFixed(1);
  select.replaceChildren(...capabilities.presets.map((preset) => element("option", {
    value: preset.id,
    disabled: !preset.can_train,
    textContent: `${preset.id} · ${(preset.parameter_count / 1e6).toFixed(0)}M parameters · about ${gigabytes(preset.training_memory_bytes)} GB to train${preset.can_train ? "" : " (does not fit)"}`,
  })));
  // The size chosen last if it fits, otherwise the largest that does.
  const trainable = capabilities.presets.filter((preset) => preset.can_train).map((preset) => preset.id);
  const chosen = localStorage.getItem("field.modelPreset");
  if (trainable.length) select.value = trainable.includes(chosen) ? chosen : trainable.at(-1);
  $("machineStatus").textContent = capabilities.gpu
    ? `${capabilities.gpu.name} · ${gigabytes(capabilities.gpu.memory_total_bytes)} GB · ${capabilities.note}`
    : "The server could not read its GPU, so no model size is ruled out.";
}

on("connected", ({ capabilities }) => {
  showMachine(capabilities);
  attempt(async () => {
    const architecture = await request("/models/transformer/architecture");
    const config = architecture.config || architecture;
    $("architectureSummary").replaceChildren(...[["LAYERS", config.layers], ["HIDDEN SIZE", config.hidden_size]].map(([label, value]) =>
      element("div", {}, [element("small", { textContent: label }), element("strong", { textContent: String(value) })])));
  });
  state = null;
  follow();
});

showButtons();
