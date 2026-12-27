// Transformer training: what the server's machine can train, one button from
// recordings to a running job, and the job's progress.
import { onServer } from "./local-models.js?v=dev";
import { blobRequest, modelBlob, request, save } from "./http.js?v=dev";
import { $, emit, invalid, on, status } from "./ui.js?v=dev";
import { ensureDataset } from "./datasets.js?v=dev";
import { cardsMissing, chosen, warnFit } from "./cards.js?v=dev";
import { duration, gpuTiles, number, tiles } from "./metrics.js?v=dev";
import { lossChart } from "./chart.js?v=dev";

const JOB_KEY = "transformerJob";
const HISTORY_KEY = "transformerHistory";
// The curve keeps at most this many points; older ones are thinned out.
const HISTORY_POINTS = 600;
const ACTIVE = ["queued", "preparing", "running", "paused", "validating", "checkpointing"];
const RESUMABLE = ["interrupted", "failed", "cancelled"];
const LIVE_FIELDS = ["transformerEpochs", "transformerLearningRate", "checkpointEvery"];
// The dimensions of a new model, by the names the server takes.
const SHAPE_FIELDS = {
  layers: "modelLayers",
  hidden_size: "modelHidden",
  attention_heads: "modelHeads",
  feed_forward_size: "modelFeedForward",
  context_frames: "modelContext",
  chunk_frames: "modelChunk",
  memory_tokens: "modelMemory",
};

const report = (message, bad = false) => status("transformerStatus", message, bad);
const job = () => JSON.parse(localStorage.getItem(JOB_KEY) || "null");
const jobPath = () => `/models/transformer/training-jobs/${encodeURIComponent(job().jobId)}`;
// The job's status names the artifact of its checkpoints, one version for each step.
const checkpointPath = ({ checkpoint_artifact, checkpoint_step }) =>
  `/v1/artifacts/${encodeURIComponent(checkpoint_artifact)}/${checkpoint_step}`;

let timer = null;
let watch = 0;
let state = null;
let starting = false;
let lastCheckpoint = null;
let checkpoints = 0;
// The last report of the job followed; its values outlive the final status.
let latest = null;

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
  $("startTraining").disabled = starting || ACTIVE.includes(state) || cardsMissing("train");
  $("resumeTraining").disabled = cardsMissing("train");
  $("createModel").disabled = starting || cardsMissing("train");
  $("cancelTraining").hidden = !ACTIVE.includes(state);
  $("resumeTraining").hidden = starting || !RESUMABLE.includes(state);
  $("downloadModel").hidden = state !== "completed";
  $("downloadCheckpoint").hidden = !checkpoint;
}

function detail(current) {
  if (current.state === "preparing") return ` · tokenizing ${current.items_done ?? 0}/${current.items_total ?? "?"} files`;
  if (current.error) return ` · ${current.error}`;
  if (current.state === "paused") return " · waiting while audio is generated on its device";
  if (current.state === "interrupted") return " · the server restarted; press Resume training";
  const parts = [];
  if (current.total_chunks) parts.push(`chunk ${current.completed_chunks}/${current.total_chunks}`);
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
    save(await blobRequest(checkpointPath(current)), `${current.model_id}-${current.job_id}-step${step}.safetensors`);
  }
}

// The curve's points, kept so that a reload does not lose them.
function history(report_) {
  let saved = JSON.parse(localStorage.getItem(HISTORY_KEY) || "null");
  if (saved?.jobId !== report_.job_id) saved = { jobId: report_.job_id, points: [] };
  const step = report_.step;
  if (step && typeof report_.loss === "number") {
    const point = { step, loss: report_.loss, validation: report_.validation_loss ?? null };
    // A resumed job goes back to its checkpoint.
    saved.points = [...saved.points.filter((p) => p.step < step), point];
    if (saved.points.length > HISTORY_POINTS) saved.points = saved.points.filter((_, i) => i % 2 === 0 || i === saved.points.length - 1);
    localStorage.setItem(HISTORY_KEY, JSON.stringify(saved));
  }
  return saved.points;
}

function metrics(values, load) {
  tiles($("transformerJobMetrics"), [
    ["STATE", values.state],
    ["EPOCH", values.epoch ? `${values.epoch} / ${values.settings?.epochs ?? "?"}` : null],
    ["STEP", values.step ? number(values.step) : null],
    ["CHUNKS", values.total_chunks ? `${number(values.completed_chunks)} / ${number(values.total_chunks)}` : null],
    ["TRAINING LOSS", number(values.loss, 4)],
    ["VALIDATION LOSS", number(values.validation_loss, 4)],
    ["TOKENS / S", number(values.tokens_per_second)],
    ["SECONDS / STEP", number(values.step_seconds, 2)],
    ["ELAPSED", duration(values.elapsed_seconds)],
    ["TIME LEFT", ACTIVE.includes(values.state) ? duration(values.eta_seconds) : null],
    ["LEARNING RATE", values.settings?.learning_rate],
    ["LAST CHECKPOINT", values.checkpoint_step ? `step ${number(values.checkpoint_step)}` : null],
    ["MATRIX MATH", values.matmul],
    ...load,
  ]);
}

function show(current, load = []) {
  const before = state;
  state = current?.state ?? null;
  emit("busy", { source: "transformer", running: ACTIVE.includes(state) });
  if (state === "failed" && before && before !== "failed") {
    emit("serverfailure", { server: "train", error: Object.assign(new Error(current.error || "The training job failed."), { status: 500 }) });
  }
  showButtons(current?.checkpoint_step);
  if (!current) {
    latest = null;
    $("transformerJobMetrics").replaceChildren();
    $("lossChart").replaceChildren();
    return;
  }
  // The final status holds less than the running ones.
  latest = latest?.job_id === current.job_id ? { ...latest, ...current } : current;
  metrics(latest, load);
  lossChart($("lossChart"), history(latest));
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
    const load = await gpuTiles("train", result.backend === "cuda" ? result.cards : []);
    if (current !== watch) return;
    // The load is the job's only while it runs.
    show(result, ACTIVE.includes(result.state) ? load : []);
    if (ACTIVE.includes(result.state)) timer = setTimeout(follow, 2500);
  } catch (error) {
    if (current !== watch) return;
    if (error.status === 404) {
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
    ...settings(), model_id: modelId, dataset_id: datasetId, resume, ...chosen("train"),
    ...(resume ? { job_id: previous.jobId } : {}),
  } });
  localStorage.setItem(JOB_KEY, JSON.stringify({ jobId: started.job_id, modelId, datasetId }));
  state = null;
  await follow();
}

async function ensureModel(modelId) {
  await onServer(modelId, "train");
  const models = await request("/models");
  const existing = models.find((model) => model.model_id === modelId);
  if (existing && existing.type !== "transformer") throw new Error(`"${modelId}" is a ${existing.type} model. Choose another name.`);
  if (existing) return false;
  if (!valid(Object.values(SHAPE_FIELDS))) throw new Error("Enter the size of the new model.");
  report(`Creating model ${modelId}…`);
  await request("/models/transformer/initialize", { method: "POST", json: {
    model_id: modelId, seed: Number($("transformerSeed").value), ...chosen("train"),
    shape: Object.fromEntries(Object.entries(SHAPE_FIELDS).map(([key, id]) => [key, Number($(id).value)])),
  } });
  emit("modelschanged");
  return true;
}

// Said as soon as the model and the cards are chosen, not only at the start.
function showFit() {
  const modelId = $("transformerModelId").value.trim();
  const fields = Object.values(SHAPE_FIELDS);
  const shape = fields.every((id) => $(id).checkValidity())
    ? Object.fromEntries(Object.entries(SHAPE_FIELDS).map(([name, id]) => [name, Number($(id).value)]))
    : null;
  const model = $("transformerModelId").checkValidity() ? { model_id: modelId, shape } : null;
  warnFit("transformerFit", "train", model, "transformerSize");
}

for (const id of ["transformerModelId", ...Object.values(SHAPE_FIELDS)]) $(id).addEventListener("change", showFit);
on("cardschanged", showFit);
on("modelschanged", showFit);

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
    report("Checking the recordings…");
    const datasetId = await ensureDataset(report);
    await ensureModel(modelId);
    report("Starting the job…");
    await begin(modelId, datasetId, false);
  });
});

// A file of the model before any training.
$("createModel").addEventListener("click", () => {
  if (!valid(["transformerModelId", "transformerSeed"])) return report("Correct the marked values first.", true);
  return starter(async () => {
    const modelId = $("transformerModelId").value.trim();
    const created = await ensureModel(modelId);
    save(await modelBlob(modelId), `${modelId}.safetensors`);
    report(created ? `Model ${modelId} created and saved to a file.` : `Model ${modelId} already exists; saved it to a file.`);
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
  const version = latest?.model_version;
  if (!version) throw new Error("This job has not finished a model.");
  const blob = await blobRequest(`/v1/artifacts/${encodeURIComponent(modelId)}/${version}`);
  save(blob, `${modelId}-${jobId}.safetensors`);
}));

$("downloadCheckpoint").addEventListener("click", () => attempt(async () => {
  const { modelId, jobId } = job();
  save(await blobRequest(checkpointPath(latest)), `${modelId}-${jobId}-checkpoint.safetensors`);
}));

// A running job takes changed settings at its next step.
for (const id of LIVE_FIELDS) {
  $(id).addEventListener("change", () => attempt(async () => {
    if (!ACTIVE.includes(state) || !valid(LIVE_FIELDS)) return;
    await request(`${jobPath()}/settings`, { method: "POST", json: settings() });
    report("Settings sent to the running job.");
  }));
}

function showMachine({ backends, note }) {
  const size = (card) => (card.memory_total_bytes ? ` ${(card.memory_total_bytes / 1e9).toFixed(1)} GB` : "");
  const found = backends.flatMap((backend) => backend.cards.map((card) => `${backend.name} ${card.name}${size(card)}`));
  $("machineStatus").textContent = `${found.join(", ")} · ${note}`;
}

on("connected", ({ capabilities }) => {
  showMachine(capabilities);
  state = null;
  follow();
});

showButtons();
on("cardschanged", () => showButtons(latest?.checkpoint_step));
