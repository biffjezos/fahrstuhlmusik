// Training, for every model type: what the server's machine can train, one
// button from recordings to a running job, and the job's progress.
import { ensureModel, newModelSpec } from "./local-models.js?v=dev";
import { blobRequest, connectedTo, request, save } from "./http.js?v=dev";
import { $, emit, invalid, on, status } from "./ui.js?v=dev";
import { ensureDataset } from "./datasets.js?v=dev";
import { stopHere, trainHere } from "./train-here.js?v=dev";
import { choiceMissing, chosen, newModelPrecision, warnFit } from "./places.js?v=dev";
import { BROWSER, chosenServer, where } from "./servers.js?v=dev";
import { duration, gpuTiles, number, tiles } from "./metrics.js?v=dev";
import { lossChart } from "./chart.js?v=dev";
import { getSettings } from "./settings.js?v=dev";

const JOB_KEY = "transformerJob";
const HISTORY_KEY = "transformerHistory";
// The curve keeps at most this many points; older ones are thinned out.
const HISTORY_POINTS = 600;
const ACTIVE = ["queued", "preparing", "running", "paused", "validating", "checkpointing"];
const RESUMABLE = ["interrupted", "failed", "cancelled"];
const trainer = () => window.Trainers.selected().id;
const nameField = () => (trainer() === "spectral" ? "spectralModelId" : "transformerModelId");
const trainingAction = document.createElement("button");
trainingAction.id = "trainingAction";
trainingAction.className = "btn-primary-custom";
trainingAction.type = "button";
trainingAction.textContent = "TRAIN";
$("startTraining").replaceWith(trainingAction);
$("cancelTraining").remove();
$("resumeTraining").remove();
// The settings a running job takes; the learning rate is the Transformer's.
const liveFields = (type) => ["transformerEpochs", "checkpointEvery", "idleStopMinutes", ...(type === "transformer" ? ["transformerLearningRate"] : [])];
// The dimensions of a new model, by the names the server takes.
const SHAPE_FIELDS = window.Trainers.list.find((entry) => entry.id === "transformer").shape;

const report = (message, bad = false) => status("transformerStatus", message, bad);
const job = () => JSON.parse(localStorage.getItem(JOB_KEY) || "null");
const jobPath = () => `/models/training-jobs/${encodeURIComponent(job().jobId)}`;
// The job's status names the artifact of its checkpoints, one version for each step.
const checkpointPath = ({ checkpoint_artifact, checkpoint_step }) =>
  `/v1/artifacts/${encodeURIComponent(checkpoint_artifact)}/${checkpoint_step}`;

let timer = null;
let watch = 0;
let state = null;
let starting = false;
// Stop pressed while a start is still trying to reach the server.
let givenUp = false;
// A job asked for whose answer was lost, until the server says whether it has it.
let unconfirmed = null;
let lastCheckpoint = null;
let checkpoints = 0;
// The last report of the job followed; its values outlive the final status.
let latest = null;

const settings = (type) => ({
  epochs: Number($("transformerEpochs").value),
  checkpoint_every: Number($("checkpointEvery").value),
  idle_stop_minutes: Number($("idleStopMinutes").value),
  ...(type === "transformer" ? { learning_rate: Number($("transformerLearningRate").value) } : {}),
});

// True if every named field holds a usable value; the others are marked.
function valid(ids) {
  const wrong = ids.map($).filter((field) => !field.checkValidity());
  for (const field of wrong) invalid(field, field.validationMessage);
  return wrong.length === 0;
}

function showButtons(checkpoint) {
  const cannotTrain = !where("train") || choiceMissing("train");
  const running = starting || !!unconfirmed || (ACTIVE.includes(state) && state !== "paused");
  const resumable = state === "paused" || RESUMABLE.includes(state);
  const hasCheckpoint = !!(checkpoint ?? latest?.checkpoint_step);
  const canDownloadModel = !running && state === "completed" && !!latest?.model_version;
  trainingAction.textContent = running ? "PAUSE" : resumable ? "RESUME" : "TRAIN";
  trainingAction.className = running || resumable ? "btn-outline-custom" : "btn-primary-custom";
  trainingAction.disabled = cannotTrain;
  $("downloadCheckpoint").hidden = false;
  $("downloadCheckpoint").disabled = !hasCheckpoint;
  $("downloadModel").hidden = false;
  $("downloadModel").disabled = !canDownloadModel;
}

function detail(current) {
  if (current.state === "preparing") return ` · preparing ${current.items_done ?? 0}/${current.items_total ?? "?"} files`;
  if (current.error) return ` · ${current.error}`;
  if (current.reason) return ` · ${current.reason}; press Resume training`;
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
  // The server has stored the model with this checkpoint.
  emit("modelschanged");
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
    ["LEARNING RATE", job()?.trainer === "spectral" ? null : values.settings?.learning_rate],
    ["LAST CHECKPOINT", values.checkpoint_step ? `step ${number(values.checkpoint_step)}` : null],
    ["MATRIX MATH", values.matmul],
    ...load,
  ]);
}

function show(current, load = []) {
  const before = state;
  state = current?.state ?? null;
  emit("busy", { source: "training", running: ACTIVE.includes(state) });
  if (state === "failed" && before && before !== "failed") {
    emit("serverfailure", { server: chosenServer("train")?.id, error: Object.assign(new Error(current.error || "The training job failed."), { status: 500 }) });
  }
  if (!current) {
    latest = null;
    showButtons();
    $("transformerJobMetrics").replaceChildren();
    $("lossChart").replaceChildren();
    return;
  }
  // The final status holds less than the running ones.
  latest = latest?.job_id === current.job_id ? { ...latest, ...current } : current;
  showButtons(current?.checkpoint_step);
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
    if (current !== watch) return;
    if (unconfirmed) {
      if (unconfirmed.stop && ACTIVE.includes(result.state)) await request(jobPath(), { method: "POST" });
      unconfirmed = null;
    }
    const load = await gpuTiles("train", result.backend === "cuda" ? result.cards : []);
    if (current !== watch) return;
    // The load is the job's only while it runs.
    show(result, ACTIVE.includes(result.state) ? load : []);
    if (ACTIVE.includes(result.state)) timer = setTimeout(follow, 2500);
  } catch (error) {
    if (current !== watch) return;
    if (error.status === 404 && unconfirmed) {
      // The server may still be taking the request in: it is asked a few times.
      if (++unconfirmed.misses < 3) {
        timer = setTimeout(follow, 5000);
        return report("Asking the server whether the job started…");
      }
      const { previous, reason } = unconfirmed;
      unconfirmed = null;
      keep(previous);
      state = null;
      await follow();
      showButtons(latest?.checkpoint_step);
      return report(`The server did not start the job${reason ? `: ${reason}` : "."}`, true);
    }
    if (error.status === 404) {
      // This server does not know the job.
      localStorage.removeItem(JOB_KEY);
      show(null);
      return report("The server no longer has this job.", true);
    }
    report(unconfirmed
      ? `The job may be running, but the server does not answer: ${error.message} Retrying…${unconfirmed.stop ? " Stop is sent once it answers." : ""}`
      : `Cannot read the job: ${error.message} Retrying…`, true);
    timer = setTimeout(follow, 5000);
  }
}

// One step of starting a job, tried again while the server cannot be reached.
// Each is safe to repeat.
const reached = (step, doing) => self.untilReached(step, {
  stopped: () => givenUp,
  tell: (message) => report(doing ? `${doing} ${message}` : message, true),
});

// The job this browser follows, as kept.
const keep = (record) => (record ? localStorage.setItem(JOB_KEY, record) : localStorage.removeItem(JOB_KEY));

async function begin(type, modelId, datasetId, resume) {
  // Named here, so that asking again after a lost answer starts no second job.
  const jobId = resume ? job().jobId : `job-${crypto.randomUUID()}`;
  const asked = {
    ...settings(type), ...(type === "spectral" ? { batch_size: getSettings().batchSize } : {}),
    model_id: modelId, dataset_id: datasetId, resume, job_id: jobId, ...chosen("train"),
  };
  const previous = localStorage.getItem(JOB_KEY);
  // The job followed until now is left alone, and the new one kept before it is
  // asked for: if the answer is lost it can still be seen and stopped.
  clearTimeout(timer);
  watch += 1;
  keep(JSON.stringify({ jobId, trainer: type, modelId, datasetId }));
  let sent = false;
  let lost = false;
  try {
    await reached(async () => {
      if (sent) {
        // Did the request whose answer was lost start it?
        const known = await request(jobPath()).catch((error) => {
          if (error.status !== 404) throw error;
          return null;
        });
        if (known && (!resume || ACTIVE.includes(known.state))) return;
      }
      report("Starting the job…");
      const again = sent;
      sent = true;
      await request("/models/train", { method: "POST", json: asked }).catch((error) => {
        // No answer of the server itself: it may or may not have the request.
        lost ||= error.status === undefined || error.status >= 500;
        // The lost request may still be taking its claims: ask once more.
        if (again && error.status === 409) error.status = 504;
        throw error;
      });
    });
  } catch (error) {
    if (!lost) {
      // Refused: what was followed before still is.
      keep(previous);
      await follow();
      throw error;
    }
    // An answer of the server itself says why; a lost one does not.
    unconfirmed = { previous, misses: 0, stop: givenUp, reason: error.status >= 500 ? error.message : "" };
  }
  state = null;
  if (!unconfirmed && givenUp) await request(jobPath(), { method: "POST" });
  await follow();
}

// What a new model of this name would be, as Libraries → Models says.
async function newModel() {
  const spec = newModelSpec(trainer());
  if (spec.type === "spectral") return spec;
  // A server decides by its own cards; this browser is told the library's rule.
  const precision = connectedTo("train") ? null : await newModelPrecision("train");
  if (precision === "") throw new Error("Choose where and what computes first.");
  return { ...spec, precision };
}

// Said as soon as the model and the cards are chosen, not only at the start.
function showFit() {
  if (trainer() !== "transformer") return;
  const modelId = $("transformerModelId").value.trim();
  const fields = Object.values(SHAPE_FIELDS);
  const shape = fields.every((id) => $(id).checkValidity())
    ? Object.fromEntries(Object.entries(SHAPE_FIELDS).map(([name, id]) => [name, Number($(id).value)]))
    : null;
  const model = $("transformerModelId").checkValidity() ? { model_id: modelId, shape } : null;
  warnFit("transformerFit", "train", model, "transformerSize");
}

for (const id of ["transformerModelId", ...Object.values(SHAPE_FIELDS)]) $(id).addEventListener("change", showFit);
on("cardschanged", () => showButtons());
on("cardschanged", showFit);
on("trainerchange", showFit);
on("modelschanged", showFit);

async function starter(action) {
  starting = true;
  givenUp = false;
  showButtons();
  try {
    await action();
  } catch (error) {
    report(givenUp ? "Stopped." : error.message, !givenUp);
  } finally {
    starting = false;
    showButtons();
  }
}

// Training in this browser; the page's job on a server, if any, is left alone.
async function beginHere(type, modelId) {
  clearTimeout(timer);
  watch += 1;
  const began = performance.now();
  const points = [];
  let values = { state: "running", settings: settings(type) };
  const update = (more) => {
    values = { ...values, ...more, elapsed_seconds: (performance.now() - began) / 1000 };
    metrics(values, []);
  };
  state = "running";
  emit("busy", { source: "training", running: true });
  showButtons();
  $("lossChart").replaceChildren();
  let ending;
  try {
    update({});
    ending = await trainHere({
      type, name: modelId, describe: newModel, tell: report,
      epochs: values.settings.epochs, learningRate: values.settings.learning_rate, checkpointEvery: values.settings.checkpoint_every,
      stopped: () => givenUp,
      step: (more) => {
        update(more);
        if (typeof more.loss === "number") {
          points.push({ step: more.step, loss: more.loss, validation: null });
          lossChart($("lossChart"), points);
        }
      },
    });
    update({ state: ending });
    report(ending === "completed" ? `Trained ${modelId}. It is under Libraries → Models.` : "Stopped. The last checkpoint is kept.");
  } catch (error) {
    update({ state: "failed" });
    throw error;
  } finally {
    state = ending === "cancelled" ? "paused" : null;
    emit("busy", { source: "training", running: false });
    showButtons();
  }
}

trainingAction.addEventListener("click", () => {
  const running = starting || !!unconfirmed || (ACTIVE.includes(state) && state !== "paused");
  if (running) {
    if (starting) {
      givenUp = true;
      stopHere();
      return report("Pausing…");
    }
    if (unconfirmed) {
      unconfirmed.stop = true;
      report("Pausing…");
      return follow();
    }
    return attempt(async () => {
      await request(jobPath(), { method: "POST" });
      report("Pausing…");
      await follow();
    });
  }

  if (state === "paused" || RESUMABLE.includes(state)) {
    if (where("train") === BROWSER) {
      const type = trainer();
      if (!valid([nameField(), ...liveFields(type)])) return report("Correct the marked values first.", true);
      return starter(() => beginHere(type, $(nameField()).value.trim()));
    }
    const saved = job();
    if (!saved) return report("There is no training job to resume.", true);
    if (!valid(liveFields(saved.trainer))) return report("Correct the marked values first.", true);
    return starter(async () => {
      report("Resuming…");
      await begin(saved.trainer, saved.modelId, saved.datasetId, true);
    });
  }

  const type = trainer();
  const fields = [nameField(), ...liveFields(type)];
  if (!valid(fields)) return report("Correct the marked values first.", true);
  return starter(async () => {
    const modelId = $(nameField()).value.trim();
    if (where("train") === BROWSER) return beginHere(type, modelId);
    report("Checking the recordings…");
    const datasetId = await reached(() => ensureDataset(report, () => givenUp));
    await reached(() => {
      report(`Recordings are ready. Preparing model ${modelId}…`);
      return ensureModel(modelId, type, newModel, report);
    }, "Preparing the model.");
    if (givenUp) return report("Stopped.");
    report("Starting the job…");
    await begin(type, modelId, datasetId, false);
  });
});

async function attempt(action) {
  try {
    await action();
  } catch (error) {
    report(error.message, true);
  }
}

$("downloadModel").addEventListener("click", () => attempt(async () => {
  const { modelId, jobId } = job();
  const version = latest?.model_version;
  if (!version) throw new Error("This job has not finished a model.");
  report("Downloading the model. The browser saves it once all of it has arrived…");
  const blob = await blobRequest(`/v1/artifacts/${encodeURIComponent(modelId)}/${version}`);
  save(blob, `${modelId}-${jobId}.safetensors`);
}));

$("downloadCheckpoint").addEventListener("click", () => attempt(async () => {
  const { modelId, jobId } = job();
  report("Downloading the checkpoint. The browser saves it once all of it has arrived…");
  save(await blobRequest(checkpointPath(latest)), `${modelId}-${jobId}-checkpoint.safetensors`);
}));

// A running job takes changed settings at its next step.
for (const id of liveFields("transformer")) {
  $(id).addEventListener("change", () => attempt(async () => {
    if (!ACTIVE.includes(state) || !liveFields(job().trainer).includes(id) || !valid(liveFields(job().trainer))) return;
    await request(`${jobPath()}/settings`, { method: "POST", json: settings(job().trainer) });
    report("Settings sent to the running job.");
  }));
}

function showMachine({ backends, note }) {
  const size = (card) => (card.memory_total_bytes ? ` ${(card.memory_total_bytes / 1e9).toFixed(1)} GB` : "");
  const found = backends.flatMap((backend) => backend.cards.map((card) => `${backend.name} ${card.name}${size(card)}`));
  const machineStatus = $("machineStatus");
  if (machineStatus) machineStatus.textContent = `${found.join(", ")} · ${note}`;
}

on("connected", ({ capabilities }) => {
  showMachine(capabilities);
  state = null;
  follow();
});

showButtons();
on("cardschanged", () => showButtons(latest?.checkpoint_step));
