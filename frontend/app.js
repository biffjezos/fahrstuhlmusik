
import init, { spectrogram } from "./pkg/audio_preprocessor.js";

const $ = (id) => document.getElementById(id);
let wasmReady = false;
let backend = sessionStorage.getItem("backendUrl") || "";
let token = sessionStorage.getItem("backendToken") || "";
let prepared = null;
let updatedModel = null;

const DEFAULT_SETTINGS = {
  batchSize: 128,
  sampleRate: 22050,
  fftSize: 1024,
  hopSize: 256,
  maxFrequency: 4000,
  generationSeconds: 12,
  temperature: 0.8
};

function getSettings() {
  try {
    return { ...DEFAULT_SETTINGS, ...JSON.parse(sessionStorage.getItem("appSettings") || "{}") };
  } catch (error) {
    notify(`Could not read session settings: ${error.message}`);
    return { ...DEFAULT_SETTINGS };
  }
}

if ($("backendUrl")) $("backendUrl").value = backend;
if ($("backendToken")) $("backendToken").value = token;

function notify(message, type = "danger", title = "") {
  let host = $("notificationHost");
  if (!host) {
    host = document.createElement("div");
    host.id = "notificationHost";
    host.className = "toast-container position-fixed top-0 end-0 p-3";
    host.style.zIndex = "1090";
    document.body.appendChild(host);
  }

  const toast = document.createElement("div");
  toast.className = `toast align-items-center text-bg-${type} border-0`;
  toast.setAttribute("role", "alert");
  toast.setAttribute("aria-live", "assertive");
  toast.setAttribute("aria-atomic", "true");

  const row = document.createElement("div");
  row.className = "d-flex";
  const body = document.createElement("div");
  body.className = "toast-body";
  const heading = title ? `${title}: ` : "";
  body.textContent = `${heading}${String(message || "An unexpected error occurred.")}`;
  const close = document.createElement("button");
  close.type = "button";
  close.className = "btn-close btn-close-white me-2 m-auto";
  close.setAttribute("data-bs-dismiss", "toast");
  close.setAttribute("aria-label", "Close");
  row.append(body, close);
  toast.appendChild(row);
  host.appendChild(toast);

  if (window.bootstrap?.Toast) {
    const instance = window.bootstrap.Toast.getOrCreateInstance(toast, { delay: 8000 });
    toast.addEventListener("hidden.bs.toast", () => toast.remove(), { once: true });
    instance.show();
  } else {
    toast.classList.add("show");
    toast.style.display = "block";
    toast.style.marginBottom = ".5rem";
    close.onclick = () => toast.remove();
  }
}

async function responseError(response, context) {
  let message = "";
  const raw = await response.text();
  if (raw) {
    try {
      const parsed = JSON.parse(raw);
      message = parsed?.error?.message || parsed?.message || "";
    } catch {
      message = raw;
    }
  }
  if (!message) message = response.statusText || "Request failed.";
  return new Error(`${context}: HTTP ${response.status} — ${message}`);
}

function status(id, message, bad = false) {
  const element = $(id);

  if (!element) {
    console.error(`Missing HTML element: #${id}. Message: ${message}`);
    return;
  }

  element.textContent = message;
  element.className = `small mt-2 ${bad ? "text-danger" : "text-secondary"}`;
  if (bad) notify(message);
}

function headers(json = true) {
  const h = {};
  if (json) h["Content-Type"] = "application/json";
  if (token) h.Authorization = `Bearer ${token}`;
  return h;
}

function updateTrainingControls() {
  $("train").disabled = !prepared;
  $("train").textContent = prepared
    ? "Upload and train"
    : "Preprocess files first";
}

async function ensureWasm() {
  if (!wasmReady) {
    await init();
    wasmReady = true;
  }
}

function downloadModelFile(model) {
  const blob = new Blob(
    [JSON.stringify(model, null, 2)],
    { type: "application/json" }
  );

  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");

  link.href = url;
  link.download = "trip-hop-model.json";
  document.body.appendChild(link);
  link.click();
  link.remove();

  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function fetchUpdatedModel() {
  status("trainStatus", "Requesting the updated model from the backend...");

  const response = await fetch(`${backend}/model`, {
    method: "GET",
    headers: headers(false)
  });

  if (!response.ok) {
    throw await responseError(response, "Backend request failed");
  }

  const model = await response.json();
  updatedModel = model;

  status(
    "modelStatus",
    `Received updated model · version ${model.version} · ${model.frames_learned} frames learned.`
  );

  return model;
}

if ($("saveConnection")) $("saveConnection").onclick = () => {
  backend = $("backendUrl").value.trim().replace(/\/+$/, "");
  token = $("backendToken").value.trim();

  $("backendUrl").value = backend;
  $("backendToken").value = token;

  sessionStorage.setItem("backendUrl", backend);
  sessionStorage.setItem("backendToken", token);

  status(
    "connectionStatus",
    backend
      ? "Connection settings saved for this browser session."
      : "No backend URL saved. Local preprocessing is still available."
  );
  if (backend) { loadModelTypes(); refreshModelLibrary(); }
if ($("dashboardBackend")) {
  if (!backend) $("dashboardBackend").textContent = "Not connected";
  else fetch(`${backend}/health`, {headers:headers(false)}).then(response => { if (!response.ok) throw new Error(`HTTP ${response.status}`); return response.json(); }).then(() => { $("dashboardBackend").textContent = "Connected"; if ($("workflowSettingsInfo")) $("workflowSettingsInfo").textContent = "Connection successful."; }).catch(() => { $("dashboardBackend").textContent = "Unavailable"; if ($("workflowSettingsInfo")) $("workflowSettingsInfo").textContent = "Backend check failed. Review Settings."; });
}
};

if ($("checkConnection")) $("checkConnection").onclick = async () => {
  if (!backend) {
    return status(
      "connectionStatus",
      "Enter and save a backend URL first.",
      true
    );
  }

  status("connectionStatus", "Checking backend authentication...");

  try {
    const healthResponse = await fetch(`${backend}/health`, {
      method: "GET",
      headers: headers(false)
    });
    if (!healthResponse.ok) throw await responseError(healthResponse, "Backend health check failed");
    const health = await healthResponse.json();
    if (health.cuda_required && health.cuda_device !== "CUDA device 0") {
      throw new Error("Backend health response does not confirm the required CUDA device.");
    }

    const response = await fetch(`${backend}/model`, {
      method: "GET",
      headers: headers(false)
    });
    if (!response.ok) throw await responseError(response, "Backend authentication check failed");
    const model = await response.json();

    status(
      "connectionStatus",
      `Backend healthy and authenticated · CUDA required · model version ${model.version} · ${model.frames_learned} frames.`
    );
  } catch (error) {
    status(
      "connectionStatus",
      `Connection failed: ${error.message}`,
      true
    );
  }
};

function estimateMetadata(buffer, file, sampleRate) {
  const channel = buffer.getChannelData(0);
  let energy = 0;
  let crossings = 0;
  let centroidProxy = 0;

  const step = Math.max(1, Math.floor(channel.length / 100000));
  let prev = channel[0] || 0;

  for (let i = 0; i < channel.length; i += step) {
    const x = channel[i] || 0;
    energy += x * x;

    if ((x >= 0) !== (prev >= 0)) crossings++;

    centroidProxy += Math.abs(x - prev);
    prev = x;
  }

  const n = Math.max(1, Math.ceil(channel.length / step));

  return {
    filename: file.name,
    duration_seconds: buffer.duration,
    sample_rate: sampleRate,
    channels: buffer.numberOfChannels,
    rms: Math.sqrt(energy / n),
    zero_crossing_rate: crossings / n,
    spectral_change_proxy: centroidProxy / n,
    genre_profile: "trip-hop/dub/downtempo"
  };
}

async function decodeFile(file, context) {
  const data = await file.arrayBuffer();
  const decoded = await context.decodeAudioData(data.slice(0));

  const mono = new Float32Array(decoded.length);

  for (let c = 0; c < decoded.numberOfChannels; c++) {
    const channel = decoded.getChannelData(c);

    for (let i = 0; i < channel.length; i++) {
      mono[i] += channel[i] / decoded.numberOfChannels;
    }
  }

  return {
    mono,
    metadata: estimateMetadata(decoded, file, decoded.sampleRate)
  };
}

$("preprocess").onclick = async () => {
  const files = [...$("musicFiles").files];

  if (!files.length) {
    return status(
      "preprocessStatus",
      "Choose at least one audio file.",
      true
    );
  }

  $("preprocess").disabled = true;
  $("train").disabled = true;
  $("progress").style.width = "0%";
  prepared = null;

  let context;

  try {
    await ensureWasm();
    context = new AudioContext();

    const totalFrames = [];
    const metadata = [];

    for (let i = 0; i < files.length; i++) {
      status(
        "preprocessStatus",
        `Decoding and preprocessing ${files[i].name}...`
      );

      const { mono, metadata: meta } =
        await decodeFile(files[i], context);

      const settings = getSettings();
      const targetRate = settings.sampleRate;
      const ratio = context.sampleRate / targetRate;
      const length = Math.floor(mono.length / ratio);
      const resampled = new Float32Array(length);

      for (let j = 0; j < length; j++) {
        resampled[j] = mono[Math.floor(j * ratio)] || 0;
      }

      const flat = spectrogram(
        resampled,
        settings.fftSize,
        settings.hopSize,
        settings.maxFrequency
      );
      const bins = Math.floor(settings.fftSize / 2) + 1;
      const frameCount = Math.floor(flat.length / bins);

      for (let f = 0; f < frameCount; f++) {
        const row = new Array(bins);

        for (let b = 0; b < bins; b++) {
          row[b] = Math.log1p(
            Math.max(0, flat[f * bins + b])
          );
        }

        totalFrames.push(row);
      }

      metadata.push(meta);

      $("progress").style.width =
        `${Math.round((i + 1) / files.length * 100)}%`;
    }

    if (totalFrames.length === 0) {
      throw new Error(
        "No spectral frames were generated. The audio may be too short."
      );
    }

    prepared = {
      frames: totalFrames,
      metadata
    };

    updatedModel = null;

    status(
      "preprocessStatus",
      `Preprocessing complete · ${prepared.frames.length} spectral frames from ${metadata.length} file(s).`
    );

    status(
      "trainStatus",
      backend
        ? "Prepared data is ready. You can now send it to the training backend."
        : "Prepared data is ready. Configure the backend to start training."
    );
  } catch (error) {
    prepared = null;

    status(
      "preprocessStatus",
      `Preprocessing failed: ${error.message}`,
      true
    );

    status("trainStatus", "No prepared data available.", true);
  } finally {
    if (context && context.state !== "closed") {
      await context.close();
    }

    $("preprocess").disabled = false;
    updateTrainingControls();
  }
};

$("musicFiles").onchange = () => {
  prepared = null;
  updatedModel = null;

  $("progress").style.width = "0%";

  status(
    "preprocessStatus",
    "Files changed. Preprocess them to prepare training data."
  );

  status("trainStatus", "No prepared data available.");

  updateTrainingControls();
};

$("train").onclick = async () => {
  if (!prepared) {
    return status("trainStatus", "Preprocess files first.", true);
  }

  if (!backend) {
    return status("trainStatus", "Configure the backend first.", true);
  }

  const selectedModelType = $("trainingModelType").value;
  const selectedTrainingModelId = $("trainingModelSelect")?.value || "";
  const settings = getSettings();
  let trainingSessionId;
  const totalFrames = prepared.frames.length;

  $("train").disabled = true;
  updatedModel = null;

  let completedFrames = 0;

  try {
    if (selectedTrainingModelId) {
      status("trainStatus", "Loading the selected model into the active training slot...");
      const activateResponse = await fetch(`${backend}/models/${encodeURIComponent(selectedTrainingModelId)}/activate`, {
        method: "POST",
        headers: headers(false)
      });
      if (!activateResponse.ok) throw await responseError(activateResponse, "Could not activate selected training model");
    }
    const sessionResponse = await fetch(`${backend}/training-sessions`, {
      method: "POST",
      headers: headers(),
      body: JSON.stringify({
        model_type: selectedModelType,
        preprocessing: {
          sample_rate: settings.sampleRate,
          fft_size: settings.fftSize,
          hop_size: settings.hopSize,
          max_frequency: settings.maxFrequency
        }
      })
    });
    if (!sessionResponse.ok) throw await responseError(sessionResponse, "Could not create training session");
    const session = await sessionResponse.json();
    trainingSessionId = session.training_session_id;
    if (totalFrames < 2) {
      throw new Error("At least two spectral frames are required for training.");
    }
    const batchSize = settings.batchSize;
    const totalBatches = Math.ceil(totalFrames / batchSize);
    // Distribute frames evenly so a final one-frame remainder is never sent;
    // the backend correctly requires at least two frames in every batch.
    const framesPerBatch = Math.ceil(totalFrames / totalBatches);
    for (let batch = 0; batch < totalBatches; batch++) {
      const start = batch * framesPerBatch;
      const end = Math.min(start + framesPerBatch, totalFrames);

      const payload = {
        model_type: selectedModelType,
        training_session_id: trainingSessionId,
        frames: prepared.frames.slice(start, end),
        metadata: batch === 0 ? prepared.metadata : []
      };

      status(
        "trainStatus",
        `Sending training request · batch ${batch + 1}/${totalBatches} · ${end - start} frames...`
      );

      const response = await fetch(`${backend}/train`, {
        method: "POST",
        headers: headers(),
        body: JSON.stringify(payload)
      });

      if (!response.ok) {
    throw await responseError(response, "Backend request failed");
  }

      status(
        "trainStatus",
        `Training response received · batch ${batch + 1}/${totalBatches}.`
      );

      const result = await response.json();

      completedFrames += end - start;

      status(
        "trainStatus",
        `Training progress: ${Math.round(completedFrames / totalFrames * 100)}% · ` +
        `${completedFrames}/${totalFrames} frames · model version ${result.version}.`
      );
    }

    status(
      "trainStatus",
      `Training requests completed · ${completedFrames} frames sent.`
    );

    const model = await fetchUpdatedModel();

    status(
      "trainStatus",
      `Training complete · received model version ${model.version} with ${model.frames_learned} learned frames. You can now save it to a file.`
    );
  } catch (error) {
    status(
      "trainStatus",
      `Training or model retrieval failed after ${completedFrames} frames: ${error.message}`,
      true
    );
  } finally {
    updateTrainingControls();
  }
};

$("generate").onclick = async () => {
  if (!backend) {
    return status(
      "generateStatus",
      "Save a backend URL first.",
      true
    );
  }

  if (!$("trainedModelSelect").value) {
    return status("generateStatus", "Select a trained model from the library first.", true);
  }
  $("generate").disabled = true;

  try {
    status("generateStatus", "Sending audio generation request...");

    const response = await fetch(`${backend}/generate`, {
      method: "POST",
      headers: headers(),
      body: JSON.stringify({
        model_id: $("trainedModelSelect").value,
        seconds: getSettings().generationSeconds,
        temperature: getSettings().temperature
      })
    });

    if (!response.ok) {
    throw await responseError(response, "Backend request failed");
  }

    status("generateStatus", "Receiving generated audio...");

    const blob = await response.blob();
    const url = URL.createObjectURL(blob);

    $("player").src = url;
    await $("player").play();

    status("generateStatus", "Generated WAV audio received and playing.");
  } catch (error) {
    status("generateStatus", `Generation failed: ${error.message}`, true);
  } finally {
    $("generate").disabled = false;
  }
};

$("saveModel").onclick = async () => {
  if (!backend) {
    return status(
      "modelStatus",
      "Connect the backend first.",
      true
    );
  }

  $("saveModel").disabled = true;

  try {
    status("modelStatus", "Requesting the latest model from the backend...");

    const response = await fetch(`${backend}/model/artifact`, {
      method: "GET",
      headers: headers(false)
    });
    if (!response.ok) throw await responseError(response, "Backend artifact request failed");

    const artifact = await response.json();
    updatedModel = artifact.weights || artifact;
    const version = updatedModel.version;
    const frames = updatedModel.frames_learned;

    status(
      "modelStatus",
      `Received model artifact · version ${version} · ${frames} frames. Preparing file...`
    );
    downloadModelFile(artifact);
    status(
      "modelStatus",
      `Model artifact saved to trip-hop-model.json · version ${version} · ${frames} frames.`
    );
  } catch (error) {
    status(
      "modelStatus",
      `Could not save model: ${error.message}`,
      true
    );
  } finally {
    $("saveModel").disabled = false;
  }
};

$("loadModel").onclick = async () => {
  if (!backend) {
    return status(
      "modelStatus",
      "Connect the backend first.",
      true
    );
  }

  const file = $("modelFile").files[0];

  if (!file) {
    return status(
      "modelStatus",
      "Choose a model file first.",
      true
    );
  }

  $("loadModel").disabled = true;

  try {
    status(
      "modelStatus",
      `Reading model file ${file.name}...`
    );

    const model = JSON.parse(await file.text());

    status(
      "modelStatus",
      "Sending model to the backend..."
    );

    const response = await fetch(`${backend}/model`, {
      method: "POST",
      headers: headers(),
      body: JSON.stringify(model)
    });

    if (!response.ok) {
    throw await responseError(response, "Backend request failed");
  }

    status(
      "modelStatus",
      "Model upload response received. Confirming updated model..."
    );

    const result = await response.json();

    updatedModel = await fetchUpdatedModel();

    status(
      "modelStatus",
      `Model uploaded and confirmed · version ${result.version} · ${result.frames_learned} frames learned.`
    );
  } catch (error) {
    status(
      "modelStatus",
      `Model upload failed: ${error.message}${/HTTP 400/.test(error.message) ? " · This endpoint accepts Spectral Analysis JSON models only. Import Full-Song .safetensors files with the Full-Song artifact importer on the Training page." : ""}`,
      true
    );
  } finally {
    $("loadModel").disabled = false;
  }
};

updateTrainingControls();


async function loadModelTypes() {
  if (!backend) return;
  try {
    const response = await fetch(`${backend}/model-types`, { headers: headers(false) });
    if (!response.ok) throw await responseError(response, "Could not load model capabilities");
    const types = await response.json();
    const select = $("trainingModelType");
    const previous = select.value;
    select.replaceChildren();
    for (const type of types) {
      const option = document.createElement("option");
      option.value = type.id;
      option.textContent = type.available ? type.display_name : `${type.display_name} (not available yet)`;
      option.disabled = !type.available || !type.training_supported;
      option.title = type.description;
      select.appendChild(option);
    }
    if ([...select.options].some(option => option.value === previous && !option.disabled)) select.value = previous;
    const selected = types.find(type => type.id === select.value);
    $("modelTypeHelp").textContent = selected
      ? selected.description + (selected.preprocessing ? ` Default preprocessing: ${selected.preprocessing.sample_rate} Hz, FFT ${selected.preprocessing.fft_size}, hop ${selected.preprocessing.hop_size}.` : "")
      : "No available training model type.";
  } catch (error) {
    $("modelTypeHelp").textContent = error.message;
  }
}
$("trainingModelType").addEventListener("change", () => {
  $("modelTypeHelp").textContent = $("trainingModelType").selectedOptions[0]?.title || "";
});

async function libraryRequest(path, options = {}) {
  const response = await fetch(`${backend}${path}`, { ...options, headers: { ...headers(!!options.body), ...(options.headers || {}) } });
  if (!response.ok) throw await responseError(response, "Model library request failed");
  return response.status === 204 ? null : response;
}

function libraryMessage(message, bad = false) {
  const node = $("libraryStatus");
  if (node) { node.textContent = message; node.className = `small mt-2 ${bad ? "text-danger" : "text-secondary"}`; }
}

async function refreshModelLibrary() {
  if (!backend) return libraryMessage("Save a backend URL first.", true);
  $("refreshModels").disabled = true;
  libraryMessage("Loading model library...");
  try {
    const response = await libraryRequest("/models");
    const models = await response.json();
    if ($("dashboardModelCount")) $("dashboardModelCount").textContent = `${models.length} models`;
    const activeDashboardModel = models.find(model => model.active);
    if ($("dashboardModel")) $("dashboardModel").textContent = activeDashboardModel?.name || "None selected";
    if ($("workflowModelInfo")) $("workflowModelInfo").textContent = activeDashboardModel ? `${activeDashboardModel.type} · ${activeDashboardModel.model_id}` : "No active model selected.";
    const trainedSelect = $("trainedModelSelect");
    const trainingSelect = $("trainingModelSelect");
    const previousSelection = trainedSelect.value;
    const previousTrainingSelection = trainingSelect.value;
    trainingSelect.replaceChildren();
    const defaultTrainingOption = document.createElement("option");
    defaultTrainingOption.value = "";
    defaultTrainingOption.textContent = "Default active model (new training)";
    trainingSelect.appendChild(defaultTrainingOption);
    trainedSelect.replaceChildren();
    for (const model of models) {
      if (model.type !== "spectral_analysis") continue;
      const trainingOption = document.createElement("option");
      trainingOption.value = model.model_id;
      trainingOption.textContent = `${model.name} · ${model.model_id}${model.active ? " · Active" : ""}`;
      trainingSelect.appendChild(trainingOption);
      const option = document.createElement("option");
      option.value = model.model_id;
      option.textContent = `${model.name} · ${model.model_id}${model.active ? " · Active" : ""}`;
      option.selected = model.active || model.model_id === previousSelection;
      trainedSelect.appendChild(option);
    }
    if ([...trainingSelect.options].some(option => option.value === previousTrainingSelection)) {
      trainingSelect.value = previousTrainingSelection;
    }
    if (!trainedSelect.options.length) {
      const option = document.createElement("option");
      option.value = "";
      option.textContent = "No compatible trained models available";
      trainedSelect.appendChild(option);
    }
    const host = $("modelLibraryList");
    host.replaceChildren();
    if (!models.length) {
      const empty = document.createElement("div");
      empty.className = "small text-secondary py-2";
      empty.textContent = "No models stored yet. Train a model or import a model artifact.";
      host.appendChild(empty);
    }
    for (const model of models) {
      const item = document.createElement("div");
      item.className = "list-group-item d-flex justify-content-between align-items-center gap-3 flex-wrap";
      const info = document.createElement("div");
      const title = document.createElement("div");
      title.className = "fw-semibold";
      title.textContent = model.name;
      const meta = document.createElement("div");
      meta.className = "small text-secondary";
      const createdValue = model.created_at;
      const createdDate = createdValue ? new Date(Number.isFinite(Number(createdValue)) ? Number(createdValue) * 1000 : createdValue).toLocaleString() : "creation date unavailable";
      const training = model.training || {};
      const config = [training.sample_rate ? `${training.sample_rate} Hz` : "", training.fft_size ? `FFT ${training.fft_size}` : "", training.hop_size ? `hop ${training.hop_size}` : ""].filter(Boolean).join(" · ");
      const dataset = training.dataset_description ? ` · ${training.dataset_description}` : "";
      meta.textContent = `${model.type} · ID: ${model.model_id} · ${createdDate}${config ? ` · ${config}` : ""}${dataset}${model.active ? " · Active" : ""}`;
      info.append(title, meta);
      const actions = document.createElement("div");
      actions.className = "d-flex gap-2 flex-wrap";
      const makeButton = (label, style, action) => {
        const button = document.createElement("button");
        button.type = "button"; button.className = `btn btn-sm ${style}`; button.textContent = label;
        button.onclick = async () => {
          button.disabled = true;
          try { await action(); } catch (error) { libraryMessage(error.message, true); }
          finally { button.disabled = false; }
        };
        return button;
      };
      if (!model.active) actions.appendChild(makeButton("Use model", "btn-outline-success", async () => {
        await libraryRequest(`/models/${encodeURIComponent(model.model_id)}/activate`, { method: "POST" });
        libraryMessage(`Active model: ${model.name}`);
        await refreshModelLibrary();
      }));
      actions.appendChild(makeButton("Export", "btn-outline-primary", async () => {
        const response = await libraryRequest(`/models/${encodeURIComponent(model.model_id)}`);
        const blob = await response.blob();
        const url = URL.createObjectURL(blob);
        const link = document.createElement("a"); link.href = url;
        link.download = `${model.model_id}.json`; link.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
        libraryMessage(`Exported ${model.name}.`);
      }));
      if (!model.active) actions.appendChild(makeButton("Delete", "btn-outline-danger", async () => {
        if (!confirm(`Delete model "${model.name}"? This cannot be undone.`)) return;
        await libraryRequest(`/models/${encodeURIComponent(model.model_id)}`, { method: "DELETE" });
        libraryMessage(`Deleted ${model.name}.`);
        await refreshModelLibrary();
      }));
      item.append(info, actions); host.appendChild(item);
    }
    libraryMessage(`${models.length} model(s) in library. Training selection is limited to model types supported by this backend.`);
  } catch (error) { libraryMessage(error.message, true); }
  finally { $("refreshModels").disabled = false; }
}


$("saveModelSnapshot").onclick = async () => {
  if (!backend) return libraryMessage("Save a backend URL first.", true);
  const name = $("snapshotModelName").value.trim();
  if (!name) return libraryMessage("Enter a name for this model snapshot.", true);
  $("saveModelSnapshot").disabled = true;
  try {
    const modelId = (globalThis.crypto?.randomUUID?.() || `model-${Date.now()}-${Math.random().toString(16).slice(2)}`);
    const response = await libraryRequest("/models/snapshot", {
      method: "POST",
      body: JSON.stringify({ model_id: modelId, name })
    });
    const result = await response.json();
    libraryMessage(`Saved ${result.name} as a separate model. The active model was not changed.`);
    $("snapshotModelName").value = "";
    await refreshModelLibrary();
  } catch (error) { libraryMessage(error.message, true); }
  finally { $("saveModelSnapshot").disabled = false; }
};

$("refreshModels").onclick = refreshModelLibrary;
$("importLibraryModel").onclick = async () => {
  const file = $("libraryModelFile").files[0];
  if (!backend) return libraryMessage("Save a backend URL first.", true);
  if (!file) return libraryMessage("Choose a model JSON file first.", true);
  $("importLibraryModel").disabled = true;
  try {
    const artifact = JSON.parse(await file.text());
    const response = await libraryRequest("/models", { method: "POST", body: JSON.stringify(artifact) });
    const result = await response.json();
    libraryMessage(`Imported model ${result.model_id}. Existing models were not overwritten.`);
    $("libraryModelFile").value = "";
    await refreshModelLibrary();
  } catch (error) { libraryMessage(error.message, true); }
  finally { $("importLibraryModel").disabled = false; }
};

if (backend) { loadModelTypes(); refreshModelLibrary(); }

window.addEventListener("error", (event) => {
  notify(event.error?.message || event.message || "An unexpected client-side error occurred.");
});
window.addEventListener("unhandledrejection", (event) => {
  const reason = event.reason;
  notify(reason instanceof Error ? reason.message : String(reason || "An unexpected asynchronous error occurred."));
});

if ($("dashboardBackend")) {
  const checked = sessionStorage.getItem("backendHealthCheck");
  const checkedUrl = sessionStorage.getItem("backendHealthCheckUrl");
  if (!backend) {
    $("dashboardBackend").textContent = "Not connected";
  } else if (checked === "ok" && checkedUrl === backend) {
    $("dashboardBackend").textContent = "Connected";
    if ($("workflowSettingsInfo")) $("workflowSettingsInfo").textContent = "Backend connection checked successfully.";
  } else {
    $("dashboardBackend").textContent = "Checking…";
    fetch(`${backend}/health`, { headers: headers(false) })
      .then(response => { if (!response.ok) throw new Error(`HTTP ${response.status}`); return response.json(); })
      .then(() => {
        sessionStorage.setItem("backendHealthCheck", "ok");
        sessionStorage.setItem("backendHealthCheckUrl", backend);
        $("dashboardBackend").textContent = "Connected";
        if ($("workflowSettingsInfo")) $("workflowSettingsInfo").textContent = "Backend connection checked successfully.";
      })
      .catch(() => {
        sessionStorage.setItem("backendHealthCheck", "failed");
        sessionStorage.setItem("backendHealthCheckUrl", backend);
        $("dashboardBackend").textContent = "Unavailable";
        if ($("workflowSettingsInfo")) $("workflowSettingsInfo").textContent = "Backend check failed. Review Settings.";
      });
  }
}
