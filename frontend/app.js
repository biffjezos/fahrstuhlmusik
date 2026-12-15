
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

$("backendUrl").value = backend;
$("backendToken").value = token;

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

$("saveConnection").onclick = () => {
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
};

$("checkConnection").onclick = async () => {
  if (!backend) {
    return status(
      "connectionStatus",
      "Enter and save a backend URL first.",
      true
    );
  }

  status("connectionStatus", "Checking backend authentication...");

  try {
    const response = await fetch(`${backend}/model`, {
      method: "GET",
      headers: headers(false)
    });

    if (!response.ok) {
    throw await responseError(response, "Backend request failed");
  }

    const model = await response.json();

    status(
      "connectionStatus",
      `Backend connected and authenticated · model version ${model.version} · ${model.frames_learned} frames.`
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

  const batchSize = getSettings().batchSize;
  const totalFrames = prepared.frames.length;
  const totalBatches = Math.ceil(totalFrames / batchSize);

  $("train").disabled = true;
  updatedModel = null;

  let completedFrames = 0;

  try {
    for (let batch = 0; batch < totalBatches; batch++) {
      const start = batch * batchSize;
      const end = Math.min(start + batchSize, totalFrames);

      const payload = {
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

  $("generate").disabled = true;

  try {
    status("generateStatus", "Sending audio generation request...");

    const response = await fetch(`${backend}/generate`, {
      method: "POST",
      headers: headers(),
      body: JSON.stringify({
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

    const response = await fetch(`${backend}/model`, {
      method: "GET",
      headers: headers(false)
    });

    if (!response.ok) {
    throw await responseError(response, "Backend request failed");
  }

    updatedModel = await response.json();

    status(
      "modelStatus",
      `Received model version ${updatedModel.version} · ${updatedModel.frames_learned} frames. Preparing file...`
    );

    downloadModelFile(updatedModel);

    status(
      "modelStatus",
      `Model saved to trip-hop-model.json · version ${updatedModel.version} · ${updatedModel.frames_learned} frames.`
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
      `Model upload failed: ${error.message}`,
      true
    );
  } finally {
    $("loadModel").disabled = false;
  }
};

updateTrainingControls();

const activeSettings = getSettings();
if ($("seconds")) $("seconds").value = activeSettings.generationSeconds;
if ($("temperature")) $("temperature").value = activeSettings.temperature;

window.addEventListener("error", (event) => {
  notify(event.error?.message || event.message || "An unexpected client-side error occurred.");
});
window.addEventListener("unhandledrejection", (event) => {
  const reason = event.reason;
  notify(reason instanceof Error ? reason.message : String(reason || "An unexpected asynchronous error occurred."));
});
