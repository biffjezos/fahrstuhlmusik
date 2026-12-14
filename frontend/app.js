import init, { spectrogram } from "./pkg/audio_preprocessor.js";

const $ = (id) => document.getElementById(id);
let wasmReady = false;
let backend = sessionStorage.getItem("backendUrl") || "";
let token = sessionStorage.getItem("backendToken") || "";
let prepared = null;

$("backendUrl").value = backend;
$("backendToken").value = token;

function status(id, message, bad=false) {
  $(id).textContent = message;
  $(id).className = `small mt-2 ${bad ? "text-danger" : "text-secondary"}`;
}
function headers(json=true) {
  const h = {};
  if (json) h["Content-Type"] = "application/json";
  if (token) h.Authorization = `Bearer ${token}`;
  return h;
}
function updateTrainingControls() {
  $("train").disabled = !prepared;
  $("train").textContent = prepared ? "Upload and train" : "Preprocess files first";
}
async function ensureWasm() {
  if (!wasmReady) {
    await init();
    wasmReady = true;
  }
}

$("saveConnection").onclick = () => {
  backend = $("backendUrl").value.trim().replace(/\/+$/, "");
  token = $("backendToken").value;
  sessionStorage.setItem("backendUrl", backend);
  sessionStorage.setItem("backendToken", token);
  $("downloadModel").href = backend ? `${backend}/model` : "#";
  status("connectionStatus", backend
    ? "Connection settings saved for this browser session."
    : "No backend URL saved. Local preprocessing is still available.");
};
$("checkConnection").onclick = async () => {
  if (!backend) return status("connectionStatus", "Enter and save a backend URL first.", true);
  try {
    const r = await fetch(`${backend}/health`, {headers: headers(false)});
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const d = await r.json();
    status("connectionStatus", `Backend online · CUDA device: ${d.cuda_device || "not detected"}`);
  } catch (e) {
    status("connectionStatus", `Connection failed: ${e.message}`, true);
  }
};

function estimateMetadata(buffer, file, sampleRate) {
  const channel = buffer.getChannelData(0);
  let energy = 0, crossings = 0, centroidProxy = 0;
  const step = Math.max(1, Math.floor(channel.length / 100000));
  let prev = channel[0] || 0;
  for (let i=0; i<channel.length; i+=step) {
    const x = channel[i] || 0;
    energy += x*x;
    if ((x >= 0) !== (prev >= 0)) crossings++;
    centroidProxy += Math.abs(x-prev);
    prev = x;
  }
  const n = Math.max(1, Math.ceil(channel.length/step));
  return {
    filename: file.name, duration_seconds: buffer.duration, sample_rate: sampleRate,
    channels: buffer.numberOfChannels, rms: Math.sqrt(energy/n),
    zero_crossing_rate: crossings/n, spectral_change_proxy: centroidProxy/n,
    genre_profile: "trip-hop/dub/downtempo"
  };
}
async function decodeFile(file, context) {
  const data = await file.arrayBuffer();
  const decoded = await context.decodeAudioData(data.slice(0));
  const mono = new Float32Array(decoded.length);
  for (let c=0; c<decoded.numberOfChannels; c++) {
    const ch = decoded.getChannelData(c);
    for (let i=0; i<ch.length; i++) mono[i] += ch[i] / decoded.numberOfChannels;
  }
  return {mono, metadata: estimateMetadata(decoded, file, decoded.sampleRate)};
}

// This step is deliberately local-only: it does not read or require backend settings.
$("preprocess").onclick = async () => {
  const files = [...$("musicFiles").files];
  if (!files.length) return status("preprocessStatus", "Choose at least one audio file.", true);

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

    for (let i=0; i<files.length; i++) {
      status("preprocessStatus", `Decoding and preprocessing ${files[i].name}…`);
      const {mono, metadata: meta} = await decodeFile(files[i], context);

      // 22.05 kHz target keeps the feature payload and model size modest.
      const targetRate = 22050;
      const ratio = context.sampleRate / targetRate;
      const length = Math.floor(mono.length / ratio);
      const resampled = new Float32Array(length);
      for (let j=0; j<length; j++) resampled[j] = mono[Math.floor(j*ratio)] || 0;

      const flat = spectrogram(resampled, 1024, 256, 4000);
      const bins = 513;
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
      $("progress").style.width = `${Math.round((i+1)/files.length*100)}%`;
    }

    if (totalFrames.length === 0) {
      throw new Error("No spectral frames were generated. The audio may be too short.");
    }

    // Store the actual preprocessing result for the training step.
    prepared = {
      frames: totalFrames,
      metadata
    };

    status(
      "preprocessStatus",
      `Preprocessing complete · ${prepared.frames.length} spectral frames from ${metadata.length} file(s). No backend connection was used.`
    );
    status(
      "trainStatus",
      backend
        ? "Prepared data is ready to upload to the configured backend."
        : "Prepared data is ready. Add a backend URL and token whenever you want to train."
    );
  } catch (e) {
    prepared = null;
    status("preprocessStatus", `Preprocessing failed: ${e.message}`, true);
    status("trainStatus", "No prepared data available.", true);
  } finally {
    if (context && context.state !== "closed") await context.close();
    $("preprocess").disabled = false;
    updateTrainingControls();
  }
};

$("musicFiles").onchange = () => {
  prepared = null;
  $("progress").style.width = "0%";
  status("preprocessStatus", "Files changed. Preprocess them to prepare training data.");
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

  const batchSize = 128;
  const totalFrames = prepared.frames.length;
  const totalBatches = Math.ceil(totalFrames / batchSize);

  $("train").disabled = true;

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
        `Training batch ${batch + 1}/${totalBatches} · ${completedFrames}/${totalFrames} frames`
      );

      const response = await fetch(`${backend}/train`, {
        method: "POST",
        headers: headers(),
        body: JSON.stringify(payload)
      });

      if (!response.ok) {
        throw new Error(
          `Batch ${batch + 1} failed: ${await response.text()}`
        );
      }

      const result = await response.json();

      completedFrames += end - start;

      status(
        "trainStatus",
        `Training ${Math.round(completedFrames / totalFrames * 100)}% · ` +
        `Model version ${result.version}`
      );
    }

    status(
      "trainStatus",
      `Training complete · ${completedFrames} frames uploaded in ${totalBatches} batches.`
    );

  } catch (error) {
    status(
      "trainStatus",
      `Training interrupted after ${completedFrames} frames: ${error.message}`,
      true
    );
  } finally {
    updateTrainingControls();
  }
};


$("generate").onclick = async () => {
  if (!backend) return status("generateStatus", "Save a backend URL first.", true);
  $("generate").disabled = true;
  try {
    const r = await fetch(`${backend}/generate`, {
      method: "POST", headers: headers(),
      body: JSON.stringify({seconds: Number($("seconds").value), temperature: Number($("temperature").value)})
    });
    if (!r.ok) throw new Error(await r.text());
    const blob = await r.blob();
    const url = URL.createObjectURL(blob);
    $("player").src = url;
    await $("player").play();
    status("generateStatus", "Generated WAV audio.");
  } catch (e) {
    status("generateStatus", e.message, true);
  } finally {
    $("generate").disabled = false;
  }
};

$("saveModel").onclick = async () => {
  if (!backend) {
    return status("modelStatus", "Connect the backend first.", true);
  }

  try {
    const response = await fetch(`${backend}/model`, {
      headers: headers(false)
    });

    if (!response.ok) throw new Error(await response.text());

    const blob = await response.blob();
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");

    link.href = url;
    link.download = "trip-hop-model.json";
    link.click();

    URL.revokeObjectURL(url);
    status("modelStatus", "Model saved successfully.");
  } catch (e) {
    status("modelStatus", e.message, true);
  }
};

$("loadModel").onclick = async () => {
  if (!backend) {
    return status("modelStatus", "Connect the backend first.", true);
  }

  const file = $("modelFile").files[0];

  if (!file) {
    return status("modelStatus", "Choose a model file first.", true);
  }

  try {
    const model = JSON.parse(await file.text());

    const response = await fetch(`${backend}/model`, {
      method: "POST",
      headers: headers(),
      body: JSON.stringify(model)
    });

    if (!response.ok) throw new Error(await response.text());

    const result = await response.json();

    status(
      "modelStatus",
      `Model loaded · version ${result.version} · ${result.frames_learned} frames.`
    );
  } catch (e) {
    status("modelStatus", `Upload failed: ${e.message}`, true);
  }
};

if (backend) $("downloadModel").href = `${backend}/model`;
updateTrainingControls();
