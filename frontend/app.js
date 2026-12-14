import init, { spectrogram } from "./pkg/audio_preprocessor.js";

const $ = (id) => document.getElementById(id);
let wasmReady = false;
let backend = sessionStorage.getItem("backendUrl") || "";
let token = sessionStorage.getItem("backendToken") || "";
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
async function ensureWasm() {
  if (!wasmReady) { await init(); wasmReady = true; }
}
$("saveConnection").onclick = () => {
  backend = $("backendUrl").value.trim().replace(/\/+$/, "");
  token = $("backendToken").value;
  sessionStorage.setItem("backendUrl", backend);
  sessionStorage.setItem("backendToken", token);
  $("downloadModel").href = `${backend}/model`;
  status("connectionStatus", "Connection settings saved for this browser session.");
};
$("checkConnection").onclick = async () => {
  try {
    const r = await fetch(`${backend}/health`, {headers: headers(false)});
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const d = await r.json();
    status("connectionStatus", `Backend online · CUDA device: ${d.cuda_device || "not detected"}`);
  } catch (e) { status("connectionStatus", `Connection failed: ${e.message}`, true); }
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
  return {decoded, mono, metadata: estimateMetadata(decoded, file, decoded.sampleRate)};
}
$("train").onclick = async () => {
  if (!backend) return status("trainStatus", "Save a backend URL first.", true);
  const files = [...$("musicFiles").files];
  if (!files.length) return status("trainStatus", "Choose at least one audio file.", true);
  $("train").disabled = true;
  $("progress").style.width = "0%";
  try {
    await ensureWasm();
    const context = new AudioContext();
    let totalFrames = [];
    let metadata = [];
    for (let i=0; i<files.length; i++) {
      status("trainStatus", `Decoding and preprocessing ${files[i].name}…`);
      const {mono, metadata: meta} = await decodeFile(files[i], context);
      // 22.05 kHz target keeps uploads and model size modest.
      const targetRate = 22050;
      const ratio = context.sampleRate / targetRate;
      const length = Math.floor(mono.length / ratio);
      const resampled = new Float32Array(length);
      for (let j=0; j<length; j++) resampled[j] = mono[Math.floor(j*ratio)] || 0;
      const flat = spectrogram(resampled, 1024, 256);
      const bins = 513;
      const frameCount = Math.floor(flat.length / bins);
      const frames = [];
      for (let f=0; f<frameCount; f++) {
        const row = Array.from(flat.slice(f*bins, (f+1)*bins));
        // Log compression and normalization reduce dynamic range.
        frames.push(row.map(v => Math.log1p(Math.max(0, v))));
      }
      totalFrames.push(...frames);
      metadata.push(meta);
      $("progress").style.width = `${Math.round((i+1)/files.length*55)}%`;
    }
    await context.close();
    if (totalFrames.length > 12000) totalFrames = totalFrames.filter((_,i) => i % Math.ceil(totalFrames.length/12000) === 0);
    status("trainStatus", `Uploading ${totalFrames.length} spectral frames…`);
    const response = await fetch(`${backend}/train`, {
      method: "POST", headers: headers(),
      body: JSON.stringify({frames: totalFrames, metadata})
    });
    if (!response.ok) throw new Error(await response.text());
    const result = await response.json();
    $("progress").style.width = "100%";
    status("trainStatus", `Model updated · ${result.frames_learned} frames · version ${result.version}`);
  } catch (e) { status("trainStatus", e.message, true); }
  finally { $("train").disabled = false; }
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
  } catch (e) { status("generateStatus", e.message, true); }
  finally { $("generate").disabled = false; }
};
if (backend) $("downloadModel").href = `${backend}/model`;
