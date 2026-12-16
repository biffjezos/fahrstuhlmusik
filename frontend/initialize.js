const $ = (id) => document.getElementById(id);
const FORMAT_VERSION = 1;
function config() {
  const fftSize = Number($("fftSize").value);
  return { fftSize, bins: Math.floor(fftSize / 2) + 1, hopSize: fftSize / 4 };
}
function updateEstimate() {
  const c = config();
  const bytes = c.bins * Float32Array.BYTES_PER_ELEMENT;
  $("parameterCount").textContent = c.bins.toLocaleString();
  $("weightSize").textContent = bytes < 1024 ? `${bytes} B` : `${(bytes / 1024).toFixed(1)} KiB`;
  $("preprocessing").textContent = `22,050 Hz · FFT ${c.fftSize} · hop ${c.hopSize}`;
}
function seededRandom(seed) {
  let state = seed >>> 0;
  return () => {
    state += 0x6D2B79F5;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function makeArtifact() {
  const c = config();
  const name = $("modelName").value.trim();
  if (!name || name.length > 160) throw new Error("Enter a model name containing 1–160 characters.");
  const seed = Number($("seed").value);
  if (!Number.isInteger(seed) || seed < 0 || seed > 4294967295) throw new Error("Seed must be an integer from 0 to 4,294,967,295.");
  const random = seededRandom(seed);
  const mean = Array.from({ length: c.bins }, () =>
    $("initMode").value === "zeros" ? 0 : (random() * 2 - 1) * 0.01
  );
  const id = globalThis.crypto?.randomUUID?.() || `spectral-${Date.now()}-${seed}`;
  return {
    format_version: FORMAT_VERSION,
    model_id: id,
    type: "spectral_analysis",
    name,
    created_at: new Date().toISOString(),
    training: {
      sample_rate: 22050,
      fft_size: c.fftSize,
      hop_size: c.hopSize,
      dataset_description: null,
      parameters: { initialization: $("initMode").value, seed, parameter_count: c.bins }
    },
    weights: { version: 0, bins: c.bins, mean, transitions: [], frames_learned: 0 }
  };
}
function download(artifact) {
  const blob = new Blob([JSON.stringify(artifact, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `${artifact.model_id}.json`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
$("fftSize").addEventListener("change", updateEstimate);
$("initialize").addEventListener("click", async () => {
  const button = $("initialize");
  button.disabled = true;
  try {
    const artifact = makeArtifact();
    let backend = sessionStorage.getItem("backendUrl") || "";
    while (backend.endsWith("/")) backend = backend.slice(0, -1);
    const token = sessionStorage.getItem("backendToken") || "";
    if (!backend) throw new Error("Model created locally but not uploaded: configure the backend in Settings, then initialize again.");
    const response = await fetch(`${backend}/models`, {
      method: "POST",
      headers: { "Content-Type": "application/json", ...(token ? { "Authorization": `Bearer ${token}` } : {}) },
      body: JSON.stringify(artifact)
    });
    if (!response.ok) {
      const raw = await response.text();
      let detail = raw;
      try { const parsed = JSON.parse(raw); detail = parsed?.error?.message || parsed?.message || raw; } catch {}
      throw new Error(`Model was initialized locally but server upload failed (${response.status}): ${detail}`);
    }
    download(artifact);
    $("status").textContent = `Initialized and uploaded ${artifact.name} · ${artifact.weights.bins.toLocaleString()} values. It is now in the server model library.`;
    $("status").className = "small text-success mt-3";
  } catch (error) {
    $("status").textContent = error.message;
    $("status").className = "small text-danger mt-3";
  } finally { button.disabled = false; }
});
updateEstimate();
