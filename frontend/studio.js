
const studio$ = (id) => document.getElementById(id);
let studioManifest = null;
let tokenizationReport = null;
let activeFullSongJob = null;
let convertedDatasetItems = [];
let datasetSplitSeed = "";
let datasetUploadComplete = false;
let datasetUploadQueue = null;
let datasetWorkspaceLoaded = false;
let datasetWorkerRegistration = null;
if ("serviceWorker" in navigator) {
  datasetWorkerRegistration = navigator.serviceWorker.register("./sw.js", {scope:"./"}).catch(() => null);
  navigator.serviceWorker.addEventListener("message", async event => {
    if (event.data?.type !== "DATASET_UPLOAD_STATUS") return;
    if (!datasetWorkspaceLoaded) await restoreDatasetWorkspace().catch(() => {});
    studioStatus("datasetStatus", event.data.message, !!event.data.bad);
    if (String(event.data.message).startsWith("Dataset ready")) {
      datasetUploadComplete = true;
      convertedDatasetItems.forEach(item => { item.state = "UPLOADED"; });
      datasetUploadQueue = null;
      renderConvertedFiles();
      persistDatasetWorkspace().catch(() => {});
      updateDatasetControls();
    }
  });
}

function studioConnection() {
  const base = (sessionStorage.getItem("backendUrl") || "").replace(/\/+$/, "");
  const token = sessionStorage.getItem("backendToken") || "";
  if (!base) throw new Error("Add your backend URL in Settings first.");
  return { base, token };
}
async function studioRequest(path, options = {}) {
  const { base, token } = studioConnection();
  const headers = new Headers(options.headers || {});
  if (token) headers.set("Authorization", `Bearer ${token}`);
  if (options.json !== undefined) {
    headers.set("Content-Type", "application/json");
    options.body = JSON.stringify(options.json);
    delete options.json;
  }
  const response = await fetch(`${base}${path}`, { ...options, headers });
  if (!response.ok) {
    const raw = await response.text();
    let message = raw;
    try { const parsed = JSON.parse(raw); message = parsed?.error?.message || parsed?.message || raw; } catch {}
    throw new Error(`${response.status} ${response.statusText}: ${message || "Request failed"}`);
  }
  if (response.status === 204) return null;
  const type = response.headers.get("content-type") || "";
  return type.includes("application/json") ? response.json() : response;
}
function studioStatus(id, message, bad = false) {
  const el = studio$(id); if (!el) return;
  el.textContent = message;
  el.style.color = bad ? "#ff9b80" : "";
}
function safeDatasetId() {
  const value = studioManifest?.dataset_id || studio$("fullSongDatasetId")?.value.trim();
  if (!value) throw new Error("No dataset has been prepared yet. Open PREPARE / DATASET, choose audio/video files under Audio/video files, then select Preprocess listed files.");
  return value;
}
function formatBytes(bytes) {
  if (!Number.isFinite(bytes)) return "—";
  const units = ["B","KB","MB","GB"]; let value = bytes, index = 0;
  while (value >= 1024 && index < units.length - 1) { value /= 1024; index++; }
  return `${value.toFixed(index ? 1 : 0)} ${units[index]}`;
}
function safeItemId(filename, index) {
  const stem = filename.replace(/\.[^.]+$/, "");
  const slug = stem.normalize("NFKD").replace(/[^a-zA-Z0-9_-]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 80);
  return `${slug || "audio"}-${index + 1}`;
}
function pcmFromAudioBuffer(buffer) {
  const channels = buffer.numberOfChannels > 1 ? 2 : 1;
  const frames = buffer.length;
  const source = Array.from({length: buffer.numberOfChannels}, (_, i) => buffer.getChannelData(i));
  const interleaved = new Float32Array(frames * channels);
  let offset = 0;
  for (let i = 0; i < frames; i++) {
    for (let c = 0; c < channels; c++) {
      let sample;
      if (channels === 1) sample = source.reduce((sum, channel) => sum + channel[i] / source.length, 0);
      else if (source.length === 2) sample = source[c][i];
      else {
        const group = source.filter((_, channelIndex) => channelIndex % 2 === c);
        sample = group.reduce((sum, channel) => sum + channel[i] / group.length, 0);
      }
      interleaved[offset++] = Math.max(-1, Math.min(1, sample));
    }
  }
  const payload = new Uint8Array(32 + interleaved.byteLength);
  const header = new DataView(payload.buffer);
  payload.set(new TextEncoder().encode("FMSKPCM1"), 0);
  header.setUint32(8, buffer.sampleRate, true);
  header.setUint16(12, channels, true);
  header.setUint16(14, 1, true);
  header.setBigUint64(16, BigInt(frames), true);
  header.setBigUint64(24, BigInt(interleaved.byteLength), true);
  payload.set(new Uint8Array(interleaved.buffer), 32);
  return new Blob([payload], {type:"application/vnd.fahrstuhlmusik.pcm"});
}
async function sha256(blob) {
  const digest = await crypto.subtle.digest("SHA-256", await blob.arrayBuffer());
  return [...new Uint8Array(digest)].map(x => x.toString(16).padStart(2, "0")).join("");
}
async function sha256Text(value) {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(value));
  return [...new Uint8Array(digest)].map(x => x.toString(16).padStart(2, "0")).join("");
}
async function assignInitialSplits(items, seed) {
  const groups = new Map();
  for (const item of items) {
    item.metadata ||= {};
    const artistId = String(item.metadata.artist_id || "").trim().toLowerCase();
    const key = artistId ? `artist:${artistId}` : `audio:${String(item.audio_sha256 || "").toLowerCase()}`;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(item);
  }
  if (groups.size < 3) {
    // Keep the dataset uploadable; training readiness is checked only when Start training is pressed.
    for (const item of items) item.split = "train";
    return false;
  }
  const ordered = await Promise.all([...groups.entries()].map(async ([key, group]) => ({
    key, group, orderHash: await sha256Text(`${seed}${key}`)
  })));
  ordered.sort((a,b) => {
    const sizeOrder = b.group.length - a.group.length;
    if (sizeOrder) return sizeOrder;
    return a.orderHash < b.orderHash ? -1 : a.orderHash > b.orderHash ? 1 : 0;
  });
  const targets = [0.8, 0.1, 0.1].map(ratio => items.length * ratio);
  const counts = [0, 0, 0];
  const splitNames = ["train", "validation", "test"];
  ordered.forEach(({group}, index) => {
    let targetIndex = index;
    if (index >= 3) {
      targetIndex = 0;
      for (let candidate = 1; candidate < 3; candidate++) {
        const deficit = targets[candidate] - counts[candidate];
        const selectedDeficit = targets[targetIndex] - counts[targetIndex];
        if (deficit > selectedDeficit) targetIndex = candidate;
      }
    }
    for (const item of group) item.split = splitNames[targetIndex];
    counts[targetIndex] += group.length;
  });
  return true;
}
function renderConvertedFiles() {
  const host = studio$("datasetFileList");
  if (!host) return;
  host.replaceChildren();
  for (const item of convertedDatasetItems) {
    const row = document.createElement("div");
    row.className = "dataset-file-row";
    const details = document.createElement("div");
    const name = document.createElement("strong"); name.textContent = item.original_filename;
    const meta = document.createElement("div"); meta.className = "small-muted";
    const artist = item.metadata?.artist_name || "Artist not identified";
    const title = item.metadata?.track_name || item.original_filename.replace(/\.[^.]+$/, "");
    meta.textContent = item.payload ? `${artist} · ${title} · ${item.duration_seconds.toFixed(1)} sec · ${item.sample_rate} Hz · ${item.channels} ch · ${formatBytes(item.payload.size)} PCM` : `${artist} · ${title}`;
    details.append(name, meta);
    const status = document.createElement("span"); status.className = "tag-muted";
    status.textContent = item.state || (datasetUploadComplete ? "UPLOADED" : item.payload ? "PROCESSED" : "ADDED");
    const remove = document.createElement("button");
    remove.type = "button"; remove.className = "btn-quiet"; remove.textContent = "Remove"; remove.disabled = !!datasetUploadQueue;
    remove.addEventListener("click", () => {
      convertedDatasetItems = convertedDatasetItems.filter(entry => entry.item_id !== item.item_id);
      datasetUploadComplete = false;
      studioManifest = null; tokenizationReport = null;
      try { const manifest = JSON.parse(studio$("datasetManifestEditor").value || "{}"); manifest.items = (manifest.items || []).filter(entry => entry.item_id !== item.item_id); studio$("datasetManifestEditor").value = JSON.stringify(manifest, null, 2); } catch {}
      renderConvertedFiles();
      persistDatasetWorkspace();
      updateDatasetControls();
      studioStatus("datasetStatus", `${convertedDatasetItems.length} file(s) remaining.`);
    });
    row.append(details, status, remove); host.appendChild(row);
  }
}
function cleanDatasetStem(filename) {
  return filename.replace(/\.[^.]+$/, "")
    .replace(/\s*\((?:\d+\s*kbps|\d{3,4}p)\)\s*/gi, " ")
    .replace(/\b\d{3,4}p\b/gi, " ")
    .replace(/\b(?:official\s+video|official\s+audio|lyrics|lyric\s+video|music\s+video)\b/gi, " ")
    .replace(/\s+/g, " ").trim();
}
function extractArtistTrack(filename) {
  const stem = cleanDatasetStem(filename);
  let parts = stem.split(/\s+-\s+|---+/).map(value => value.trim()).filter(Boolean);
  if (parts.length >= 2 && !/\s+-\s+/.test(stem)) parts = parts.map(value => value.replace(/-/g, " ").trim());
  if (parts.length < 2) {
    const compact = stem.match(/^(.+?)---(.+)$/);
    if (compact) parts = [compact[1].replace(/-/g, " ").trim(), compact[2].replace(/-/g, " ").trim()];
  }
  if (parts.length < 2) return { artist_name: "", track_name: stem };
  return { artist_name: parts[0], track_name: parts.slice(1).join(" - ").replace(/\s*\(.*?\)\s*$/, "").trim() };
}
function persistDatasetWorkspace() {
  if (!("indexedDB" in window)) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const request = indexedDB.open("fahrstuhlmusik-dataset-workspace", 1);
    request.onupgradeneeded = () => request.result.createObjectStore("workspace");
    request.onerror = () => reject(request.error);
    request.onsuccess = () => {
      const db = request.result;
      const tx = db.transaction("workspace", "readwrite");
      const store = tx.objectStore("workspace");
      const get = store.get("current");
      get.onsuccess = () => {
        const previous = get.result || {};
        store.put({
          ...previous,
          items: datasetWorkspaceLoaded ? convertedDatasetItems : (previous.items || convertedDatasetItems),
          uploadComplete: datasetWorkspaceLoaded ? datasetUploadComplete : !!previous.uploadComplete,
          uploadQueue: datasetUploadQueue ? (previous.uploadQueue || datasetUploadQueue) : null,
          manifest: studio$("datasetManifestEditor") ? studio$("datasetManifestEditor").value : (previous.manifest || ""),
          datasetId: studio$("fullSongDatasetId") ? studio$("fullSongDatasetId").value : (previous.datasetId || ""),
          description: studio$("datasetDescription") ? studio$("datasetDescription").value : (previous.description || ""),
          rights: studio$("datasetRightsBasis") ? studio$("datasetRightsBasis").value : (previous.rights || ""),
          rightsConfirmed: studio$("datasetRightsConfirmed") ? studio$("datasetRightsConfirmed").checked : !!previous.rightsConfirmed,
          autoSplits: studio$("datasetAutoSplits") ? studio$("datasetAutoSplits").checked : previous.autoSplits !== false,
          trainer: studio$("datasetTrainerSelect") ? studio$("datasetTrainerSelect").value : (previous.trainer || ""),
          modelId: studio$("datasetModelId") ? studio$("datasetModelId").value : (previous.modelId || ""),
          autoUpload: studio$("datasetAutoUpload") ? studio$("datasetAutoUpload").checked : !!previous.autoUpload
        }, "current");
      };
      get.onerror = () => { db.close(); reject(get.error); };
      tx.oncomplete = () => { db.close(); resolve(); };
      tx.onerror = () => { db.close(); reject(tx.error); };
    };
  });
}
async function restoreDatasetWorkspace() {
  if (!("indexedDB" in window)) { datasetWorkspaceLoaded = true; return; }
  const state = await new Promise((resolve, reject) => {
    const request = indexedDB.open("fahrstuhlmusik-dataset-workspace", 1);
    request.onupgradeneeded = () => request.result.createObjectStore("workspace");
    request.onerror = () => reject(request.error);
    request.onsuccess = () => {
      const db = request.result, tx = db.transaction("workspace", "readonly");
      const get = tx.objectStore("workspace").get("current");
      get.onsuccess = () => { const value = get.result || null; db.close(); resolve(value); };
      get.onerror = () => { db.close(); reject(get.error); };
    };
  });
  if (!state) { datasetWorkspaceLoaded = true; return; }
  convertedDatasetItems = Array.isArray(state.items) ? state.items.map(item => ({...item, state: item.state || (item.payload ? "PROCESSED" : "ADDED")})) : [];
  datasetUploadComplete = !!state.uploadComplete;
  datasetUploadQueue = state.uploadQueue || null;
  datasetWorkspaceLoaded = true;
  if (studio$("datasetManifestEditor")) studio$("datasetManifestEditor").value = state.manifest || "";
  if (studio$("fullSongDatasetId")) studio$("fullSongDatasetId").value = state.datasetId || "";
  if (studio$("datasetDescription")) studio$("datasetDescription").value = state.description || "User-imported music training dataset";
  if (studio$("datasetRightsBasis")) studio$("datasetRightsBasis").value = state.rights || "";
  if (studio$("datasetRightsConfirmed")) studio$("datasetRightsConfirmed").checked = !!state.rightsConfirmed;
  if (studio$("datasetAutoSplits")) studio$("datasetAutoSplits").checked = state.autoSplits !== false;
  if (studio$("datasetTrainerSelect")) studio$("datasetTrainerSelect").value = state.trainer || "";
  if (studio$("datasetModelId")) studio$("datasetModelId").value = state.modelId || "";
  if (studio$("datasetAutoUpload")) studio$("datasetAutoUpload").checked = !!state.autoUpload;
  renderConvertedFiles();
  studioStatus("datasetStatus", convertedDatasetItems.length ? `Restored ${convertedDatasetItems.length} file(s) from this browser.` : "No training files loaded.");
  updateDatasetControls();
  maybeEnableAutoUpload();
  if (datasetUploadQueue) startBackgroundDatasetUpload();
}
function renderDatasetManifest() {
  const datasetId = studio$("fullSongDatasetId")?.value.trim() || `dataset-${crypto.randomUUID()}`;
  if (studio$("fullSongDatasetId")) studio$("fullSongDatasetId").value = datasetId;
  datasetSplitSeed = datasetId;
  const rights = studio$("datasetRightsBasis")?.value.trim() || "";
  let previous = {};
  try { previous = JSON.parse(studio$("datasetManifestEditor")?.value || "{}"); } catch {}
  const previousItems = new Map((previous.items || []).map(item => [item.item_id, item]));
  const manifest = {
    ...previous,
    manifest_version: previous.manifest_version || 1,
    dataset_id: datasetId,
    description: previous.description || studio$("datasetDescription")?.value.trim() || "User-imported music training dataset",
    items: convertedDatasetItems.map(item => ({
      ...(previousItems.get(item.item_id) || {}),
      item_id: item.item_id,
      audio_sha256: item.audio_sha256 || "0".repeat(64),
      duration_ms: item.duration_ms || 1,
      sample_rate: item.sample_rate || 22050,
      channels: item.channels || 1,
      split: item.split || "train",
      provenance: `Imported locally from ${item.original_filename}`,
      rights_basis: rights,
      metadata: item.metadata
    }))
  };
  if (studio$("datasetManifestEditor")) studio$("datasetManifestEditor").value = JSON.stringify(manifest, null, 2);
  return manifest;
}
function updateDatasetControls() {
  const hasFiles = convertedDatasetItems.length > 0;
  const processed = hasFiles && convertedDatasetItems.every(item => !!item.payload);
  const rights = !!studio$("datasetRightsConfirmed")?.checked;
  const trainer = !!studio$("datasetTrainerSelect")?.value;
  const modelId = !!studio$("datasetModelId")?.value.trim();
  const backend = !!(sessionStorage.getItem("backendUrl") || "").trim();
  const ready = rights && trainer && modelId && backend;
  if (studio$("preprocessDataset")) studio$("preprocessDataset").disabled = !hasFiles || processed || !!datasetUploadQueue;
  if (studio$("prepareDataset")) studio$("prepareDataset").disabled = !processed || !rights || datasetUploadComplete || !!datasetUploadQueue;
  if (studio$("datasetAutoUpload")) studio$("datasetAutoUpload").disabled = !ready || !!datasetUploadQueue;
  if (!ready && studio$("datasetAutoUpload")) studio$("datasetAutoUpload").checked = false;
  for (const id of ["datasetManifestEditor","datasetDescription","datasetRightsBasis","datasetRightsConfirmed","datasetAutoSplits","datasetTrainerSelect","datasetModelId"]) {
    if (studio$(id)) studio$(id).disabled = !!datasetUploadQueue;
  }
}
async function validateAutoUploadPrerequisites() {
  const trainer = studio$("datasetTrainerSelect")?.value;
  const modelId = studio$("datasetModelId")?.value.trim();
  if (!trainer || !modelId) return false;
  const {base, token} = studioConnection();
  const headers = new Headers(); if (token) headers.set("Authorization", `Bearer ${token}`);
  if (trainer === "spectral_analysis") {
    const response = await fetch(`${base}/models`, {headers});
    if (!response.ok) return false;
    const models = await response.json();
    return models.some(model => model.model_id === modelId && model.type === "spectral_analysis");
  }
  const response = await fetch(`${base}/models/full-song/${encodeURIComponent(modelId)}/artifact`, {headers});
  return response.ok;
}
async function maybeEnableAutoUpload() {
  updateDatasetControls();
  const checkbox = studio$("datasetAutoUpload");
  if (!checkbox || checkbox.disabled) return;
  try {
    const exists = await validateAutoUploadPrerequisites();
    checkbox.disabled = !exists;
    if (!exists) checkbox.checked = false;
    await persistDatasetWorkspace();
  } catch {
    checkbox.disabled = true;
    checkbox.checked = false;
  }
}
studio$("datasetAudioFiles")?.addEventListener("change", async (event) => {
  if (!datasetWorkspaceLoaded) await restoreDatasetWorkspace();
  const input = event.target, files = [...(input.files || [])];
  input.value = "";
  if (!files.length) return;
  const existing = new Set(convertedDatasetItems.map(item => item.source_key));
  for (const file of files) {
    const sourceKey = `${file.name}:${file.size}:${file.lastModified}`;
    if (existing.has(sourceKey)) continue;
    const parsed = extractArtistTrack(file.name);
    const artistId = parsed.artist_name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "");
    const usedIds = new Set(convertedDatasetItems.map(item => item.item_id));
    let index = convertedDatasetItems.length, itemId = safeItemId(file.name, index);
    while (usedIds.has(itemId)) itemId = safeItemId(file.name, ++index);
    datasetUploadComplete = false;
    convertedDatasetItems.push({
      item_id: itemId, original_filename: file.name, source_key: sourceKey, sourceFile: file,
      was_video: /\\.(mp4|m4v|mp4v)$/i.test(file.name),
      duration_seconds: 0, duration_ms: 1, sample_rate: 0, channels: 0, payload: null, state: "ADDED",
      metadata: {source_filename:file.name, artist_id:artistId || "unknown-artist", ...(parsed.artist_name ? {artist_name:parsed.artist_name} : {}), track_name:parsed.track_name}
    });
  }
  renderConvertedFiles();
  studioStatus("datasetStatus", `${convertedDatasetItems.length} file(s) added.`);
  updateDatasetControls();
  try { await persistDatasetWorkspace(); } catch(error) { studioStatus("datasetStatus", `Could not save this dataset in the browser: ${error.message}`, true); }
});
studio$("preprocessDataset")?.addEventListener("click", async () => {
  const button = studio$("preprocessDataset"); button.disabled = true;
  let context;
  try {
    context = new AudioContext();
        const pending = convertedDatasetItems.filter(item => !item.payload);
    for (let index = 0; index < pending.length; index++) {
      const item = pending[index];
      studioStatus("datasetStatus", `Preprocessing ${item.original_filename} · ${index + 1}/${pending.length}…`);
      const decoded = await context.decodeAudioData(await item.sourceFile.arrayBuffer());
      item.payload = pcmFromAudioBuffer(decoded);
      item.state = "PROCESSED";
      item.duration_seconds = decoded.duration;
      item.duration_ms = Math.max(1, Math.round(decoded.duration * 1000));
      item.sample_rate = decoded.sampleRate;
      item.channels = Math.min(2, decoded.numberOfChannels);
      renderConvertedFiles();
      updateDatasetControls();
      studioStatus("datasetStatus", `Processed ${index + 1}/${pending.length} · ${item.original_filename}`);
      await persistDatasetWorkspace();

      item.state = "FINGERPRINTING";
      renderConvertedFiles();
      studioStatus("datasetStatus", `Calculating SHA-256 · ${index + 1}/${pending.length} · ${item.original_filename}`);
      item.audio_sha256 = await sha256(item.payload);
      item.state = "PROCESSED";
      renderConvertedFiles();
      await persistDatasetWorkspace();
    }
    const manifest = renderDatasetManifest();
    if (await assignInitialSplits(convertedDatasetItems, manifest.dataset_id)) renderDatasetManifest();
    renderConvertedFiles();
    updateDatasetControls();
    await persistDatasetWorkspace();
    studioStatus("datasetStatus", `Preprocessing complete · ${convertedDatasetItems.length} file(s). Review the manifest and rights declaration.`);
    if (studio$("datasetAutoUpload")?.checked && !studio$("datasetAutoUpload").disabled) await uploadPreparedDataset();
  } catch(error) {
    studioStatus("datasetStatus", `Preprocessing failed: ${error.message}`, true);
  } finally {
    if (context && context.state !== "closed") await context.close();
    updateDatasetControls();
  }
});
async function uploadAudioChunked(datasetId, item, blob, fileIndex, totalFiles) {
  const itemPath = `/datasets/${encodeURIComponent(datasetId)}/items/${encodeURIComponent(item.item_id)}`;
  const availability = await studioRequest(`${itemPath}/availability`);
  if (availability.available) {
    item.state = "REUSED";
    renderConvertedFiles();
    await persistDatasetWorkspace().catch(() => {});
    studioStatus("datasetUploadStatus", `Already on server · reused ${item.original_filename} · no upload needed.`);
    return;
  }
  const session = await studioRequest(`${itemPath}/uploads`, {method:"POST"});
  if (blob.size > session.max_bytes) throw new Error(`${item.item_id} exceeds the server's ${formatBytes(session.max_bytes)} per-file upload limit.`);
  const uploadPath = `${itemPath}/uploads/${encodeURIComponent(session.upload_id)}`;
  let offset = Number(session.offset || 0), retries = 0;
  let lastOffset = offset, lastSampleAt = performance.now();
  item.state = "UPLOADING";
  renderConvertedFiles();
  while (offset < blob.size) {
    const end = Math.min(offset + session.chunk_size, blob.size);
    const chunk = blob.slice(offset, end);
    const headers = new Headers({"Content-Type":"application/octet-stream","Upload-Offset":String(offset)});
    try {
      const progress = await studioRequest(`${uploadPath}/chunks`, {method:"PUT",headers,body:chunk});
      offset = Number(progress.offset);
      retries = 0;
    } catch (error) {
      const expected = String(error.message).match(/(?:expects?|expected) byte\s+(\d+)/i);
      if (!String(error.message).startsWith("409") || retries++ >= 3) throw error;
      if (expected) offset = Number(expected[1]);
      else {
        const current = await studioRequest(uploadPath);
        offset = Number(current.offset || 0);
      }
      if (!Number.isFinite(offset) || offset < 0 || offset > blob.size) throw error;
      continue;
    }
    const confirmed = await studioRequest(uploadPath);
    const confirmedOffset = Number(confirmed.offset);
    if (!Number.isFinite(confirmedOffset) || confirmedOffset < 0 || confirmedOffset > blob.size) throw new Error(`The server returned an invalid upload offset for ${item.item_id}.`);
    offset = confirmedOffset;
    const now = performance.now();
    const elapsed = Math.max(0.001, (now - lastSampleAt) / 1000);
    const speed = Math.max(0, offset - lastOffset) / elapsed;
    const rate = speed >= 1024 * 1024 ? `${(speed / (1024 * 1024)).toFixed(2)} MB/s` : `${(speed / 1024).toFixed(1)} kB/s`;
    lastOffset = offset; lastSampleAt = now;
    studioStatus("datasetUploadStatus", `Uploading ${fileIndex + 1}/${totalFiles} · ${item.original_filename} · ${formatBytes(offset)} / ${formatBytes(blob.size)} · ${rate}`);
  }
  await studioRequest(`${uploadPath}/complete`, {method:"POST"});
  item.state = "UPLOADED";
  renderConvertedFiles();
  await persistDatasetWorkspace().catch(() => {});
}
async function startBackgroundDatasetUpload() {
  if (!datasetUploadQueue || !("serviceWorker" in navigator)) return false;
  try {
    let registration = await datasetWorkerRegistration;
    if (!registration?.active) registration = await navigator.serviceWorker.ready;
    if (!registration?.active) return false;
    if (registration.sync) await registration.sync.register("fahrstuhlmusik-dataset-upload").catch(() => {});
    registration.active.postMessage({type:"START_DATASET_UPLOAD"});
    return true;
  } catch {
    return false;
  }
}
async function uploadPreparedDataset() {
  if (!convertedDatasetItems.length || convertedDatasetItems.some(item => !item.payload)) throw new Error("Preprocess every listed file first.");
  if (!studio$("datasetRightsConfirmed").checked) throw new Error("Confirm that you have permission to use these recordings for model training.");
  let manifest;
  try { manifest = JSON.parse(studio$("datasetManifestEditor").value); }
  catch(error) { throw new Error(`The manifest JSON has an error: ${error.message}`); }
  if (!manifest || !Array.isArray(manifest.items) || manifest.items.length !== convertedDatasetItems.length) throw new Error("The manifest must contain exactly one entry for each loaded file.");
  const rightsDefault = studio$("datasetRightsBasis").value.trim();
  for (const item of manifest.items) {
    if (!item.rights_basis?.trim()) item.rights_basis = rightsDefault;
    if (!item.provenance?.trim()) item.provenance = `Imported locally: ${item.item_id}`;
    const source = convertedDatasetItems.find(entry => entry.item_id === item.item_id);
    if (!source) throw new Error(`Manifest item ${item.item_id} has no matching loaded audio file.`);
    if (!source.audio_sha256) {
      source.state = "FINGERPRINTING";
      renderConvertedFiles();
      studioStatus("datasetStatus", `Calculating SHA-256 · ${item.item_id}`);
      source.audio_sha256 = await sha256(source.payload);
      source.state = "PROCESSED";
      renderConvertedFiles();
      await persistDatasetWorkspace();
    }
    item.audio_sha256 = source.audio_sha256;
    item.duration_ms = source.duration_ms;
    item.sample_rate = source.sample_rate;
    item.channels = source.channels;
  }
  const autoSplits = studio$("datasetAutoSplits").checked;
  const splitsAssigned = autoSplits ? await assignInitialSplits(manifest.items, manifest.dataset_id) : false;
  studioManifest = manifest;
  studio$("fullSongDatasetId").value = manifest.dataset_id;
  studio$("datasetManifestEditor").value = JSON.stringify(manifest, null, 2);
  studioStatus("datasetStatus", "Checking manifest fields, SHA-256 digest format, duplicate-content and artist split consistency, and required metadata…");
  const validation = await studioRequest("/datasets/validate", {method:"POST",json:manifest});
  if (splitsAssigned) {
    const splitReport = await studioRequest(`/datasets/${encodeURIComponent(manifest.dataset_id)}/splits/assign`, {method:"POST",json:{seed:manifest.dataset_id,train_ratio:0.8,validation_ratio:0.1,test_ratio:0.1}});
    studioStatus("datasetStatus", `Manifest valid · ${validation.item_count} files · train ${splitReport.splits.train} / validation ${splitReport.splits.validation} / test ${splitReport.splits.test}.`);
  } else {
    studioStatus("datasetStatus", `Manifest valid · ${validation.item_count} files. Split readiness will be checked when training starts.`);
  }
  studioStatus("datasetUploadStatus", "Uploading audio…");
  const filenameItems = manifest.items.filter(item => String(item.metadata?.source_filename || "").includes(" - ")).map(item => ({item_id:item.item_id,filename:item.metadata.source_filename,kind:"track"}));
  if (filenameItems.length) await studioRequest(`/datasets/${encodeURIComponent(manifest.dataset_id)}/metadata/parse-filenames`, {method:"POST",json:{items:filenameItems}});
  if ("serviceWorker" in navigator) {
    const connection = studioConnection();
    datasetUploadQueue = {backend:connection.base,token:connection.token,manifest,nextIndex:0,uploadId:null,offset:0,status:"pending"};
    renderConvertedFiles();
    updateDatasetControls();
    await persistDatasetWorkspace();
    if (await startBackgroundDatasetUpload()) {
      studioStatus("datasetUploadStatus", `Uploading ${manifest.items.length} audio file(s)…`);
      return;
    }
    datasetUploadQueue = null;
    await persistDatasetWorkspace();
  }
  let uploaded = 0;
  for (const item of manifest.items) {
    const source = convertedDatasetItems.find(entry => entry.item_id === item.item_id);
    await uploadAudioChunked(manifest.dataset_id, item, source.payload, uploaded, manifest.items.length);
    uploaded++;
  }
  datasetUploadComplete = true;
  await persistDatasetWorkspace();
  updateDatasetControls();
  studioStatus("datasetUploadStatus", `Dataset ingest complete · ${uploaded} audio file(s) uploaded or reused · SHA-256 verified.`);
  studioStatus("datasetStatus", "Dataset is ready for training.");
  studioStatus("pipelineStatus", "Dataset is ingested. Run EnCodec tokenization, pack training examples, then start training.");
}
studio$("prepareDataset")?.addEventListener("click", async () => {
  const button = studio$("prepareDataset"); button.disabled = true;
  try { await uploadPreparedDataset(); }
  catch(error) { studioStatus("datasetUploadStatus", error.message, true); }
  finally { updateDatasetControls(); }
});
for (const id of ["datasetDescription","datasetRightsBasis","datasetRightsConfirmed","datasetAutoSplits","datasetTrainerSelect","datasetModelId","datasetAutoUpload","datasetManifestEditor"]) {
  studio$(id)?.addEventListener("change", async () => {
    await persistDatasetWorkspace().catch(() => {});
    if (id === "datasetTrainerSelect" || id === "datasetModelId" || id === "datasetRightsConfirmed") await maybeEnableAutoUpload();
    else updateDatasetControls();
  });
}
studio$("datasetAutoUpload")?.addEventListener("change", async () => {
  await persistDatasetWorkspace().catch(() => {});
  if (studio$("datasetAutoUpload").checked && convertedDatasetItems.length && convertedDatasetItems.every(item => item.payload)) {
    try { await uploadPreparedDataset(); } catch(error) { studioStatus("datasetStatus", error.message, true); }
  }
});
restoreDatasetWorkspace().catch(error => studioStatus("datasetStatus", `Could not restore the dataset workspace: ${error.message}`, true));
studio$("refreshDataset")?.addEventListener("click", async () => {
  try {
    const id = safeDatasetId();
    const result = await studioRequest(`/datasets/${encodeURIComponent(id)}/status`);
    studioStatus("datasetStatus", JSON.stringify(result, null, 2));
  } catch (error) { studioStatus("datasetStatus", error.message, true); }
});

studio$("deleteDataset")?.addEventListener("click", async () => {
  const current = studio$("fullSongDatasetId")?.value.trim() || studioManifest?.dataset_id || "";
  const id = prompt("Delete which dataset from the server? Its recordings, tokens and training examples are removed and cannot be restored. Trained models and files in this browser are kept. Dataset ID:", current)?.trim();
  if (!id) return;
  try {
    await studioRequest(`/datasets/${encodeURIComponent(id)}`, {method:"DELETE"});
    datasetUploadQueue = null;
    datasetUploadComplete = false;
    if (studio$("datasetAutoUpload")) studio$("datasetAutoUpload").checked = false;
    await persistDatasetWorkspace();
    updateDatasetControls();
    studioStatus("datasetStatus", `Dataset "${id}" was deleted from the server.`);
  } catch (error) { studioStatus("datasetStatus", error.message, true); }
});

studio$("tokenizeDataset")?.addEventListener("click", async () => {
  try {
    const id = safeDatasetId();
    studioStatus("pipelineStatus", "Running EnCodec tokenization. This can take some time on large datasets…");
    tokenizationReport = await studioRequest(`/datasets/${encodeURIComponent(id)}/codec-tokens/prepare`, {method:"POST"});
    const count = tokenizationReport.items?.length || 0;
    studioStatus("pipelineStatus", `Tokenization complete · ${count} item(s) · ${tokenizationReport.total_token_frames?.toLocaleString() || "—"} token frames · ${tokenizationReport.total_tokenization_wall_seconds?.toFixed?.(1) || "—"} sec. Now pack the training examples.`);
  } catch (error) { studioStatus("pipelineStatus", error.message, true); }
});

studio$("prepareCodecExamples")?.addEventListener("click", async () => {
  try {
    const id = safeDatasetId();
    if (!tokenizationReport?.items?.length) throw new Error("Run EnCodec tokenization first.");
    const items = tokenizationReport.items.map(item => ({
      item_id:item.item_id, source_sha256:item.source_sha256,
      token_sha256:item.token_sha256, token_object_key:item.token_object_key
    }));
    const result = await studioRequest(`/datasets/${encodeURIComponent(id)}/codec-training-examples/prepare`, {method:"POST",json:{items}});
    studioStatus("pipelineStatus", `Training examples packed · ${result.example_count} examples · ${result.frame_count?.toLocaleString?.() || "—"} frames. Dataset is ready for Full-Song training.`);
  } catch (error) { studioStatus("pipelineStatus", error.message, true); }
});

studio$("evaluateDatasetCodec")?.addEventListener("click", async () => {
  try {
    const id = safeDatasetId();
    studioStatus("pipelineStatus", "Running the codec evaluation on the GPU backend…");
    const report = await studioRequest(`/datasets/${encodeURIComponent(id)}/codec-evaluation/run`);
    studioStatus("pipelineStatus", `Codec evaluation complete · ${JSON.stringify(report)}`);
  } catch (error) { studioStatus("pipelineStatus", error.message, true); }
});

studio$("initializeFullSong")?.addEventListener("click", async () => {
  const button = studio$("initializeFullSong"); button.disabled = true;
  studioStatus("fullSongStatus", "Initializing Full-Song model…");
  try {
    const modelId = studio$("fullSongModelId").value.trim();
    const seed = Number(studio$("fullSongSeed").value);
    if (!modelId || !/^[a-zA-Z0-9_-]{1,96}$/.test(modelId)) throw new Error("Model ID must use 1–96 letters, digits, hyphens, or underscores.");
    if (!Number.isSafeInteger(seed) || seed < 0) throw new Error("Seed must be a non-negative integer.");
    const result = await studioRequest("/models/full-song/initialize", {method:"POST",json:{model_id:modelId,seed}});
    studioStatus("fullSongStatus", `Initialized ${modelId} · ${Number(result?.manifest?.parameter_count || result?.parameter_count || 0).toLocaleString()} parameters · artifact ready.`);
  } catch (error) { studioStatus("fullSongStatus", error.message, true); }
  finally { button.disabled = false; }
});


studio$("validateFullSongArtifact")?.addEventListener("click", async () => {
  try {
    const modelId=studio$("fullSongModelId").value.trim();
    if(!modelId) throw new Error("Enter a Full-Song model ID.");
    const result=await studioRequest(`/models/full-song/${encodeURIComponent(modelId)}/artifact`);
    studioStatus("fullSongStatus",`Artifact valid · ${result.model_id || modelId} · ${result.parameter_count?.toLocaleString?.() || "parameter count recorded"} parameters.`);
  } catch(error) { studioStatus("fullSongStatus",error.message,true); }
});
studio$("importFullSongArtifact")?.addEventListener("click", async () => {
  const button=studio$("importFullSongArtifact"); button.disabled=true;
  try {
    const modelId=studio$("fullSongModelId").value.trim();
    const file=studio$("fullSongArtifactFile").files?.[0];
    if(!modelId || !/^[a-zA-Z0-9_-]{1,96}$/.test(modelId)) throw new Error("Enter a valid Full-Song model ID first.");
    if(!file) throw new Error("Choose a .safetensors artifact to import.");
    const {base,token}=studioConnection();
    const headers=new Headers({"Content-Type":"application/octet-stream"});
    if(token) headers.set("Authorization",`Bearer ${token}`);
    const response=await fetch(`${base}/models/full-song/import/${encodeURIComponent(modelId)}`,{method:"POST",headers,body:file});
    if(!response.ok) { const message=await response.text(); throw new Error(`Artifact import failed: ${response.status} ${message}`); }
    const result=await response.json();
    studioStatus("fullSongStatus",`Imported and validated ${modelId} · ${Number(result?.manifest?.parameter_count || result?.parameter_count || 0).toLocaleString()} parameters.`);
  } catch(error) { studioStatus("fullSongStatus",error.message,true); }
  finally { button.disabled=false; }
});

function renderFullSongJob(job) {
  activeFullSongJob = job.job_id || activeFullSongJob;
  const metrics = studio$("fullSongJobMetrics");
  const values = [
    ["STATE", job.state || "—"],
    ["STEP", job.global_step ?? job.step ?? "—"],
    ["LOSS", typeof job.loss === "number" ? job.loss.toFixed(5) : (job.train_loss ?? "—")]
  ];
  metrics.replaceChildren(...values.map(([label,value]) => {
    const node=document.createElement("div"), small=document.createElement("small"), strong=document.createElement("strong");
    small.textContent=label; strong.textContent=String(value); node.append(small,strong); return node;
  }));
  studio$("cancelFullSongTraining").disabled = ["completed","failed","cancelled"].includes(job.state);
  const downloadButton = studio$("downloadFullSongRevision");
  if (downloadButton) downloadButton.disabled = job.state !== "completed";
  studioStatus("fullSongStatus", `Job ${job.job_id || activeFullSongJob || ""} · ${job.state || "status unavailable"}${job.message ? " · "+job.message : ""}`);
}
let fullSongPollTimer = null;
async function refreshFullSongJob() {
  const jobId = studio$("fullSongJobId").value.trim() || activeFullSongJob;
  if (!jobId) throw new Error("Enter or start a Full-Song job ID first.");
  const job = await studioRequest(`/models/full-song/training-jobs/${encodeURIComponent(jobId)}`);
  renderFullSongJob(job); return job;
}
async function pollFullSongJob() {
  try {
    const job = await refreshFullSongJob();
    if (["completed","failed","cancelled"].includes(job.state)) {
      if (fullSongPollTimer) clearTimeout(fullSongPollTimer);
      fullSongPollTimer = null;
      return;
    }
    fullSongPollTimer = setTimeout(pollFullSongJob, 2500);
  } catch (error) {
    studioStatus("fullSongStatus", `Job status polling paused: ${error.message}`, true);
    fullSongPollTimer = null;
  }
}
studio$("refreshFullSongJob")?.addEventListener("click", async () => {
  try { await refreshFullSongJob(); } catch(error) { studioStatus("fullSongStatus", error.message, true); }
});
studio$("startFullSongTraining")?.addEventListener("click", async () => {
  const button=studio$("startFullSongTraining"); button.disabled=true;
  try {
    const modelId=studio$("fullSongModelId").value.trim(), datasetId=safeDatasetId();
    const epochs=Number(studio$("fullSongEpochs").value), learningRate=Number(studio$("fullSongLearningRate").value);
    if(!modelId) throw new Error("Initialize a Full-Song model first.");
    if(!Number.isInteger(epochs)||epochs<1||epochs>100) throw new Error("Epochs must be between 1 and 100.");
    if(!Number.isFinite(learningRate)||learningRate<1e-7||learningRate>1e-2) throw new Error("Learning rate must be between 1e-7 and 1e-2.");
    const jobId=studio$("fullSongJobId").value.trim() || undefined;
    const resume=studio$("resumeFullSong").checked;
    studioStatus("fullSongStatus","Checking dataset readiness. If needed, EnCodec tokenization and training-example packing will run automatically before the requested epochs begin…");
    const started=await studioRequest("/models/full-song/train",{method:"POST",json:{model_id:modelId,dataset_id:datasetId,epochs,learning_rate:learningRate,resume,job_id:jobId}});
    activeFullSongJob=started.job_id || jobId;
    if(activeFullSongJob) studio$("fullSongJobId").value=activeFullSongJob;
    studioStatus("fullSongStatus",`Training job accepted · ${activeFullSongJob || "job ID pending"}.`);
    await refreshFullSongJob();
    if (fullSongPollTimer) clearTimeout(fullSongPollTimer);
    fullSongPollTimer = setTimeout(pollFullSongJob, 2500);
  } catch(error) { studioStatus("fullSongStatus",error.message,true); }
  finally { button.disabled=false; }
});
studio$("downloadFullSongRevision")?.addEventListener("click", async () => {
  const button=studio$("downloadFullSongRevision"); button.disabled=true;
  try {
    const modelId=studio$("fullSongModelId").value.trim();
    const jobId=studio$("fullSongJobId").value.trim() || activeFullSongJob;
    if(!modelId || !jobId) throw new Error("Enter the model ID and completed training job ID.");
    const {base,token}=studioConnection();
    const headers=new Headers(); if(token) headers.set("Authorization",`Bearer ${token}`);
    const response=await fetch(`${base}/models/full-song/${encodeURIComponent(modelId)}/revisions/${encodeURIComponent(jobId)}/artifact`,{headers});
    if(!response.ok) throw new Error(`Model download failed: ${response.status} ${await response.text()}`);
    const blob=await response.blob();
    const url=URL.createObjectURL(blob), link=document.createElement("a");
    link.href=url; link.download=`${modelId}-${jobId}.safetensors`;
    document.body.append(link); link.click(); link.remove(); setTimeout(()=>URL.revokeObjectURL(url),30000);
    studioStatus("fullSongStatus",`Downloaded trained model revision ${jobId} (${(blob.size/1048576).toFixed(1)} MiB).`);
  } catch(error) { studioStatus("fullSongStatus",error.message,true); }
  finally { button.disabled=false; }
});

studio$("cancelFullSongTraining")?.addEventListener("click", async () => {
  try {
    const jobId=studio$("fullSongJobId").value.trim() || activeFullSongJob;
    if(!jobId) throw new Error("No active job ID.");
    await studioRequest(`/models/full-song/training-jobs/${encodeURIComponent(jobId)}`,{method:"POST"});
    studioStatus("fullSongStatus",`Cancellation requested for ${jobId}.`);
    await refreshFullSongJob();
  } catch(error) { studioStatus("fullSongStatus",error.message,true); }
});
async function loadArchitectureSummary() {
  try {
    const report=await studioRequest("/models/full-song/architecture");
    const config=report.config || report;
    const stats=studio$("architectureSummary");
    const items=[
      ["LAYERS",config.layers],
      ["HIDDEN SIZE",config.hidden_size],
      ["PARAMETERS",report.parameter_count ? Number(report.parameter_count).toLocaleString() : "See manifest"]
    ];
    if(stats && items.every(x=>x[1]!==undefined)) stats.replaceChildren(...items.map(([a,b])=>{const d=document.createElement("div"),s=document.createElement("small"),v=document.createElement("strong");s.textContent=a;v.textContent=String(b);d.append(s,v);return d;}));
  } catch(error) { studioStatus("fullSongStatus",`Architecture unavailable: ${error.message}`); }
}
loadArchitectureSummary();
const settings = (()=>{try{return JSON.parse(sessionStorage.getItem("appSettings")||"{}")}catch{return {}}})();
if(studio$("durationSummary")) studio$("durationSummary").textContent=`${settings.generationSeconds || 12} sec`;
if(studio$("temperatureSummary")) studio$("temperatureSummary").textContent=String(settings.temperature || 0.8);

