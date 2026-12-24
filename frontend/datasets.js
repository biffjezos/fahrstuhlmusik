// The recordings of a training run: read them in the browser, keep them between
// visits and upload them to the server.
import { connection, request } from "./http.js?v=dev";
import { $, button, element, emit, on, status } from "./ui.js?v=dev";

const DATABASE = "fahrstuhlmusik-dataset-workspace";
const STORE = "workspace";

let items = [];
let uploadComplete = false;
let uploadQueue = null;
// Recordings are read one after the other, in the order they were chosen.
let reading = Promise.resolve();
// Who waits for the background upload to end.
let waiting = [];

const report = (message, bad = false) => status("datasetStatus", message, bad);
const worker = "serviceWorker" in navigator
  ? navigator.serviceWorker.register("./sw.js", { scope: "./" }).catch(() => null)
  : null;

function database() {
  return new Promise((resolve, reject) => {
    const open = indexedDB.open(DATABASE, 1);
    open.onupgradeneeded = () => open.result.createObjectStore(STORE);
    open.onerror = () => reject(open.error);
    open.onsuccess = () => resolve(open.result);
  });
}

async function stored() {
  const db = await database();
  return new Promise((resolve, reject) => {
    const get = db.transaction(STORE, "readonly").objectStore(STORE).get("current");
    get.onsuccess = () => { db.close(); resolve(get.result || {}); };
    get.onerror = () => { db.close(); reject(get.error); };
  });
}

async function write() {
  await restored;
  const db = await database();
  return new Promise((resolve, reject) => {
    const transaction = db.transaction(STORE, "readwrite");
    const store = transaction.objectStore(STORE);
    const get = store.get("current");
    get.onsuccess = () => store.put({
      items,
      uploadComplete,
      // The service worker records the upload's progress in the stored queue.
      uploadQueue: uploadQueue && (get.result?.uploadQueue || uploadQueue),
      manifest: $("datasetManifestEditor").value,
      datasetId: $("transformerDatasetId").value,
      description: $("datasetDescription").value,
      rights: $("datasetRightsBasis").value,
      rightsConfirmed: $("datasetRightsConfirmed").checked,
      autoSplits: $("datasetAutoSplits").checked,
    }, "current");
    transaction.oncomplete = () => { db.close(); resolve(); };
    transaction.onerror = () => { db.close(); reject(transaction.error); };
  });
}

function persist() {
  return write().catch((error) => report(`Could not keep the recordings in this browser: ${error.message}`, true));
}

async function restore() {
  const state = await stored();
  items = (state.items || []).map((item) => ({ ...item, state: item.payload ? item.state || "PROCESSED" : "ADDED" }));
  uploadComplete = !!state.uploadComplete;
  uploadQueue = state.uploadQueue || null;
  $("datasetManifestEditor").value = state.manifest || "";
  $("transformerDatasetId").value = state.datasetId || "";
  if (state.description) $("datasetDescription").value = state.description;
  if (state.rights) $("datasetRightsBasis").value = state.rights;
  $("datasetRightsConfirmed").checked = !!state.rightsConfirmed;
  $("datasetAutoSplits").checked = state.autoSplits !== false;
  renderFiles();
  if (items.length) report(`${items.length} recording(s) kept from an earlier visit.`);
}

const restored = restore().catch((error) => report(`Could not restore the recordings: ${error.message}`, true));

function changed() {
  uploadComplete = false;
}

function removeItem(id) {
  items = items.filter((item) => item.item_id !== id);
  changed();
  const editor = $("datasetManifestEditor");
  try {
    const manifest = JSON.parse(editor.value);
    manifest.items = manifest.items.filter((item) => item.item_id !== id);
    editor.value = JSON.stringify(manifest, null, 2);
  } catch {
    // An unreadable manifest is written anew.
    editor.value = "";
  }
  renderFiles();
  report(`${items.length} recording(s).`);
  return persist();
}

function renderFiles() {
  $("datasetFileList").replaceChildren(...items.map((item) => {
    const artist = item.metadata?.artist_name || "Artist not identified";
    const title = item.metadata?.track_name || item.original_filename;
    const audio = item.payload
      ? ` · ${item.duration_seconds.toFixed(1)} s · ${item.sample_rate} Hz · ${item.channels} ch · ${formatBytes(item.payload.size)}`
      : "";
    const remove = button("Remove", () => removeItem(item.item_id));
    remove.disabled = !!uploadQueue;
    return element("div", { className: "dataset-file-row" }, [
      element("div", {}, [
        element("strong", { textContent: item.original_filename }),
        element("div", { className: "small-muted", textContent: `${artist} · ${title}${audio}` }),
      ]),
      element("span", { className: "tag-muted", textContent: uploadComplete ? "UPLOADED" : item.state }),
      remove,
    ]);
  }));
  for (const id of ["datasetManifestEditor", "datasetDescription", "datasetRightsBasis", "datasetRightsConfirmed", "datasetAutoSplits"]) {
    $(id).disabled = !!uploadQueue;
  }
  emit("datasetschanged", items.length);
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
async function assignInitialSplits(entries, seed) {
  const groups = new Map();
  for (const item of entries) {
    item.metadata ||= {};
    const artistId = String(item.metadata.artist_id || "").trim().toLowerCase();
    const key = artistId ? `artist:${artistId}` : `audio:${String(item.audio_sha256 || "").toLowerCase()}`;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(item);
  }
  if (groups.size < 3) {
    // Keep the dataset uploadable; training readiness is checked only when Start training is pressed.
    for (const item of entries) item.split = "train";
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
  const targets = [0.8, 0.1, 0.1].map(ratio => entries.length * ratio);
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

function renderManifest() {
  const datasetId = $("transformerDatasetId").value.trim() || `dataset-${crypto.randomUUID()}`;
  $("transformerDatasetId").value = datasetId;
  let previous = {};
  try {
    previous = JSON.parse($("datasetManifestEditor").value);
  } catch {
    // Nothing to keep.
  }
  const earlier = new Map((previous.items || []).map((item) => [item.item_id, item]));
  const manifest = {
    ...previous,
    manifest_version: previous.manifest_version || 1,
    dataset_id: datasetId,
    description: previous.description || $("datasetDescription").value.trim(),
    items: items.filter((item) => item.payload).map((item) => ({
      ...earlier.get(item.item_id),
      item_id: item.item_id,
      audio_sha256: item.audio_sha256,
      duration_ms: item.duration_ms,
      sample_rate: item.sample_rate,
      channels: item.channels,
      split: item.split || "train",
      provenance: `Imported locally from ${item.original_filename}`,
      rights_basis: $("datasetRightsBasis").value.trim(),
      metadata: item.metadata,
    })),
  };
  $("datasetManifestEditor").value = JSON.stringify(manifest, null, 2);
  return manifest;
}

// Decode the new recordings to the server's PCM format.
async function read() {
  const context = new AudioContext();
  try {
    for (const item of items.filter((entry) => !entry.payload && entry.sourceFile)) {
      try {
        report(`Reading ${item.original_filename}…`);
        item.state = "READING";
        renderFiles();
        const decoded = await context.decodeAudioData(await item.sourceFile.arrayBuffer());
        const payload = pcmFromAudioBuffer(decoded);
        item.audio_sha256 = await sha256(payload);
        item.duration_seconds = decoded.duration;
        item.duration_ms = Math.max(1, Math.round(decoded.duration * 1000));
        item.sample_rate = decoded.sampleRate;
        item.channels = Math.min(2, decoded.numberOfChannels);
        item.payload = payload;
        item.state = "PROCESSED";
      } catch (error) {
        item.state = "UNREADABLE";
        report(`Could not read ${item.original_filename}: ${error.message || "unsupported audio"}`, true);
      }
    }
  } finally {
    await context.close();
  }
  if (items.some((item) => item.payload)) {
    const manifest = renderManifest();
    if (await assignInitialSplits(items.filter((item) => item.payload), manifest.dataset_id)) renderManifest();
  }
  renderFiles();
  const unreadable = items.filter((item) => !item.payload).length;
  if (!unreadable) report(`${items.length} recording(s) ready.`);
  await persist();
}

$("datasetAudioFiles").addEventListener("change", async (event) => {
  const files = [...event.target.files];
  event.target.value = "";
  await restored;
  const known = new Set(items.map((item) => item.source_key));
  for (const file of files) {
    const sourceKey = `${file.name}:${file.size}:${file.lastModified}`;
    if (known.has(sourceKey)) continue;
    const parsed = extractArtistTrack(file.name);
    const artistId = parsed.artist_name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "");
    const usedIds = new Set(items.map((item) => item.item_id));
    let index = items.length;
    while (usedIds.has(safeItemId(file.name, index))) index++;
    changed();
    items.push({
      item_id: safeItemId(file.name, index), original_filename: file.name, source_key: sourceKey, sourceFile: file,
      payload: null, state: "ADDED",
      metadata: { source_filename: file.name, artist_id: artistId || "unknown-artist", ...(parsed.artist_name ? { artist_name: parsed.artist_name } : {}), track_name: parsed.track_name },
    });
  }
  renderFiles();
  reading = reading.then(read).catch((error) => report(`Could not read the recordings: ${error.message}`, true));
});

async function uploadAudioChunked(datasetId, item, blob, fileIndex, totalFiles) {
  const itemPath = `/datasets/${encodeURIComponent(datasetId)}/items/${encodeURIComponent(item.item_id)}`;
  const availability = await request(`${itemPath}/availability`);
  if (availability.available) {
    item.state = "REUSED";
    renderFiles();
    await persist();
    report(`Already on server · reused ${item.original_filename} · no upload needed.`);
    return;
  }
  const session = await request(`${itemPath}/uploads`, {method:"POST"});
  if (blob.size > session.max_bytes) throw new Error(`${item.item_id} exceeds the server's ${formatBytes(session.max_bytes)} per-file upload limit.`);
  const uploadPath = `${itemPath}/uploads/${encodeURIComponent(session.upload_id)}`;
  let offset = Number(session.offset || 0), retries = 0;
  let lastOffset = offset, lastSampleAt = performance.now();
  item.state = "UPLOADING";
  renderFiles();
  while (offset < blob.size) {
    const end = Math.min(offset + session.chunk_size, blob.size);
    const chunk = blob.slice(offset, end);
    const headers = new Headers({"Content-Type":"application/octet-stream","Upload-Offset":String(offset)});
    try {
      const progress = await request(`${uploadPath}/chunks`, {method:"PUT",headers,body:chunk});
      offset = Number(progress.offset);
      retries = 0;
    } catch (error) {
      const expected = String(error.message).match(/(?:expects?|expected) byte\s+(\d+)/i);
      if (!String(error.message).startsWith("409") || retries++ >= 3) throw error;
      if (expected) offset = Number(expected[1]);
      else {
        const current = await request(uploadPath);
        offset = Number(current.offset || 0);
      }
      if (!Number.isFinite(offset) || offset < 0 || offset > blob.size) throw error;
      continue;
    }
    const confirmed = await request(uploadPath);
    const confirmedOffset = Number(confirmed.offset);
    if (!Number.isFinite(confirmedOffset) || confirmedOffset < 0 || confirmedOffset > blob.size) throw new Error(`The server returned an invalid upload offset for ${item.item_id}.`);
    offset = confirmedOffset;
    const now = performance.now();
    const elapsed = Math.max(0.001, (now - lastSampleAt) / 1000);
    const speed = Math.max(0, offset - lastOffset) / elapsed;
    const rate = speed >= 1024 * 1024 ? `${(speed / (1024 * 1024)).toFixed(2)} MB/s` : `${(speed / 1024).toFixed(1)} kB/s`;
    lastOffset = offset; lastSampleAt = now;
    report(`Uploading ${fileIndex + 1}/${totalFiles} · ${item.original_filename} · ${formatBytes(offset)} / ${formatBytes(blob.size)} · ${rate}`);
  }
  await request(`${uploadPath}/complete`, {method:"POST"});
  item.state = "UPLOADED";
  renderFiles();
  await persist();
}

function finishUpload(error) {
  for (const { resolve, reject } of waiting.splice(0)) {
    if (error) reject(error);
    else resolve();
  }
}

function uploaded() {
  uploadComplete = true;
  uploadQueue = null;
  for (const item of items) item.state = "UPLOADED";
  renderFiles();
  finishUpload();
  return persist();
}

navigator.serviceWorker?.addEventListener("message", async (event) => {
  if (event.data?.type !== "DATASET_UPLOAD_STATUS") return;
  await restored;
  report(event.data.message, !!event.data.bad);
  if (event.data.bad) finishUpload(new Error(event.data.message));
  else if (String(event.data.message).startsWith("Dataset ready")) await uploaded();
});

// Hand the queue to the service worker, which goes on when the page is closed,
// and wait for it. False without a usable service worker.
async function uploadInBackground() {
  if (!worker) return false;
  let registration = await worker;
  if (!registration?.active) registration = await navigator.serviceWorker.ready;
  if (!registration?.active) return false;
  const done = new Promise((resolve, reject) => waiting.push({ resolve, reject }));
  if (registration.sync) await registration.sync.register("fahrstuhlmusik-dataset-upload").catch(() => {});
  const state = await stored();
  if (state.uploadComplete && !state.uploadQueue) await uploaded();
  else registration.active.postMessage({ type: "START_DATASET_UPLOAD" });
  await done;
  return true;
}

// Whether the server still holds every recording of this dataset.
async function onServer(datasetId) {
  try {
    const state = await request(`/datasets/${encodeURIComponent(datasetId)}/status`);
    return state.missing_count === 0 && state.item_count === items.length;
  } catch (error) {
    if (error.message.startsWith("404")) return false;
    throw error;
  }
}

async function upload() {
  let manifest;
  try {
    manifest = JSON.parse($("datasetManifestEditor").value);
  } catch (error) {
    throw new Error(`The manifest has an error: ${error.message}`);
  }
  if (manifest?.items?.length !== items.length) throw new Error("The manifest must have exactly one entry for each recording.");
  for (const entry of manifest.items) {
    const source = items.find((item) => item.item_id === entry.item_id);
    if (!source) throw new Error(`Manifest item ${entry.item_id} has no recording.`);
    entry.rights_basis = entry.rights_basis?.trim() || $("datasetRightsBasis").value.trim();
    entry.provenance = entry.provenance?.trim() || `Imported locally: ${entry.item_id}`;
    Object.assign(entry, { audio_sha256: source.audio_sha256, duration_ms: source.duration_ms, sample_rate: source.sample_rate, channels: source.channels });
  }
  const splitsAssigned = $("datasetAutoSplits").checked && await assignInitialSplits(manifest.items, manifest.dataset_id);
  $("transformerDatasetId").value = manifest.dataset_id;
  $("datasetManifestEditor").value = JSON.stringify(manifest, null, 2);
  report("Checking the manifest…");
  const path = `/datasets/${encodeURIComponent(manifest.dataset_id)}`;
  await request("/datasets/validate", { method: "POST", json: manifest });
  if (splitsAssigned) {
    await request(`${path}/splits/assign`, { method: "POST", json: { seed: manifest.dataset_id, train_ratio: 0.8, validation_ratio: 0.1, test_ratio: 0.1 } });
  }
  const names = manifest.items.filter((item) => String(item.metadata?.source_filename || "").includes(" - "))
    .map((item) => ({ item_id: item.item_id, filename: item.metadata.source_filename, kind: "track" }));
  if (names.length) await request(`${path}/metadata/parse-filenames`, { method: "POST", json: { items: names } });
  report("Uploading…");
  const { base, token } = connection();
  uploadQueue = { backend: base, token, manifest, nextIndex: 0, uploadId: null, offset: 0, status: "pending" };
  renderFiles();
  await persist();
  if (await uploadInBackground()) return;
  uploadQueue = null;
  for (const [index, entry] of manifest.items.entries()) {
    const source = items.find((item) => item.item_id === entry.item_id);
    await uploadAudioChunked(manifest.dataset_id, entry, source.payload, index, manifest.items.length);
  }
  await uploaded();
}

// The ID of a dataset the server holds completely, uploading what is missing.
export async function ensureDataset() {
  await restored;
  await reading;
  const datasetId = $("transformerDatasetId").value.trim();
  if (!items.length) {
    if (!datasetId) throw new Error("Choose recordings first.");
    await request(`/datasets/${encodeURIComponent(datasetId)}/status`);
    return datasetId;
  }
  const unread = items.filter((item) => !item.payload);
  if (unread.length) throw new Error(`Remove what could not be read, or choose it again: ${unread.map((item) => item.original_filename).join(", ")}`);
  if (!$("datasetRightsConfirmed").checked) throw new Error("Confirm that you have permission to train on these recordings.");
  const { base, token } = connection();
  if (uploadQueue && (uploadQueue.backend !== base || uploadQueue.token !== token)) uploadQueue = null;
  if (uploadQueue) {
    await uploadInBackground();
  } else if (!uploadComplete || !await onServer(datasetId)) {
    await upload();
  }
  return $("transformerDatasetId").value;
}

for (const id of ["datasetManifestEditor", "datasetDescription", "datasetRightsBasis", "datasetRightsConfirmed", "datasetAutoSplits", "transformerDatasetId"]) {
  $(id).addEventListener("change", () => {
    if (id === "datasetManifestEditor" || id === "datasetAutoSplits") changed();
    return persist();
  });
}

$("deleteDataset").addEventListener("click", async () => {
  const id = $("transformerDatasetId").value.trim();
  if (!id) return report("There is no dataset ID to delete.", true);
  if (!confirm(`Delete dataset "${id}" from the server? Its recordings, tokens and training examples cannot be restored. Trained models and the files in this browser are kept.`)) return;
  try {
    await request(`/datasets/${encodeURIComponent(id)}`, { method: "DELETE" });
    uploadQueue = null;
    changed();
    renderFiles();
    await persist();
    report(`Dataset "${id}" was deleted from the server.`);
  } catch (error) {
    report(error.message, true);
  }
});

$("evaluateDatasetCodec").addEventListener("click", async () => {
  try {
    const id = await ensureDataset();
    report("Evaluating the codec on the server…");
    const result = await request(`/datasets/${encodeURIComponent(id)}/codec-evaluation/run`, { method: "POST" });
    report(`Codec evaluation complete · ${JSON.stringify(result)}`);
  } catch (error) {
    report(error.message, true);
  }
});

on("viewshown", (view) => {
  if (view === "train") renderFiles();
});
