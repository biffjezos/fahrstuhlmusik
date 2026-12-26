// The recordings: read them in the browser, keep them between visits and upload
// them to the server.
import init, * as library from "./pkg/audio_preprocessor.js";
import { browserTokenizer, detect } from "./browser-song.js?v=dev";
import { connection, request, save } from "./http.js?v=dev";
import { readLibrary, writeLibrary } from "./recording-library.js?v=dev";
import { $, button, element, emit, on, sha256Hex, status } from "./ui.js?v=dev";

const DATABASE = "fahrstuhlmusik-dataset-workspace";
const STORE = "workspace";
// Each recording has a record of its own, so that one change writes one.
const itemKey = (id) => `item:${id}`;

// A recording has its audio, or only the tokens a library file kept of it.
const usable = (item) => !!(item.payload || item.tokens);

let items = [];
let uploadComplete = false;
let uploading = false;
// The recording whose upload was broken off, so that it can go on there.
let resume = null;
const loaded = init();
// Files chosen again, told after the others are read.
let skipped = [];
// Recordings are read one after the other, in the order they were chosen.
let reading = Promise.resolve();

// Whoever waits for the recordings, such as Train, hears what is said about them.
let waiting = null;
// What the reading says now; it is told to whoever starts to wait.
let readingNow = "";
const report = (message, bad = false) => {
  status("datasetStatus", message, bad);
  if (!bad) waiting?.(message);
};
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

// One transaction on the store; `work` returns the requests whose results are wanted.
async function transact(mode, work) {
  const db = await database();
  return new Promise((resolve, reject) => {
    const transaction = db.transaction(STORE, mode);
    const requests = work(transaction.objectStore(STORE));
    transaction.oncomplete = () => { db.close(); resolve(requests.map((request_) => request_.result)); };
    transaction.onerror = () => { db.close(); reject(transaction.error); };
    transaction.onabort = () => { db.close(); reject(transaction.error); };
  });
}

const notKept = (error) => report(`Could not keep the recordings in this browser: ${error.message}`, true);

// The settings of the dataset, without the recordings.
async function write() {
  await restored;
  await transact("readwrite", (store) => [store.put({
    uploadComplete,
    resume,
    manifest: $("datasetManifestEditor").value,
    datasetId: $("transformerDatasetId").value,
    description: $("datasetDescription").value,
    rights: $("datasetRightsBasis").value,
    rightsConfirmed: $("datasetRightsConfirmed").checked,
    autoSplits: $("datasetAutoSplits").checked,
  }, "current")]);
}

function persist() {
  return write().catch(notKept);
}

// A recording removed meanwhile is not written back.
async function persistItem(item) {
  await restored;
  if (!items.includes(item)) return;
  await transact("readwrite", (store) => [store.put(item, itemKey(item.item_id))]).catch(notKept);
}

async function restore() {
  const [state = {}, recordings] = await transact("readonly", (store) => [
    store.get("current"),
    store.getAll(IDBKeyRange.bound("item:", "item:\uffff")),
  ]);
  items = recordings.sort((a, b) => a.added - b.added)
    .map((item) => ({ ...item, state: usable(item) ? "PROCESSED" : "ADDED" }));
  // A record of the earlier layout still holds audio and upload state that
  // nothing reads: it is written over once.
  if (state.items || state.uploadQueue) {
    delete state.items;
    delete state.uploadQueue;
    await transact("readwrite", (store) => [store.put(state, "current")]);
  }
  uploadComplete = !!state.uploadComplete;
  resume = state.resume || null;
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
  transact("readwrite", (store) => [store.delete(itemKey(id))]).catch(notKept);
  return persist();
}

function renderFiles() {
  $("datasetFileList").replaceChildren(...items.map((item) => {
    const artist = item.metadata?.artist_name || "Artist not identified";
    const title = item.metadata?.track_name || item.original_filename;
    const audio = item.payload
      ? ` · ${item.duration_seconds.toFixed(1)} s · ${item.sample_rate} Hz · ${item.channels} ch · ${formatBytes(item.payload.size)}`
      : item.tokens ? ` · ${item.duration_seconds.toFixed(1)} s · tokens only, no audio` : "";
    const remove = button("Remove", () => removeItem(item.item_id));
    remove.disabled = uploading;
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
    $(id).disabled = uploading;
  }
  const processed = items.filter(usable);
  emit("datasetschanged", {
    total: items.length,
    processed: processed.length,
    seconds: processed.reduce((sum, item) => sum + item.duration_seconds, 0),
    size: formatBytes(processed.reduce((sum, item) => sum + (item.payload || item.tokens).size, 0)),
    artists: new Set(items.map((item) => item.metadata?.artist_id)).size,
  });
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
  const planar = new Float32Array(buffer.length * buffer.numberOfChannels);
  for (let c = 0; c < buffer.numberOfChannels; c++) planar.set(buffer.getChannelData(c), c * buffer.length);
  const file = library.pcm_file(buffer.sampleRate, planar, buffer.numberOfChannels);
  return new Blob([file], { type: "application/vnd.fahrstuhlmusik.pcm" });
}
// Keeps each artist in one split. With fewer than three artists everything is
// for training and false is returned: the recordings can still be uploaded.
function assignInitialSplits(entries, seed) {
  let splits = null;
  try {
    splits = JSON.parse(library.assign_splits(JSON.stringify(entries), seed));
  } catch {
    // Whether it can be trained on is checked when training starts.
  }
  entries.forEach((entry, index) => { entry.split = splits ? splits[index].split : "train"; });
  return splits !== null;
}
function trackMetadata(filename) {
  try {
    return JSON.parse(library.track_metadata(filename));
  } catch {
    // Not "artist - title": the name is the title.
    return { track_name: library.clean_stem(filename) };
  }
}

// A recording from a library keeps what the library says of it.
const provenance = (item) => item.provenance || `Imported locally from ${item.original_filename}`;
const rightsBasis = (item) => item.rights_basis || $("datasetRightsBasis").value.trim();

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
    items: items.filter(usable).map((item) => ({
      ...earlier.get(item.item_id),
      item_id: item.item_id,
      audio_sha256: item.audio_sha256,
      duration_ms: item.duration_ms,
      sample_rate: item.sample_rate,
      channels: item.channels,
      split: item.split || "train",
      provenance: provenance(item),
      rights_basis: rightsBasis(item),
      metadata: item.metadata,
    })),
  };
  $("datasetManifestEditor").value = JSON.stringify(manifest, null, 2);
  return manifest;
}

// The digests of the files the recordings came from.
async function sources() {
  for (const item of items.filter((entry) => !entry.source_sha256 && entry.sourceFile)) {
    item.source_sha256 = await sha256Hex(item.sourceFile);
    await persistItem(item);
  }
  return new Set(items.map((item) => item.source_sha256));
}

// Decode the new recordings to the server's PCM format.
async function read() {
  await loaded;
  const context = new AudioContext();
  try {
    for (const item of items.filter((entry) => !entry.payload && entry.sourceFile)) {
      try {
        const done = items.filter((entry) => entry.payload).length;
        readingNow = `Processing recording ${done + 1} of ${items.length}: ${item.original_filename}…`;
        report(readingNow);
        item.state = "READING";
        renderFiles();
        const decoded = await context.decodeAudioData(await item.sourceFile.arrayBuffer());
        const payload = pcmFromAudioBuffer(decoded);
        item.source_sha256 ||= await sha256Hex(item.sourceFile);
        item.audio_sha256 = await sha256Hex(payload);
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
      // Kept at once: a reload goes on with the ones still to do.
      await persistItem(item);
    }
  } finally {
    readingNow = "";
    await context.close();
  }
  if (items.some(usable)) {
    const manifest = renderManifest();
    assignInitialSplits(manifest.items, manifest.dataset_id);
    for (const entry of manifest.items) {
      const item = items.find((candidate) => candidate.item_id === entry.item_id);
      if (item.split === entry.split) continue;
      item.split = entry.split;
      await persistItem(item);
    }
    renderManifest();
  }
  renderFiles();
  const unreadable = items.filter((item) => !usable(item)).length;
  if (!unreadable) report(`${items.length} of ${items.length} recording(s) processed.${skipped.length ? ` Already in the list, skipped: ${skipped.join(", ")}.` : ""}`);
  skipped = [];
  await persist();
}

$("datasetAudioFiles").addEventListener("change", async (event) => {
  const files = [...event.target.files];
  event.target.value = "";
  await restored;
  await loaded;
  const known = await sources();
  for (const file of files) {
    const sourceKey = `${file.name}:${file.size}:${file.lastModified}`;
    // The file's own bytes say whether it is here already, under any name.
    const digest = await sha256Hex(file);
    if (known.has(digest)) {
      skipped.push(file.name);
      continue;
    }
    known.add(digest);
    const parsed = trackMetadata(file.name);
    const artistId = (parsed.artist_name || "").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "");
    const usedIds = new Set(items.map((item) => item.item_id));
    let index = items.length;
    while (usedIds.has(safeItemId(file.name, index))) index++;
    changed();
    const item = {
      item_id: safeItemId(file.name, index), original_filename: file.name, source_key: sourceKey, sourceFile: file,
      source_sha256: digest, added: Date.now() + index, payload: null, state: "ADDED",
      metadata: { source_filename: file.name, artist_id: artistId || "unknown-artist", ...parsed },
    };
    items.push(item);
    await persistItem(item);
  }
  renderFiles();
  readPending();
});

function readPending() {
  reading = reading.then(read).catch((error) => report(`Could not read the recordings: ${error.message}`, true));
}

// Reading a reload broke off goes on.
restored.then(() => {
  if (items.some((item) => !usable(item))) readPending();
});

// The files of the recordings, for the model that reads them itself, and how
// many have none because they came from a library.
export async function recordingFiles() {
  await restored;
  const files = items.map((item) => item.sourceFile).filter(Boolean);
  return { files, without: items.length - files.length };
}

// What the upload says while it runs.
function uploadEvent(event) {
  const item = items.find((entry) => entry.item_id === event.item_id);
  if (item && event.state) {
    item.state = event.state;
    renderFiles();
  }
  if (event.resume) resume = { backend: connection().base, ...event.resume };
  if (event.message) report(event.message);
  if (event.resume) persist();
}

// Run the job in the service worker. A browser may stop a worker that works for
// long; it is then asked again and goes on where the upload stands.
function inWorker(active, job) {
  return new Promise((resolve, reject) => {
    let watch;
    const post = (message, heard) => {
      const channel = new MessageChannel();
      channel.port1.onmessage = ({ data }) => heard(data);
      active.postMessage(message, [channel.port2]);
    };
    const end = (error) => {
      clearInterval(watch);
      if (error) reject(new Error(error));
      else resolve();
    };
    const start = () => post({ type: "UPLOAD", job }, (event) => {
      if (event.done) end();
      else if (event.error) end(event.error);
      else {
        job.resume = event.resume || job.resume;
        uploadEvent(event);
      }
    });
    start();
    watch = setInterval(() => post({ type: "ALIVE" }, ({ running }) => {
      if (!running) start();
    }), 15000);
  });
}

// The token is only handed on in memory: to the service worker, which goes on
// when the page is left, or to the upload run here.
// `files` replaces the decoded audio of the recordings it holds.
async function transfer(manifest, files) {
  const { base, token } = connection();
  const job = {
    backend: base,
    token,
    datasetId: manifest.dataset_id,
    items: manifest.items.map(({ item_id }) => ({ item_id })),
    recordings: new Map(items.map((item) => [item.item_id, files.get(item.item_id) || item.payload])),
    resume: resume?.backend === base ? resume : null,
  };
  const active = await worker && (await navigator.serviceWorker.ready).active;
  uploading = true;
  emit("busy", { source: "upload", running: true });
  renderFiles();
  try {
    if (active) await inWorker(active, job);
    else await self.uploadDataset(job, uploadEvent);
  } catch (error) {
    // The upload does not go through request(); the status light hears it here.
    emit("serverfailure", { server: "train", error: Object.assign(error, { status: error.status || 500 }) });
    throw error;
  } finally {
    emit("busy", { source: "upload", running: false });
    uploading = false;
    renderFiles();
  }
  uploadComplete = true;
  resume = null;
  for (const item of items) item.state = "UPLOADED";
  renderFiles();
  report(`Dataset ready · ${job.items.length} audio file(s) uploaded or reused and SHA-256 verified.`);
  await persist();
}

// Whether the server still holds every recording of this dataset.
async function onServer(datasetId) {
  try {
    const state = await request(`/datasets/${encodeURIComponent(datasetId)}/status`);
    return state.missing_count === 0 && state.item_count === items.length;
  } catch (error) {
    if (error.status === 404) return false;
    throw error;
  }
}

async function upload() {
  await loaded;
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
  if ($("datasetAutoSplits").checked) assignInitialSplits(manifest.items, manifest.dataset_id);
  $("transformerDatasetId").value = manifest.dataset_id;
  const backend = $("datasetTokenizer").value;
  const has = (entry, field) => !!items.find((item) => item.item_id === entry.item_id)[field];
  const audio = manifest.items.filter((entry) => has(entry, "payload"));
  const tokensOnly = manifest.items.filter((entry) => !has(entry, "payload"));
  if (!backend && audio.length) throw new Error("Choose on the Recordings tab where the recordings are tokenized.");
  const { files, decodedOnly } = backend === "original" ? await originals({ items: audio }) : { files: new Map(), decodedOnly: [] };
  $("datasetManifestEditor").value = JSON.stringify(manifest, null, 2);
  report("Checking the manifest…");
  await request("/datasets/validate", { method: "POST", json: manifest });
  if (backend === "cpu" || backend === "webgpu") return transferTokens(manifest, backend);
  if (audio.length) {
    report("Uploading…");
    await transfer({ ...manifest, items: audio }, files);
  }
  if (tokensOnly.length) await transferTokens({ ...manifest, items: tokensOnly }, backend);
  if (audio.length && tokensOnly.length) {
    report(`Dataset ready · the audio of ${audio.length} and the tokens of ${tokensOnly.length} recording(s) are on the server.`);
  }
  if (decodedOnly.length) {
    report(`Dataset ready · the server cannot read the format of ${decodedOnly.join(", ")}: sent as decoded audio.`);
  }
}

// Describes each entry by the recording's own file and returns what to send for
// it. A format the server cannot read goes as decoded audio, and is named.
async function originals(manifest) {
  const files = new Map();
  const decodedOnly = [];
  for (const [index, entry] of manifest.items.entries()) {
    const item = items.find((candidate) => candidate.item_id === entry.item_id);
    report(`Reading ${index + 1} of ${manifest.items.length}: ${item.original_filename}…`);
    // The page is not repainted while the file is decoded.
    await new Promise((resolve) => setTimeout(resolve, 20));
    let facts;
    try {
      facts = JSON.parse(library.audio_facts(new Uint8Array(await item.sourceFile.arrayBuffer())));
    } catch {
      decodedOnly.push(item.original_filename);
      continue;
    }
    Object.assign(entry, facts, { audio_sha256: await sha256Hex(item.sourceFile) });
    files.set(item.item_id, item.sourceFile);
  }
  return { files, decodedOnly };
}

async function makeTokens(tokenizer, item, name) {
  // The encoder takes the audio in steps of just under a second.
  const seconds = Math.ceil(item.duration_seconds / 0.99);
  report(`Tokenizing ${name}…`);
  Object.assign(item, await tokenizer.tokens(item.payload,
    (second) => report(`Tokenizing ${name} · ${second}/${seconds} s…`)));
  await persistItem(item);
}

// The server gets token files made here instead of the audio.
async function transferTokens(manifest, backend) {
  uploading = true;
  emit("busy", { source: "upload", running: true });
  renderFiles();
  let tokenizer = null;
  try {
    let done = 0;
    for (const entry of manifest.items) {
      const item = items.find((candidate) => candidate.item_id === entry.item_id);
      const name = `${++done} of ${manifest.items.length}: ${item.original_filename}`;
      if (!item.tokens) {
        tokenizer ||= browserTokenizer(backend);
        await makeTokens(tokenizer, item, name);
      }
      report(`Sending the tokens of ${name}…`);
      await request(`/datasets/${encodeURIComponent(manifest.dataset_id)}/items/${encodeURIComponent(entry.item_id)}/tokens`, {
        method: "PUT",
        headers: { "Source-Sha256": entry.audio_sha256, "Input-Version": item.token_version },
        body: item.tokens,
      }).catch(async (error) => {
        // Tokens of an older build of the page are made again next time.
        if (error.status === 409) {
          delete item.tokens;
          await persistItem(item);
        }
        throw error;
      });
    }
  } finally {
    tokenizer?.close();
    emit("busy", { source: "upload", running: false });
    uploading = false;
    renderFiles();
  }
  uploadComplete = true;
  resume = null;
  for (const item of items) item.state = "UPLOADED";
  renderFiles();
  report(`Dataset ready · the tokens of ${manifest.items.length} recording(s) are on the server.`);
  await persist();
}

// The ID of a dataset the server holds completely, uploading what is missing.
export async function ensureDataset(tell) {
  waiting = tell;
  try {
    return await preparedDataset();
  } finally {
    waiting = null;
  }
}

async function preparedDataset() {
  await restored;
  if (readingNow) report(readingNow);
  await reading;
  const datasetId = $("transformerDatasetId").value.trim();
  if (!items.length) {
    if (!datasetId) throw new Error("Add recordings on the Recordings tab first.");
    await request(`/datasets/${encodeURIComponent(datasetId)}/status`);
    return datasetId;
  }
  const unread = items.filter((item) => !usable(item));
  if (unread.length) throw new Error(`Remove what could not be read, or choose it again: ${unread.map((item) => item.original_filename).join(", ")}`);
  if (!$("datasetRightsConfirmed").checked) throw new Error("Confirm on the Recordings tab that you have permission to train on these recordings.");
  report(`All ${items.length} recording(s) processed. Checking what the server has…`);
  if (!uploadComplete || !await onServer(datasetId)) {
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
    resume = null;
    changed();
    renderFiles();
    await persist();
    report(`Dataset "${id}" was deleted from the server.`);
  } catch (error) {
    report(error.message, true);
  }
});

const here = detect();
here.then(({ webgpuUnavailable: reason }) => {
  if (!reason) return;
  const option = $("datasetTokenizer").querySelector('[value="webgpu"]');
  option.disabled = true;
  option.textContent += ` (${reason})`;
  if (option.selected) $("datasetTokenizer").value = "";
});

const libraryReport = (message, bad = false) => status("recordingLibraryStatus", message, bad);

// The input version this browser's tokens are made for.
async function inputVersion() {
  const { version } = await here;
  if (!version) throw new Error("This browser cannot run the tokenizer, so it cannot tell which tokens fit.");
  return version;
}

// Write every recording's tokens and description to a library file, making the
// tokens that are missing.
async function saveLibrary() {
  await restored;
  await reading;
  const name = $("libraryName").value.trim();
  if (!name) throw new Error("Enter a library name.");
  if (!items.length) throw new Error("Add recordings on the Recordings tab first.");
  if (items.some((item) => !usable(item))) throw new Error("Remove the recordings that could not be read.");
  const unlicensed = items.filter((item) => !rightsBasis(item));
  if (unlicensed.length) throw new Error("Enter the rights / license basis on the Recordings tab (Advanced).");
  const version = await inputVersion();
  await sources();
  const missing = items.filter((item) => item.payload && item.token_version !== version);
  const backend = $("datasetTokenizer").value;
  if (missing.length && backend !== "cpu" && backend !== "webgpu") {
    throw new Error(`${missing.length} recording(s) have no tokens in this browser yet. Choose CPU or WebGPU under Tokenize on the Recordings tab, then save again.`);
  }
  uploading = true;
  emit("busy", { source: "upload", running: true });
  renderFiles();
  let tokenizer = null;
  try {
    for (const [index, item] of missing.entries()) {
      tokenizer ||= browserTokenizer(backend);
      delete item.tokens;
      libraryReport(`Tokenizing ${index + 1} of ${missing.length}: ${item.original_filename}…`);
      await makeTokens(tokenizer, item, `${index + 1} of ${missing.length}: ${item.original_filename}`);
    }
    // Two files with the same bytes are one recording.
    const bySource = new Map(items.map((item) => [item.source_sha256, item]));
    const recordings = [...bySource.values()].map((item) => ({
      tokens: item.tokens,
      entry: {
        source_sha256: item.source_sha256,
        preprocessing: item.token_version,
        filename: item.original_filename,
        artist: item.metadata?.artist_name || "",
        title: item.metadata?.track_name || item.original_filename,
        split: item.split || "train",
        duration_ms: item.duration_ms,
        sample_rate: item.sample_rate,
        channels: item.channels,
        provenance: provenance(item),
        rights_basis: rightsBasis(item),
        metadata: Object.fromEntries(Object.entries(item.metadata || {}).filter(([, value]) => typeof value === "string")),
      },
    }));
    const file = await writeLibrary(name, recordings);
    save(file, `${name.replace(/[^a-zA-Z0-9_-]+/g, "-")}.hmlib`);
    libraryReport(`Saved “${name}”: ${recordings.length} recording(s), ${formatBytes(file.size)}.`);
  } finally {
    tokenizer?.close();
    emit("busy", { source: "upload", running: false });
    uploading = false;
    renderFiles();
  }
}

// Add a library's recordings to the list, skipping the ones it holds already.
async function loadLibrary(file) {
  await restored;
  await reading;
  await loaded;
  const version = await inputVersion();
  libraryReport(`Reading ${file.name}…`);
  const { name, recordings } = await readLibrary(file);
  const known = await sources();
  let added = 0;
  let present = 0;
  let other = 0;
  for (const { entry, tokens } of recordings) {
    if (entry.preprocessing !== version) { other++; continue; }
    if (known.has(entry.source_sha256)) { present++; continue; }
    known.add(entry.source_sha256);
    const usedIds = new Set(items.map((item) => item.item_id));
    let index = items.length;
    while (usedIds.has(safeItemId(entry.filename, index))) index++;
    const item = {
      item_id: safeItemId(entry.filename, index), original_filename: entry.filename,
      source_key: `library:${entry.source_sha256}`, added: Date.now() + index, payload: null, state: "PROCESSED",
      source_sha256: entry.source_sha256, audio_sha256: entry.source_sha256,
      duration_ms: entry.duration_ms, duration_seconds: entry.duration_ms / 1000,
      sample_rate: entry.sample_rate, channels: entry.channels, split: entry.split,
      metadata: entry.metadata, provenance: entry.provenance, rights_basis: entry.rights_basis,
      tokens: new Blob([await tokens.arrayBuffer()]), token_version: entry.preprocessing,
    };
    items.push(item);
    await persistItem(item);
    added++;
  }
  if (added) {
    changed();
    renderManifest();
  }
  if (!$("libraryName").value.trim()) $("libraryName").value = name;
  renderFiles();
  await persist();
  libraryReport(`Loaded “${name}”: ${added} added, ${present} already in the list${other ? `, ${other} made by another version of the tokenizer and left out` : ""}.`);
}

$("saveLibrary").addEventListener("click", () => saveLibrary().catch((error) => libraryReport(error.message, true)));
$("loadLibraryFile").addEventListener("change", (event) => {
  const [file] = event.target.files;
  event.target.value = "";
  if (file) loadLibrary(file).catch((error) => libraryReport(`Could not load ${file.name}: ${error.message}`, true));
});

on("viewshown", (view) => {
  if (view === "recordings") renderFiles();
});
