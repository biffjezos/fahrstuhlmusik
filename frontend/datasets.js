// The recordings: read them in the browser, keep them between visits and upload
// them to the server.
import init, * as library from "./pkg/audio_preprocessor.js";
import { browserTokenizer, webgpuUnavailable } from "./browser-song.js?v=dev";
import { connection, request } from "./http.js?v=dev";
import { $, button, element, emit, on, sha256Hex, status } from "./ui.js?v=dev";

const DATABASE = "fahrstuhlmusik-dataset-workspace";
const STORE = "workspace";
// Each recording has a record of its own, so that one change writes one.
const itemKey = (id) => `item:${id}`;

const usable = (item) => !!item.payload;
// The places that make tokens in this browser.
const inBrowser = (backend) => backend === "cpu" || backend === "webgpu";
// The recording being processed, so that removing it ends its work.
let current = null;

let items = [];
let uploadComplete = false;
let uploading = false;
// The recording whose upload was broken off, so that it can go on there.
let resume = null;
const loaded = init();
// The person stopped the work: nothing goes on until they ask for it.
let stop = new AbortController();
const stopped = () => new Error("Stopped. What is done is kept.");
const checkStop = () => { if (stop.signal.aborted) throw stopped(); };
// A run the person started, from the first decode to the last upload.
let runAsked = false;
let readingActive = false;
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
    const failed = () => { db.close(); reject(transaction.error || new Error("the browser refused to store it")); };
    transaction.onerror = failed;
    transaction.onabort = failed;
  });
}

// Decoded audio is large; a browser that is out of room says so only by name.
const notKept = (error) => report(`Could not keep the recordings in this browser: ${
  error.name === "QuotaExceededError" ? "its storage for this page is full. They are gone after a reload." : error.message || error.name
}`, true);

// The settings of the dataset, without the recordings.
async function write() {
  await restored;
  await transact("readwrite", (store) => [store.put({
    uploadComplete,
    resume,
    stopped: stop.signal.aborted,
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
    .map((item) => ({ ...item, state: item.payload ? "PROCESSED" : "ADDED" }));
  // A record of the earlier layout still holds audio and upload state that
  // nothing reads: it is written over once.
  if (state.items || state.uploadQueue) {
    delete state.items;
    delete state.uploadQueue;
    await transact("readwrite", (store) => [store.put(state, "current")]);
  }
  if (state.stopped) stop.abort();
  for (const item of items) if (item.error) item.state = "UNREADABLE";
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

// What processing at `backend` still has to do; a failed recording waits until
// the person asks for it.
const waitingAt = (backend) => items.filter((item) => !item.error && item.sourceFile
  && (!item.payload || (inBrowser(backend) && !item.tokens)));

function showControls() {
  const busy = runAsked || readingActive || uploading;
  $("processRecordings").disabled = busy;
  $("datasetTokenizer").disabled = busy;
  $("stopProcessing").hidden = !busy;
  $("stopProcessing").disabled = stop.signal.aborted;
}

// The upload may be running in the service worker.
function stopUpload() {
  self.uploadStopped = true;
  navigator.serviceWorker?.controller?.postMessage({ type: "STOP" });
}

function stopWork() {
  stop.abort();
  stopUpload();
  if (readingActive) report("Stopping…");
  showControls();
  return persist();
}

// The person asks for the work to go on.
function goOn() {
  if (!stop.signal.aborted) return;
  stop = new AbortController();
  showControls();
  persist();
}

// Runs work that sends or changes the recordings: none can be removed meanwhile.
async function working(work) {
  uploading = true;
  emit("busy", { source: "upload", running: true });
  renderFiles();
  try {
    return await work();
  } catch (error) {
    report(error.message, true);
    throw error;
  } finally {
    emit("busy", { source: "upload", running: false });
    uploading = false;
    renderFiles();
  }
}

// A removed recording is not worked on or sent again.
function removeItem(id) {
  // A service worker may still be sending from before a reload.
  stopUpload();
  if (current?.id === id) current.abort.abort();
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
      : "";
    const remove = button("Remove", () => removeItem(item.item_id));
    remove.disabled = uploading;
    return element("div", { className: "dataset-file-row" }, [
      element("div", {}, [
        element("strong", { textContent: item.original_filename }),
        element("div", { className: "small-muted", textContent: `${artist} · ${title}${audio}` }),
        ...(item.error ? [
          element("div", { className: "small-muted", textContent: `Failed: ${item.error}` }),
          button("Retry", () => retry(item)),
        ] : []),
      ]),
      element("span", { className: "tag-muted", textContent: uploadComplete ? "UPLOADED" : item.state }),
      remove,
    ]);
  }));
  for (const id of ["datasetManifestEditor", "datasetDescription", "datasetRightsBasis", "datasetRightsConfirmed", "datasetAutoSplits"]) {
    $(id).disabled = uploading;
  }
  const processed = items.filter((item) => item.payload);
  emit("datasetschanged", {
    total: items.length,
    processed: processed.length,
    seconds: processed.reduce((sum, item) => sum + item.duration_seconds, 0),
    size: formatBytes(processed.reduce((sum, item) => sum + item.payload.size, 0)),
    artists: new Set(items.map((item) => item.metadata?.artist_id)).size,
  });
  showControls();
}

function forget(item) {
  delete item.error;
  item.state = item.payload ? "PROCESSED" : "ADDED";
  return persistItem(item);
}

async function retry(item) {
  await forget(item);
  renderFiles();
  await processRecordings();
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
// One piece of work in a worker of its own, so that the page stays responsive.
function inBackground(message, moved = []) {
  const background = new Worker("./recordings-worker.js?v=dev", { type: "module" });
  return new Promise((resolve, reject) => {
    background.onerror = (event) => reject(new Error(event.message || "the browser could not start the worker"));
    background.onmessage = ({ data }) => (data.error ? reject(new Error(data.error)) : resolve(data.result));
    background.postMessage(message, moved);
  }).finally(() => background.terminate());
}

// The samples are copied in pieces, so that the page answers in between.
const COPY_SAMPLES = 1 << 22;

async function pcmFromAudioBuffer(buffer) {
  const planar = new Float32Array(buffer.length * buffer.numberOfChannels);
  for (let c = 0; c < buffer.numberOfChannels; c++) {
    const channel = buffer.getChannelData(c);
    for (let at = 0; at < buffer.length; at += COPY_SAMPLES) {
      planar.set(channel.subarray(at, at + COPY_SAMPLES), c * buffer.length + at);
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
  }
  return inBackground({ planar, rate: buffer.sampleRate, channels: buffer.numberOfChannels }, [planar.buffer]);
}

// Why a file the browser failed on cannot be read.
async function whyUnreadable(item, error) {
  const said = error.message || "no reason given";
  if (error.name !== "EncodingError") return said;
  const found = await inBackground({ file: item.sourceFile }).then(
    () => "its contents can be read otherwise", (cause) => cause.message);
  return `the browser cannot decode this file (${said}); ${found}.`;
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
// Decode the recordings that wait and, where this browser makes the tokens,
// tokenize each one straight after it is decoded.
async function read(backend) {
  await loaded;
  const pending = waitingAt(backend);
  const context = new AudioContext();
  let tokenizer = null;
  readingActive = true;
  showControls();
  try {
    for (const [index, item] of pending.entries()) {
      if (stop.signal.aborted) break;
      if (!items.includes(item)) continue;
      current = { id: item.item_id, abort: new AbortController() };
      const name = `${index + 1} of ${pending.length}: ${item.original_filename}`;
      try {
        if (!item.payload) await decode(context, item, name);
        if (inBrowser(backend) && !item.tokens && items.includes(item)) {
          tokenizer ||= browserTokenizer(backend);
          await makeTokens(tokenizer, item, name, AbortSignal.any([stop.signal, current.abort.signal]));
        }
      } catch (error) {
        // A tokenizer that failed or was stopped is not used again.
        tokenizer?.close();
        tokenizer = null;
        // Stopped or removed: nothing is wrong with the recording.
        if (stop.signal.aborted || !items.includes(item)) continue;
        item.state = "UNREADABLE";
        item.error = await whyUnreadable(item, error);
        report(`Could not process ${item.original_filename}: ${item.error}`, true);
      }
      // Kept at once: a later run goes on with the ones still to do.
      await persistItem(item);
    }
  } finally {
    tokenizer?.close();
    current = null;
    readingNow = "";
    readingActive = false;
    showControls();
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
  const done = items.length - items.filter((item) => item.error).length - waitingAt(backend).length;
  const failed = items.filter((item) => item.error).map((item) => item.original_filename);
  const rest = `${failed.length ? `. Failed: ${failed.join(", ")}` : ""}${stop.signal.aborted && waitingAt(backend).length ? ". Stopped" : ""}`;
  if (items.length) report(`${done} of ${items.length} recording(s) processed${rest}.`, !!failed.length);
  await persist();
}

async function decode(context, item, name) {
  readingNow = `Processing ${name} · decoding…`;
  report(readingNow);
  item.state = "READING";
  renderFiles();
  const decoded = await context.decodeAudioData(await item.sourceFile.arrayBuffer());
  // Removed while it was decoded: nothing more is done with it.
  if (!items.includes(item)) return;
  const { payload, sha256 } = await pcmFromAudioBuffer(decoded);
  item.audio_sha256 = sha256;
  item.duration_seconds = decoded.duration;
  item.duration_ms = Math.max(1, Math.round(decoded.duration * 1000));
  item.sample_rate = decoded.sampleRate;
  item.channels = Math.min(2, decoded.numberOfChannels);
  item.payload = payload;
  item.state = "PROCESSED";
  await persistItem(item);
}

$("datasetAudioFiles").addEventListener("change", async (event) => {
  const files = [...event.target.files];
  event.target.value = "";
  await restored;
  await loaded;
  const known = new Map(items.map((item) => [item.source_key, item]));
  for (const file of files) {
    const sourceKey = `${file.name}:${file.size}:${file.lastModified}`;
    const listed = known.get(sourceKey);
    if (listed) {
      // Choosing a failed file again asks for it to be tried again.
      if (listed.error) await forget(listed);
      continue;
    }
    const parsed = trackMetadata(file.name);
    const artistId = (parsed.artist_name || "").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "");
    const usedIds = new Set(items.map((item) => item.item_id));
    let index = items.length;
    while (usedIds.has(safeItemId(file.name, index))) index++;
    changed();
    const item = {
      item_id: safeItemId(file.name, index), original_filename: file.name, source_key: sourceKey, sourceFile: file,
      added: Date.now() + index, payload: null, state: "ADDED",
      metadata: { source_filename: file.name, artist_id: artistId || "unknown-artist", ...parsed },
    };
    items.push(item);
    await persistItem(item);
  }
  renderFiles();
  if (!runAsked) report(`${items.length} recording(s) listed. Press Process.`);
});

function readPending(backend) {
  reading = reading.then(() => read(backend)).catch((error) => report(`Could not read the recordings: ${error.message}`, true));
  return reading;
}

// The person asks for everything unprocessed or failed to be processed.
async function processRecordings() {
  await restored;
  if (runAsked || uploading) return;
  const backend = $("datasetTokenizer").value;
  if (!backend) return report("Choose where to process the recordings first.", true);
  goOn();
  runAsked = true;
  showControls();
  try {
    await run(backend);
  } finally {
    runAsked = false;
    showControls();
  }
}

async function run(backend) {
  for (const item of items.filter((entry) => entry.error)) await forget(item);
  await readPending(backend);
  // For a server, processing ends with the upload.
  if (inBrowser(backend) || stop.signal.aborted || !items.length || items.some((item) => item.error || !item.payload)) return;
  if (!$("datasetRightsConfirmed").checked) return report("Decoded. Confirm that you have permission to train on these recordings, then press Process to upload.", true);
  try {
    const datasetId = $("transformerDatasetId").value.trim();
    if (!uploadComplete || !await onServer(datasetId)) await upload();
  } catch (error) {
    report(error.message, true);
  }
}

// The files of the recordings, for the model that reads them itself.
export async function recordingFiles() {
  await restored;
  return items.map((item) => item.sourceFile);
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
  checkStop();
  self.uploadStopped = false;
  try {
    if (active) await inWorker(active, job);
    else await self.uploadDataset(job, uploadEvent);
  } catch (error) {
    // The upload does not go through request(); the status light hears it here.
    if (stop.signal.aborted) throw stopped();
    emit("serverfailure", { server: "train", error: Object.assign(error, { status: error.status || 500 }) });
    throw error;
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

function upload() {
  return working(send);
}

async function send() {
  await loaded;
  checkStop();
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
  if (!backend) throw new Error("Choose on the Recordings tab where the recordings are processed.");
  const { files, decodedOnly } = backend === "original" ? await originals(manifest) : { files: new Map(), decodedOnly: [] };
  $("datasetManifestEditor").value = JSON.stringify(manifest, null, 2);
  report("Checking the manifest…");
  let renamed = "";
  await request("/datasets/validate", { method: "POST", json: manifest }).catch(async (error) => {
    // The server holds this dataset with other bytes of a recording, as after
    // a change between original and decoded audio: a dataset of its own then.
    if (error.status !== 409) throw error;
    renamed = ` The server has dataset ${manifest.dataset_id} with other audio of these recordings, so this one is ${manifest.dataset_id = `dataset-${crypto.randomUUID()}`}.`;
    $("transformerDatasetId").value = manifest.dataset_id;
    $("datasetManifestEditor").value = JSON.stringify(manifest, null, 2);
    resume = null;
    await persist();
    await request("/datasets/validate", { method: "POST", json: manifest });
  });
  if (inBrowser(backend)) {
    await transferTokens(manifest);
    if (renamed) report(`Dataset ready.${renamed}`);
    return;
  }
  report("Uploading…");
  await transfer(manifest, files);
  if (decodedOnly.length) {
    report(`Dataset ready · the server cannot read the format of ${decodedOnly.join(", ")}: sent as decoded audio.`);
  }
  if (renamed) report(`Dataset ready.${renamed}${decodedOnly.length ? ` Sent as decoded audio: ${decodedOnly.join(", ")}.` : ""}`);
}

// Describes each entry by the recording's own file and returns what to send for
// it. A format the server cannot read goes as decoded audio, and is named.
async function originals(manifest) {
  const files = new Map();
  const decodedOnly = [];
  for (const [index, entry] of manifest.items.entries()) {
    const item = items.find((candidate) => candidate.item_id === entry.item_id);
    checkStop();
    report(`Reading ${index + 1} of ${manifest.items.length}: ${item.original_filename}…`);
    let facts;
    try {
      facts = await inBackground({ file: item.sourceFile });
    } catch {
      decodedOnly.push(item.original_filename);
      continue;
    }
    Object.assign(entry, facts, { audio_sha256: await sha256Hex(item.sourceFile) });
    files.set(item.item_id, item.sourceFile);
  }
  return { files, decodedOnly };
}

async function makeTokens(tokenizer, item, name, signal) {
  // The encoder takes the audio in steps of just under a second.
  const seconds = Math.ceil(item.duration_seconds / 0.99);
  readingNow = `Processing ${name} · tokenizing…`;
  report(readingNow);
  Object.assign(item, await tokenizer.tokens(item.payload,
    (second) => report(`Processing ${name} · tokenizing ${second}/${seconds} s…`), signal));
  await persistItem(item);
}

// The server gets the token files made here instead of the audio.
async function transferTokens(manifest) {
  let done = 0;
  for (const entry of manifest.items) {
    checkStop();
    const item = items.find((candidate) => candidate.item_id === entry.item_id);
    report(`Sending the tokens of ${++done} of ${manifest.items.length}: ${item.original_filename}…`);
    await request(`/datasets/${encodeURIComponent(manifest.dataset_id)}/items/${encodeURIComponent(entry.item_id)}/tokens`, {
      method: "PUT",
      headers: { "Source-Sha256": entry.audio_sha256, "Input-Version": item.token_version },
      body: item.tokens,
    }).catch(async (error) => {
      // Tokens of an older build of the page are made again by Process.
      if (error.status === 409) {
        delete item.tokens;
        await persistItem(item);
      }
      throw error;
    });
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
  const failed = items.filter((item) => item.error);
  if (failed.length) throw new Error(`Retry or remove what could not be read: ${failed.map((item) => item.original_filename).join(", ")}`);
  const backend = $("datasetTokenizer").value;
  if (!backend) throw new Error("Choose on the Recordings tab where the recordings are processed.");
  const unprocessed = items.filter((item) => !item.payload || (inBrowser(backend) && !item.tokens));
  if (unprocessed.length) throw new Error(`${unprocessed.length} recording(s) are not processed. Press Process on the Recordings tab.`);
  // Sending is asked for: a stop from before no longer holds.
  goOn();
  if (!$("datasetRightsConfirmed").checked) throw new Error("Confirm on the Recordings tab that you have permission to train on these recordings.");
  report("Checking what the server has…");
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

$("stopProcessing").addEventListener("click", stopWork);
$("processRecordings").addEventListener("click", processRecordings);

webgpuUnavailable().then((reason) => {
  if (!reason) return;
  const option = $("datasetTokenizer").querySelector('[value="webgpu"]');
  option.disabled = true;
  option.textContent += ` (${reason})`;
  if (option.selected) $("datasetTokenizer").value = "";
});

on("viewshown", (view) => {
  if (view === "recordings") renderFiles();
});
