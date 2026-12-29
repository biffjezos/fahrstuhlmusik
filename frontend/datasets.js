// The recordings: read them in the browser, keep them between visits and upload
// them to the server.
import init, * as library from "./pkg/audio_preprocessor.js";
import { browserTokenizer, detect } from "./browser-song.js?v=dev";
import { connection, request, connectedTo, save } from "./http.js?v=dev";
import { BROWSER, list, where } from "./servers.js?v=dev";
import { readLibrary, writeLibrary } from "./recording-library.js?v=dev";
import { getSettings } from "./settings.js?v=dev";
import { $, button, element, emit, on, status } from "./ui.js?v=dev";
import { decodeRecording, inBackground, sendable } from "./recording-decode.js?v=dev";
import { backendOf, chosen as computeChosen } from "./places.js?v=dev";
import { FIRST_LIBRARY, itemKey, libraryOf, stateKey } from "./recording-identity.js?v=dev";
import { createProcessingJob, ProcessingJobRegistry, persistedJob, restorePersistedJob } from "./processing-jobs.js?v=dev";

const DATABASE = "fahrstuhlmusik-dataset-workspace";
const STORE = "workspace";

// The places that make tokens in this browser.
const inBrowser = (backend) => backend === "cpu" || backend === "webgpu";
// What is known of a recording's result at `backend`: the audio that was sent to
// the server, or the audio this browser made its tokens of. Decoded audio itself
// is never kept.
// The seconds the tokenizer counts for a recording: it takes the audio in steps
// of just under one.
const tokenSteps = (facts) => Math.ceil(facts.duration_ms / 990);
// A recording loaded from a library has no audio, only the tokens kept of it,
// so there is nothing left to process wherever the others are processed.
const fromLibrary = (item) => !item.sourceFile;
// What the selected model type learns from: tokens, or for the Spectral model
// frames of the window chosen in Settings (null for tokens).
const window_ = () => (window.Trainers.selected().id === "spectral" ? getSettings().fftSize : null);
const product = () => (window_() ? `frames-${window_()}` : "tokens");
const sentAs = () => `${product()}@${connectedTo("train")}`;
// Those the selected model type can use: a library holds tokens only.
const usable = () => items.filter((item) => !(window_() && fromLibrary(item)));
// Results are kept in this browser wherever they were made, so they are never
// made again, on this server or another.
const held = (item, fft) => !!item.pcm && (fft ? !!item.frames?.[fft] : !!item.tokens);
const doneAt = (item, backend) => (fromLibrary(item) ? !window_() && held(item) : !!backend && held(item, window_()));
// Whether the audio this choice sends is on the server.
function sentFor(item, backend) {
  if (!item.sent || item.sent.base !== connectedTo("process")) return false;
  // A file the server cannot read ("container") goes decoded at either server choice.
  return item.sent.from === "container" || item.sent.from === (backend === "original" ? "file" : "decoded");
}
// Where the files are decoded: in this browser, or on the processing server
// from the original files. "" while that is still to be chosen.
const decodeAt = () => (where("process") === BROWSER ? BROWSER : localStorage.getItem("decode") || "");

// What processing does with a recording: "cpu" or "webgpu" here; "original" or
// "server" (decoded here) on a server. "" while a choice is open.
function chosen() {
  if (!where("process")) return "";
  if (where("process") === BROWSER) return backendOf("process");
  return { server: "original", browser: "server" }[decodeAt()] || "";
}
// The recording being processed, so that removing it ends its work.
const processingJobs = new ProcessingJobRegistry();
let activeJob = null;
let recoveredJobs = [];
// What is being done with a recording and how far it is, for its row.
const progress = new Map();

// The recordings of the chosen library; those of the others wait in `shelved`.
let items = [];
let shelved = [];
let libraries = [FIRST_LIBRARY];
let library_ = FIRST_LIBRARY;
// What the training server holds completely: tokens or the frames of one window.
let uploadComplete = false;
let uploading = false;
// The recording whose upload was broken off, so that it can go on there.
let resume = null;
// Audio sent for recordings that are gone, not yet deleted on its server.
let discarded = [];
// What the upload run in this page is asked to leave out.
const loaded = init();
// The person stopped the work: nothing goes on until they ask for it.
let stop = new AbortController();
const stopped = () => new Error("Stopped. What is done is kept.");
const checkStop = () => { if (stop.signal.aborted || activeJob?.abortController.signal.aborted) throw stopped(); };
const jobStopped = (job) => job.abortController.signal.aborted || job.current?.abort.signal.aborted;
const reportJob = (job, message, bad = false) => {
  job.readingNow = message;
  if (library_ === job.library) { readingNow = message; report(message, bad); }
};
// A run the person started, from the first decode to the last upload.
let runAsked = false;
// Recordings are read one after the other, in the order they were chosen.
let reading = Promise.resolve();

// Whoever waits for the recordings, such as Train, hears what is said about them.
let waiting = null;
// Whether whoever waits has asked to stop.
let givenUp = () => false;
// What the reading says now; it is told to whoever starts to wait.
let readingNow = "";
const report = (message, bad = false) => {
  status("datasetStatus", message, bad);
  waiting?.(message, bad);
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

// The libraries and the settings of the chosen one's dataset, without the
// recordings.
async function write() {
  await restored;
  await transact("readwrite", (store) => [
    store.put({ libraries, discarded, stopped: stop.signal.aborted }, "shelf"),
    ...(activeJob ? [store.put(persistedJob(activeJob), "job:" + activeJob.id)] : []),
    store.put({
      uploadComplete,
      resume,
      manifest: $("datasetManifestEditor").value,
      datasetId: $("transformerDatasetId").value,
      description: $("datasetDescription").value,
      rights: $("datasetRightsBasis").value,
      rightsConfirmed: $("datasetRightsConfirmed").checked,
      autoSplits: $("datasetAutoSplits").checked,
    }, stateKey(library_)),
  ]);
}

function persist() {
  return write().catch(notKept);
}

// A recording removed meanwhile is not written back.
async function persistItem(item) {
  await restored;
  if (!items.includes(item) && !shelved.includes(item)) return;
  await transact("readwrite", (store) => [store.put(item, itemKey(item))]).catch(notKept);
}

// The dataset fields as they are before anything is typed into them.
const FIELD_DEFAULTS = Object.fromEntries(["datasetDescription", "datasetRightsBasis"].map((id) => [id, $(id).value]));

function showDataset(state) {
  uploadComplete = !!state.uploadComplete;
  resume = state.resume || null;
  $("datasetManifestEditor").value = state.manifest || "";
  $("transformerDatasetId").value = state.datasetId || "";
  $("datasetDescription").value = state.description || FIELD_DEFAULTS.datasetDescription;
  $("datasetRightsBasis").value = state.rights || FIELD_DEFAULTS.datasetRightsBasis;
  $("datasetRightsConfirmed").checked = !!state.rightsConfirmed;
  $("datasetAutoSplits").checked = state.autoSplits !== false;
}

const stored = async (key) => (await transact("readonly", (store) => [store.get(key)]))[0];

async function restore() {
  const [shelf, recordings, savedJobs] = await transact("readonly", (store) => [
    store.get("shelf"),
    store.getAll(IDBKeyRange.bound("item:", "item:\uffff")),
    store.getAll(IDBKeyRange.bound("job:", "job:\uffff")),
  ]);
  recoveredJobs = savedJobs.map(restorePersistedJob);
  const all = recordings.sort((a, b) => a.added - b.added).map((item) => ({ ...item, state: "ADDED" }));
  // Decoded audio an earlier build kept is dropped: it is written over once.
  for (const item of all.filter((entry) => entry.payload)) {
    delete item.payload;
    await transact("readwrite", (store) => [store.put(item, itemKey(item))]);
  }
  const state = await stored("current") || {};
  // A record of the earlier layout still holds audio and upload state that
  // nothing reads: it is written over once.
  if (state.items || state.uploadQueue) {
    delete state.items;
    delete state.uploadQueue;
    await transact("readwrite", (store) => [store.put(state, "current")]);
  }
  // An earlier build had one library, and kept these with its dataset.
  const global = shelf || state;
  libraries = [...new Set([FIRST_LIBRARY, ...(shelf?.libraries || []), ...all.map(libraryOf)])];
  const chosenLibrary = localStorage.getItem("recordingLibrary");
  library_ = libraries.includes(chosenLibrary) ? chosenLibrary : FIRST_LIBRARY;
  items = all.filter((item) => libraryOf(item) === library_);
  shelved = all.filter((item) => libraryOf(item) !== library_);
  if (global.stopped) stop.abort();
  for (const item of all) if (item.error) item.state = "UNREADABLE";
  discarded = global.discarded || [];
  showDataset(library_ === FIRST_LIBRARY ? state : await stored(stateKey(library_)) || {});
  showLibraries();
  renderFiles();
  const interrupted = recoveredJobs.filter((job) => job.status === "interrupted");
  if (interrupted.length) {
    report(`${interrupted.length} processing job(s) were interrupted by an earlier page close. Their recordings and completed work were kept; press Process to continue.`);
  } else if (items.length) report(`${items.length} recording(s) kept from an earlier visit.`);
}

const sizeOf = (item) => [item.sourceFile, item.tokens, ...Object.values(item.frames || {})]
  .reduce((sum, part) => sum + (part?.size || 0), 0);

// Every library as a row, each with what can be done with it.
function showLibraries() {
  const all = [...items, ...shelved];
  $("recordingLibraries").replaceChildren(...libraries.map((name) => {
    const own = all.filter((item) => libraryOf(item) === name);
    const shown = name === library_;
    const act = (label, work, style) => {
      const node = button(label, () => work().catch((error) => libraryReport(error.message, true)), style);
      node.disabled = atWork();
      return node;
    };
    const open = act(shown ? "Shown below" : "Open", () => openLibrary(name));
    if (shown) open.disabled = true;
    return element("div", { className: "button-row model-row" }, [
      element("div", {}, [
        element("strong", { textContent: name }),
        element("div", { className: "small-muted", textContent: `${own.length} recording(s) · ${formatBytes(own.reduce((sum, item) => sum + sizeOf(item), 0))}` }),
      ]),
      element("div", { className: "row-actions" }, [
        open,
        act("Save to file", async () => { await openLibrary(name); await saveLibrary(); }, "btn-outline-custom"),
        ...(name === FIRST_LIBRARY ? [] : [act("Delete", async () => { await openLibrary(name); await deleteLibrary(); }, "btn-danger-quiet")]),
      ]),
    ]);
  }));
  $("shownLibrary").textContent = `LIBRARY: ${library_.toUpperCase()}`;
}

// Work on the recordings belongs to the library it started in.
const atWork = () => runAsked || uploading;

// Show the library `name`, made if there is none of that name.
async function openLibrary(name) {
  await restored;
  await reading;
  if (name === library_) return;
  if (atWork()) throw new Error("Wait until the recordings are done with, or press Stop.");
  await persist();
  const all = [...items, ...shelved];
  if (!libraries.includes(name)) libraries.push(name);
  const state = await stored(stateKey(name)) || {};
  library_ = name;
  localStorage.setItem("recordingLibrary", name);
  items = all.filter((item) => libraryOf(item) === name).sort((a, b) => a.added - b.added);
  shelved = all.filter((item) => libraryOf(item) !== name);
  showDataset(state);
  showLibraries();
  renderFiles();
  await persist();
  report(`${items.length} recording(s) in “${name}”.`);
}

async function newLibrary() {
  const name = prompt("Name of the new library:")?.trim();
  if (!name) return;
  if (libraries.includes(name)) throw new Error(`There is a library “${name}” already.`);
  await openLibrary(name);
}

async function deleteLibrary() {
  await restored;
  if (library_ === FIRST_LIBRARY) return;
  if (atWork()) throw new Error("Wait until the recordings are done with, or press Stop.");
  const name = library_;
  if (!confirm(`Delete the library “${name}” and its ${items.length} recording(s) from this browser?`)) return;
  for (const item of [...items]) await removeItem(item.item_id);
  await openLibrary(FIRST_LIBRARY);
  libraries = libraries.filter((known) => known !== name);
  await transact("readwrite", (store) => [store.delete(stateKey(name))]);
  showLibraries();
  await persist();
  report(`Deleted the library “${name}”.`);
}

const restored = restore().catch((error) => report(`Could not restore the recordings: ${error.message}`, true));

// Ask the server to delete what these recordings sent. What a dataset declares
// stays until the dataset is deleted.
function discard(gone) {
  const still = new Set([...items, ...shelved].filter((item) => !gone.includes(item)).flatMap((item) => (item.uploads || []).map(({ sha }) => sha)));
  discarded.push(...gone.flatMap((item) => item.uploads || []).filter(({ sha }) => !still.has(sha)));
  return deleteDiscarded();
}

// What a server holds is deleted when that server is set; until then it is
// kept in the list. Browser processing never needs one.
async function deleteDiscarded() {
  let failure = null;
  for (const server of list()) {
    const base = connectedTo(server.id);
    if (!base) continue;
    for (const entry of discarded.filter((known) => known.base === base)) {
      try {
        await request(`/audio/${entry.sha}`, { server: server.id, method: "DELETE" });
        discarded = discarded.filter((known) => known !== entry);
      } catch (error) {
        failure = error;
      }
    }
  }
  if (failure) report(`The server has not deleted all removed audio: ${failure.message}. It is asked again with the next removal, Process or dataset deletion.`, true);
  await persist();
}

function changed() {
  uploadComplete = false;
}

// What processing at `backend` still has to do; a failed recording waits until
// the person asks for it.
const waitingAt = (backend) => items.filter((item) => !item.error && item.sourceFile && !doneAt(item, backend));

function showControls() {
  const busy = runAsked || uploading;
  $("processRecordings").disabled = busy;
  $("processPlace").disabled = busy;
  $("newLibrary").disabled = busy;
  showLibraries();
  $("stopProcessing").hidden = !busy;
  $("stopProcessing").disabled = stop.signal.aborted;
}

// The upload may be running in the service worker.
function stopUpload(job = activeJob) {
  if (!job) return;
  job.uploadState ||= { resume: null, halted: false, dropped: new Set() };
  job.uploadState.halted = true;
  navigator.serviceWorker?.controller?.postMessage({ type: "STOP", jobId: job.id });
}

// A removed recording is left out of an upload that runs.
function dropUpload(id, job = activeJob) {
  if (!job) return;
  job.uploadState ||= { resume: null, halted: false, dropped: new Set() };
  job.uploadState.dropped.add(id);
  navigator.serviceWorker?.controller?.postMessage({ type: "DROP", jobId: job.id, id });
}

function stopWork() {
  if (activeJob) processingJobs.cancel(activeJob.id);
  stop.abort();
  stopUpload();
  if (runAsked) report("Stopping…");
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
  const removed = items.find((item) => item.item_id === id);
  for (const job of processingJobs.list()) {
    if (job.library !== libraryOf(removed || { item_id: id }) || !job.recordingIds.includes(id)) continue;
    dropUpload(id, job);
    if (job.current?.id === id) job.current.abort.abort();
  }
  const gone = items.filter((item) => item.item_id === id);
  items = items.filter((item) => item.item_id !== id);
  discard(gone);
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
  transact("readwrite", (store) => gone.map((item) => store.delete(itemKey(item)))).catch(notKept);
  return persist();
}

// The row of each recording, so that progress is shown without rebuilding the
// list under the pointer.
const rows = new Map();

function showProgress(row, id) {
  const now = progress.get(id);
  row.step.textContent = now?.text || "";
  row.bar.hidden = now?.done === undefined;
  if (now?.done !== undefined) {
    row.bar.max = now.total || 1;
    row.bar.value = Math.min(now.done, row.bar.max);
  }
}

// Say what is being done with a recording; `done` of `total` where it is known.
function track(item, text, done, total, job = null) {
  const value = text ? { text, done, total, updatedAt: Date.now() } : null;
  if (job && job.library === libraryOf(item) && job.recordingIds.includes(item.item_id)) {
    if (value) job.progress.set(item.item_id, value);
    else job.progress.delete(item.item_id);
    job.currentRecordingId = value ? item.item_id : null;
  }
  // The page cache is presentation-only; another library's job cannot overwrite it.
  if (libraryOf(item) === library_) {
    if (value) progress.set(item.item_id, value);
    else progress.delete(item.item_id);
    const row = rows.get(item.item_id);
    if (row) showProgress(row, item.item_id);
  }
}

// The names a person knows a recording by.
const named = (item) => [item.metadata?.artist_name, item.metadata?.track_name].filter(Boolean).join(" - ")
  || item.original_filename;

// What is held of a recording here, each with its size.
function holdings(item) {
  return [
    item.sourceFile ? `${formatOf(item) || "source"} file ${formatBytes(item.sourceFile.size)}` : "",
    item.tokens ? `tokens ${formatBytes(item.tokens.size)}` : "",
    ...Object.entries(item.frames || {}).map(([fft, frames]) => `frames ${fft}: ${formatBytes(frames.size)}`),
  ].filter(Boolean).join(" · ");
}

// Artist and title go into the manifest and the library file.
async function rename(item) {
  const artist = prompt("Artist:", item.metadata?.artist_name || "");
  if (artist === null) return;
  const title = prompt("Track name:", item.metadata?.track_name || item.original_filename);
  if (title === null) return;
  const slug = artist.trim().toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "");
  item.metadata = { ...item.metadata, artist_name: artist.trim(), track_name: title.trim(), artist_id: slug || "unknown-artist" };
  await persistItem(item);
  changed();
  if ($("datasetManifestEditor").value) renderManifest();
  renderFiles();
  await persist();
}

function renderFiles() {
  const backend = chosen();
  rows.clear();
  $("datasetFileList").replaceChildren(...items.map((item) => {
    const facts = item.pcm || item.sent;
    const audio = facts
      ? `${(facts.duration_ms / 1000).toFixed(1)} s · ${facts.sample_rate} Hz · ${facts.channels} ch`
      : "";
    const remove = button("Remove", () => removeItem(item.item_id));
    const edit = button("Edit", () => rename(item));
    remove.disabled = edit.disabled = uploading;
    const line = (text) => element("div", { className: "small-muted", textContent: text });
    const row = { step: line(""), bar: element("progress", { className: "row-progress" }) };
    rows.set(item.item_id, row);
    showProgress(row, item.item_id);
    return element("div", { className: "dataset-file-row" }, [
      element("div", {}, [
        element("strong", { textContent: named(item) }),
        line([item.original_filename, audio].filter(Boolean).join(" · ")),
        line(holdings(item)),
        ...(item.note ? [line(`Note: ${item.note}`)] : []),
        ...(item.error ? [line(`Failed: ${item.error}`), button("Retry", () => retry(item))] : []),
        row.step,
        row.bar,
      ]),
      element("span", { className: "tag-muted", textContent: stateOf(item, backend) }),
      element("div", { className: "row-actions" }, [edit, remove]),
    ]);
  }));
  emit("recordingschanged");
  showLibraries();
  // Only source files are processed: a library of tokens has nothing to set.
  const withSources = items.some((item) => item.sourceFile);
  $("processPlace").hidden = $("processRecordings").hidden = !withSources;
  for (const id of ["datasetDescription", "datasetRightsBasis", "datasetRightsConfirmed", "datasetAutoSplits"]) {
    $(id).disabled = uploading;
  }
  const processed = items.filter((item) => doneAt(item, backend));
  emit("datasetschanged", {
    library: library_,
    total: items.length,
    processed: processed.length,
    seconds: processed.reduce((sum, item) => sum + item.pcm.duration_ms / 1000, 0),
    size: formatBytes(processed.reduce((sum, item) => sum + (item.sourceFile ?? item.tokens).size, 0)),
    artists: new Set(items.map((item) => item.metadata?.artist_id)).size,
  });
  showControls();
}

function stateOf(item, backend) {
  if (item.error) return "UNREADABLE";
  if (item.state === "READING" || item.state === "UPLOADING") return item.state;
  if (fromLibrary(item) && window_()) return "TOKENS ONLY";
  if (!doneAt(item, backend)) return "ADDED";
  return inBrowser(backend) || fromLibrary(item) ? "PROCESSED" : "ON SERVER";
}

function forget(item) {
  delete item.error;
  item.state = "ADDED";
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
const declared = ({ audio_sha256, duration_ms, sample_rate, channels }) => ({ audio_sha256, duration_ms, sample_rate, channels });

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
    items: items.filter((item) => doneAt(item, chosen())).map((item) => ({
      ...earlier.get(item.item_id),
      item_id: item.item_id,
      ...declared(item.pcm),
      split: item.split || "train",
      provenance: provenance(item),
      rights_basis: rightsBasis(item),
      metadata: item.metadata,
    })),
  };
  $("datasetManifestEditor").value = JSON.stringify(manifest, null, 2);
  return manifest;
}

// Resolve a job's recording by its immutable library/ID identity, not by
// whichever library happens to be displayed in the page.
function jobRecording(job, item) {
  if (!job.recordingIds.includes(item.item_id) || libraryOf(item) !== job.library) return false;
  return [...items, ...shelved].some((candidate) =>
    candidate.item_id === item.item_id && libraryOf(candidate) === job.library);
}

// Decode the new recordings to the server's PCM format.
// Take each waiting recording all the way to its result at `backend`: tokens
// made here, or the audio on the server. One at a time, and no decoded audio is
// kept.
async function read(job) {
  await loaded;
  const backend = job.backend.mode;
  const fft = job.window;
  const pending = job.liveRecordings;
  const context = new AudioContext();
  let tokenizer = null;
  try {
    for (const [index, item] of pending.entries()) {
      if (jobStopped(job)) break;
      if (!jobRecording(job, item)) continue;
      job.current = { id: item.item_id, abort: new AbortController() };
      const name = `${index + 1} of ${pending.length}: ${item.original_filename}`;
      try {
        let sent = false;
        // Sent before and not tokenized yet: the server has it.
        if (!inBrowser(backend) && sentFor(item, backend)) continue;
        // A file the server reads itself is not decoded here.
        if (backend === "original") {
          job.readingNow = `Processing ${name} · extracting audio from ${formatOf(item) || "the file"}…`;
          reportJob(job, job.readingNow);
          track(item, "Extracting audio…", undefined, undefined, job);
          const found = await sendable(item.sourceFile);
          // Removed or stopped meanwhile: nothing more is done with it.
          if (!jobRecording(job, item) || jobStopped(job)) continue;
          if (found) {
            const sha256 = await inBackground({ digest: found.blob });
            if (!jobRecording(job, item) || jobStopped(job)) continue;
            // Sent at once, not after the others have been looked at.
            await sendRecordings([{ id: item.item_id, name: item.original_filename, position: name, format: `${found.copied ? "AAC" : formatOf(item)} audio`.trim(), blob: found.blob, sha256 }], "file", job);
          }
          sent = !!found;
        }
        const { payload, sha256, facts } = sent ? {} : await decode(context, item, name, job);
        // Removed or stopped while it was decoded: nothing more is done with it.
        if (!jobRecording(job, item) || jobStopped(job)) continue;
        if (sent) {
          // Nothing left to do here.
        } else if (inBrowser(backend) && fft) {
          await makeFrames(item, name, payload, facts, fft, job);
        } else if (inBrowser(backend)) {
          tokenizer ||= browserTokenizer(backend);
          await makeTokens(tokenizer, item, name, payload, facts, AbortSignal.any([job.abortController.signal, job.current.abort.signal]), job);
        } else {
          await sendRecordings([{ id: item.item_id, name: item.original_filename, position: name, format: "raw audio", blob: payload, sha256 }],
            backend === "original" ? "container" : "decoded", job);
        }
      } catch (error) {
        // A tokenizer that failed or was stopped is not used again.
        tokenizer?.close();
        tokenizer = null;
        // Stopped or removed: nothing is wrong with the recording.
        if (jobStopped(job) || !jobRecording(job, item)) continue;
        // The server or the connection failing is not this file's fault.
        if (error.server) throw error;
        await fail(item, error.message || "no reason given");
      } finally {
        track(item, undefined, undefined, undefined, job);
        if (item.state === "READING" || item.state === "UPLOADING") item.state = "ADDED";
      }
      // Kept at once: a later run goes on with the ones still to do.
      await persistItem(item);
      renderFiles();
    }
    if (!inBrowser(backend) && !jobStopped(job)) await processOnServer(pending, backend, fft, job);
  } finally {
    tokenizer?.close();
    job.current = null;
    job.readingNow = "";
    if (library_ === job.library) readingNow = "";
    await context.close();
    renderFiles();
  }
}

// The server makes the tokens, or for a window `fft` the frames, of what was sent: all are queued at once, so that
// it goes on with them when this page is closed, and then watched.
async function processOnServer(pending, backend, fft, job) {
  const sent = pending.filter((item) => jobRecording(job, item) && !item.error && sentFor(item, backend));
  if (!sent.length) return;
  // Frames are computed on the processor; tokens on the training device.
  const device = fft ? null : job.device;
  if (!fft && !device) throw new Error("Choose the backend that tokenizes under Backend.");
  const url = (item) => `/audio/${item.sent.audio_sha256}/${fft ? `frames/${fft}` : "tokens"}`;
  const doing = fft ? "Making frames on the server" : "Tokenizing on the server";
  const open = new Map();
  const version = fft ? null : await inputVersion();
  const retried = (run) => self.untilReached(run, { stopped: () => jobStopped(job), tell: (message) => reportJob(job, message) });
  const ask = (path, options) => retried(() => request(path, { server: "process", ...options }));
  const settle = async (item, state) => {
    if (state.state === "done") {
      reportJob(job, `Downloading the ${fft ? "frames" : "tokens"} of ${item.original_filename}…`);
      track(item, `Downloading the ${fft ? "frames" : "tokens"}…`, undefined, undefined, job);
      const path = fft ? `${url(item)}/data` : `${url(item)}/${version}`;
      // The body is read inside the retry: a download can drop halfway.
      const made = await retried(async () => (await request(path, { server: "process" })).blob());
      if (fft) item.frames = { ...item.frames, [fft]: made };
      else Object.assign(item, { tokens: made, token_version: version });
      item.pcm = declared(item.sent);
      // The server has dropped the audio: more of it would be sent anew.
      const { base, audio_sha256: sha } = item.sent;
      delete item.sent;
      item.uploads = item.uploads?.filter((known) => known.base !== base || known.sha !== sha);
      await persistItem(item);
    } else if (state.state === "failed") {
      await fail(item, state.error);
    } else if (state.state === "none") {
      throw Object.assign(new Error("The server dropped the processing. Press Process again."), { server: true });
    } else {
      open.set(item, state);
      return;
    }
    track(item, undefined, undefined, undefined, job);
    open.delete(item);
    renderFiles();
  };
  try {
    for (const [index, item] of sent.entries()) {
      if (jobStopped(job)) throw stopped();
      // With several cards chosen they take the recordings in turn.
      const asked = fft ? { method: "POST" } : { method: "POST", json: { backend: device.backend, card: device.cards[index % device.cards.length] } };
      await settle(item, await ask(url(item), asked).catch(async (error) => {
        if (error.status === 404) {
          delete item.sent;
          await persistItem(item);
          error.message = `The server no longer holds ${item.original_filename}. Press Process again.`;
        }
        throw error;
      }));
    }
    const secondsOf = (facts) => (fft ? Math.ceil(facts.duration_ms / 1000) : tokenSteps(facts));
    while (open.size) {
      const [item] = [...open].find(([, known]) => known.state === "running") || [...open][0];
      job.readingNow = `${doing} · ${sent.length - open.size + 1} of ${sent.length}: ${item.original_filename}…`;
      if (library_ === job.library) { readingNow = job.readingNow; report(job.readingNow); }
      for (const [waitingItem, known] of open) {
        if (known.state === "running") track(waitingItem, `${doing} ${known.segments}/${secondsOf(waitingItem.sent)} s`, known.segments, secondsOf(waitingItem.sent), job);
        else track(waitingItem, known.waiting ? `Waiting: ${known.waiting}` : "Queued on the server", undefined, undefined, job);
      }
      await new Promise((resolve) => setTimeout(resolve, 1000));
      for (const waitingItem of [...open.keys()]) {
        if (jobStopped(job)) throw stopped();
        // Removed meanwhile: deleting its audio ended its tokenizing.
        if (!jobRecording(job, waitingItem)) open.delete(waitingItem);
        else await settle(waitingItem, await ask(url(waitingItem)));
      }
    }
  } catch (error) {
    for (const item of open.keys()) track(item, undefined, undefined, undefined, job);
    if (!jobStopped(job)) throw error;
    await Promise.all([...open.keys()].map((item) => request(url(item), { server: "process", method: "DELETE" })));
  }
}

async function fail(item, reason) {
  item.error = reason;
  item.state = "UNREADABLE";
  if (!activeJob || activeJob.library === libraryOf(item)) report(`Could not process ${item.original_filename}: ${reason}`, true);
  await persistItem(item);
}

// The file's format by its name, as "MP3"; "" if the name says none.
const formatOf = (item) => (item.original_filename.includes(".") ? item.original_filename.split(".").pop().toUpperCase() : "");

async function decode(context, item, name, job) {
  job.readingNow = `Processing ${name} · extracting audio from ${formatOf(item) || "the file"}…`;
  if (library_ === job.library) { readingNow = job.readingNow; report(job.readingNow); }
  item.state = "READING";
  renderFiles();
  track(item, "Extracting audio…", undefined, undefined, job);
  const audio = await decodeRecording(context, item.sourceFile);
  item.note = audio.note;
  const frames = audio.planar.length / audio.channels;
  const facts = {
    duration_ms: Math.max(1, Math.round(frames / audio.rate * 1000)),
    sample_rate: audio.rate,
    channels: Math.min(2, audio.channels),
  };
  const { payload, sha256 } = await inBackground(audio, [audio.planar.buffer]);
  return { payload, sha256, facts: { audio_sha256: sha256, ...facts } };
}

// Puts the recordings' splits in place once all their facts are known.
async function assignSplits() {
  const manifest = renderManifest();
  if (!$("datasetAutoSplits").checked || !manifest.items.length) return;
  assignInitialSplits(manifest.items, manifest.dataset_id);
  for (const entry of manifest.items) {
    const item = items.find((candidate) => candidate.item_id === entry.item_id);
    if (item.split === entry.split) continue;
    item.split = entry.split;
    await persistItem(item);
  }
  renderManifest();
}

$("addAudioFiles").addEventListener("click", () => $("datasetAudioFiles").click());
$("datasetAudioFiles").addEventListener("change", async (event) => {
  const files = [...event.target.files];
  event.target.value = "";
  await restored;
  await loaded;
  const known = new Map(items.map((item) => [item.source_key, item]));
  // Those loaded from a library are told by the file's bytes, under any name.
  const loadedSources = new Set(items.filter(fromLibrary).map((item) => item.source_sha256));
  const skipped = [];
  for (const file of files) {
    const sourceKey = `${file.name}:${file.size}:${file.lastModified}`;
    const listed = known.get(sourceKey);
    if (listed) {
      // Choosing a failed file again asks for it to be tried again.
      if (listed.error) await forget(listed);
      continue;
    }
    if (loadedSources.size && loadedSources.has(await inBackground({ digest: file }))) {
      skipped.push(file.name);
      continue;
    }
    const parsed = trackMetadata(file.name);
    const artistId = (parsed.artist_name || "").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "");
    const usedIds = new Set(items.map((item) => item.item_id));
    let index = items.length;
    while (usedIds.has(safeItemId(file.name, index))) index++;
    changed();
    const item = {
      ...(library_ === FIRST_LIBRARY ? {} : { library: library_ }),
      item_id: safeItemId(file.name, index), original_filename: file.name, source_key: sourceKey, sourceFile: file,
      added: Date.now() + index, state: "ADDED",
      metadata: { source_filename: file.name, artist_id: artistId || "unknown-artist", ...parsed },
    };
    items.push(item);
    await persistItem(item);
  }
  renderFiles();
  const already = skipped.length ? ` Already in the list from a library, skipped: ${skipped.join(", ")}.` : "";
  if (!runAsked) report(`${items.length} recording(s) listed. Press Process.${already}`);
});

function readPending(job) {
  // The job owns its read lifecycle; `reading` remains only a compatibility
  // handle for page-level operations that must wait for the active run.
  job.reading = Promise.resolve().then(() => read(job)).catch((error) => {
    const wasStopped = jobStopped(job);
    if (library_ === job.library) report(wasStopped ? "Stopped. What is done is kept." : `Processing ended: ${error.message}`, !wasStopped);
    return error;
  });
  reading = job.reading;
  return job.reading;
}

// The person asks for everything unprocessed or failed to be processed.
async function processRecordings() {
  await restored;
  if (runAsked || uploading) return;
  const backend = chosen();
  if (!backend) return report("Choose where to process the recordings, how to decode them and the backend first.", true);
  if (!inBrowser(backend)) {
    if (!connectedTo("process")) return report("Connect a server in Settings, or choose to process in this browser.", true);
    if (!$("datasetRightsConfirmed").checked) return report("Confirm that you have permission to train on these recordings: processing on the server sends them to it.", true);
  }
  goOn();
  const inputs = waitingAt(backend);
  activeJob = inputs.length ? processingJobs.add(createProcessingJob({
    library: library_,
    recordings: inputs,
    backend: { id: backend, url: connectedTo("process") || "browser", mode: backend },
    settings: getSettings(),
  })) : null;
  if (activeJob) {
    activeJob.liveRecordings = inputs;
    activeJob.window = window_();
    activeJob.device = activeJob.window ? null : computeChosen("process");
    activeJob.status = "running";
  }
  runAsked = true;
  if (activeJob) await persist();
  emit("busy", { source: "upload", running: true });
  showControls();
  try {
    await deleteDiscarded();
    for (const item of items.filter((entry) => entry.error)) await forget(item);
    renderFiles();
    const ended = activeJob ? await readPending(activeJob) : null;
    await assignSplits();
    renderFiles();
    await persist();
    if (ended || !usable().length) return;
    const done = usable().filter((item) => doneAt(item, backend)).length;
    const failed = items.filter((item) => item.error).map((item) => item.original_filename);
    const rest = `${failed.length ? `. Failed: ${failed.join(", ")}` : ""}${stop.signal.aborted && done + failed.length < usable().length ? ". Stopped" : ""}`;
    report(`${done} of ${usable().length} recording(s) processed${rest}.`, !!failed.length);
  } catch (error) {
    if (activeJob) activeJob.status = activeJob.abortController.signal.aborted || stop.signal.aborted ? "cancelled" : "failed";
    // Process never ends without saying why.
    report(`Processing ended: ${error.message}`, true);
  } finally {
    if (activeJob && activeJob.status === "running") activeJob.status = stop.signal.aborted ? "cancelled" : "completed";
    if (activeJob) {
      await persist();
      processingJobs.remove(activeJob.id);
    }
    activeJob = null;
    emit("busy", { source: "upload", running: false });
    runAsked = false;
    showControls();
  }
}

// What the upload says while it runs; `from` is what was sent.
async function uploadEvent(event, from, base, job) {
  const item = [...items, ...shelved].find((entry) =>
    libraryOf(entry) === job.library && entry.item_id === event.id);
  if (event.message) reportJob(job, event.message);
  if (event.progress) {
    const { id, done, total } = event.progress;
    const sending = [...items, ...shelved].find((entry) =>
      libraryOf(entry) === job.library && entry.item_id === id);
    if (sending) track(sending, `Uploading ${formatBytes(done)} of ${formatBytes(total)}`, done, total, job);
  }
  if (event.resume) {
    job.uploadState.resume = { base, ...event.resume };
    persist();
  }
  if (!item) return;
  if (event.facts || event.failed) track(item, undefined, undefined, undefined, job);
  if (event.facts) {
    item.sent = { base, from, ...declared(event.facts) };
    item.state = "ADDED";
    job.uploadState.resume = null;
    await persistItem(item);
  } else if (event.failed) {
    await fail(item, event.failed);
  } else {
    item.state = "UPLOADING";
  }
  renderFiles();
}

// Run the job in the service worker. A browser may stop a worker that works for
// long; it is then asked again and goes on where the upload stands.
function inWorker(active, job, tell) {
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
    const start = () => post({ type: "UPLOAD", jobId: job.jobId, job }, (event) => {
      if (event.done) end();
      else if (event.error) end(event.error);
      else {
        job.resume = event.resume || job.resume;
        tell(event);
      }
    });
    start();
    watch = setInterval(() => post({ type: "ALIVE", jobId: job.jobId }, ({ running }) => {
      if (!running) start();
    }), 15000);
  });
}

// Sends files to the server. The token is only handed on in memory: to the
// service worker, which goes on when the page is left, or to the upload run here.
async function sendRecordings(recordings, from, context) {
  if (!context) throw new Error("An upload must belong to a processing job.");
  const { base, token, id: server } = connection("process");
  const uploadState = context.uploadState ||= { resume: null, halted: false, dropped: new Set() };
  const uploadJob = { jobId: context.id, backend: base, token, recordings,
    resume: uploadState.resume?.base === base ? uploadState.resume : null };
  const events = [];
  const heard = (event) => events.push(uploadEvent(event, from, base, context));
  const active = await worker && (await navigator.serviceWorker.ready).active;
  checkStop();
  uploadState.halted = false;
  uploadState.dropped.clear();
  const uploadHalt = {
    stopped: () => uploadState.halted || context.abortController.signal.aborted,
    dropped: (id) => uploadState.dropped.has(id),
  };
  // Noted before it is sent, so that it can be deleted however this ends.
  for (const { id, sha256 } of recordings) {
    const item = [...items, ...shelved].find((entry) =>
      libraryOf(entry) === context.library && entry.item_id === id);
    if (!item || item.uploads?.some((known) => known.base === base && known.sha === sha256)) continue;
    item.uploads = [...(item.uploads || []), { base, sha: sha256 }];
    await persistItem(item);
  }
  try {
    if (active) await inWorker(active, uploadJob, heard);
    else await self.uploadRecordings(uploadJob, heard, uploadHalt);
  } catch (error) {
    // The upload does not go through request(); the status light hears it here.
    if (context.abortController.signal.aborted) throw stopped();
    emit("serverfailure", { server, error: Object.assign(error, { status: error.status || 500 }) });
    throw Object.assign(error, { server: true });
  } finally {
    await Promise.all(events);
  }
}

// Whether the server still holds every recording of this dataset.
async function onServer(datasetId) {
  try {
    const state = await request(`/datasets/${encodeURIComponent(datasetId)}/status`);
    return state.missing_count === 0 && state.item_count === usable().length;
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
  // Written anew from the recordings: a library may not have one yet.
  const manifest = renderManifest();
  if (manifest.items.length !== usable().length) throw new Error("The manifest must have exactly one entry for each recording.");
  for (const entry of manifest.items) {
    const source = items.find((item) => item.item_id === entry.item_id);
    if (!source) throw new Error(`Manifest item ${entry.item_id} has no recording.`);
    entry.rights_basis = entry.rights_basis?.trim() || $("datasetRightsBasis").value.trim();
    entry.provenance = entry.provenance?.trim() || `Imported locally: ${entry.item_id}`;
    Object.assign(entry, declared(source.pcm));
  }
  if ($("datasetAutoSplits").checked) assignInitialSplits(manifest.items, manifest.dataset_id);
  $("transformerDatasetId").value = manifest.dataset_id;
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
  const fft = window_();
  await transfer(manifest, fft);
  uploadComplete = sentAs();
  renderFiles();
  report(`Dataset ready · ${manifest.items.length} recording(s) are on the server.${renamed}`);
  await persist();
}

async function makeFrames(item, name, payload, facts, fft, job) {
  job.readingNow = `Processing ${name} · making frames…`;
  if (library_ === job.library) { readingNow = job.readingNow; report(job.readingNow); }
  track(item, "Making frames…", undefined, undefined, job);
  item.frames = { ...item.frames, [fft]: await inBackground({ frames: payload, fft }) };
  item.pcm = facts;
  item.state = "ADDED";
}

async function makeTokens(tokenizer, item, name, payload, facts, signal, job) {
  const seconds = tokenSteps(facts);
  job.readingNow = `Processing ${name} · tokenizing…`;
  if (library_ === job.library) { readingNow = job.readingNow; report(job.readingNow); }
  track(item, "Loading the tokenizer…", undefined, undefined, job);
  Object.assign(item, await tokenizer.tokens(payload, (second) => {
    const message = `Processing ${name} · tokenizing ${second}/${seconds} s…`;
    job.readingNow = message;
    if (library_ === job.library) report(message);
    track(item, `Tokenizing ${second}/${seconds} s`, second, seconds, job);
  }, signal), { pcm: facts });
  item.state = "ADDED";
}

// The training server gets what it does not hold: the tokens or frames, never
// the audio. A lost connection repeats the recording it hit, not the dataset.
async function transfer(manifest, fft, recordingOf = (entry) => items.find((candidate) => candidate.item_id === entry.item_id)) {
  for (const [index, entry] of manifest.items.entries()) {
    checkStop();
    if (givenUp()) throw stopped();
    const item = recordingOf(entry);
    const path = `/datasets/${encodeURIComponent(manifest.dataset_id)}/items/${encodeURIComponent(entry.item_id)}`;
    const doing = `Adding ${index + 1} of ${manifest.items.length} to the dataset: ${item.original_filename}`;
    await self.untilReached(async () => {
      report(`${doing}…`);
      const { available } = await request(`${path}/${fft ? `frames/${fft}` : "availability"}`);
      if (available) return;
      await request(`${path}/${fft ? `frames/${fft}` : "tokens"}`, {
        method: "PUT",
        headers: { "Source-Sha256": entry.audio_sha256, ...(fft ? {} : { "Input-Version": item.token_version }) },
        body: fft ? item.frames[fft] : item.tokens,
      }).catch(async (error) => {
        // Tokens of an older build of the page are made again by Process. A
        // library's are all there is of the recording and stay.
        if (error.status === 409 && !fft && !fromLibrary(item)) {
          delete item.tokens;
          await persistItem(item);
        }
        throw error;
      });
    }, { stopped: () => stop.signal.aborted || givenUp(), tell: (message) => report(`${doing}. ${message}`, true) });
  }
}

// The ID of a dataset the server holds completely, uploading what is missing.
export async function ensureDataset(tell, stopAsked = () => false) {
  waiting = tell;
  givenUp = stopAsked;
  try {
    return await preparedDataset();
  } finally {
    waiting = null;
    givenUp = () => false;
  }
}

async function preparedDataset() {
  await restored;
  const picked = localStorage.getItem("trainData") || "";
  if (picked.startsWith("server:")) return serverDataset(picked.slice(7));
  if (picked.startsWith("saved:")) return savedDataset(picked.slice(6));
  if (readingNow) report(readingNow);
  await reading;
  const datasetId = $("transformerDatasetId").value.trim();
  if (!items.length) {
    if (!datasetId) throw new Error("Add recordings under Libraries → Recordings first.");
    await request(`/datasets/${encodeURIComponent(datasetId)}/status`);
    return datasetId;
  }
  const failed = items.filter((item) => item.error);
  if (failed.length) throw new Error(`Retry or remove what could not be read: ${failed.map((item) => item.original_filename).join(", ")}`);
  const backend = chosen();
  // A library of tokens has no processing settings, and needs none.
  if (!backend && usable().some((item) => !fromLibrary(item))) throw new Error("Choose under Libraries → Recordings where the recordings are processed.");
  if (!usable().length) throw new Error("The recordings from a library hold tokens, which this model cannot use. Add audio files.");
  const unprocessed = usable().filter((item) => !doneAt(item, backend));
  if (unprocessed.length) throw new Error(`${unprocessed.length} recording(s) are not processed. Press Process under Libraries → Recordings.`);
  // Sending is asked for: a stop from before no longer holds.
  goOn();
  if (!$("datasetRightsConfirmed").checked) throw new Error("Confirm under Libraries → Recordings that you have permission to train on these recordings.");
  report("Checking what the server has…");
  if (uploadComplete !== sentAs() || !await onServer(datasetId)) {
    await upload();
  }
  return $("transformerDatasetId").value;
}

// Of a manifest's recordings, sends what the server lacks from whichever
// library holds them. Says which ones neither has.
async function sendHeld(manifest, fft) {
  const all = [...items, ...shelved];
  const found = new Map(manifest.items.map((entry) => [entry.item_id,
    all.find((item) => item.pcm?.audio_sha256 === entry.audio_sha256 && held(item, fft))]));
  const missing = [];
  for (const entry of manifest.items) {
    if (found.get(entry.item_id)) continue;
    const path = `/datasets/${encodeURIComponent(manifest.dataset_id)}/items/${encodeURIComponent(entry.item_id)}`;
    const { available } = await request(`${path}/${fft ? `frames/${fft}` : "availability"}`);
    if (!available) missing.push(entry.item_id);
  }
  if (missing.length) throw new Error(`${missing.length} recording(s) have no ${fft ? "frames" : "tokens"}, neither on the server nor in this browser. Load or process them under Libraries → Recordings: ${missing.join(", ")}`);
  const here_ = { ...manifest, items: manifest.items.filter((entry) => found.get(entry.item_id)) };
  await working(() => transfer(here_, fft, (entry) => found.get(entry.item_id)));
}

// A manifest the training server holds. One whose upload was not finished
// lacks recordings there, which this browser may still have.
async function serverDataset(id) {
  report(`Checking dataset ${id} on the server…`);
  const state = await request(`/datasets/${encodeURIComponent(id)}/status`);
  const fft = window_();
  // Frames are not part of the status, so each recording is asked about.
  if (!fft && !state.missing_count) return id;
  await reading;
  goOn();
  await sendHeld(await request(`/datasets/${encodeURIComponent(id)}`), fft);
  return id;
}

// A manifest kept in this browser: the server gets it, and of its recordings,
// from whichever library holds them, what it lacks.
async function savedDataset(name) {
  const saved = savedManifests().find((entry) => entry.name === name);
  if (!saved) throw new Error(`The manifest “${name}” is no longer here. Choose the training data again.`);
  goOn();
  const manifest = structuredClone(saved.manifest);
  const fft = window_();
  // The server adds to a dataset it has: one holding other recordings than
  // this manifest would train on those too, so this one gets an ID of its own.
  const stored_ = await request(`/datasets/${encodeURIComponent(manifest.dataset_id)}`).catch((error) => {
    if (error.status !== 404) throw error;
    return null;
  });
  const wanted = new Set(manifest.items.map((entry) => `${entry.item_id} ${entry.audio_sha256}`));
  if (stored_?.items.some((entry) => !wanted.has(`${entry.item_id} ${entry.audio_sha256}`))) {
    manifest.dataset_id = `dataset-${crypto.randomUUID()}`;
    keepManifest(name, manifest);
  }
  report("Checking the manifest…");
  await request("/datasets/validate", { method: "POST", json: manifest }).catch(async (error) => {
    // The same ID with other audio of a recording.
    if (error.status !== 409) throw error;
    manifest.dataset_id = `dataset-${crypto.randomUUID()}`;
    keepManifest(name, manifest);
    await request("/datasets/validate", { method: "POST", json: manifest });
  });
  await sendHeld(manifest, fft);
  return manifest.dataset_id;
}

// What Train in this browser learns from: the token files, or the frames for
// `fft`, of the library shown or of the manifest chosen on Train.
export async function browserData(fft) {
  await restored;
  await reading;
  const picked = localStorage.getItem("trainData") || "";
  if (picked.startsWith("server:")) throw new Error("A manifest on a server trains on that server. Choose other training data.");
  let chosenItems = items.filter((item) => !(fft && fromLibrary(item))).map((item) => ({ item, split: item.split, name: item.original_filename }));
  if (picked.startsWith("saved:")) {
    const saved = savedManifests().find((entry) => entry.name === picked.slice(6));
    if (!saved) throw new Error("The manifest is no longer here. Choose the training data again.");
    const all = [...items, ...shelved];
    chosenItems = saved.manifest.items.map((entry) => ({
      item: all.find((item) => item.pcm?.audio_sha256 === entry.audio_sha256 && held(item, fft)),
      split: entry.split,
      name: entry.item_id,
    }));
  }
  if (!chosenItems.length) throw new Error("Add recordings under Libraries → Recordings first.");
  const missing = chosenItems.filter(({ item }) => !item || !held(item, fft));
  if (missing.length) throw new Error(`This browser has no ${fft ? "frames" : "tokens"} for: ${missing.map((entry) => entry.name).join(", ")}. Press Process under Libraries → Recordings.`);
  return chosenItems.map(({ item, split }) => ({ id: item.item_id, held: split === "validation", skip: split === "test", data: fft ? item.frames[fft] : item.tokens }))
    .filter((entry) => !entry.skip);
}

const MANIFESTS = "trainingManifests";

// The training manifests kept in this browser, each under a name.
export function savedManifests() {
  return JSON.parse(localStorage.getItem(MANIFESTS) || "[]");
}

function storeManifests(all) {
  localStorage.setItem(MANIFESTS, JSON.stringify(all));
  emit("manifestschanged");
}

export function keepManifest(name, manifest) {
  storeManifests([...savedManifests().filter((entry) => entry.name !== name), { name, manifest }]
    .sort((a, b) => a.name.localeCompare(b.name)));
}

export function dropManifest(name) {
  storeManifests(savedManifests().filter((entry) => entry.name !== name));
}

// The recording libraries and what has tokens in each, to make a manifest of.
export async function processedRecordings() {
  await restored;
  const all = [...items, ...shelved];
  return libraries.map((name) => {
    const own = all.filter((item) => libraryOf(item) === name);
    return {
      library: name,
      total: own.length,
      recordings: own.filter((item) => item.pcm && item.tokens).map((item) => ({ item, name: named(item) })),
    };
  });
}

// A manifest of these recordings, from any of the libraries. The same audio
// counts once, and two recordings of one name are told apart.
export async function manifestOf(recordings) {
  await loaded;
  await persist();
  const datasetId = `dataset-${crypto.randomUUID()}`;
  const audio = new Set();
  const ids = new Set();
  const entries = [];
  for (const item of recordings) {
    if (audio.has(item.pcm.audio_sha256)) continue;
    audio.add(item.pcm.audio_sha256);
    let id = item.item_id;
    for (let copy = 2; ids.has(id); copy++) id = `${item.item_id.slice(0, 80)}-${copy}`;
    ids.add(id);
    const settings = await stored(stateKey(libraryOf(item))) || {};
    entries.push({
      item_id: id,
      ...declared(item.pcm),
      split: item.split || "train",
      provenance: provenance(item),
      rights_basis: item.rights_basis || settings.rights || FIELD_DEFAULTS.datasetRightsBasis,
      metadata: item.metadata,
    });
  }
  assignInitialSplits(entries, datasetId);
  return { manifest_version: 1, dataset_id: datasetId, description: FIELD_DEFAULTS.datasetDescription, items: entries };
}

for (const id of ["datasetDescription", "datasetRightsBasis", "datasetRightsConfirmed", "datasetAutoSplits", "transformerDatasetId"]) {
  $(id).addEventListener("change", () => {
    if (id === "datasetAutoSplits") changed();
    return persist();
  });
}

// Another place or model type keeps the results that fit it; the rest wait for
// Process.
function showDone() {
  showAdapter();
  renderFiles();
  const backend = chosen();
  const done = usable().filter((item) => doneAt(item, backend)).length;
  if (backend && items.length) report(`${done} of ${usable().length} recording(s) are processed there. Press Process for the rest.`);
}
function showDecode() {
  const field = $("processDecode");
  const here_ = where("process") === BROWSER;
  const [browserOption, serverOption] = [field.querySelector('[value="browser"]'), field.querySelector('[value="server"]')];
  browserOption.textContent = here_ ? "In this browser: a server gets only the result" : "In this browser: uploads the decoded audio";
  serverOption.textContent = `On the server: uploads your original files (of a video only its sound, decoded)${here_ ? " (choose a server under Where)" : ""}`;
  serverOption.disabled = here_;
  field.value = decodeAt();
}
$("processDecode").addEventListener("change", () => {
  localStorage.setItem("decode", $("processDecode").value);
  changed();
  showDone();
});
on("placeschanged", (step) => {
  if (step === "process") changed();
  showDecode();
  showDone();
});
on("serverschanged", () => {
  showDecode();
  renderFiles();
});
on("herechanged", () => renderFiles());
showDecode();
on("trainerchange", showDone);
// The window of the frames is a setting of another page.
on("viewshown", () => renderFiles());

$("stopProcessing").addEventListener("click", stopWork);
$("processRecordings").addEventListener("click", processRecordings);

// Names the adapter WebGPU computes on: one that is software is slower than
// the CPU choice, and looks the same otherwise.
let adapterText = "";
function showAdapter() {
  const hint = $("datasetAdapter");
  hint.textContent = adapterText;
  hint.hidden = chosen() !== "webgpu" || !adapterText;
}
async function findAdapter() {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) return;
  const info = adapter.info || {};
  const name = [info.vendor, info.architecture, info.device, info.description].filter(Boolean).join(" ") || "not named by this browser";
  const software = info.isFallbackAdapter || adapter.isFallbackAdapter || /swiftshader|llvmpipe|software|basic render/i.test(name);
  adapterText = `WebGPU adapter: ${name}${software ? " — a software adapter: no graphics card is used" : ""}.`;
  showAdapter();
}

const here = detect();
here.then(({ webgpuUnavailable: reason }) => {
  if (!reason) return findAdapter();
});

const libraryReport = (message, bad = false) => status("recordingLibraryStatus", message, bad);

// The input version this browser's tokens are made for.
async function inputVersion() {
  const { version } = await here;
  if (!version) throw new Error("This browser cannot run the tokenizer, so it cannot tell which tokens fit.");
  return version;
}

// The digest of the file each recording came from.
async function sources() {
  for (const item of items.filter((entry) => !entry.source_sha256)) {
    item.source_sha256 = await inBackground({ digest: item.sourceFile });
    await persistItem(item);
  }
  return new Set(items.map((item) => item.source_sha256));
}

// Write every recording's tokens and description to a library file.
async function saveLibrary() {
  await restored;
  await reading;
  const name = library_;
  if (!items.length) throw new Error("Add recordings under Libraries → Recordings first.");
  if (items.some((item) => !rightsBasis(item))) throw new Error("Enter the rights / license basis under Libraries → Recordings (Advanced).");
  const version = await inputVersion();
  // Tokens of an older build are dropped, so that Process makes them again.
  for (const item of items.filter((entry) => !fromLibrary(entry) && entry.tokens && entry.token_version !== version)) {
    delete item.tokens;
    await persistItem(item);
  }
  renderFiles();
  const missing = items.filter((item) => !item.tokens);
  if (missing.length) {
    throw new Error(`${missing.length} recording(s) have no tokens in this browser. Under Libraries → Recordings press Process, with Where set to the server that processed them (their tokens are downloaded) or to This browser (they are made here), then save.`);
  }
  await sources();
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
      duration_ms: item.pcm.duration_ms,
      sample_rate: item.pcm.sample_rate,
      channels: item.pcm.channels,
      provenance: provenance(item),
      rights_basis: rightsBasis(item),
      metadata: Object.fromEntries(Object.entries(item.metadata || {}).filter(([, value]) => typeof value === "string")),
    },
  }));
  const file = await writeLibrary(name, recordings);
  save(file, `${name.replace(/[^a-zA-Z0-9_-]+/g, "-")}.hmlib`);
  libraryReport(`Saved “${name}”: ${recordings.length} recording(s), ${formatBytes(file.size)}.`);
}

// Add a library's recordings to the list, skipping the ones it holds already.
async function loadLibrary(file) {
  await restored;
  await reading;
  await loaded;
  const version = await inputVersion();
  libraryReport(`Reading ${file.name}…`);
  const { name, recordings } = await readLibrary(file);
  // A file loads into the library of its name.
  await openLibrary(name.trim() || file.name);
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
      ...(library_ === FIRST_LIBRARY ? {} : { library: library_ }),
      item_id: safeItemId(entry.filename, index), original_filename: entry.filename,
      source_key: `library:${entry.source_sha256}`, source_sha256: entry.source_sha256,
      added: Date.now() + index, state: "ADDED", split: entry.split,
      metadata: entry.metadata, provenance: entry.provenance, rights_basis: entry.rights_basis,
      pcm: { audio_sha256: entry.source_sha256, duration_ms: entry.duration_ms, sample_rate: entry.sample_rate, channels: entry.channels },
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
  renderFiles();
  await persist();
  report(`${items.length} recording(s) in “${library_}”.`);
  libraryReport(`Loaded “${name}”: ${added} added, ${present} already in the list${other ? `, ${other} made by another version of the tokenizer and left out` : ""}.`);
}

const libraryFailed = (error) => libraryReport(error.message, true);
$("newLibrary").addEventListener("click", () => newLibrary().catch(libraryFailed));
$("loadLibrary").addEventListener("click", () => $("loadLibraryFile").click());
$("loadLibraryFile").addEventListener("change", (event) => {
  const [file] = event.target.files;
  event.target.value = "";
  if (file) loadLibrary(file).catch((error) => libraryReport(`Could not load ${file.name}: ${error.message}`, true));
});

// The name of the recording whose audio or file has this digest, if it is here.
export function nameOfAudio(sha) {
  const item = [...items, ...shelved].find((entry) => [entry.source_sha256, entry.pcm?.audio_sha256, entry.sent?.audio_sha256].includes(sha));
  return item && named(item);
}

// A server no longer holds this audio: nothing here counts on it.
export async function forgetServerAudio(base, sha) {
  for (const item of [...items, ...shelved]) {
    const sent = item.sent?.base === base && item.sent.audio_sha256 === sha;
    if (sent) delete item.sent;
    const before = item.uploads?.length || 0;
    if (before) item.uploads = item.uploads.filter((known) => known.base !== base || known.sha !== sha);
    if (sent || before !== (item.uploads?.length || 0)) await persistItem(item);
  }
  changed();
  renderFiles();
  await persist();
}
