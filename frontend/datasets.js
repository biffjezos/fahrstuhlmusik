// The recordings: read them in the browser, keep them between visits and upload
// them to the server.
import init, * as library from "./pkg/audio_preprocessor.js";
import { browserTokenizer, detect } from "./browser-song.js?v=dev";
import { blobRequest, connection, request, connectedTo, save } from "./http.js?v=dev";
import { BROWSER, list, where } from "./servers.js?v=dev";
import { readLibrary, writeLibrary } from "./recording-library.js?v=dev";
import { getSettings } from "./settings.js?v=dev";
import { $, button, element, emit, on, status } from "./ui.js?v=dev";
import { decodeRecording, inBackground, sendable } from "./recording-decode.js?v=dev";
import { backendOf, chosen as computeChosen } from "./places.js?v=dev";

const DATABASE = "fahrstuhlmusik-dataset-workspace";
const STORE = "workspace";
// Each recording has a record of its own, so that one change writes one.
const itemKey = (id) => `item:${id}`;

// The places that make tokens in this browser.
const inBrowser = (backend) => backend === "cpu" || backend === "webgpu";
// What is known of a recording's result at `backend`: the audio that was sent to
// the server, or the audio this browser made its tokens of. Decoded audio itself
// is never kept.
// The seconds the tokenizer counts for a recording: it takes the audio in steps
// of just under one.
const tokenSteps = (facts) => Math.ceil(facts.duration_ms / 990);
// The time the rest takes at the pace since `from`, once a pace is known.
function timeLeft(done, total, from) {
  const seconds = (performance.now() - from.at) / 1000;
  if (done <= from.done || seconds < 5) return "";
  const left = Math.max(0, total - done) * seconds / (done - from.done);
  return ` · about ${left < 90 ? `${Math.ceil(left)} s` : `${Math.ceil(left / 60)} min`} left`;
}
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
const factsAt = (item, backend) => (inBrowser(backend) || fromLibrary(item) ? item.pcm : item.sent);
function doneAt(item, backend) {
  const fft = window_();
  if (fromLibrary(item)) return !fft && !!item.tokens && !!item.pcm;
  if (!backend) return false;
  if (inBrowser(backend)) return !!item.pcm && (fft ? !!item.frames?.[fft] : !!item.tokens);
  if (!sentFor(item, backend)) return false;
  return fft ? !!item.sent.frames?.includes(fft) : item.sent.tokens === true;
}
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
let current = null;

let items = [];
// What the training server holds completely: tokens or the frames of one window.
let uploadComplete = false;
let uploading = false;
// The recording whose upload was broken off, so that it can go on there.
let resume = null;
// Audio sent for recordings that are gone, not yet deleted on its server.
let discarded = [];
// What the upload run in this page is asked to leave out.
let halted = false;
const dropped = new Set();
const halt = { stopped: () => halted, dropped: (id) => dropped.has(id) };
const loaded = init();
// The person stopped the work: nothing goes on until they ask for it.
let stop = new AbortController();
const stopped = () => new Error("Stopped. What is done is kept.");
const checkStop = () => { if (stop.signal.aborted) throw stopped(); };
// A run the person started, from the first decode to the last upload.
let runAsked = false;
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
    discarded,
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
  items = recordings.sort((a, b) => a.added - b.added).map((item) => ({ ...item, state: "ADDED" }));
  // Decoded audio an earlier build kept is dropped: it is written over once.
  for (const item of items.filter((entry) => entry.payload)) {
    delete item.payload;
    await transact("readwrite", (store) => [store.put(item, itemKey(item.item_id))]);
  }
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
  discarded = state.discarded || [];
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

// Ask the server to delete what these recordings sent. What a dataset declares
// stays until the dataset is deleted.
function discard(gone) {
  const still = new Set(items.filter((item) => !gone.includes(item)).flatMap((item) => (item.uploads || []).map(({ sha }) => sha)));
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
  $("stopProcessing").hidden = !busy;
  $("stopProcessing").disabled = stop.signal.aborted;
}

// The upload may be running in the service worker.
function stopUpload() {
  halted = true;
  navigator.serviceWorker?.controller?.postMessage({ type: "STOP" });
}

// A removed recording is left out of an upload that runs.
function dropUpload(id) {
  dropped.add(id);
  navigator.serviceWorker?.controller?.postMessage({ type: "DROP", id });
}

function stopWork() {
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
  dropUpload(id);
  if (current?.id === id) current.abort.abort();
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
  transact("readwrite", (store) => [store.delete(itemKey(id))]).catch(notKept);
  return persist();
}

function renderFiles() {
  const backend = chosen();
  $("datasetFileList").replaceChildren(...items.map((item) => {
    const artist = item.metadata?.artist_name || "Artist not identified";
    const title = item.metadata?.track_name || item.original_filename;
    const facts = factsAt(item, backend) || item.sent || item.pcm;
    const audio = facts
      ? ` · ${(facts.duration_ms / 1000).toFixed(1)} s · ${facts.sample_rate} Hz · ${facts.channels} ch`
      : "";
    const remove = button("Remove", () => removeItem(item.item_id));
    remove.disabled = uploading;
    return element("div", { className: "dataset-file-row" }, [
      element("div", {}, [
        element("strong", { textContent: item.original_filename }),
        element("div", { className: "small-muted", textContent: `${artist} · ${title}${audio} · ${fromLibrary(item) ? "tokens from a library, no audio" : formatBytes(item.sourceFile.size)}` }),
        ...(item.note ? [element("div", { className: "small-muted", textContent: `Note: ${item.note}` })] : []),
        ...(item.error ? [
          element("div", { className: "small-muted", textContent: `Failed: ${item.error}` }),
          button("Retry", () => retry(item)),
        ] : []),
      ]),
      element("span", { className: "tag-muted", textContent: stateOf(item, backend) }),
      remove,
    ]);
  }));
  for (const id of ["datasetManifestEditor", "datasetDescription", "datasetRightsBasis", "datasetRightsConfirmed", "datasetAutoSplits"]) {
    $(id).disabled = uploading;
  }
  const processed = items.filter((item) => doneAt(item, backend));
  emit("datasetschanged", {
    total: items.length,
    processed: processed.length,
    seconds: processed.reduce((sum, item) => sum + factsAt(item, backend).duration_ms / 1000, 0),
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
      ...declared(factsAt(item, chosen())),
      split: item.split || "train",
      provenance: provenance(item),
      rights_basis: rightsBasis(item),
      metadata: item.metadata,
    })),
  };
  $("datasetManifestEditor").value = JSON.stringify(manifest, null, 2);
  return manifest;
}

// Decode the new recordings to the server's PCM format.
// Take each waiting recording all the way to its result at `backend`: tokens
// made here, or the audio on the server. One at a time, and no decoded audio is
// kept.
async function read(backend) {
  await loaded;
  const pending = waitingAt(backend);
  const context = new AudioContext();
  let tokenizer = null;
  const originals = [];
  try {
    for (const [index, item] of pending.entries()) {
      if (stop.signal.aborted) break;
      if (!items.includes(item)) continue;
      current = { id: item.item_id, abort: new AbortController() };
      const name = `${index + 1} of ${pending.length}: ${item.original_filename}`;
      try {
        // Sent before and not tokenized yet: the server has it.
        if (!inBrowser(backend) && sentFor(item, backend)) continue;
        // A file the server reads itself is not decoded here.
        if (backend === "original" && await sendable(item.sourceFile)) {
          readingNow = `Checking ${name}…`;
          report(readingNow);
          originals.push({ id: item.item_id, name: item.original_filename, blob: item.sourceFile, sha256: await inBackground({ digest: item.sourceFile }) });
          continue;
        }
        const { payload, sha256, facts } = await decode(context, item, name);
        // Removed or stopped while it was decoded: nothing more is done with it.
        if (!items.includes(item) || stop.signal.aborted) continue;
        if (inBrowser(backend) && window_()) {
          await makeFrames(item, name, payload, facts, window_());
        } else if (inBrowser(backend)) {
          tokenizer ||= browserTokenizer(backend);
          await makeTokens(tokenizer, item, name, payload, facts, AbortSignal.any([stop.signal, current.abort.signal]));
        } else {
          await sendRecordings([{ id: item.item_id, name: item.original_filename, blob: payload, sha256 }],
            backend === "original" ? "container" : "decoded");
        }
      } catch (error) {
        // A tokenizer that failed or was stopped is not used again.
        tokenizer?.close();
        tokenizer = null;
        // Stopped or removed: nothing is wrong with the recording.
        if (stop.signal.aborted || !items.includes(item)) continue;
        // The server or the connection failing is not this file's fault.
        if (error.server) throw error;
        await fail(item, error.message || "no reason given");
      } finally {
        if (item.state === "READING" || item.state === "UPLOADING") item.state = "ADDED";
      }
      // Kept at once: a later run goes on with the ones still to do.
      await persistItem(item);
      renderFiles();
    }
    const wanted = originals.filter((file) => items.some((item) => item.item_id === file.id));
    if (wanted.length && !stop.signal.aborted) await sendRecordings(wanted, "file");
    if (!inBrowser(backend) && !stop.signal.aborted) await processOnServer(pending, backend, window_());
  } finally {
    tokenizer?.close();
    current = null;
    readingNow = "";
    await context.close();
    renderFiles();
  }
}

// The server makes the tokens, or for a window `fft` the frames, of what was sent: all are queued at once, so that
// it goes on with them when this page is closed, and then watched.
async function processOnServer(pending, backend, fft) {
  const sent = pending.filter((item) => items.includes(item) && !item.error && sentFor(item, backend));
  if (!sent.length) return;
  // Frames are computed on the processor; tokens on the training device.
  const device = fft ? null : computeChosen("process");
  if (!fft && !device) throw new Error("Choose the backend that tokenizes under Backend.");
  const url = (item) => `/audio/${item.sent.audio_sha256}/${fft ? `frames/${fft}` : "tokens"}`;
  const doing = fft ? "Making frames on the server" : "Tokenizing on the server";
  const open = new Map();
  const settle = async (item, state) => {
    if (state.state === "done") {
      if (fft) item.sent.frames = [...new Set([...(item.sent.frames || []), fft])];
      else item.sent.tokens = true;
      await persistItem(item);
    } else if (state.state === "failed") {
      await fail(item, state.error);
    } else if (state.state === "none") {
      throw Object.assign(new Error("The server dropped the processing. Press Process again."), { server: true });
    } else {
      open.set(item, state);
      return;
    }
    open.delete(item);
    renderFiles();
  };
  try {
    for (const item of sent) {
      checkStop();
      const asked = fft ? { method: "POST" } : { method: "POST", json: { backend: device.backend, card: device.cards[0] } };
      await settle(item, await request(url(item), { server: "process", ...asked }).catch(async (error) => {
        if (error.status === 404) {
          delete item.sent;
          await persistItem(item);
          error.message = `The server no longer holds ${item.original_filename}. Press Process again.`;
        }
        throw error;
      }));
    }
    const paces = new Map();
    const secondsOf = (facts) => (fft ? Math.ceil(facts.duration_ms / 1000) : tokenSteps(facts));
    while (open.size) {
      const [item, state] = [...open].find(([, known]) => known.state === "running") || [...open][0];
      readingNow = `${doing} · ${sent.length - open.size + 1} of ${sent.length}: ${item.original_filename}${
        state.state === "running" ? ` · ${state.segments} of about ${secondsOf(item.sent)} s${
          timeLeft(state.segments, secondsOf(item.sent), paces.get(item) || paces.set(item, { done: state.segments, at: performance.now() }).get(item))}` : state.waiting ? ` · waiting: ${state.waiting}` : ""}…`;
      report(readingNow);
      await new Promise((resolve) => setTimeout(resolve, 1000));
      for (const waitingItem of [...open.keys()]) {
        checkStop();
        // Removed meanwhile: deleting its audio ended its tokenizing.
        if (!items.includes(waitingItem)) open.delete(waitingItem);
        else await settle(waitingItem, await request(url(waitingItem), { server: "process" }));
      }
    }
  } catch (error) {
    if (!stop.signal.aborted) throw error;
    await Promise.all([...open.keys()].map((item) => request(url(item), { server: "process", method: "DELETE" })));
  }
}

async function fail(item, reason) {
  item.error = reason;
  item.state = "UNREADABLE";
  report(`Could not process ${item.original_filename}: ${reason}`, true);
  await persistItem(item);
}

async function decode(context, item, name) {
  readingNow = `Processing ${name} · decoding…`;
  report(readingNow);
  item.state = "READING";
  renderFiles();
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

function readPending(backend) {
  reading = reading.then(() => read(backend)).catch((error) => {
    report(stop.signal.aborted ? "Stopped. What is done is kept." : `Processing ended: ${error.message}`, !stop.signal.aborted);
    return error;
  });
  return reading;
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
  runAsked = true;
  emit("busy", { source: "upload", running: true });
  showControls();
  try {
    await deleteDiscarded();
    for (const item of items.filter((entry) => entry.error)) await forget(item);
    renderFiles();
    const ended = await readPending(backend);
    await assignSplits();
    renderFiles();
    await persist();
    if (ended || !usable().length) return;
    const done = usable().filter((item) => doneAt(item, backend)).length;
    const failed = items.filter((item) => item.error).map((item) => item.original_filename);
    const rest = `${failed.length ? `. Failed: ${failed.join(", ")}` : ""}${stop.signal.aborted && done + failed.length < usable().length ? ". Stopped" : ""}`;
    report(`${done} of ${usable().length} recording(s) processed${rest}.`, !!failed.length);
  } catch (error) {
    // Process never ends without saying why.
    report(`Processing ended: ${error.message}`, true);
  } finally {
    emit("busy", { source: "upload", running: false });
    runAsked = false;
    showControls();
  }
}

// What the upload says while it runs; `from` is what was sent.
async function uploadEvent(event, from, base) {
  const item = items.find((entry) => entry.item_id === event.id);
  if (event.message) report(event.message);
  if (event.resume) {
    resume = { base, ...event.resume };
    persist();
  }
  if (!item) return;
  if (event.facts) {
    item.sent = { base, from, ...declared(event.facts) };
    item.state = "ADDED";
    resume = null;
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
    const start = () => post({ type: "UPLOAD", job }, (event) => {
      if (event.done) end();
      else if (event.error) end(event.error);
      else {
        job.resume = event.resume || job.resume;
        tell(event);
      }
    });
    start();
    watch = setInterval(() => post({ type: "ALIVE" }, ({ running }) => {
      if (!running) start();
    }), 15000);
  });
}

// Sends files to the server. The token is only handed on in memory: to the
// service worker, which goes on when the page is left, or to the upload run here.
async function sendRecordings(recordings, from) {
  const { base, token, id: server } = connection("process");
  const job = { backend: base, token, recordings, resume: resume?.base === base ? resume : null };
  const events = [];
  const heard = (event) => events.push(uploadEvent(event, from, base));
  const active = await worker && (await navigator.serviceWorker.ready).active;
  checkStop();
  halted = false;
  // Noted before it is sent, so that it can be deleted however this ends.
  for (const { id, sha256 } of recordings) {
    const item = items.find((entry) => entry.item_id === id);
    if (!item || item.uploads?.some((known) => known.base === base && known.sha === sha256)) continue;
    item.uploads = [...(item.uploads || []), { base, sha: sha256 }];
    await persistItem(item);
  }
  try {
    if (active) await inWorker(active, job, heard);
    else await self.uploadRecordings(job, heard, halt);
  } catch (error) {
    // The upload does not go through request(); the status light hears it here.
    if (stop.signal.aborted) throw stopped();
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
  let manifest;
  try {
    manifest = JSON.parse($("datasetManifestEditor").value);
  } catch (error) {
    throw new Error(`The manifest has an error: ${error.message}`);
  }
  if (manifest?.items?.length !== usable().length) throw new Error("The manifest must have exactly one entry for each recording.");
  for (const entry of manifest.items) {
    const source = items.find((item) => item.item_id === entry.item_id);
    if (!source) throw new Error(`Manifest item ${entry.item_id} has no recording.`);
    entry.rights_basis = entry.rights_basis?.trim() || $("datasetRightsBasis").value.trim();
    entry.provenance = entry.provenance?.trim() || `Imported locally: ${entry.item_id}`;
    Object.assign(entry, declared(factsAt(source, chosen())));
  }
  if ($("datasetAutoSplits").checked) assignInitialSplits(manifest.items, manifest.dataset_id);
  $("transformerDatasetId").value = manifest.dataset_id;
  const backend = chosen();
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
  // Recordings from a library are sent as their tokens whatever the choice.
  const part = (wanted) => ({ ...manifest, items: manifest.items.filter((entry) => wanted(items.find((item) => item.item_id === entry.item_id))) });
  const fft = window_();
  if (inBrowser(backend)) await (fft ? transferFrames(manifest, fft) : transferTokens(manifest));
  else {
    if (!fft) await transferTokens(part(fromLibrary));
    const processed = part((item) => !fromLibrary(item));
    if (connectedTo("process") === connectedTo("train")) await link(processed, fft);
    else await handOn(processed, fft);
  }
  uploadComplete = sentAs();
  renderFiles();
  report(`Dataset ready · ${manifest.items.length} recording(s) are on the server.${renamed}`);
  await persist();
}

// Ties each entry to what the server made of its recording.
async function link(manifest, fft) {
  for (const [index, entry] of manifest.items.entries()) {
    checkStop();
    const item = items.find((candidate) => candidate.item_id === entry.item_id);
    report(`Adding ${index + 1} of ${manifest.items.length} to the dataset: ${item.original_filename}…`);
    const { available } = await request(`/datasets/${encodeURIComponent(manifest.dataset_id)}/items/${encodeURIComponent(entry.item_id)}/${fft ? `frames/${fft}` : "availability"}`);
    if (available) continue;
    if (fft) item.sent.frames = item.sent.frames.filter((made) => made !== fft);
    else delete item.sent;
    await persistItem(item);
    throw new Error(`The server no longer holds ${item.original_filename}. Press Process on the Recordings tab.`);
  }
}

// Another server made the tokens or frames than the one that trains: the page
// takes them there, never the audio.
async function handOn(manifest, fft) {
  const version = fft ? null : await inputVersion();
  for (const [index, entry] of manifest.items.entries()) {
    checkStop();
    const item = items.find((candidate) => candidate.item_id === entry.item_id);
    report(`Passing on ${index + 1} of ${manifest.items.length}: ${item.original_filename}…`);
    const made = `/audio/${entry.audio_sha256}/${fft ? `frames/${fft}/data` : `tokens/${version}`}`;
    const file = await blobRequest(made, { server: "process" });
    await request(`/datasets/${encodeURIComponent(manifest.dataset_id)}/items/${encodeURIComponent(entry.item_id)}/${fft ? `frames/${fft}` : "tokens"}`, {
      method: "PUT",
      headers: { "Source-Sha256": entry.audio_sha256, ...(fft ? {} : { "Input-Version": version }) },
      body: file,
    });
  }
}

async function makeFrames(item, name, payload, facts, fft) {
  readingNow = `Processing ${name} · making frames…`;
  report(readingNow);
  item.frames = { ...item.frames, [fft]: await inBackground({ frames: payload, fft }) };
  item.pcm = facts;
  item.state = "ADDED";
}

// The server gets the frames made here instead of the audio.
async function transferFrames(manifest, fft) {
  let done = 0;
  for (const entry of manifest.items) {
    checkStop();
    const item = items.find((candidate) => candidate.item_id === entry.item_id);
    report(`Sending the frames of ${++done} of ${manifest.items.length}: ${item.original_filename}…`);
    await request(`/datasets/${encodeURIComponent(manifest.dataset_id)}/items/${encodeURIComponent(entry.item_id)}/frames/${fft}`, {
      method: "PUT",
      headers: { "Source-Sha256": entry.audio_sha256 },
      body: item.frames[fft],
    });
  }
}

async function makeTokens(tokenizer, item, name, payload, facts, signal) {
  const seconds = tokenSteps(facts);
  readingNow = `Processing ${name} · tokenizing…`;
  report(readingNow);
  // Timed from the first step: loading the encoder is not part of the pace.
  let from = null;
  Object.assign(item, await tokenizer.tokens(payload, (second) => {
    from ||= { done: second, at: performance.now() };
    report(`Processing ${name} · tokenizing ${second}/${seconds} s${timeLeft(second, seconds, from)}…`);
  }, signal), { pcm: facts });
  item.state = "ADDED";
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
      // Tokens of an older build of the page are made again by Process. A
      // library's are all there is of the recording and stay.
      if (error.status === 409 && !fromLibrary(item)) {
        delete item.tokens;
        await persistItem(item);
      }
      throw error;
    });
  }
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
  const backend = chosen();
  if (!backend) throw new Error("Choose on the Recordings tab where the recordings are processed.");
  if (!usable().length) throw new Error("The recordings from a library hold tokens, which this model cannot use. Add audio files.");
  const unprocessed = usable().filter((item) => !doneAt(item, backend));
  if (unprocessed.length) throw new Error(`${unprocessed.length} recording(s) are not processed. Press Process on the Recordings tab.`);
  // Sending is asked for: a stop from before no longer holds.
  goOn();
  if (!$("datasetRightsConfirmed").checked) throw new Error("Confirm on the Recordings tab that you have permission to train on these recordings.");
  report("Checking what the server has…");
  if (uploadComplete !== sentAs() || !await onServer(datasetId)) {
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
  if (!confirm(`Delete dataset "${id}" and every recording sent from here from the server? Recordings, tokens and training examples cannot be restored. Trained models and the files in this browser are kept.`)) return;
  try {
    // A dataset the server never got has nothing of its own, but audio may have been sent.
    await request(`/datasets/${encodeURIComponent(id)}`, { method: "DELETE" }).catch((error) => {
      if (error.status !== 404) throw error;
    });
    resume = null;
    changed();
    await discard(items);
    for (const item of items) {
      delete item.sent;
      delete item.uploads;
      await persistItem(item);
    }
    renderFiles();
    await persist();
    report(`Dataset "${id}" was deleted from the server.`);
  } catch (error) {
    report(error.message, true);
  }
});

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
  field.querySelector('[value="server"]').disabled = here_;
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
  const name = $("libraryName").value.trim();
  if (!name) throw new Error("Enter a library name.");
  if (!items.length) throw new Error("Add recordings on the Recordings tab first.");
  if (items.some((item) => !rightsBasis(item))) throw new Error("Enter the rights / license basis on the Recordings tab (Advanced).");
  const version = await inputVersion();
  // Tokens of an older build are dropped, so that Process makes them again.
  for (const item of items.filter((entry) => !fromLibrary(entry) && entry.tokens && entry.token_version !== version)) {
    delete item.tokens;
    await persistItem(item);
  }
  renderFiles();
  const missing = items.filter((item) => !item.tokens);
  if (missing.length) {
    throw new Error(`${missing.length} recording(s) have no tokens in this browser. On the Recordings tab, choose this browser (CPU or WebGPU) under Tokenize, press Process, then save.`);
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
  if (!$("libraryName").value.trim()) $("libraryName").value = name;
  renderFiles();
  await persist();
  libraryReport(`Loaded “${name}”: ${added} added, ${present} already in the list${other ? `, ${other} made by another version of the tokenizer and left out` : ""}.`);
}

$("saveLibrary").addEventListener("click", () => saveLibrary().catch((error) => libraryReport(error.message, true)));
$("loadLibrary").addEventListener("click", () => $("loadLibraryFile").click());
$("loadLibraryFile").addEventListener("change", (event) => {
  const [file] = event.target.files;
  event.target.value = "";
  if (file) loadLibrary(file).catch((error) => libraryReport(`Could not load ${file.name}: ${error.message}`, true));
});

on("viewshown", (view) => {
  if (view === "recordings") renderFiles();
});
