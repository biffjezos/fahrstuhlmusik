// Generates and tokenizes on this computer, off the page's thread.
import "./api.js?v=dev";
import init, { codec_url as codecUrl, generate, generate_spectral as generateSpectral, input_version as inputVersion, model_info as modelInfo, new_model as newModel, new_model_precision as newModelPrecision, Splitter, Tokenizer, train_spectral as trainSpectral, train_transformer as trainTransformer, webgpu_unavailable as webgpuUnavailable } from "./pkg-song/song_wasm.js";

const CACHE = "encodec";

// The browser's cache, or else its database: some browsers refuse one of them.
function database(mode, work) {
  return new Promise((resolve, reject) => {
    const open = indexedDB.open("fahrstuhlmusik-codec", 1);
    open.onupgradeneeded = () => open.result.createObjectStore("files");
    open.onerror = () => reject(open.error);
    open.onsuccess = () => {
      const transaction = open.result.transaction("files", mode);
      const asked = work(transaction.objectStore("files"));
      transaction.oncomplete = () => { open.result.close(); resolve(asked.result); };
      transaction.onabort = () => { open.result.close(); reject(transaction.error); };
    };
  });
}

async function keptWeights(url) {
  const cached = await caches.open(CACHE).then((cache) => cache.match(url)).catch(() => undefined);
  if (cached) return cached.arrayBuffer();
  return database("readonly", (store) => store.get(url)).catch(() => undefined);
}

// Downloaded once, then kept by the browser. `note` is told where they come
// from, and why they could not be kept.
async function codecWeights(url, note = () => {}) {
  const kept = await keptWeights(url);
  if (kept) return kept;
  note("Downloading EnCodec (76 MB)…");
  // Asks the browser not to drop what this page keeps when space runs low.
  await navigator.storage?.persist?.().catch(() => false);
  let shown = 0;
  const file = await self.download(async (from, signal) => {
    const response = await fetch(url, { signal, headers: from ? { Range: `bytes=${from}-` } : {} });
    if (!response.ok) throw Object.assign(new Error(`HTTP ${response.status} for the EnCodec weights`), { status: response.status });
    return response;
  }, {
    tell: note,
    progress: (done) => {
      if (done - shown < 2e6) return;
      shown = done;
      note(`Downloading EnCodec · ${(done / 1e6).toFixed(0)} of 76 MB…`);
    },
  });
  const bytes = await file.arrayBuffer();
  await caches.open(CACHE).then((cache) => cache.put(url, new Response(bytes.slice(0))))
    .catch(() => database("readwrite", (store) => store.put(bytes, url)))
    .catch((error) => note(`This browser cannot keep EnCodec (${error?.name}: ${error?.message}): it is downloaded again next time.`));
  return bytes;
}

const forgetWeights = (url) => Promise.all([
  caches.delete(CACHE).catch(() => false),
  database("readwrite", (store) => store.delete(url)).catch(() => undefined),
]);

const piece = (wav, report) => self.postMessage({ wav, report }, [wav.buffer]);

async function make({ trainer, backend, model, seconds, temperature, seed }) {
  if (trainer === "spectral") {
    piece(await generateSpectral(backend, new Uint8Array(model), seconds, temperature));
    return;
  }
  const codec = await codecWeights(codecUrl(), (note) => self.postMessage({ note }));
  await generate(backend, new Uint8Array(model), new Uint8Array(codec), seconds, temperature, BigInt(seed),
    (wav, report) => piece(wav, JSON.parse(report)));
}

// One of these per worker: the encoder of a pool's worker, kept for all the
// segments it gets, or the recording a splitting worker cuts up.
let tokenizer = null;
let splitter = null;

// Tokenizing, one question at a time; false if `data` asks for something else.
async function tokenizing(data) {
  if (data.open) {
    tokenizer = await Tokenizer.open(data.open, new Uint8Array(await codecWeights(codecUrl())));
    self.postMessage({ opened: true });
  } else if (data.split) {
    splitter = new Splitter(new Uint8Array(data.split));
    self.postMessage({ split: true });
  } else if (data.next) {
    self.postMessage({ segment: splitter.next_segment() ?? null });
  } else if (data.segment) {
    const ids = await tokenizer.encode(...data.segment);
    self.postMessage({ ids }, [ids.buffer]);
  } else if (data.assemble) {
    const file = splitter.assemble(data.assemble);
    self.postMessage({ tokens: file, version: inputVersion() }, [file.buffer]);
  } else {
    return false;
  }
  return true;
}

self.addEventListener("message", async ({ data }) => {
  try {
    await init();
    if (data.detect) {
      const unavailable = await webgpuUnavailable() ?? null;
      const precisions = { cpu: await newModelPrecision("cpu") };
      if (unavailable === null) precisions.webgpu = await newModelPrecision("webgpu");
      self.postMessage({ webgpuUnavailable: unavailable, version: inputVersion(), precisions });
      return;
    }
    if (data.describe) {
      self.postMessage({ info: JSON.parse(modelInfo(new Uint8Array(data.describe))) });
      return;
    }
    if (data.create) {
      const file = newModel(data.create.name, JSON.stringify(data.create.model), data.create.precision);
      self.postMessage({ file }, [file.buffer]);
      return;
    }
    if (data.train) {
      const { model, ids, files, validation, fft, epochs, learningRate, checkpointEvery } = data.train;
      const bytes = files.map((file) => new Uint8Array(file));
      const event = (report, file) => self.postMessage({ step: JSON.parse(report), model: file }, file ? [file.buffer] : []);
      if (fft) await trainSpectral(new Uint8Array(model), bytes, fft, epochs, event);
      else await trainTransformer(new Uint8Array(model), ids, bytes, new Uint8Array(validation), epochs, learningRate, checkpointEvery, event);
      self.postMessage({ done: true });
      return;
    }
    if (!await tokenizing(data)) {
      await make(data);
      self.postMessage({ done: true });
    }
  } catch (error) {
    const message = String(error.message ?? error);
    // A bad download is not kept: the next song fetches it again.
    if (message.startsWith("EnCodec weights")) await forgetWeights(codecUrl());
    self.postMessage({ error: message });
  }
});
