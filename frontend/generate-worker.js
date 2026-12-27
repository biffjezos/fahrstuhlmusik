// Generates and tokenizes on this computer, off the page's thread.
import init, { codec_url as codecUrl, generate, generate_spectral as generateSpectral, input_version as inputVersion, model_info as modelInfo, new_model as newModel, new_model_precision as newModelPrecision, Splitter, Tokenizer, webgpu_unavailable as webgpuUnavailable } from "./pkg-song/song_wasm.js";

const CACHE = "encodec";

// Downloaded once, then kept by the browser.
async function codecWeights(url) {
  const cache = await caches.open(CACHE);
  let response = await cache.match(url);
  if (!response) {
    response = await fetch(url);
    if (!response.ok) throw new Error(`HTTP ${response.status} for the EnCodec weights`);
    await cache.put(url, response.clone());
  }
  return response.arrayBuffer();
}

const piece = (wav, report) => self.postMessage({ wav, report }, [wav.buffer]);

async function make({ trainer, backend, model, seconds, temperature, seed }) {
  if (trainer === "spectral") {
    piece(await generateSpectral(backend, new Uint8Array(model), seconds, temperature));
    return;
  }
  const codec = await codecWeights(codecUrl());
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
    if (!await tokenizing(data)) {
      await make(data);
      self.postMessage({ done: true });
    }
  } catch (error) {
    const message = String(error.message ?? error);
    // A bad download is not kept: the next song fetches it again.
    if (message.startsWith("EnCodec weights")) await caches.delete(CACHE);
    self.postMessage({ error: message });
  }
});
