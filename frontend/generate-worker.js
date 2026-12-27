// Generates and tokenizes on this computer, off the page's thread.
import init, { codec_url as codecUrl, generate, generate_spectral as generateSpectral, input_version as inputVersion, model_info as modelInfo, new_model as newModel, Tokenizer, webgpu_unavailable as webgpuUnavailable } from "./pkg-song/song_wasm.js";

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

// Kept for the recordings that follow.
let tokenizer = null;

async function tokens({ backend, pcm }) {
  tokenizer ||= await Tokenizer.open(backend, new Uint8Array(await codecWeights(codecUrl())));
  const file = await tokenizer.tokenize(new Uint8Array(pcm),
    (segments) => self.postMessage({ segments }));
  self.postMessage({ tokens: file, version: inputVersion() }, [file.buffer]);
}

self.addEventListener("message", async ({ data }) => {
  try {
    await init();
    if (data.detect) {
      self.postMessage({ webgpuUnavailable: await webgpuUnavailable() ?? null, version: inputVersion() });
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
    if (data.pcm) await tokens(data);
    else {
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
