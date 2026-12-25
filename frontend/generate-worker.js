// Generates one song on this computer's CPU, off the page's thread.
import init, { codec_url as codecUrl, generate } from "./pkg-song/song_wasm.js";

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

self.addEventListener("message", async ({ data }) => {
  try {
    await init();
    const codec = await codecWeights(codecUrl());
    await generate(new Uint8Array(data.model), new Uint8Array(codec), data.seconds, data.temperature, BigInt(data.seed),
      (wav, report) => self.postMessage({ wav, report: JSON.parse(report) }, [wav.buffer]));
    self.postMessage({ done: true });
  } catch (error) {
    const message = String(error.message ?? error);
    // A bad download is not kept: the next song fetches it again.
    if (message.startsWith("EnCodec weights")) await caches.delete(CACHE);
    self.postMessage({ error: message });
  }
});
