// Generates one song on this computer's CPU, off the page's thread.
import init, { generate } from "./pkg-song/song_wasm.js";

self.addEventListener("message", async ({ data }) => {
  try {
    await init();
    generate(new Uint8Array(data.model), new Uint8Array(data.codec), data.seconds, data.temperature, BigInt(data.seed),
      (wav, frames) => self.postMessage({ wav, frames }, [wav.buffer]));
    self.postMessage({ done: true });
  } catch (error) {
    self.postMessage({ error: String(error.message ?? error) });
  }
});
