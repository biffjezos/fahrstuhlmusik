// The heavy work on a recording, off the page's thread. One worker does one
// piece of work, so that its memory goes with it.
import { sha256Hex } from "./digest.js?v=dev";
import init, { pcm_file as pcmFile, unreadable_reason as unreadableReason } from "./pkg/audio_preprocessor.js";

async function answer(data) {
  if (data.digest) return sha256Hex(data.digest);
  if (data.planar) {
    const file = new Blob([pcmFile(data.rate, data.planar, data.channels)], { type: "application/vnd.fahrstuhlmusik.pcm" });
    return { payload: file, sha256: await sha256Hex(file) };
  }
  return unreadableReason(new Uint8Array(await data.file.arrayBuffer())) ?? null;
}

self.addEventListener("message", async ({ data }) => {
  try {
    await init();
    self.postMessage({ result: await answer(data) });
  } catch (error) {
    self.postMessage({ error: String(error.message ?? error) });
  }
});
