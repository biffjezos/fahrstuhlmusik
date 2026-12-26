// The heavy work on a recording, off the page's thread. One worker does one
// piece of work, so that its memory goes with it.
import init, { Digest, pcm_file as pcmFile, unreadable_reason as unreadableReason } from "./pkg/audio_preprocessor.js";

// A file is hashed in pieces of this size, so that it is never held whole.
const PIECE = 1 << 23;

async function digestOf(file) {
  const digest = new Digest();
  for (let at = 0; at < file.size; at += PIECE) digest.update(new Uint8Array(await file.slice(at, at + PIECE).arrayBuffer()));
  return digest.finish();
}

async function answer(data) {
  if (data.digest) return digestOf(data.digest);
  if (data.planar) {
    const file = new Blob([pcmFile(data.rate, data.planar, data.channels)], { type: "application/vnd.fahrstuhlmusik.pcm" });
    return { payload: file, sha256: await digestOf(file) };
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
