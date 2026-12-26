// SHA-256 of a file, read piece by piece so that it is never held whole. Used
// by the page and by its worker.
import init, { Digest } from "./pkg/audio_preprocessor.js";

const PIECE = 1 << 23;

export async function sha256Hex(blob) {
  await init();
  const digest = new Digest();
  for (let at = 0; at < blob.size; at += PIECE) digest.update(new Uint8Array(await blob.slice(at, at + PIECE).arrayBuffer()));
  return digest.finish();
}
