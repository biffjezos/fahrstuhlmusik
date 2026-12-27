// The heavy work on a recording, off the page's thread. One worker does one
// piece of work, so that its memory goes with it.
import { sha256Hex } from "./digest.js?v=dev";
import init, { pcm_header as pcmHeader, pcm_piece as pcmPiece, check_sendable as checkSendable, audio_track as audioTrack, decode_audio as decodeAudio } from "./pkg/audio_preprocessor.js";

// The Spectral model's frames of an upload file, made by the module that also
// generates in this browser; loaded only when asked for.
async function spectralFrames(pcm, fftSize) {
  const song = await import("./pkg-song/song_wasm.js");
  await song.default();
  return new Blob([song.spectral_frames(new Uint8Array(await pcm.arrayBuffer()), fftSize)]);
}

// Frames converted at a time.
const PIECE = 1 << 20;

// The upload file of decoded audio, made piece by piece.
function pcmFile({ planar, rate, channels }) {
  const frames = planar.length / channels;
  const parts = [pcmHeader(rate, channels, frames)];
  for (let at = 0; at < frames; at += PIECE) {
    const length = Math.min(PIECE, frames - at);
    const piece = new Float32Array(length * channels);
    for (let c = 0; c < channels; c++) piece.set(planar.subarray(c * frames + at, c * frames + at + length), c * length);
    parts.push(pcmPiece(piece, channels));
  }
  return new Blob(parts, { type: "application/vnd.fahrstuhlmusik.pcm" });
}

async function answer(data) {
  if (data.digest) return sha256Hex(data.digest);
  if (data.frames) return spectralFrames(data.frames, data.fft);
  if (data.planar) {
    const file = pcmFile(data);
    return { payload: file, sha256: await sha256Hex(file) };
  }
  const file = new Uint8Array(await (data.decode || data.sendable).arrayBuffer());
  if (data.sendable) {
    try {
      checkSendable(file);
      return { whole: true };
    } catch {
      // Throws if the file has no audio that may be copied out of it.
      const track = new Blob([audioTrack(file)], { type: "audio/aac" });
      return { track };
    }
  }
  const audio = decodeAudio(file);
  return { planar: audio.planar, rate: audio.sample_rate, channels: audio.channels, mayBeHeAac: audio.may_be_he_aac };
}

self.addEventListener("message", async ({ data }) => {
  try {
    await init();
    const result = await answer(data);
    self.postMessage({ result }, result?.planar ? [result.planar.buffer] : []);
  } catch (error) {
    self.postMessage({ error: String(error.message ?? error) });
  }
});
